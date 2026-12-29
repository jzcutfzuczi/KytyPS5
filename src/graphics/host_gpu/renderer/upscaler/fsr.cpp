#include "graphics/host_gpu/renderer/upscaler/fsr.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "gpu_blit_shaders/gpu_frame_edge_guard_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/host_gpu/vulkanRecording.h"

#include <SDL3/SDL_loadso.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

// AMD's headers declare the DLL exports for Windows only.
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#define __declspec(attribute)
#endif
#include <api/include/vk/ffx_api_vk.h>
#include <framegeneration/include/ffx_framegeneration.h>
#include <upscalers/include/ffx_upscale.h>
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#undef __declspec
#endif

namespace Libs::Graphics::Fsr {

using Dlss::Creation;
using Dlss::Inputs;

namespace {

struct Api {
	PfnFfxCreateContext  create;
	PfnFfxDestroyContext destroy;
	PfnFfxQuery          query;
	PfnFfxDispatch       dispatch;
	PfnFfxConfigure      configure;
};

SDL_SharedObject*      g_module = nullptr;
Api                    g_api {};
ffxCreateBackendVKDesc g_backend {};
// A queued dispatch failed: known only after its Evaluate returned.
std::atomic<bool>      g_dispatch_failed {false};

// Frame generation. The recording thread only sets `failed`.
struct Interpolation {
	bool              available = false;
	std::atomic<bool> failed {false};
	ffxContext        context = nullptr;
	// The format and size of the last flip, and those of the context.
	VkFormat flip_format = VK_FORMAT_UNDEFINED, format = VK_FORMAT_UNDEFINED;
	uint32_t flip_width = 0, flip_height = 0, width = 0, height = 0;
	uint32_t max_width = 0, max_height = 0;
	uint64_t frame    = 0;     // The next flip's id.
	bool     prepared = false; // It has depth and motion.
	bool     reset    = true;  // The flip before it was not interpolated.
	// Flips since their size or format last changed, and a replaced context with its flips since.
	uint32_t   stable        = 0;
	ffxContext retired       = nullptr;
	uint32_t   retired_flips = 0;
};
Interpolation g_interpolation;

// The compute queue frame generation runs on. Its commands are recorded and submitted where the
// library records (Queue), with the driver's own entries.
struct AsyncCompute {
	static constexpr uint32_t Buffers = 4;

	VkDevice                              device = VK_NULL_HANDLE;
	VkQueue                               queue  = VK_NULL_HANDLE;
	VkCommandPool                         pool   = VK_NULL_HANDLE;
	std::array<VkCommandBuffer, Buffers>  buffers {};
	VkSemaphore                           timeline = VK_NULL_HANDLE;
	uint64_t                              ticket   = 0; // The last one given out.
	PFN_vkBeginCommandBuffer              begin       = nullptr;
	PFN_vkEndCommandBuffer                end         = nullptr;
	PFN_vkQueueSubmit                     submit      = nullptr;
	PFN_vkQueueWaitIdle                   wait_idle   = nullptr;
	PFN_vkWaitSemaphores                  wait        = nullptr;
	PFN_vkDestroyCommandPool              destroy_pool = nullptr;
	PFN_vkDestroySemaphore                destroy_semaphore = nullptr;
};
AsyncCompute g_async;

// Limits the border of a generated frame to the colors both flips around it have there
// (gpu_frame_edge_guard.comp), recorded behind the library's commands with the driver's own
// entries.
struct EdgeGuard {
	static constexpr int32_t Border = 96;
	// What the shader reads around a border pixel.
	static constexpr int32_t Reach  = 16;
	// The largest flip whose border fits the history buffer, which holds 32 bits a pixel.
	static constexpr uint64_t MaxPixels = uint64_t {3840} * 2160;

	struct Parameters {
		int32_t offset[2];
		int32_t size[2];
		int32_t extent[2];
		int32_t border;
		int32_t store;
	};

	vk::Device                    device;
	// The border of the last flip, used by the queue that generates frames only.
	vk::Buffer                    history;
	vk::DeviceMemory              memory;
	vk::DescriptorSetLayout       descriptors;
	vk::PipelineLayout            layout;
	vk::Pipeline                  pipeline;
	PFN_vkCmdPipelineBarrier      barrier  = nullptr;
	PFN_vkCmdBindPipeline         bind     = nullptr;
	PFN_vkCmdPushDescriptorSetKHR push     = nullptr;
	PFN_vkCmdPushConstants        push_constants = nullptr;
	PFN_vkCmdDispatch             dispatch = nullptr;
};
EdgeGuard g_edge_guard;

void ShutdownEdgeGuard();

void InitEdgeGuard(const GraphicContext& graphics, PFN_vkGetDeviceProcAddr get) {
	auto&      guard  = g_edge_guard;
	const auto device = static_cast<VkDevice>(graphics.device);
	const auto bind   = [&](auto& function, const char* name) {
		function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(get(device, name));
		return function != nullptr;
	};
	if (!bind(guard.barrier, "vkCmdPipelineBarrier") || !bind(guard.bind, "vkCmdBindPipeline") ||
	    !bind(guard.push, "vkCmdPushDescriptorSetKHR") ||
	    !bind(guard.push_constants, "vkCmdPushConstants") ||
	    !bind(guard.dispatch, "vkCmdDispatch")) {
		return;
	}
	vk::BufferCreateInfo buffer {};
	buffer.size  = EdgeGuard::MaxPixels * sizeof(uint32_t);
	buffer.usage = vk::BufferUsageFlagBits::eStorageBuffer;
	guard.device = graphics.device;
	if (guard.device.createBuffer(&buffer, nullptr, &guard.history) != vk::Result::eSuccess) {
		ShutdownEdgeGuard();
		return;
	}
	const auto  needs = guard.device.getBufferMemoryRequirements(guard.history);
	const auto& types = graphics.physical_device_memory_properties;
	vk::MemoryAllocateInfo allocate {};
	allocate.allocationSize  = needs.size;
	allocate.memoryTypeIndex = types.memoryTypeCount;
	for (uint32_t i = types.memoryTypeCount; i-- > 0;) {
		if ((needs.memoryTypeBits & (1u << i)) != 0 &&
		    (types.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
			allocate.memoryTypeIndex = i;
		}
	}
	if (allocate.memoryTypeIndex == types.memoryTypeCount ||
	    guard.device.allocateMemory(&allocate, nullptr, &guard.memory) != vk::Result::eSuccess ||
	    guard.device.bindBufferMemory(guard.history, guard.memory, 0) != vk::Result::eSuccess) {
		ShutdownEdgeGuard();
		return;
	}
	constexpr auto   Stage = vk::ShaderStageFlagBits::eCompute;
	const std::array bindings {
	    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eSampledImage, 1, Stage},
	    vk::DescriptorSetLayoutBinding {1, vk::DescriptorType::eSampledImage, 1, Stage},
	    vk::DescriptorSetLayoutBinding {2, vk::DescriptorType::eStorageImage, 1, Stage},
	    vk::DescriptorSetLayoutBinding {3, vk::DescriptorType::eStorageBuffer, 1, Stage}};
	vk::DescriptorSetLayoutCreateInfo set {};
	set.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	set.bindingCount = bindings.size();
	set.pBindings    = bindings.data();
	RequireVulkanSuccess(guard.device.createDescriptorSetLayout(&set, nullptr, &guard.descriptors),
	                     "create frame edge descriptor layout");
	const vk::PushConstantRange  range {Stage, 0, sizeof(EdgeGuard::Parameters)};
	vk::PipelineLayoutCreateInfo layout {};
	layout.setLayoutCount         = 1;
	layout.pSetLayouts            = &guard.descriptors;
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges    = &range;
	RequireVulkanSuccess(guard.device.createPipelineLayout(&layout, nullptr, &guard.layout),
	                     "create frame edge pipeline layout");
	guard.pipeline = CreateComputePipeline(guard.device, GPU_FRAME_EDGE_GUARD_SPV, guard.layout,
	                                       "create frame edge pipeline");
}

void ShutdownEdgeGuard() {
	auto& guard = g_edge_guard;
	if (guard.device != nullptr) {
		guard.device.destroyPipeline(guard.pipeline, nullptr);
		guard.device.destroyPipelineLayout(guard.layout, nullptr);
		guard.device.destroyDescriptorSetLayout(guard.descriptors, nullptr);
		guard.device.destroyBuffer(guard.history, nullptr);
		guard.device.freeMemory(guard.memory, nullptr);
	}
	guard = {};
}

// `first`: the flip before this one was not interpolated, so its border is not at hand.
void GuardEdges(VkCommandBuffer command, VkImageView flip, VkImageView generated, int32_t width,
                int32_t height, bool first) {
	const auto& guard = g_edge_guard;
	if (guard.pipeline == nullptr || width <= 2 * EdgeGuard::Border ||
	    height <= 2 * EdgeGuard::Border ||
	    static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > EdgeGuard::MaxPixels) {
		return;
	}
	constexpr auto        Stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
	const VkMemoryBarrier written {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
	                               VK_ACCESS_SHADER_WRITE_BIT,
	                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
	guard.barrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, Stage, 0, 1, &written, 0, nullptr, 0,
	              nullptr);
	guard.bind(command, VK_PIPELINE_BIND_POINT_COMPUTE, static_cast<VkPipeline>(guard.pipeline));
	const VkDescriptorImageInfo images[] {{VK_NULL_HANDLE, flip, VK_IMAGE_LAYOUT_GENERAL},
	                                      {VK_NULL_HANDLE, generated, VK_IMAGE_LAYOUT_GENERAL}};
	const VkDescriptorBufferInfo        history {static_cast<VkBuffer>(guard.history), 0,
	                                             VK_WHOLE_SIZE};
	std::array<VkWriteDescriptorSet, 4> writes {};
	for (uint32_t i = 0; i < writes.size(); i++) {
		writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstBinding      = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType  = i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
		                                   : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		writes[i].pImageInfo      = &images[std::min(i, 1u)];
	}
	writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writes[3].pBufferInfo    = &history;
	const auto layout = static_cast<VkPipelineLayout>(guard.layout);
	guard.push(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, writes.size(), writes.data());
	const auto run = [&](int32_t strip, bool store) {
		const EdgeGuard::Parameters strips[] {
		    {{0, 0}, {width, strip}, {width, height}, EdgeGuard::Border, store},
		    {{0, height - strip}, {width, strip}, {width, height}, EdgeGuard::Border, store},
		    {{0, strip}, {strip, height - 2 * strip}, {width, height}, EdgeGuard::Border, store},
		    {{width - strip, strip},
		     {strip, height - 2 * strip},
		     {width, height},
		     EdgeGuard::Border,
		     store}};
		for (const auto& part: strips) {
			guard.push_constants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(part),
			                     &part);
			guard.dispatch(command, static_cast<uint32_t>(part.size[0] + 7) / 8,
			               static_cast<uint32_t>(part.size[1] + 7) / 8, 1);
		}
	};
	if (!first) {
		run(EdgeGuard::Border, false);
		guard.barrier(command, Stage, Stage, 0, 1, &written, 0, nullptr, 0, nullptr);
	}
	run(std::min(EdgeGuard::Border + EdgeGuard::Reach, std::min(width, height) / 2), true);
}

void Warn(std::string_view text) {
	Log::WriteToConsoleAndLog(fmt::format("WARNING: FSR: {}; PSSR scales linearly.\n", text));
}

template <typename Function>
bool Bind(Function& function, const char* name) {
	function = reinterpret_cast<Function>(SDL_LoadFunction(g_module, name));
	return function != nullptr;
}

void InitAsync(const GraphicContext& graphics, PFN_vkGetDeviceProcAddr get) {
	const auto device = static_cast<VkDevice>(graphics.device);
	const auto bind   = [&](auto& function, const char* name) {
		function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(get(device, name));
		return function != nullptr;
	};
	PFN_vkCreateCommandPool      create_pool      = nullptr;
	PFN_vkAllocateCommandBuffers allocate         = nullptr;
	PFN_vkCreateSemaphore        create_semaphore = nullptr;
	auto&                        async            = g_async;
	if (graphics.async_queue == nullptr || !bind(create_pool, "vkCreateCommandPool") ||
	    !bind(allocate, "vkAllocateCommandBuffers") ||
	    !bind(create_semaphore, "vkCreateSemaphore") || !bind(async.begin, "vkBeginCommandBuffer") ||
	    !bind(async.end, "vkEndCommandBuffer") || !bind(async.submit, "vkQueueSubmit") ||
	    !bind(async.wait_idle, "vkQueueWaitIdle") || !bind(async.wait, "vkWaitSemaphores") ||
	    !bind(async.destroy_pool, "vkDestroyCommandPool") ||
	    !bind(async.destroy_semaphore, "vkDestroySemaphore")) {
		return;
	}
	const VkCommandPoolCreateInfo pool {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
	                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
	                                    graphics.async_queue_family};
	const VkSemaphoreTypeCreateInfo type {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
	                                      VK_SEMAPHORE_TYPE_TIMELINE, 0};
	const VkSemaphoreCreateInfo semaphore {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type, 0};
	async.device = device;
	if (create_pool(device, &pool, nullptr, &async.pool) != VK_SUCCESS ||
	    create_semaphore(device, &semaphore, nullptr, &async.timeline) != VK_SUCCESS) {
		return;
	}
	const VkCommandBufferAllocateInfo buffers {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                           nullptr, async.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                           AsyncCompute::Buffers};
	if (allocate(device, &buffers, async.buffers.data()) == VK_SUCCESS) {
		async.queue = static_cast<VkQueue>(graphics.async_queue);
	}
}

void ShutdownAsync() {
	auto& async = g_async;
	if (async.queue != VK_NULL_HANDLE) {
		async.wait_idle(async.queue);
	}
	if (async.device != VK_NULL_HANDLE) {
		async.destroy_pool(async.device, async.pool, nullptr);
		async.destroy_semaphore(async.device, async.timeline, nullptr);
	}
	async.queue  = VK_NULL_HANDLE;
	async.device = VK_NULL_HANDLE;
}

void WaitTimeline(uint64_t value) {
	const VkSemaphoreWaitInfo info {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1,
	                                &g_async.timeline, &value};
	(void)g_async.wait(g_async.device, &info, UINT64_MAX);
}

// Images stay in GENERAL, FidelityFX's unordered access state.
FfxApiResource Describe(const Dlss::Resource* resource) {
	if (resource == nullptr) {
		return {};
	}
	FfxApiResourceDescription description {};
	description.type     = FFX_API_RESOURCE_TYPE_TEXTURE2D;
	description.format   = ffxApiGetSurfaceFormatVK(resource->format);
	description.width    = resource->width;
	description.height   = resource->height;
	description.depth    = 1;
	description.mipCount = 1;
	description.usage    = resource->read_write != 0 ? FFX_API_RESOURCE_USAGE_UAV : 0;
	if (ffxApiIsDepthFormat(resource->format)) {
		description.usage |= FFX_API_RESOURCE_USAGE_DEPTHTARGET;
	}
	if (ffxApiIsStencilFormat(resource->format)) {
		description.usage |= FFX_API_RESOURCE_USAGE_STENCILTARGET;
	}
	return ffxApiGetResourceVK(resource->image, description,
	                           FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
}

} // namespace

// FidelityFX views images from their origin, in the formats it knows, sampled as floats.
bool Reads(const Pssr::Request& request, const Inputs& inputs) {
	const auto known = [](const Dlss::Resource* resource) {
		if (resource == nullptr) {
			return true;
		}
		const std::string_view numeric =
		    vk::componentNumericFormat(static_cast<vk::Format>(resource->format), 0);
		return ffxApiGetSurfaceFormatVK(resource->format) != FFX_API_SURFACE_FORMAT_UNKNOWN &&
		       numeric != "UINT" && numeric != "SINT";
	};
	return request.x == 0 && request.y == 0 && known(&inputs.color) && known(&inputs.depth) &&
	       known(&inputs.motion) && known(inputs.exposure) && known(&inputs.output);
}

std::optional<Creation> Choose(const Pssr::Request& request, const Inputs& inputs) {
	const Creation creation {.output_width  = inputs.output.width,
	                         .output_height = inputs.output.height,
	                         .flags         = request.flags & Dlss::FIXED_FLAGS,
	                         .min_width     = 1,
	                         .min_height    = 1,
	                         .max_width     = std::min(inputs.color.width, inputs.output.width),
	                         .max_height    = std::min(inputs.color.height, inputs.output.height)};
	if (!Dlss::Takes(creation, request, inputs)) {
		return std::nullopt;
	}
	return creation;
}

void SetCreation(ffxCreateContextDescUpscale& desc, const Creation& creation) {
	desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;
	if ((creation.flags & Pssr::kReverseDepth) != 0) {
		desc.flags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
	}
	if ((creation.flags & Pssr::kAutoExposure) != 0) {
		desc.flags |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
	}
	desc.maxRenderSize  = {creation.max_width, creation.max_height};
	desc.maxUpscaleSize = {creation.output_width, creation.output_height};
}

void SetDispatch(ffxDispatchDescUpscale& desc, const Pssr::Request& request, const Inputs& inputs,
                 bool reset, float frame_time) {
	desc.color             = Describe(&inputs.color);
	desc.depth             = Describe(&inputs.depth);
	desc.motionVectors     = Describe(&inputs.motion);
	desc.exposure          = Describe(inputs.exposure);
	desc.output            = Describe(&inputs.output);
	desc.jitterOffset      = {request.jitter[0], request.jitter[1]};
	desc.motionVectorScale = {request.motion_scale[0], request.motion_scale[1]};
	desc.renderSize        = {request.width, request.height};
	desc.upscaleSize       = {inputs.output.width, inputs.output.height};
	desc.frameTimeDelta    = frame_time;
	desc.preExposure       = request.pre_exposure > 0.0f ? request.pre_exposure : 1.0f;
	desc.reset             = reset;
	// PSSR has no camera; these pass FidelityFX's checks.
	desc.cameraNear              = 0.1f;
	desc.cameraFar               = 1000.0f;
	desc.cameraFovAngleVertical  = 1.0f;
	desc.viewSpaceToMetersFactor = 1.0f;
}

void Load() {
	if (!Config::Ps5ProEnabled() || Config::GetPssrUpscaler() != Config::PssrUpscaler::FSR) {
		return;
	}
	const auto& folder = Config::GetFsrFolder();
	if (folder.empty()) {
		Warn("no folder is set");
		return;
	}
	g_module =
	    SDL_LoadObject(Common::PathToString(folder / "amd_fidelityfx_loader_vk.dll").c_str());
	if (g_module == nullptr) {
		Warn(fmt::format("{} has no amd_fidelityfx_loader_vk.dll for this system",
		                 Common::PathToString(folder)));
		return;
	}
	if (!Bind(g_api.create, "ffxCreateContext") || !Bind(g_api.destroy, "ffxDestroyContext") ||
	    !Bind(g_api.query, "ffxQuery") || !Bind(g_api.dispatch, "ffxDispatch") ||
	    !Bind(g_api.configure, "ffxConfigure")) {
		Warn("the FidelityFX loader lacks an entry point");
		Shutdown();
	}
}

void Init(const GraphicContext& graphics, PFN_vkGetDeviceProcAddr get_device_proc_addr) {
	if (g_module == nullptr) {
		return;
	}
	g_backend = {{FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK, nullptr},
	             {static_cast<VkDevice>(graphics.device),
	              static_cast<VkPhysicalDevice>(graphics.physical_device), get_device_proc_addr}};
	// The first version is the one contexts get.
	uint64_t                count   = 1;
	const char*             version = nullptr;
	ffxQueryDescGetVersions versions {{FFX_API_QUERY_DESC_TYPE_GET_VERSIONS, nullptr},
	                                  FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE,
	                                  &g_backend.deviceContext,
	                                  &count,
	                                  nullptr,
	                                  &version};
	if (g_api.query(nullptr, &versions.header) != FFX_API_RETURN_OK || count == 0 ||
	    version == nullptr) {
		Warn("amd_fidelityfx_upscaler_vk.dll is missing or has no upscaler for this GPU");
		Shutdown();
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format("FSR: upscaling PSSR with FSR {} from the DLLs in {}\n",
	                                      version, Common::PathToString(Config::GetFsrFolder())));
	if (Config::FrameGenerationEnabled()) {
		count                  = 1;
		version                = nullptr;
		versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
		g_interpolation.available = g_api.query(nullptr, &versions.header) == FFX_API_RETURN_OK &&
		                            count != 0 && version != nullptr;
		Log::WriteToConsoleAndLog(
		    g_interpolation.available
		        ? fmt::format("FSR: frame generation {}\n", version)
		        : "WARNING: FSR: amd_fidelityfx_framegeneration_vk.dll is missing or has no frame "
		          "generation for this GPU\n");
		if (g_interpolation.available) {
			InitAsync(graphics, get_device_proc_addr);
			InitEdgeGuard(graphics, get_device_proc_addr);
			LOGF("FSR: frame generation on %s\n",
			     g_async.queue != VK_NULL_HANDLE ? "the compute queue" : "the graphics queue");
		}
	}
}

void Shutdown() {
	ShutdownAsync();
	ShutdownEdgeGuard();
	for (auto* context: {&g_interpolation.context, &g_interpolation.retired}) {
		if (*context != nullptr) {
			g_api.destroy(context, nullptr);
			*context = nullptr;
		}
	}
	g_interpolation.available = false;
	SDL_UnloadObject(g_module);
	g_module  = nullptr;
	g_backend = {};
}

bool Enabled() {
	return g_module != nullptr;
}

Context* CreateContext(const Creation& creation) {
	ffxCreateContextDescUpscaleVersion version {
	    {FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION, &g_backend.header},
	    FFX_UPSCALER_VERSION};
	ffxCreateContextDescUpscale desc {{FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &version.header}};
	SetCreation(desc, creation);
	// No queued dispatch runs in the library meanwhile.
	VulkanRecording::Drain();
	ffxContext context = nullptr;
	if (const auto result = g_api.create(&context, &desc.header, nullptr);
	    result != FFX_API_RETURN_OK) {
		Warn(fmt::format("creating a {}x{} to {}x{} context failed ({})", creation.max_width,
		                 creation.max_height, creation.output_width, creation.output_height,
		                 result));
		return nullptr;
	}
	return static_cast<Context*>(context);
}

// Milliseconds since the previous call, `first` for the first one. Long gaps (loading, a pause) are
// cut to what FidelityFX expects of a slow frame.
static float NextFrameTime(float first) {
	using Clock = std::chrono::steady_clock;
	static Clock::time_point last {};
	const auto               now     = Clock::now();
	const float              elapsed = last == Clock::time_point {}
	                                       ? first
	                                       : std::chrono::duration<float, std::milli>(now - last).count();
	last = now;
	return std::clamp(elapsed, 1.0f, 100.0f);
}

// Queues a call that records into a command buffer: the library records with the driver's own
// entries, so it runs in the place of the calls queued around it, on the recording thread.
template <typename Data>
static void Queue(void (*run)(const void*), const Data& data) {
	static_assert(std::is_trivially_copyable_v<Data>);
	if (!VulkanRecording::EnqueueOrdered(run, &data, sizeof(data))) {
		run(&data);
	}
}

static void InterpolationFailed(std::string_view what, ffxReturnCode_t result) {
	if (!g_interpolation.failed.exchange(true)) {
		Log::WriteToConsoleAndLog(
		    fmt::format("WARNING: FSR: {} failed ({}); no generated frames.\n", what, result));
	}
}

// Creates the frame generation context once the size and format of the flips are known.
static void CreateInterpolation(const Pssr::Request& request, const Inputs& inputs) {
	auto& state = g_interpolation;
	if (state.context != nullptr || state.flip_format == VK_FORMAT_UNDEFINED) {
		return;
	}
	ffxCreateContextDescFrameGenerationVersion version {
	    {FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION, &g_backend.header},
	    FFX_FRAMEGENERATION_VERSION};
	ffxCreateContextDescFrameGeneration desc {
	    {FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION, &version.header}};
	desc.flags = FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE;
	if (g_async.queue != VK_NULL_HANDLE) {
		desc.flags |= FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT;
	}
	if ((request.flags & Pssr::kReverseDepth) != 0) {
		// Reversed depth comes with an infinite far plane in practice.
		desc.flags |=
		    FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED | FFX_FRAMEGENERATION_ENABLE_DEPTH_INFINITE;
	}
	state.max_width       = inputs.depth.width;
	state.max_height      = inputs.depth.height;
	state.format          = state.flip_format;
	state.width           = state.flip_width;
	state.height          = state.flip_height;
	desc.displaySize      = {state.width, state.height};
	desc.maxRenderSize    = {state.max_width, state.max_height};
	desc.backBufferFormat = ffxApiGetSurfaceFormatVK(state.format);
	VulkanRecording::Drain();
	const auto result = g_api.create(&state.context, &desc.header, nullptr);
	if (result != FFX_API_RETURN_OK) {
		state.context = nullptr;
		InterpolationFailed("creating the frame generation context", result);
		return;
	}
	LOGF("FSR: frame generation context %ux%u, format %d, render size up to %ux%u\n", state.width,
	     state.height, static_cast<int>(state.format), state.max_width, state.max_height);
}

// Hands the depth and motion of the frame being rendered to frame generation.
static void PrepareInterpolation(vk::CommandBuffer command, const ffxDispatchDescUpscale& upscale,
                                 const Pssr::Request& request, const Inputs& inputs) {
	auto& state = g_interpolation;
	if (!InterpolationEnabled()) {
		return;
	}
	CreateInterpolation(request, inputs);
	if (state.context == nullptr || request.width > state.max_width ||
	    request.height > state.max_height) {
		return;
	}
	struct Prepare {
		ffxContext                              context;
		ffxDispatchDescFrameGenerationPrepareV2 desc;
	};
	Prepare prepare {state.context, {{FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2, nullptr}}};
	auto&   desc                 = prepare.desc;
	desc.frameID                 = state.frame;
	desc.commandList             = static_cast<VkCommandBuffer>(command);
	desc.renderSize              = upscale.renderSize;
	desc.jitterOffset            = upscale.jitterOffset;
	desc.motionVectorScale       = upscale.motionVectorScale;
	desc.frameTimeDelta          = upscale.frameTimeDelta;
	desc.reset                   = upscale.reset;
	desc.cameraNear              = upscale.cameraNear;
	desc.cameraFar               = upscale.cameraFar;
	desc.cameraFovAngleVertical  = upscale.cameraFovAngleVertical;
	desc.viewSpaceToMetersFactor = upscale.viewSpaceToMetersFactor;
	desc.depth                   = upscale.depth;
	desc.motionVectors           = upscale.motionVectors;
	desc.cameraUp[1]             = 1.0f;
	desc.cameraRight[0]          = 1.0f;
	desc.cameraForward[2]        = 1.0f;
	Queue(
	    [](const void* data) {
		    auto queued = *static_cast<const Prepare*>(data);
		    if (const auto result = g_api.dispatch(&queued.context, &queued.desc.header);
		        result != FFX_API_RETURN_OK) {
			    InterpolationFailed("preparing a generated frame", result);
		    }
	    },
	    prepare);
	state.prepared = true;
}

bool InterpolationEnabled() {
	return g_interpolation.available && !g_interpolation.failed.load(std::memory_order_relaxed);
}

// Replaces the context when the flips have another size or format for good (a resized window).
static void UpdateInterpolationContext() {
	// Far more flips than the GPU can be behind.
	constexpr uint32_t Settled = 30;
	auto&              state   = g_interpolation;
	if (state.retired != nullptr && ++state.retired_flips > Settled) {
		VulkanRecording::Drain();
		if (g_async.queue != VK_NULL_HANDLE) {
			g_async.wait_idle(g_async.queue);
		}
		g_api.destroy(&state.retired, nullptr);
		state.retired = nullptr;
	}
	if (state.context != nullptr && state.retired == nullptr && state.stable > Settled &&
	    (state.flip_format != state.format || state.flip_width != state.width ||
	     state.flip_height != state.height)) {
		state.retired       = std::exchange(state.context, nullptr);
		state.retired_flips = 0;
	}
}

bool TakesInterpolation(VkFormat format, uint32_t width, uint32_t height) {
	auto& state = g_interpolation;
	state.stable =
	    format == state.flip_format && width == state.flip_width && height == state.flip_height
	        ? state.stable + 1u
	        : 0u;
	state.flip_format = format;
	state.flip_width  = width;
	state.flip_height = height;
	UpdateInterpolationContext();
	if (!InterpolationEnabled() || state.context == nullptr || !state.prepared ||
	    format != state.format || width != state.width || height != state.height) {
		state.prepared = false;
		state.reset    = true;
		return false;
	}
	return true;
}

void WaitInterpolation(uint64_t ticket) {
	if (ticket != 0 && g_async.queue != VK_NULL_HANDLE) {
		WaitTimeline(ticket);
	}
}

uint64_t Interpolate(vk::CommandBuffer command, const InterpolationImages& images) {
	auto&      state    = g_interpolation;
	const auto describe = [&](VkImage image, uint32_t usage) {
		FfxApiResourceDescription description {};
		description.type     = FFX_API_RESOURCE_TYPE_TEXTURE2D;
		description.format   = ffxApiGetSurfaceFormatVK(images.format);
		description.width    = images.width;
		description.height   = images.height;
		description.depth    = 1;
		description.mipCount = 1;
		description.usage    = usage;
		return ffxApiGetResourceVK(image, description, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
	};
	struct Generate {
		ffxContext                      context;
		ffxConfigureDescFrameGeneration configure;
		ffxDispatchDescFrameGeneration  desc;
		VkSemaphore                     ready;
		uint64_t                        ready_value;
		uint64_t                        ticket; // 0: into desc.commandList.
		VkImageView                     source_view;
		VkImageView                     output_view;
	};
	Generate generate {state.context,
	                   {{FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION, nullptr}},
	                   {{FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION, nullptr}},
	                   images.ready,
	                   images.ready_value,
	                   g_async.queue != VK_NULL_HANDLE ? ++g_async.ticket : 0,
	                   images.source_view,
	                   images.output_view};
	const FfxApiRect2D rect {0, 0, static_cast<int32_t>(images.width),
	                         static_cast<int32_t>(images.height)};
	auto&              configure     = generate.configure;
	configure.frameGenerationEnabled = true;
	configure.allowAsyncWorkloads    = generate.ticket != 0;
	configure.flags                  = FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY;
	configure.generationRect         = rect;
	configure.frameID                = state.frame;
	if (images.scene != VK_NULL_HANDLE) {
		configure.HUDLessColor = describe(images.scene, FFX_API_RESOURCE_USAGE_READ_ONLY);
	}
	auto& desc                       = generate.desc;
	desc.commandList                 = static_cast<VkCommandBuffer>(command);
	desc.presentColor                = describe(images.source, FFX_API_RESOURCE_USAGE_READ_ONLY);
	desc.outputs[0]                  = describe(images.output, FFX_API_RESOURCE_USAGE_UAV);
	desc.numGeneratedFrames          = 1;
	desc.reset                       = state.reset;
	desc.backbufferTransferFunction  = images.pq ? FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ
	                                             : FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
	desc.minMaxLuminance[0]          = 0.0f;
	desc.minMaxLuminance[1]          = 1000.0f;
	desc.generationRect              = rect;
	desc.frameID                     = state.frame;
	Queue(
	    [](const void* data) {
		    auto        queued = *static_cast<const Generate*>(data);
		    const auto& async  = g_async;
		    const auto  buffer = async.buffers[queued.ticket % AsyncCompute::Buffers];
		    if (queued.ticket != 0) {
			    if (queued.ticket > AsyncCompute::Buffers) {
				    WaitTimeline(queued.ticket - AsyncCompute::Buffers);
			    }
			    const VkCommandBufferBeginInfo begin {
			        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
			        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
			    async.begin(buffer, &begin);
			    queued.desc.commandList = buffer;
		    }
		    if (const auto result = g_api.configure(&queued.context, &queued.configure.header);
		        result != FFX_API_RETURN_OK) {
			    InterpolationFailed("configuring frame generation", result);
		    } else if (const auto dispatched = g_api.dispatch(&queued.context, &queued.desc.header);
		               dispatched != FFX_API_RETURN_OK) {
			    InterpolationFailed("generating a frame", dispatched);
		    } else {
			    GuardEdges(static_cast<VkCommandBuffer>(queued.desc.commandList),
			               queued.source_view, queued.output_view,
			               queued.desc.generationRect.width, queued.desc.generationRect.height,
			               queued.desc.reset);
		    }
		    if (queued.ticket == 0) {
			    return;
		    }
		    // Submitted even when the library failed: threads wait for the ticket.
		    async.end(buffer);
		    const VkTimelineSemaphoreSubmitInfo values {
		        VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr, 1, &queued.ready_value, 1,
		        &queued.ticket};
		    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
		    const VkSubmitInfo         submit {VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                                       &values,
		                                       1,
		                                       &queued.ready,
		                                       &stage,
		                                       1,
		                                       &buffer,
		                                       1,
		                                       &async.timeline};
		    if (const auto result = async.submit(async.queue, 1, &submit, VK_NULL_HANDLE);
		        result != VK_SUCCESS) {
			    EXIT("submitting a generated frame failed: %d\n", static_cast<int>(result));
		    }
	    },
	    generate);
	state.frame++;
	state.prepared = false;
	state.reset    = false;
	return generate.ticket;
}

bool Evaluate(vk::CommandBuffer command, Context* context, const Pssr::Request& request,
              const Inputs& inputs, bool reset) {
	if (g_dispatch_failed.load(std::memory_order_relaxed)) {
		return false;
	}
	// PSSR has no frame time: the time since the last dispatch is it, as there is one a frame. The
	// vblank period stands in for the first one. FidelityFX reuses a dispatch's views three
	// dispatches later, which one PSSR dispatch a frame keeps clear of the GPU.
	const float frame_time = NextFrameTime(1000.0f / static_cast<float>(Config::GetVblankFrequency()));
	ffxDispatchDescUpscale desc {{FFX_API_DISPATCH_DESC_TYPE_UPSCALE, nullptr},
	                             static_cast<VkCommandBuffer>(command)};
	SetDispatch(desc, request, inputs, reset, frame_time);
	struct Dispatch {
		ffxContext             context;
		ffxDispatchDescUpscale desc;
	};
	const Dispatch dispatch {context, desc};
	const auto     run = [](const void* data) {
		auto queued = *static_cast<const Dispatch*>(data);
		if (const auto result = g_api.dispatch(&queued.context, &queued.desc.header);
		    result != FFX_API_RETURN_OK && !g_dispatch_failed.exchange(true)) {
			Warn(fmt::format("dispatch failed ({})", result));
		}
	};
	Queue(run, dispatch);
	PrepareInterpolation(command, desc, request, inputs);
	return !g_dispatch_failed.load(std::memory_order_relaxed);
}

void ReleaseContext(Context* context) {
	VulkanRecording::Drain();
	ffxContext ffx = context;
	g_api.destroy(&ffx, nullptr);
}

} // namespace Libs::Graphics::Fsr
