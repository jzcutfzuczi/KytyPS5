#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FSR_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FSR_H_

#include "graphics/host_gpu/renderer/upscaler/dlss.h"

struct ffxCreateContextDescUpscale;
struct ffxDispatchDescUpscale;

namespace Libs::Graphics::Fsr {

struct Context;

[[nodiscard]] bool Reads(const Pssr::Request& request, const Dlss::Inputs& inputs);
[[nodiscard]] std::optional<Dlss::Creation> Choose(const Pssr::Request& request,
                                                   const Dlss::Inputs&  inputs);
void SetCreation(ffxCreateContextDescUpscale& desc, const Dlss::Creation& creation);
void SetDispatch(ffxDispatchDescUpscale& desc, const Pssr::Request& request,
                 const Dlss::Inputs& inputs, bool reset, float frame_time);

// Call before the device.
void Load();
void Init(const GraphicContext& graphics, PFN_vkGetDeviceProcAddr get_device_proc_addr);
// Call after every context is released and before the device is destroyed.
void               Shutdown();
[[nodiscard]] bool Enabled();

// A null context or false means FSR can't take the request.
[[nodiscard]] Context* CreateContext(const Dlss::Creation& creation);
[[nodiscard]] bool Evaluate(vk::CommandBuffer command, Context* context,
                            const Pssr::Request& request, const Dlss::Inputs& inputs, bool reset);
void               ReleaseContext(Context* context);

// Frame generation: the frame halfway between the last two flips, from the depth and the motion
// vectors of the upscaler's requests (Evaluate). GPU thread only.
[[nodiscard]] bool InterpolationEnabled();
struct InterpolationImages {
	VkImage  source; // The flipped image; both are in GENERAL.
	VkImage  scene; // It without the interface, or null.
	VkImage  output;
	// Of `source` and `output`.
	VkImageView source_view;
	VkImageView output_view;
	VkFormat format;
	uint32_t width;
	uint32_t height;
	bool     pq;
	// The timeline value that the submission holding `command` signals.
	VkSemaphore ready;
	uint64_t    ready_value;
};
// Call for every flip: whether it can have a generated frame, which Interpolate then generates:
// on the compute queue once `ready` is reached, where the device has one, beside the next frame's
// rendering; else recorded into `command`. Returns the ticket that WaitInterpolation takes, 0 when
// the frame is ready with `command`.
[[nodiscard]] bool     TakesInterpolation(VkFormat format, uint32_t width, uint32_t height);
[[nodiscard]] uint64_t Interpolate(vk::CommandBuffer command, const InterpolationImages& images);
// Blocks until the generated frame of the ticket is complete. Any thread.
void WaitInterpolation(uint64_t ticket);

} // namespace Libs::Graphics::Fsr

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_FSR_H_
