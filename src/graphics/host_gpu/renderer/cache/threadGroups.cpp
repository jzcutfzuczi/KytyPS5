#include "graphics/host_gpu/renderer/cache/threadGroups.h"

#include "common/assert.h"
#include "gpu_blit_shaders/gpu_thread_groups_spv.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <cstring>

namespace Libs::Graphics {

namespace {
struct GroupRecord {
	std::array<uint32_t, 2> threads {};
	std::array<uint32_t, 2> extents {};
	std::array<uint32_t, 4> group_size {};
	std::array<uint32_t, 4> max_groups {};
	std::array<uint32_t, 4> groups {};
};
static_assert(sizeof(GroupRecord) == 64);

std::array<uint32_t, 2> Words(uint64_t value) {
	return {static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32u)};
}
} // namespace

ThreadGroups::ThreadGroups(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_ring(graphics, scheduler, MemoryUsage::Stream, RingSize) {
	SetVulkanObjectNameF(m_graphics.device, m_ring.Handle(), "Kyty.ThreadGroupsRing");
	m_ring.SetFaultLabel("thread groups ring");

	vk::PipelineLayoutCreateInfo layout_info {};
	RequireVulkanSuccess(m_graphics.device.createPipelineLayout(&layout_info, nullptr, &m_layout),
	                     "create thread groups pipeline layout");

	const auto                                      ring_words = Words(m_ring.BufferDeviceAddress());
	const std::array<vk::SpecializationMapEntry, 2> entries {
	    vk::SpecializationMapEntry {0, 0, sizeof(uint32_t)},
	    vk::SpecializationMapEntry {1, sizeof(uint32_t), sizeof(uint32_t)},
	};
	vk::SpecializationInfo specialization {};
	specialization.mapEntryCount = static_cast<uint32_t>(entries.size());
	specialization.pMapEntries   = entries.data();
	specialization.dataSize      = sizeof(ring_words);
	specialization.pData         = ring_words.data();

	const auto module = CompileSPV(GPU_THREAD_GROUPS_SPV, m_graphics.device);
	vk::PipelineShaderStageCreateInfo stage {};
	stage.stage               = vk::ShaderStageFlagBits::eCompute;
	stage.module              = module;
	stage.pName               = "main";
	stage.pSpecializationInfo = &specialization;
	vk::ComputePipelineCreateInfo pipeline_info {};
	pipeline_info.flags  = vk::PipelineCreateFlagBits::eDispatchBase;
	pipeline_info.stage  = stage;
	pipeline_info.layout = m_layout;
	const auto result =
	    m_graphics.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_pipeline);
	m_graphics.device.destroyShaderModule(module, nullptr);
	RequireVulkanSuccess(result, "create thread groups pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_pipeline, "Kyty.ThreadGroups");
}

ThreadGroups::~ThreadGroups() {
	m_graphics.device.destroyPipeline(m_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_layout, nullptr);
}

ThreadGroups::Slot ThreadGroups::Reserve() {
	const auto [mapped, offset] = m_ring.Map(SlotBytes, SlotBytes, false);
	EXIT_IF(mapped != nullptr && offset % SlotBytes != 0);
	return {mapped, offset};
}

uint64_t ThreadGroups::Record(vk::CommandBuffer command, const Slot& slot, vk::DeviceAddress threads,
                              vk::DeviceAddress extents, const std::array<uint32_t, 3>& group_size,
                              const std::array<uint32_t, 3>& max_groups) {
	EXIT_IF(slot.mapped == nullptr);
	GroupRecord record {.threads = Words(threads), .extents = Words(extents)};
	for (size_t axis = 0; axis < 3; ++axis) {
		record.group_size[axis] = std::max(group_size[axis], 1u);
		record.max_groups[axis] = max_groups[axis];
	}
	std::memcpy(slot.mapped, &record, sizeof(record));
	m_ring.Commit();

	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &barrier, 0, nullptr, 0,
	                        nullptr);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	command.dispatchBase(static_cast<uint32_t>(slot.offset / SlotBytes), 0, 0, 1, 1, 1);
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask =
	    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eIndirectCommandRead;
	command.pipelineBarrier(
	    vk::PipelineStageFlagBits::eComputeShader,
	    vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eDrawIndirect, {}, 1,
	    &barrier, 0, nullptr, 0, nullptr);
	return slot.offset + offsetof(GroupRecord, groups);
}

} // namespace Libs::Graphics
