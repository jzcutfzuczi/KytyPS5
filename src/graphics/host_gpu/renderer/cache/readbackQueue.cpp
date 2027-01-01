#include "graphics/host_gpu/renderer/cache/readbackQueue.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <immintrin.h>

#include <chrono>
#include <vector>

namespace Libs::Graphics {

std::unique_ptr<ReadbackQueue> ReadbackQueue::Create(GraphicContext&   graphics,
                                                     CommandScheduler& scheduler) {
	if (graphics.transfer_queue == nullptr) {
		return nullptr;
	}
	std::unique_ptr<ReadbackQueue> queue(new ReadbackQueue(graphics, scheduler));
	const bool                     ready = queue->Init();
	LOGF("Readbacks on the transfer queue: %s\n", ready ? "on" : "not available");
	return ready ? std::move(queue) : nullptr;
}

ReadbackQueue::ReadbackQueue(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics),
      m_buffer(graphics, scheduler, MemoryUsage::Download, 0,
               vk::BufferUsageFlagBits::eTransferDst, Slots * SlotSize) {}

ReadbackQueue::~ReadbackQueue() {
	const auto device = static_cast<VkDevice>(m_graphics.device);
	if (m_value != 0) {
		Wait({.slot = 0, .value = m_value, .data = nullptr});
	}
	const auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
	if (m_pool != VK_NULL_HANDLE) {
		dispatch.vkDestroyCommandPool(device, m_pool, nullptr);
	}
	if (m_timeline != VK_NULL_HANDLE) {
		dispatch.vkDestroySemaphore(device, m_timeline, nullptr);
	}
}

bool ReadbackQueue::Init() {
	const auto device = static_cast<VkDevice>(m_graphics.device);
	const auto get    = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	const auto bind   = [&](auto& function, const char* name) {
		function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(get(device, name));
		return function != nullptr;
	};
	PFN_vkCreateCommandPool      create_pool      = nullptr;
	PFN_vkAllocateCommandBuffers allocate         = nullptr;
	PFN_vkCreateSemaphore        create_semaphore = nullptr;
	if (m_buffer.Mapped().empty() || !bind(create_pool, "vkCreateCommandPool") ||
	    !bind(allocate, "vkAllocateCommandBuffers") ||
	    !bind(create_semaphore, "vkCreateSemaphore") || !bind(m_begin, "vkBeginCommandBuffer") ||
	    !bind(m_end, "vkEndCommandBuffer") || !bind(m_copy, "vkCmdCopyBuffer") ||
	    !bind(m_barrier, "vkCmdPipelineBarrier") || !bind(m_submit, "vkQueueSubmit") ||
	    !bind(m_wait, "vkWaitSemaphores") || !bind(m_counter, "vkGetSemaphoreCounterValue")) {
		return false;
	}
	const VkCommandPoolCreateInfo pool {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
	                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
	                                    m_graphics.transfer_queue_family};
	const VkSemaphoreTypeCreateInfo type {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
	                                      VK_SEMAPHORE_TYPE_TIMELINE, 0};
	const VkSemaphoreCreateInfo semaphore {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type, 0};
	if (create_pool(device, &pool, nullptr, &m_pool) != VK_SUCCESS ||
	    create_semaphore(device, &semaphore, nullptr, &m_timeline) != VK_SUCCESS) {
		return false;
	}
	const VkCommandBufferAllocateInfo buffers {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                           nullptr, m_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                           Slots};
	return allocate(device, &buffers, m_commands.data()) == VK_SUCCESS;
}

std::optional<ReadbackQueue::Ticket>
ReadbackQueue::Copy(vk::Buffer source, std::span<const vk::BufferCopy> regions, uint64_t total,
                    vk::Semaphore wait, uint64_t wait_value) {
	if (total > SlotSize || regions.empty()) {
		return std::nullopt;
	}
	uint32_t slot = Slots;
	for (uint32_t i = 0; i < Slots && slot == Slots; i++) {
		const auto candidate = (m_next + i) % Slots;
		if (!m_taken[candidate].load(std::memory_order_acquire)) {
			slot = candidate;
		}
	}
	if (slot == Slots) {
		return std::nullopt;
	}
	const auto                             offset = slot * SlotSize;
	thread_local std::vector<VkBufferCopy> moved;
	moved.assign(regions.begin(), regions.end());
	for (auto& region: moved) {
		region.dstOffset += offset;
	}
	const auto                     command = m_commands[slot];
	const VkCommandBufferBeginInfo begin {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
	                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
	if (m_begin(command, &begin) != VK_SUCCESS) {
		return std::nullopt;
	}
	// The wait for the semaphore makes the graphics queue's writes visible here.
	m_copy(command, static_cast<VkBuffer>(source), static_cast<VkBuffer>(m_buffer.Handle()),
	       static_cast<uint32_t>(moved.size()), moved.data());
	const VkMemoryBarrier to_host {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
	                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
	m_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host,
	          0, nullptr, 0, nullptr);
	if (m_end(command) != VK_SUCCESS) {
		return std::nullopt;
	}
	const uint64_t                      value     = m_value + 1u;
	const auto                          semaphore = static_cast<VkSemaphore>(wait);
	const VkPipelineStageFlags          stage     = VK_PIPELINE_STAGE_TRANSFER_BIT;
	const VkTimelineSemaphoreSubmitInfo timeline {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
	                                              nullptr, 1, &wait_value, 1, &value};
	const VkSubmitInfo                  submit {VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                            &timeline,
	                                            1,
	                                            &semaphore,
	                                            &stage,
	                                            1,
	                                            &command,
	                                            1,
	                                            &m_timeline};
	const auto result = m_submit(static_cast<VkQueue>(m_graphics.transfer_queue), 1, &submit,
	                             VK_NULL_HANDLE);
	if (result != VK_SUCCESS) {
		m_graphics.ReportLostDevice(static_cast<vk::Result>(result));
		EXIT("vkQueueSubmit of a readback failed: %s\n",
		     vk::to_string(static_cast<vk::Result>(result)).c_str());
	}
	m_value = value;
	m_next  = slot + 1u;
	m_taken[slot].store(true, std::memory_order_release);
	return Ticket {slot, value, m_buffer.Mapped().data() + offset};
}

uint64_t ReadbackQueue::Completed() const {
	uint64_t   value  = 0;
	const auto result = m_counter(static_cast<VkDevice>(m_graphics.device), m_timeline, &value);
	// Some drivers return UINT64_MAX for a lost device.
	if (result != VK_SUCCESS || value == UINT64_MAX) {
		m_graphics.ReportLostDevice(vk::Result::eErrorDeviceLost);
		EXIT("the transfer queue's semaphore failed: %s\n",
		     vk::to_string(static_cast<vk::Result>(result)).c_str());
	}
	return value;
}

void ReadbackQueue::Wait(const Ticket& ticket) {
	// A copy of finished bytes takes some 20 us, waking from the driver's wait about 50.
	const auto begin = std::chrono::steady_clock::now();
	do {
		if (Completed() >= ticket.value) {
			return;
		}
		for (uint32_t spin = 0; spin < 32; spin++) {
			_mm_pause();
		}
	} while (std::chrono::steady_clock::now() - begin < std::chrono::microseconds(80));
	const VkSemaphoreWaitInfo info {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1,
	                                &m_timeline, &ticket.value};
	const auto result = m_wait(static_cast<VkDevice>(m_graphics.device), &info, UINT64_MAX);
	if (result != VK_SUCCESS) {
		m_graphics.ReportLostDevice(static_cast<vk::Result>(result));
		EXIT("vkWaitSemaphores for a readback failed: %s\n",
		     vk::to_string(static_cast<vk::Result>(result)).c_str());
	}
}

void ReadbackQueue::Release(const Ticket& ticket) {
	m_taken[ticket.slot].store(false, std::memory_order_release);
}

} // namespace Libs::Graphics
