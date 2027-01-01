#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKQUEUE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKQUEUE_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <span>

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;

// Copies GPU-written guest memory to the host on the device's transfer queue, for a guest thread
// that waits for the bytes. A copy on the graphics queue runs behind everything submitted before
// it: the guest waited milliseconds for bytes that were written long ago. Here it waits for the
// submission that wrote them only.
//
// The GPU thread submits, any thread waits, and whoever published the bytes releases the slot.
// The functions come from the driver directly: the recording thread knows nothing of these buffers.
class ReadbackQueue {
public:
	static constexpr uint32_t Slots    = 32;
	static constexpr uint64_t SlotSize = uint64_t {1} << 20u;

	struct Ticket {
		uint32_t       slot  = 0;
		uint64_t       value = 0;
		const uint8_t* data  = nullptr;
	};

	// Null when the device has no transfer queue of its own.
	[[nodiscard]] static std::unique_ptr<ReadbackQueue> Create(GraphicContext&   graphics,
	                                                           CommandScheduler& scheduler);
	~ReadbackQueue();
	KYTY_CLASS_NO_COPY(ReadbackQueue);

	// Copies the regions (their dstOffset counts from the ticket's data) once `wait` reached
	// `wait_value`, a submitted tick. Nothing when every slot is taken or `total` is too large.
	[[nodiscard]] std::optional<Ticket> Copy(vk::Buffer source, std::span<const vk::BufferCopy> regions,
	                                         uint64_t total, vk::Semaphore wait,
	                                         uint64_t wait_value);
	// Returns once the copy is done and its bytes are visible to the host.
	void Wait(const Ticket& ticket);
	void Release(const Ticket& ticket);
	[[nodiscard]] bool Done(const Ticket& ticket) const { return Completed() >= ticket.value; }

private:
	ReadbackQueue(GraphicContext& graphics, CommandScheduler& scheduler);
	[[nodiscard]] bool Init();
	[[nodiscard]] uint64_t Completed() const;

	GraphicContext& m_graphics;
	Buffer          m_buffer;
	VkCommandPool   m_pool     = VK_NULL_HANDLE;
	VkSemaphore     m_timeline = VK_NULL_HANDLE;
	uint64_t        m_value    = 0; // The latest submission (GPU thread).
	uint32_t        m_next     = 0;
	std::array<VkCommandBuffer, Slots>   m_commands {};
	std::array<std::atomic<bool>, Slots> m_taken {};

	PFN_vkBeginCommandBuffer          m_begin   = nullptr;
	PFN_vkEndCommandBuffer            m_end     = nullptr;
	PFN_vkCmdCopyBuffer               m_copy    = nullptr;
	PFN_vkCmdPipelineBarrier          m_barrier = nullptr;
	PFN_vkQueueSubmit                 m_submit  = nullptr;
	PFN_vkWaitSemaphores              m_wait    = nullptr;
	PFN_vkGetSemaphoreCounterValue    m_counter = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKQUEUE_H_
