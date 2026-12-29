#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_THREADGROUPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_THREADGROUPS_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

// Indirect dispatches whose arguments count threads, not workgroups. When the GPU wrote the
// arguments, the host would have to wait for them to do the division; a small dispatch
// (gpu_thread_groups.comp) does it on the GPU instead. Like UploadScatter it binds no
// descriptors and pushes no constants.
class ThreadGroups {
public:
	struct Slot {
		uint8_t* mapped = nullptr; // null when the ring has no room without a wait
		uint64_t offset = 0;
	};

	ThreadGroups(GraphicContext& graphics, CommandScheduler& scheduler);
	~ThreadGroups();
	KYTY_CLASS_NO_COPY(ThreadGroups);

	[[nodiscard]] Slot Reserve();
	// Records the conversion with its barriers. `extents` (0: none) receives the thread counts.
	// Returns the offset of the workgroup counts in Ring(). Binds its own compute pipeline.
	[[nodiscard]] uint64_t Record(vk::CommandBuffer command, const Slot& slot,
	                              vk::DeviceAddress threads, vk::DeviceAddress extents,
	                              const std::array<uint32_t, 3>& group_size,
	                              const std::array<uint32_t, 3>& max_groups);
	[[nodiscard]] vk::Buffer Ring() const { return m_ring.Handle(); }

private:
	static constexpr uint64_t SlotBytes = 256;
	static constexpr uint64_t RingSize  = 4 * 1024 * 1024;
	static_assert(RingSize / SlotBytes <= 65535);

	GraphicContext&    m_graphics;
	StreamBuffer       m_ring;
	vk::PipelineLayout m_layout   = nullptr;
	vk::Pipeline       m_pipeline = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_THREADGROUPS_H_
