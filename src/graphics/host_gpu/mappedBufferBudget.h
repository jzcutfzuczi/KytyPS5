#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MAPPEDBUFFERBUDGET_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MAPPEDBUFFERBUDGET_H_

#include <atomic>
#include <cstdint>
#include <span>

// How much of the device-local memory the host can map goes to host-readable game buffers.
//
// Without resizable BAR that memory is a heap of 256 MiB. VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT
// does not keep the game buffers inside it: VMA checks the budget for new blocks, and then falls
// back to a dedicated allocation without checking it. The driver accepts these, and the memory
// over the heap's size lives in system memory, where the GPU reads it over the bus. So the bytes
// are counted here, and a buffer without room is an ordinary device-local buffer. Vulkan-free.
class MappedBufferBudget {
public:
	static constexpr uint64_t Unlimited = UINT64_MAX;
	static constexpr uint32_t AutoMiB   = UINT32_MAX;

	struct Heap {
		uint64_t size         = 0;
		bool     device_local = false;
		bool     mappable     = false; // Has a device-local, host-visible memory type.
	};

	struct Limits {
		uint64_t total  = Unlimited; // Of all the buffers together.
		uint64_t single = Unlimited; // Of one buffer: a large one would take the room of many.
	};

	// `option_mib`: AutoMiB, 0 = no host-readable buffers, or their total in MiB. Auto limits them
	// only where the mappable heap is less than half of the largest device-local heap: half of it,
	// as the stream rings live there too.
	[[nodiscard]] static Limits Decide(std::span<const Heap> heaps, uint32_t option_mib) {
		uint64_t largest  = 0;
		uint64_t mappable = 0;
		for (const auto& heap: heaps) {
			if (heap.device_local) {
				largest  = heap.size > largest ? heap.size : largest;
				mappable = heap.mappable && heap.size > mappable ? heap.size : mappable;
			}
		}
		if (option_mib != AutoMiB) {
			const auto total = uint64_t {option_mib} << 20u;
			return {total, total};
		}
		if (mappable >= largest / 2) {
			return {};
		}
		return {mappable / 2, mappable / 32};
	}

	void SetLimits(Limits limits) { m_limits = limits; }

	[[nodiscard]] Limits   GetLimits() const { return m_limits; }
	[[nodiscard]] uint64_t Used() const { return m_used.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t Refused() const { return m_refused.load(std::memory_order_relaxed); }

	[[nodiscard]] bool Reserve(uint64_t bytes) {
		auto used = m_used.load(std::memory_order_relaxed);
		do {
			if (bytes > m_limits.single || used > m_limits.total || bytes > m_limits.total - used) {
				m_refused.fetch_add(1, std::memory_order_relaxed);
				return false;
			}
		} while (!m_used.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
		return true;
	}

	void Release(uint64_t bytes) { m_used.fetch_sub(bytes, std::memory_order_relaxed); }

private:
	Limits                m_limits;
	std::atomic<uint64_t> m_used {0};
	std::atomic<uint64_t> m_refused {0};
};

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MAPPEDBUFFERBUDGET_H_
