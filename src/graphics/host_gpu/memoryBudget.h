#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

// Device-memory budget arithmetic for the caches. Vulkan-free so it can be unit tested; the
// numbers come from VK_EXT_memory_budget through VMA.
namespace Libs::Graphics::MemoryBudget {

inline constexpr uint64_t MiB = 1024ull * 1024;
inline constexpr uint64_t GiB = 1024ull * MiB;

// Some drivers never report more usage than the budget (seen on an 8 GiB Radeon: 6.6 GiB of 6.6
// with 8.5 GiB allocated). What VMA holds is a floor, or the shortage would read as zero.
[[nodiscard]] constexpr uint64_t KnownUsage(uint64_t reported, uint64_t blocks) {
	return reported > blocks ? reported : blocks;
}

// A heap (or the sum of the heaps of one kind) as VK_EXT_memory_budget reports it.
struct HeapState {
	uint64_t budget = 0; // What the process may use before the OS moves allocations out.
	uint64_t usage  = 0; // Whole process: VMA's blocks plus allocations the driver makes itself.
	uint64_t blocks = 0; // Device memory that VMA allocated for the emulator.
	uint64_t allocations = 0; // The part of `blocks` that images and buffers occupy.
};

// Size of the device-memory blocks VMA suballocates from on heaps above 1 GiB (smaller heaps
// keep VMA's heap/8). With VMA's 256 MiB default a frequently freed pool kept a nearly empty
// block per memory type, and the free ranges of a block are only returned when the whole block
// is: in Saros 0.9-1.8 GiB of the blocks held no image or buffer, and with 64 MiB still
// 1.5-3.2 GiB after the scene changed (0.2-1.0 GiB with 16 MiB). Requests above half the block
// size get memory of their own; that makes about 500 memory objects, of the 4096 Vulkan allows.
//
// AMD's Windows driver puts no limit on the number of memory objects. There the blocks are 4 MiB:
// a small image that stays behind after a scene change then keeps 4 MiB instead of 16 (back in
// the hall 0.4-0.5 GiB of the blocks were empty instead of 1.1-1.7 GiB, with the same frame rate
// and as many hitches; 2 MiB saved 0.2 GiB more, with a few more hitches). It takes 650-1050
// memory objects instead of 370-420.
inline constexpr uint64_t AllocatorBlockSize      = 16 * MiB;
inline constexpr uint64_t AllocatorSmallBlockSize = 4 * MiB;
inline constexpr uint32_t ManyMemoryObjects       = 65536;

[[nodiscard]] constexpr uint64_t ChooseAllocatorBlockSize(uint32_t max_memory_objects) {
	return max_memory_objects >= ManyMemoryObjects ? AllocatorSmallBlockSize : AllocatorBlockSize;
}

// Memory of the heap that VMA does not own: the driver's local-memory surface for spills and
// private arrays, pipelines, descriptor heaps, swapchain images.
[[nodiscard]] constexpr uint64_t DriverUsage(const HeapState& heap) {
	return heap.usage > heap.blocks ? heap.usage - heap.blocks : 0;
}

// Memory of VMA's blocks that no image or buffer occupies.
[[nodiscard]] constexpr uint64_t UnusedInBlocks(const HeapState& heap) {
	return heap.blocks > heap.allocations ? heap.blocks - heap.allocations : 0;
}

// Room kept free for driver allocations that appear later. When the heap is full, the OS
// demotes whole allocations to system memory, and it may pick a driver surface that every
// shader reads (a demoted local-memory surface made each spill cross the bus).
[[nodiscard]] constexpr uint64_t DriverHeadroom(uint64_t budget) {
	return std::clamp<uint64_t>(budget / 16, 256 * MiB, 1 * GiB);
}

// What VMA's blocks may occupy while the headroom stays free: the budget minus the driver's
// memory minus the headroom.
[[nodiscard]] constexpr uint64_t CacheLimit(const HeapState& heap) {
	const auto reserved = DriverUsage(heap) + DriverHeadroom(heap.budget);
	return heap.budget > reserved ? heap.budget - reserved : 0;
}

// Usage of the device heaps (VMA's blocks plus the driver's memory) above which the caches give
// memory back at once: past it the driver headroom is used up, and past the budget the OS pages
// allocations over the bus around each submission.
[[nodiscard]] constexpr uint64_t UsageLimit(uint64_t budget) {
	const auto headroom = DriverHeadroom(budget);
	return budget > headroom ? budget - headroom : 0;
}

// Device-memory usage marks of a cache's garbage collector, derived from the budget the caches
// work with (GraphicContext::GetTotalMemoryBudget: the device-local budget minus a reserve).
// Above `trigger` the collector deletes entries nobody used for a while, above `pressure` it
// also writes GPU-written contents back to guest memory to delete them, above `critical` it
// collects more per pass.
struct CollectionMarks {
	uint64_t trigger  = 0;
	uint64_t pressure = 0;
	uint64_t critical = 0;

	friend constexpr bool operator==(const CollectionMarks&, const CollectionMarks&) = default;
};

namespace Detail {

// Up to 8 GiB of the budget are spread between the marks; larger budgets keep the marks at the
// same distance below the budget.
[[nodiscard]] constexpr int64_t MarkSpan(int64_t budget) {
	return std::min<int64_t>(budget, 8 * static_cast<int64_t>(GiB));
}
[[nodiscard]] constexpr int64_t PressureMark(int64_t budget) {
	return std::min(budget - 6 * MarkSpan(budget) / 10, budget - static_cast<int64_t>(GiB));
}
[[nodiscard]] constexpr int64_t CriticalMark(int64_t budget) {
	return std::min(budget - 2 * MarkSpan(budget) / 10, budget - static_cast<int64_t>(GiB / 2));
}
[[nodiscard]] constexpr uint64_t AtLeast(int64_t mark, uint64_t floor) {
	return std::max(mark, static_cast<int64_t>(floor)) > 0
	           ? static_cast<uint64_t>(std::max(mark, static_cast<int64_t>(floor)))
	           : 0;
}

} // namespace Detail

[[nodiscard]] constexpr CollectionMarks TextureMarks(uint64_t cache_budget) {
	const auto budget = static_cast<int64_t>(std::min<uint64_t>(cache_budget, INT64_MAX / 2));
	return {.trigger  = Detail::AtLeast((budget - Detail::MarkSpan(budget)) / 2, 0),
	        .pressure = Detail::AtLeast(Detail::PressureMark(budget), GiB + GiB / 2),
	        .critical = Detail::AtLeast(Detail::CriticalMark(budget), 3 * GiB)};
}

// The buffer collector has no write-back stage of its own: it starts at the texture pressure mark.
[[nodiscard]] constexpr CollectionMarks BufferMarks(uint64_t cache_budget) {
	const auto budget  = static_cast<int64_t>(std::min<uint64_t>(cache_budget, INT64_MAX / 2));
	const auto trigger = Detail::AtLeast(Detail::PressureMark(budget), GiB);
	return {.trigger  = trigger,
	        .pressure = trigger,
	        .critical = Detail::AtLeast(Detail::CriticalMark(budget), 2 * GiB)};
}

// The marks of `budget` once the session had the larger `peak`. The marks keep a wide distance to
// the budget (1.6 GiB at the critical mark, on top of the reserve of GetTotalMemoryBudget), and a
// budget drop that took them down with it put the usage above the critical mark at once although it
// still fitted the smaller budget: a 16 GB card's budget fell from 14,426 to 13,059 MiB for a few
// seconds, the critical mark from 12,787 to 11,420 with 11,963 in use, and the collectors freed
// images the title used every few frames (white one-frame squares seen then, 47 -> 28 fps for
// 100 s). The marks therefore stay where the peak put them as far as the smaller budget has room
// for them: at least DropDistance below it at the critical mark, and twice that at the others.
inline constexpr uint64_t DropDistance = GiB / 2;
[[nodiscard]] constexpr CollectionMarks MarksAfterDrop(const CollectionMarks& own,
                                                       const CollectionMarks& peak,
                                                       uint64_t               budget) {
	const auto keep = [budget](uint64_t own_mark, uint64_t peak_mark, uint64_t distance) {
		const auto room = budget > distance ? budget - distance : 0;
		return std::max(own_mark, std::min(peak_mark, room));
	};
	return {.trigger  = keep(own.trigger, peak.trigger, 2 * DropDistance),
	        .pressure = keep(own.pressure, peak.pressure, 2 * DropDistance),
	        .critical = keep(own.critical, peak.critical, DropDistance)};
}

// Follows the budget the OS gives the process while the title runs: other programs' device
// memory and the OS change it (a 12 GB card's budget fell from 10.9 to 10.0 GiB during one
// session), and marks read once at start then let the caches grow past it. Budget changes below
// Hysteresis are ignored: the budget of a busy session moves by up to ~300 MiB from one second
// to the next. A drop is followed at once. A rise is followed once the budget stayed Hysteresis
// above the marks' budget for RiseConfirmMs, or for RiseHoldMs when the marks already rose within
// RiseFlapWindowMs before the rise began, and then to the lowest budget seen while it held. A
// 16 GB card's budget switched between 14,185 and ~13,300 MiB about every minute in one session,
// and following both directions moved every mark by ~900 MiB each time; a 12 GB card's budget
// fell by 1.2 GiB during a load and came back 0.7 GiB a few seconds later, and holding that rise
// for RiseHoldMs kept the buffer collector at its critical mark for the rest of the load, where it
// evicted GPU-written buffers shaders read again later (lost accesses). RiseConfirmMs keeps a
// reading that is high for a moment (seen while another process held device memory) from moving
// the marks and from starting a flap window. O(1).
class LiveMarks {
public:
	static constexpr uint64_t Hysteresis       = 512 * MiB;
	static constexpr uint64_t RiseConfirmMs    = 5'000;
	static constexpr uint64_t RiseHoldMs       = 30'000;
	static constexpr uint64_t RiseFlapWindowMs = 10 * RiseHoldMs;

	// Returns true when the marks changed.
	bool Update(uint64_t cache_budget, uint64_t now_ms) {
		if (!m_valid || cache_budget + Hysteresis <= m_budget) {
			Set(cache_budget);
			return true;
		}
		if (cache_budget < m_budget + Hysteresis) {
			m_rising = false;
			return false;
		}
		if (!m_rising) {
			m_rising     = true;
			m_rise_since = now_ms;
			m_rise_low   = cache_budget;
			m_rise_hold =
			    m_rose && now_ms - m_rose_ms < RiseFlapWindowMs ? RiseHoldMs : RiseConfirmMs;
		}
		m_rise_low = std::min(m_rise_low, cache_budget);
		if (now_ms - m_rise_since < m_rise_hold) {
			return false;
		}
		Rise(m_rise_low, now_ms);
		return true;
	}

	[[nodiscard]] uint64_t        Budget() const { return m_budget; }
	[[nodiscard]] CollectionMarks Texture() const { return m_texture; }
	[[nodiscard]] CollectionMarks Buffer() const { return m_buffer; }
	// Changes with every update that moved the marks (0 before the first).
	[[nodiscard]] uint64_t Generation() const { return m_generation; }

private:
	void Rise(uint64_t cache_budget, uint64_t now_ms) {
		Set(cache_budget);
		m_rose    = true;
		m_rose_ms = now_ms;
	}

	void Set(uint64_t cache_budget) {
		m_valid   = true;
		m_rising  = false;
		m_budget  = cache_budget;
		m_peak    = std::max(m_peak, cache_budget);
		m_texture = MarksAfterDrop(TextureMarks(cache_budget), TextureMarks(m_peak), cache_budget);
		m_buffer  = MarksAfterDrop(BufferMarks(cache_budget), BufferMarks(m_peak), cache_budget);
		m_generation++;
	}

	uint64_t        m_budget     = 0;
	uint64_t        m_peak       = 0; // The largest budget the marks followed.
	uint64_t        m_generation = 0;
	uint64_t        m_rise_since = 0;
	uint64_t        m_rise_low   = 0;
	uint64_t        m_rise_hold  = 0; // How long the current rise must hold (m_rising).
	uint64_t        m_rose_ms    = 0; // When the marks last rose (valid with m_rose).
	CollectionMarks m_texture;
	CollectionMarks m_buffer;
	bool            m_valid  = false;
	bool            m_rising = false;
	bool            m_rose   = false;
};

// Accesses through the BDA page table to memory no buffer caches are lost for their dispatch (a
// read sees zeros, a write is dropped). Over the device budget a collector can evict buffers that
// shaders still use, and one 12 GB session logged 108,527 of them, a line each. The first
// FirstReports are logged one by one; later ones are counted and summarized at most once per
// period. O(1) per access.
class LostAccessReport {
public:
	static constexpr uint64_t FirstReports = 32;
	static constexpr uint64_t PeriodMs     = 10'000;

	// Returns true when this access is to be logged on its own.
	bool Note() {
		m_total++;
		if (m_total <= FirstReports) {
			return true;
		}
		m_unreported++;
		return false;
	}

	// The fault report area overflowed: reports past its end were dropped, so the accesses they
	// held are neither logged nor counted (watched buffers count as accessed instead).
	void NoteOverflow() {
		m_overflows++;
		m_unreported_overflows++;
	}

	struct Due {
		uint64_t accesses  = 0;
		uint64_t overflows = 0;

		[[nodiscard]] explicit operator bool() const { return accesses != 0 || overflows != 0; }
	};

	// Returns what to summarize now (nothing when nothing is due): the accesses not logged on
	// their own and the overflows since the last summary, once a period has passed since it.
	[[nodiscard]] Due Summary(uint64_t now_ms) {
		if ((m_unreported == 0 && m_unreported_overflows == 0) ||
		    (m_summarized && now_ms - m_last_ms < PeriodMs)) {
			return {};
		}
		m_summarized = true;
		m_last_ms    = now_ms;
		return {std::exchange(m_unreported, 0), std::exchange(m_unreported_overflows, 0)};
	}

	[[nodiscard]] uint64_t Total() const { return m_total; }
	[[nodiscard]] uint64_t Overflows() const { return m_overflows; }

private:
	uint64_t m_total                = 0;
	uint64_t m_unreported           = 0;
	uint64_t m_overflows            = 0;
	uint64_t m_unreported_overflows = 0;
	uint64_t m_last_ms              = 0;
	bool     m_summarized           = false;
};

// Decides when to print the heap state: at most once per period, and only when the driver's
// device memory grew, the driver's memory in the host heap grew (allocations demoted out
// of device memory land there), or the memory at low residency priority (the first to be
// demoted) moved by PriorityChange in either direction. Shrinking driver memory moves the
// reference down silently. While the device heaps use more than their budget it reports every
// period (the OS then pages allocations in and out around each submission: a 12 GB card ran
// 60-128 ms of GPU time per frame instead of ~35), and once more when usage is back within the
// budget. O(1) per sample.
class Monitor {
public:
	static constexpr uint64_t PeriodMs       = 10'000;
	static constexpr uint64_t DeviceGrowth   = 64 * MiB;
	static constexpr uint64_t HostGrowth     = 64 * MiB;
	static constexpr uint64_t PriorityChange = 512 * MiB;

	enum class Report : uint8_t {
		None,
		First,
		DriverGrew,
		Demoted,
		Priorities,
		OverBudget,
		WithinBudget
	};

	[[nodiscard]] Report Sample(const HeapState& device, const HeapState& host, uint64_t now_ms,
	                            uint64_t low_priority = 0) {
		if (m_sampled && now_ms - m_last_ms < PeriodMs) {
			return Report::None;
		}
		m_last_ms          = now_ms;
		const auto driver  = DriverUsage(device);
		const auto demoted = DriverUsage(host);
		const bool first   = !m_sampled;
		const bool grew    = !first && driver >= m_driver + DeviceGrowth;
		const bool moved   = !first && demoted >= m_demoted + HostGrowth;
		const bool aged    = !first && (low_priority >= m_low + PriorityChange ||
		                                m_low >= low_priority + PriorityChange);
		const bool over    = device.usage > device.budget;
		const bool back    = m_over && !over;
		m_sampled          = true;
		m_over             = over;
		if (first || grew || moved || aged || over || back) {
			m_driver  = driver;
			m_demoted = demoted;
			m_low     = low_priority;
			return first   ? Report::First
			       : over  ? Report::OverBudget
			       : back  ? Report::WithinBudget
			       : moved ? Report::Demoted
			       : grew  ? Report::DriverGrew
			               : Report::Priorities;
		}
		m_driver  = std::min(m_driver, driver);
		m_demoted = std::min(m_demoted, demoted);
		return Report::None;
	}

private:
	uint64_t m_last_ms = 0;
	uint64_t m_driver  = 0;
	uint64_t m_demoted = 0;
	uint64_t m_low     = 0;
	bool     m_sampled = false;
	bool     m_over    = false;
};

} // namespace Libs::Graphics::MemoryBudget
