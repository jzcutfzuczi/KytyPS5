#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKHEAT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKHEAT_H_

#include <cstdint>
#include <map>

// Which guest pages the guest reads back often. Where host-readable buffers are scarce
// (MappedBufferBudget) only buffers over such pages are made host-readable. Kept by address, as
// buffers are replaced all the time by larger ones over the same pages. GPU thread only.
class ReadbackHeat {
public:
	static constexpr uint32_t PageBits = 14;
	static constexpr uint32_t Hot      = 8;    // Readbacks that make a range hot.
	static constexpr uint32_t Max      = 1024; // Of one page: a burst cools within ten decays.

	void Note(uint64_t address) {
		auto& count = m_pages[address >> PageBits];
		count       = count < Max ? count + 1 : Max;
	}

	[[nodiscard]] uint64_t Sum(uint64_t address, uint64_t size) const {
		uint64_t   sum = 0;
		const auto end = m_pages.upper_bound((address + size - 1) >> PageBits);
		for (auto it = m_pages.lower_bound(address >> PageBits); it != end; ++it) {
			sum += it->second;
		}
		return sum;
	}

	[[nodiscard]] bool IsHot(uint64_t address, uint64_t size) const {
		return Sum(address, size) >= Hot;
	}

	// Halves every count and forgets the pages that reach zero.
	void Decay() {
		std::erase_if(m_pages, [](auto& page) { return (page.second /= 2) == 0; });
	}

private:
	std::map<uint64_t, uint32_t> m_pages;
};

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_READBACKHEAT_H_
