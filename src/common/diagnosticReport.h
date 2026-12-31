#ifndef KYTY_COMMON_DIAGNOSTIC_REPORT_H_
#define KYTY_COMMON_DIAGNOSTIC_REPORT_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>

// A small text file a player can attach to a problem report (--diagnostics): the graphics card and
// driver, the options, and every ten seconds the frame rate, hitches, video memory and how complete
// the light grids were. It holds no paths, names or game data. Off unless asked for.
namespace Common::DiagnosticReport {

inline constexpr const char* FileName     = "saros-report.txt";
inline constexpr const char* PreviousName = "saros-report-previous.txt";

inline std::atomic<bool> g_enabled {false};

[[nodiscard]] inline bool Enabled() noexcept {
	return g_enabled.load(std::memory_order_relaxed);
}

// The options without anything personal: a value stays only when it is a number or a short word,
// and never for an option that names a user, file or folder.
[[nodiscard]] inline std::string SafeOptions(int argc, const char* const* argv) {
	const auto word = [](std::string_view text) {
		return !text.empty() && text.size() <= 16 && std::ranges::all_of(text, [](char c) {
			return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
			       c == '.' || c == '-';
		});
	};
	std::string out;
	bool        personal = false;
	for (int i = 1; i < argc; i++) {
		const std::string_view arg(argv[i]);
		if (arg == "--guest-exec") {
			break;
		}
		if (arg.starts_with("--")) {
			personal = false;
			for (const auto* part: {"user", "name", "game", "file", "dir", "folder", "list", "key",
			                        "addcont", "psn"}) {
				personal = personal || arg.find(part) != std::string_view::npos;
			}
			out += out.empty() ? "" : " ";
			out += arg;
		} else {
			out += ' ';
			out += !personal && word(arg) ? arg : std::string_view("<hidden>");
		}
	}
	return out;
}

class Report {
public:
	static Report& Get() {
		static Report report;
		return report;
	}

	void Start(const std::string& version, const std::string& options) {
		std::scoped_lock lock(m_mutex);
		std::remove(PreviousName);
		std::rename(FileName, PreviousName);
		m_file = std::fopen(FileName, "wb");
		if (m_file == nullptr) {
			return;
		}
		m_start = m_window = Clock::now();
		std::fprintf(m_file,
		             "KytyPS5 diagnostic report. No paths, names or game data.\n"
		             "Please add a photo or short video, where it was, and what happened before "
		             "(loading, death, new area).\n\nversion: %s\noptions: %s\n",
		             version.c_str(), options.c_str());
		std::fflush(m_file);
		g_enabled.store(true, std::memory_order_relaxed);
	}

	void Device(const std::string& text) {
		std::scoped_lock lock(m_mutex);
		if (m_file != nullptr) {
			std::fprintf(m_file, "graphics: %s\n\n", text.c_str());
			std::fflush(m_file);
		}
	}

	void Memory(uint64_t used, uint64_t budget) noexcept {
		m_used.store(used, std::memory_order_relaxed);
		m_budget.store(budget, std::memory_order_relaxed);
	}

	// A compute pass that read many volumes, as the light grids do: `listed` of them, `missing`
	// without an image although the game set one.
	void Volumes(uint32_t listed, uint32_t missing) noexcept {
		m_passes.fetch_add(1, std::memory_order_relaxed);
		if (missing != 0) {
			m_incomplete.fetch_add(1, std::memory_order_relaxed);
			m_missing.fetch_add(missing, std::memory_order_relaxed);
		}
		auto most = m_listed.load(std::memory_order_relaxed);
		while (most < listed &&
		       !m_listed.compare_exchange_weak(most, listed, std::memory_order_relaxed)) {
		}
	}

	// Once per frame the game shows.
	void Frame(uint32_t width, uint32_t height) {
		const auto       now = Clock::now();
		std::scoped_lock lock(m_mutex);
		if (m_file == nullptr) {
			return;
		}
		if (m_last != Clock::time_point {}) {
			const auto ms = std::chrono::duration<double, std::milli>(now - m_last).count();
			m_worst       = std::max(m_worst, ms);
			m_hitches += m_average > 0.0 && ms > 50.0 && ms >= 2.0 * m_average ? 1u : 0u;
			m_long += ms > 100.0 ? 1u : 0u;
			m_average = m_average > 0.0 ? m_average * 0.95 + ms * 0.05 : ms;
		}
		m_last = now;
		m_frames++;
		const auto seconds = std::chrono::duration<double>(now - m_window).count();
		if (seconds < 10.0) {
			return;
		}
		if (m_lines++ < MaxLines) {
			std::fprintf(
			    m_file,
			    "%6.0f s  %5.1f fps  worst %6.0f ms  hitches %3u  over 100 ms %3u  memory %6" PRIu64
			    " of %6" PRIu64 " MB  %ux%u  light passes %3u  most volumes %3u  incomplete %u "
			    "(%u missing)\n",
			    std::chrono::duration<double>(now - m_start).count(), m_frames / seconds, m_worst,
			    m_hitches, m_long, m_used.load(std::memory_order_relaxed) >> 20u,
			    m_budget.load(std::memory_order_relaxed) >> 20u, width, height,
			    m_passes.exchange(0), m_listed.exchange(0), m_incomplete.exchange(0),
			    m_missing.exchange(0));
			std::fflush(m_file);
		}
		m_window = now;
		m_frames = m_hitches = m_long = 0;
		m_worst                       = 0.0;
	}

private:
	using Clock = std::chrono::steady_clock;

	static constexpr uint32_t MaxLines = 8640; // One day.

	std::mutex            m_mutex;
	std::FILE*            m_file = nullptr;
	Clock::time_point     m_start {}, m_window {}, m_last {};
	double                m_average = 0.0, m_worst = 0.0;
	uint32_t              m_frames = 0, m_hitches = 0, m_long = 0, m_lines = 0;
	std::atomic<uint64_t> m_used {0}, m_budget {0};
	std::atomic<uint32_t> m_passes {0}, m_listed {0}, m_incomplete {0}, m_missing {0};
};

} // namespace Common::DiagnosticReport

#endif // KYTY_COMMON_DIAGNOSTIC_REPORT_H_
