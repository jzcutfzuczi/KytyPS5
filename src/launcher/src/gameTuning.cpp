#include "gameTuning.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace GameTuning {

constexpr char MARKER[]     = "; Written by kyty_launcher, replaced at every start.";
constexpr char FSR_FOLDER[] = "fsr-4.1.2";

struct Monitor {
	QString resolution;
	bool    radeon = false;
};

// Asks Windows: Qt reports sizes divided by the desktop scaling, and the first graphics card can
// be a virtual one that shows nothing.
static Monitor MainMonitor() {
	Monitor monitor;
#if defined(_WIN32)
	DISPLAY_DEVICEW device {};
	device.cb = sizeof(device);
	for (DWORD i = 0; EnumDisplayDevicesW(nullptr, i, &device, 0) != 0; i++) {
		if ((device.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE) == 0) {
			continue;
		}
		DEVMODEW mode {};
		mode.dmSize = sizeof(mode);
		if (EnumDisplaySettingsW(device.DeviceName, ENUM_CURRENT_SETTINGS, &mode) != 0) {
			monitor.resolution = Configuration::NormalizeResolution(
			    QStringLiteral("%1x%2").arg(mode.dmPelsWidth).arg(mode.dmPelsHeight));
		}
		monitor.radeon = QString::fromWCharArray(device.DeviceString)
		                     .contains(QStringLiteral("Radeon"), Qt::CaseInsensitive);
		break;
	}
#endif
	return monitor;
}

void Recommend(Configuration& info, const QString& runtime_directory) {
	const auto monitor = MainMonitor();
	const bool fsr =
	    monitor.radeon &&
	    QFileInfo::exists(QDir(runtime_directory)
	                          .filePath(QString::fromLatin1(FSR_FOLDER) +
	                                    QStringLiteral("/amd_fidelityfx_loader_vk.dll")));
	if (!monitor.resolution.isEmpty()) {
		info.screen_resolution = monitor.resolution;
	}
	info.present_mode              = Configuration::PresentMode::Mailbox;
	info.hdr_enabled               = true; // Used only while HDR is on in Windows.
	info.skip_notice_screen        = true;
	info.skip_overwritten_textures = true;
	info.perf_overlay_enabled      = true; // F2 hides it.
	info.printf_direction          = Configuration::LogDirection::File;
	info.pro_enabled               = fsr;
	info.vblank_frequency          = fsr ? Configuration::FRAME_GENERATION_VBLANK : 60;
	info.pssr_upscaler =
	    fsr ? Configuration::PssrUpscaler::FSR : Configuration::PssrUpscaler::Linear;
	if (fsr) {
		info.fsr_folder = QString::fromLatin1(FSR_FOLDER);
	}
	info.frame_generation = fsr;
	info.render_quality   = Configuration::RenderQuality::Balanced;
	info.sharp_shadows    = true;
}

QString EngineIni(const Configuration& info) {
	if (!info.pro_enabled || info.title_id != QLatin1String(TITLE_ID)) {
		return {};
	}
	QString text;
	switch (info.render_quality) {
		case Configuration::RenderQuality::Original: break;
		case Configuration::RenderQuality::Balanced:
			text += QStringLiteral("r.SecondaryScreenPercentage.GameViewport=66.67\n");
			break;
		case Configuration::RenderQuality::Performance:
			text += QStringLiteral("r.SecondaryScreenPercentage.GameViewport=50\n");
			break;
	}
	if (info.sharp_shadows) {
		text += QStringLiteral("r.Shadow.Virtual.ResolutionLodBiasLocal=-1\n"
		                       "r.Shadow.Virtual.ResolutionLodBiasLocalMoving=-1\n");
	}
	return text.isEmpty() ? text
	                      : QString::fromLatin1(MARKER) + QStringLiteral("\n[SystemSettings]\n") + text;
}

bool SyncEngineIni(const Configuration& info, const QString& runtime_directory) {
	if (info.title_id != QLatin1String(TITLE_ID)) {
		return true;
	}
	const auto path = QDir(runtime_directory)
	                      .filePath(QStringLiteral("_DownloadData/%1/guest/saved/ps5/engine.ini")
	                                    .arg(info.title_id));
	const auto wanted = EngineIni(info).toUtf8();
	QFile      file(path);
	if (file.exists()) {
		if (!file.open(QIODevice::ReadOnly)) {
			return false;
		}
		const auto found = file.readAll();
		file.close();
		if (found == wanted) {
			return true;
		}
		if (!found.startsWith(MARKER)) {
			return false;
		}
	}
	if (wanted.isEmpty()) {
		return !file.exists() || file.remove();
	}
	QSaveFile out(path);
	return QDir().mkpath(QFileInfo(path).absolutePath()) && out.open(QIODevice::WriteOnly) &&
	       out.write(wanted) == wanted.size() && out.commit();
}

} // namespace GameTuning
