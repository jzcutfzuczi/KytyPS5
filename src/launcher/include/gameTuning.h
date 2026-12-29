#ifndef LAUNCHER_INCLUDE_GAMETUNING_H_
#define LAUNCHER_INCLUDE_GAMETUNING_H_

#include "configuration.h"

#include <QString>

// Settings for Saros that are more than an emulator option.
namespace GameTuning {

inline constexpr char TITLE_ID[] = "PPSA07631";

// The settings this build was tuned with, for this computer: the main monitor's resolution, and
// PS5 Pro mode with FSR and frame generation when the monitor is on a Radeon card and
// `runtime_directory` holds the FSR libraries. Leaves the user, controller, audio and paths alone.
void Recommend(Configuration& info, const QString& runtime_directory);

// The game's engine.ini for `info`; empty when the game's own values are to be used.
QString EngineIni(const Configuration& info);

// Writes, replaces or removes the engine.ini of the game to be started. A file that the launcher
// did not write is left as it is; returns false then, if it holds other text than wanted.
bool SyncEngineIni(const Configuration& info, const QString& runtime_directory);

} // namespace GameTuning

#endif /* LAUNCHER_INCLUDE_GAMETUNING_H_ */
