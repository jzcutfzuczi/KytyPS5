# Changelog

Community build of 2027-01-01 (v3.2), based on the Saros fork
[CarRamRod-963/KytyPS5 `saros-v0.1.26`](https://github.com/CarRamRod-963/KytyPS5/releases/tag/saros-v0.1.26).
Everything new in v0.1.26 is included. This file lists only what this build adds.

Unofficial test build. Please do not report its problems to the KytyPS5 or CarRamRod-963 projects.

## New in v3.2

Faster and smoother while walking. Picture quality, resolution and ray tracing are unchanged.

- **Less waiting for the graphics card:** the game reads back a lot of data the GPU has written. That data was usually finished long ago, but fetching it queued behind all other GPU work, and the game's main thread waited about a third of the time while walking. It is now fetched over the GPU's separate copy queue. Cards without one use the old way.
- **Finished frames are shown at once.** They used to wait for the next step of a fixed 4.2 ms grid, which made short and long frames alternate more than needed.

| Real fps while walking, Resizable BAR on | v3.1 | v3.2 |
|---|---|---|
| Area before the second boss (Prophet) | 35 fps (32-40) | **49 fps** (49-50) |
| Rocky outdoor area | 47 fps (44-51) | **54 fps** (51-56) |
| Frames over 45 ms in 20 seconds, before the boss | 33 | **2** |
| Frames over 45 ms in 20 seconds, rocky area | 5.5 | 4 |
| Jumps of more than 8 ms from one frame to the next | 24-34 % | **5-6 %** |

**Resizable BAR (Smart Access Memory) was on** for these numbers. RX 9070 XT, PS5 Pro mode with ray tracing, FSR, Balanced, HDR, frame generation on; only real frames are counted. The same 20 second route, both versions in turns, 4 to 5 runs each.

Without Resizable BAR the first change alone was measured on the same two places: 31 to 36 fps and 40 to 44 fps (3 runs each).

Checked: 57,500 copies compared byte for byte with the old way, pictures at five places, dying and restarting. Not checked: a long play session, boss fights, other graphics cards.

To update from v2, v3 or v3.1, extract v3.2 over your old folder: settings, saves and shader cache stay.

## New in v3.1

### Fixed: picture

- **The whole picture suddenly turned glaring red and yellow with glowing dots.** When Saros enlarges its stack of light and reflection images, the GPU copies the old images while the CPU writes the new ones. One CPU write made the emulator reload the whole stack from memory: the copied images were lost and old texture data was shown as light. Now only the images the CPU really wrote are reloaded.
  Tested by triggering the fault on purpose at the same place: glaring before, clean after. **Not confirmed in a long play session yet.**
- **Missing lights in fog and air:** with more than 32 lights the emulator bound some light volumes too late, and the 3D light grid was built without them. All of them are now bound at once. Whether this caused the haze some people saw is not proven.
- **Old image data could overwrite newer data in the same memory** during clean-up. Found in the code, not seen in a real session.

### Video memory

- Unused parts of large game buffers are released instead of keeping whole blocks.
- Smaller memory blocks: less stays behind after a scene change.
- Old textures that were never released are now cleaned up.

### Launcher

- **Diagnostic report**, off by default: tick "Write a diagnostic report" in the settings. The emulator then writes `saros-report.txt` next to the program, one line every 10 seconds with fps, hitches and video memory, plus graphics card and settings. No paths, names or game data. Nothing is sent anywhere. Attach it when you report a problem, with a photo or short video and what happened before (loading, death, new area).
- **Prepare shaders:** builds the known shaders before you play, useful after an emulator or driver update. Play the game once first. Whether it reduces stutter was not measured.

### Speed

About the same as v3 at the one place compared (49 fps v3, 50-51 fps v3.1, standing still, one run of v3 and two of v3.1).

To update from v2 or v3, extract v3.1 over your old folder: settings, saves and shader cache stay. Replace launcher and emulator together.

## New in v3

- **Much faster ray tracing in the first large hall and around it** (PS5 Pro mode). The game places the same large object several times at exactly the same spot, and every ray searched each copy. Exact copies are now skipped.

| Standing still, Pro mode, FSR, Balanced | v2 | v3 |
|---|---|---|
| First large hall | 24-25 fps | **32-36 fps** |
| In front of the hall | 38 fps | **43 fps** |
| Room below the hall | 30-33 fps | **37-39 fps** |
| Three other places | 36-48 fps | about the same |

Real frames, no generated ones, one or two runs per place. Pictures of the hall looked the same before and after.

Only the emulator changed. To update from v2, extract v3 over your old folder: settings, saves and shader cache stay.

## Performance

Measured on an RX 9070 XT (Resizable BAR off), Core Ultra 5 250KF Plus, 2560x1440, HDR. Real frames, no generated ones.

| Standing still, normal mode | official v0.1.26 | this work* |
|---|---|---|
| Place 1 | 23 fps | **39-40 fps** |
| Place 2 | 28 fps | **40-41 fps** |

*Measured with the build just before v0.1.26 was merged. A short comparison: two places, few runs.

| PS5 Pro mode with FSR and ray tracing | before merging v0.1.26 | this build |
|---|---|---|
| Turning the camera at a cave exit (average) | 44-45 fps | **47-48 fps** |
| Standing still, six places | 36-48 fps | **37-50 fps** |

"This build" in this section is v2; see above for the newer versions.

| Render quality in the launcher (Pro mode, FSR) | Original | Balanced | Performance |
|---|---|---|---|
| One place, standing still, one run each | 38 fps | 50 fps | 56 fps |

What made the difference:

- **Fast color clears:** about 5,000 "clear if needed" commands per frame are now one batched draw per check.
- **Small mappable video memory (no Resizable BAR):** game buffers no longer overfill the 256 MB window and get pushed out to system memory.
- **PS5 Pro ray tracing (BVH8):** the emulated traversal is much faster. The most expensive shader went from 7.0 to 3.4 ms.
- **Readbacks:** the game thread that needs GPU data waits by itself, the command thread keeps going. Pages nobody reads any more are no longer copied back every frame, which had made long sessions slower and slower.
- **Large texture tables:** compared on several cores, about 0.7 instead of 1.4 ms per frame.
- **Video memory:** less empty memory is held back when it runs low.
- Profile-guided build for CPUs with AVX2.

## Added

- **PS5 Pro mode starts with FSR 4.1.2.** On the test system the official v0.1.26 closed at startup in this mode (2 of 2 starts).
- **FSR frame generation** (`--frame-generation`), with the HUD kept sharp. Doubles the shown frames, not the real ones.
- **Everything can be set in the launcher:** frame generation, render quality and sharper shadows are new there, next to resolution, HDR, PS5 Pro mode and FSR.
- The launcher fills in tuned settings for your monitor and graphics card at the first start. The button `Saros settings` brings them back.
- The launcher also finds a game when you add the game's own folder instead of the folder above it.
- FPS panel and log show GPU waits, video memory and hitches in more detail.

## Fixed: picture

- **White or black squares when turning the camera:** reused video memory was shown as depth for one or two frames because the first clear was skipped.
- **Rows of white blocks and missing HUD** while the camera moves.
- **Small squares at the screen border in generated frames** while turning.
- **Dense fog after loading or dying** when video memory runs low.
- **Colorful wrong textures on suit, face and weapons:** old tiles came back after a texture had been moved out of video memory.
- **Pitch-black room and missing ground fog:** an outdated "this image is empty" note was kept after a shader had written the image.
- **Wrong lighting when video memory is low:** older buffer data overwrote newer lighting data. One cause is fixed, others may remain.

## Fixed: crashes

- **Scene changes (device lost):** the upload ring could overwrite data that was still waiting to be copied.
- **Raising the shield in Pro mode (device lost):** a ray tracing shader could loop forever when a memory page was not on the GPU yet.
- **Lost game writes:** cleaning up video memory could write old GPU data over newer game data.
- Shaders built shortly before a crash are now rebuilt at the next start instead of causing hitches.

## Fixed: sound

- **Too quiet on stereo devices:** 7.1 sound was mixed down 13.5 dB too low.

## Known problems

- **Glowing orbs can turn into large solid white squares.** Cause not found yet. If you see it, try turning off "Skip overwritten textures" in the launcher; it is not confirmed that this helps.
- **The start of the game is still the slowest part:** about 32 to 43 real fps standing still in the first large hall and around it (RX 9070 XT, Balanced, measured with v3 and Resizable BAR off), less while moving or loading.
- **Stutter on the first run through an area,** sometimes over a second, while shaders are built. It gets better the more you play. Keep the folder `_PipelineCache` when you update.
- **Frame generation draws blocky edges and small squares around fast glowing projectiles.** Turn off "Frame generation" in the launcher for a clean picture.
- Squares or other artifacts were seen briefly a few times on loading screens. Cause not found yet.
- Hair can turn white against bright light.
- Black surfaces or dark bands can appear on rocks and floors, mostly after long play or with low video memory.
- Shadows can hang behind for a moment while running.
- Hitches when many new things load. Many areas stay below 60 real fps.
- Rare crashes are still possible.

## Not tested

- Any system other than the one above: other Radeon cards, NVIDIA, Intel, other resolutions.
- A long play session, many fights or the whole game with exactly this build.
