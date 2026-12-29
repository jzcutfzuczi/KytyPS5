# Building this version (Windows)

Base: https://github.com/CarRamRod-963/KytyPS5, tag `saros-v0.1.26` (commit 50a3ead), plus the changes in this tree.
CHANGELOG-COMMUNITY.md describes them.

Needed: Visual Studio 2022 build tools, LLVM (clang-cl), CMake, Ninja, Vulkan SDK. In a VS x64 prompt:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON -DKYTY_BUILD_LAUNCHER=OFF -DKYTY_TARGET_ARCH=x86-64-v3 -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl
    ninja -C build kyty_emulator

The released program was also built with a run profile (`-DKYTY_PGO_USE`); CMakeLists.txt explains how to record one. Without it the program is a little slower, nothing else changes.

The launcher and the updater were built with Qt 6.12.1 for MinGW and its GCC 15.1 (both from the Qt installer), with GCC, Ninja, CMake and Qt's `bin` folder in PATH:

    cmake -S . -B build-launcher -G Ninja -DCMAKE_BUILD_TYPE=Release -DKYTY_BUILD_LAUNCHER=ON -DKYTY_LAUNCHER_WITH_EMULATOR=OFF -DCMAKE_PREFIX_PATH=C:/Qt/6.12.1/mingw_64 -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
    ninja -C build-launcher launcher

`windeployqt` runs by itself. Add libgcc_s_seh-1.dll, libstdc++-6.dll and libwinpthread-1.dll from the compiler's `bin` folder. The official toolchain (clang-cl with Qt for MSVC) works as before.
