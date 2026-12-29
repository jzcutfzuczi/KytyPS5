#include "graphics/host_gpu/mappedBufferBudget.h"
#include "graphics/host_gpu/renderer/cache/readbackHeat.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Heap = MappedBufferBudget::Heap;

constexpr uint64_t MiB = 1024 * 1024;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "MappedBufferBudgetTests: failed: %s\n", text);
    std::abort();
  }
}

} // namespace

int main() {
  constexpr auto Auto = MappedBufferBudget::AutoMiB;
  constexpr auto Unlimited = MappedBufferBudget::Unlimited;
  // RX 9070 XT without resizable BAR.
  const std::vector<Heap> small{{16048 * MiB, true, false}, {16240 * MiB, false, false}, {256 * MiB, true, true}};
  const std::vector<Heap> rebar{{16304 * MiB, true, true}, {16240 * MiB, false, false}};
  const auto limits = MappedBufferBudget::Decide(small, Auto);
  Check(limits.total == 128 * MiB && limits.single == 8 * MiB, "small heap: half, one 32nd each");
  Check(MappedBufferBudget::Decide(rebar, Auto).total == Unlimited, "resizable BAR: not limited");
  Check(MappedBufferBudget::Decide({}, Auto).total == Unlimited, "no heaps: not limited");
  Check(MappedBufferBudget::Decide(rebar, 64).total == 64 * MiB, "the option wins");

  MappedBufferBudget budget;
  Check(budget.Reserve(4096 * MiB), "not limited by default");
  budget.Release(4096 * MiB);
  budget.SetLimits(limits);
  Check(!budget.Reserve(8 * MiB + 1), "one buffer too large");
  for (int i = 0; i < 16; i++) {
    Check(budget.Reserve(8 * MiB), "fits");
  }
  Check(!budget.Reserve(1), "full");
  budget.Release(8 * MiB);
  Check(budget.Reserve(1), "room after a release");
  Check(budget.Refused() == 2, "refusals counted");

  MappedBufferBudget none;
  none.SetLimits(MappedBufferBudget::Decide(small, 0));
  Check(!none.Reserve(4096), "0: no host-readable buffers");

  ReadbackHeat heat;
  for (uint32_t i = 0; i < ReadbackHeat::Hot; i++) {
    Check(!heat.IsHot(0x10000, 0x8000), "not hot yet");
    heat.Note(0x14000 + i);
  }
  Check(heat.IsHot(0x10000, 0x8000), "hot: any page of the range");
  Check(heat.IsHot(0x17fff, 1), "hot: the last byte of the page");
  Check(heat.Sum(0x10000, 0x4000) == 0 && heat.Sum(0x18000, 0x4000) == 0, "neighbors are cold");
  heat.Decay();
  Check(!heat.IsHot(0x14000, 1) && heat.Sum(0x14000, 1) == 4, "cools");
  for (int i = 0; i < 3; i++) {
    heat.Decay();
  }
  Check(heat.Sum(0, UINT64_MAX) == 0, "forgotten");
  return 0;
}
