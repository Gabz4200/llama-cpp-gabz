#pragma once

#include <cstdint>

namespace evictor {

// Deterministic 64-bit splitmix64 PRNG.
// Same seed yields the same sequence: output is fully deterministic.
// Caller derives the seed from (session_seed, compaction_step, chunk_id).
class SplitMix64 {
  public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}

    SplitMix64(uint64_t seed_a, uint64_t seed_b) : state_(seed_a ^ seed_b) {}

    uint64_t splitmix64() {
        uint64_t x = state_;
        x += 0x9e3779b97f4a7c15ULL;
        x      = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x      = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x      = x ^ (x >> 31);
        state_ = x;
        return x;
    }

    uint64_t state() const { return state_; }

  private:
    uint64_t state_;
};

}  // namespace evictor
