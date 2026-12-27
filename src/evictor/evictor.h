#ifndef LLAMA_EVICTOR_H
#define LLAMA_EVICTOR_H

#include <cstdint>
#include <vector>
#include <string>
#include <memory>
#include <functional>

#include "ikv_adapter.h"

namespace evictor {

// Hard caps.
static constexpr uint32_t SINK_CAP      = 4;
static constexpr uint32_t CARD_CAP      = 1536;
static constexpr uint32_t RECENT_CAP    = 1024;
static constexpr uint32_t MAX_CHUNK_TOK = 192;
static constexpr uint32_t REPLY_RESERVE_R = 512;
static constexpr float    EPS_MIN       = 1e-4f;

struct EvictorConfig {
    // Ablation toggles (one variable at a time; see CLI flags --evictor-*).
    enum class DimsMode   { k64_255, full_256 };
    enum class PoolMode   { blend,   p90   };
    enum class HeadFusion { max,     weighted };
    enum class KQuant     { q8_0,    q4_0   };

    uint32_t n_ctx            = 8196;
    uint32_t sink_cap         = SINK_CAP;
    uint32_t card_cap         = CARD_CAP;
    uint32_t recent_cap       = RECENT_CAP;
    uint32_t max_chunk_tok    = MAX_CHUNK_TOK;
    DimsMode   nestedkiv_dims = DimsMode::k64_255;
    PoolMode   nestedkiv_pool = PoolMode::blend;
    HeadFusion nestedkiv_head_fusion = HeadFusion::max;
    float      rp_entity_bonus      = 0.0f;
    float      user_turn_mult       = 1.0f;
    KQuant     kv_quant             = KQuant::q8_0;
    bool       force_random         = false;
    float      eps_min              = EPS_MIN;
};

// One sealed chunk of history cells with NestedKV sufficient stats.
struct Chunk {
    uint32_t start      = 0;   // first cell index
    uint32_t n          = 0;   // token count
    uint32_t token_count = 0;
    float    sum_k0[256]  = {};  // per-dim K sum (frozen at seal)
    float    sum_k1[256]  = {};  // second KV head
    float    r_max0       = 0.0f;
    float    r_max1       = 0.0f;
    uint64_t tokens       = 0;   // entity bonus accumulator
    bool     stats_valid  = false;
    Modality modality     = Modality::TEXT;
    Role     role         = Role::USER;
};

// KeyMem bucket chain with bidirectional idle lending.
struct KeyMemBuckets {
    static constexpr uint32_t TEXT_BUCKETS = 4;
    static constexpr uint32_t VIS_BUCKETS  = 4;
    static constexpr uint32_t TEXT_CAPS[TEXT_BUCKETS] = {1792, 1280, 1024, 768};
    static constexpr uint32_t VIS_CAPS [VIS_BUCKETS]  = {192, 192, 192, 192};
    static constexpr uint32_t TEXT_NOM   = 4864;
    static constexpr uint32_t VIS_NOM    = 768;

    uint32_t used_text[TEXT_BUCKETS]  = {};
    uint32_t used_vis [VIS_BUCKETS]  = {};

    void reset() {
        for (auto &u : used_text) u = 0;
        for (auto &u : used_vis)  u = 0;
    }

    // Bidirectional idle-lend: reclaim slack across chains.
    bool lend(uint32_t &text_used, uint32_t text_cap,
              uint32_t &vis_used,  uint32_t vis_cap);
};

class Evictor {
public:
    explicit Evictor(const EvictorConfig &cfg, IKVAdapter &adapter);
    ~Evictor();

    // Record a newly decoded batch (cells + parallel token ids).
    void record_batch(const std::vector<uint32_t> &cells,
                      const std::vector<int32_t>  *tokens = nullptr);

    // Main eviction entry: free at least n_new cells, respecting hard cap.
    void evict_to_free(uint32_t n_new, bool protect_sink_card);

    // T-tier cascade.
    void cascade_promote();
    void promote_t0_to_t1();
    void promote_t1_to_t2();
    void promote_t2_to_t3();
    void merge_t3_pair();

    // Rollover (FP16 snapshot + position shift).
    void rollover_if_needed();

    // Rebuild logical state from adapter (after resync / divergence).
    void resync_from_adapter();

    // Accessors.
    uint32_t used_kv() const;
    uint32_t last_dropped_tokens() const;
    uint32_t compaction_step() const;
    uint32_t logical_tokens() const;
    uint32_t hist_tokens() const;
    uint32_t rollover_base() const;
    uint32_t fp16_sink_size() const;
    uint32_t fp16_card_size() const;

    const std::vector<Chunk> &t0() const { return t0_; }
    const std::vector<Chunk> &t1() const { return t1_; }
    const std::vector<Chunk> &t2() const { return t2_; }
    const std::vector<Chunk> &t3() const { return t3_; }

    // Backward-compatible alias: chains() returns T0 (newest-first order,
    // back() is the most recent chunk).
    const std::vector<Chunk> &chains() const { return t0_; }

    const KeyMemBuckets &buckets() const { return buckets_; }

    // Test hooks.
    void test_set_logical_tokens(uint32_t v);
    void test_clear();
    void test_add_hist(uint32_t n);

private:
    void ensure_stats(Chunk &c, uint32_t cell);
    float  chunk_score(const Chunk &c) const;
    void   semantic_split(const std::vector<uint32_t> &cells);
    void   sink_card_init();

    IKVAdapter &adapter_;
    EvictorConfig cfg;

    std::vector<Chunk> t0_;  // T0: newest sealed (burst guard)
    std::vector<Chunk> t1_;  // T1: promoted from T0 (trimmed ~25%)
    std::vector<Chunk> t2_;  // T2: promoted from T1
    std::vector<Chunk> t3_;  // T3: coldest, pairwise-mergeable

    KeyMemBuckets buckets_;

    uint32_t hist_tokens_     = 0;
    uint32_t compaction_step_ = 0;
    uint32_t last_dropped_    = 0;
    uint32_t rollover_base_   = 0;
    uint32_t logical_tokens_  = 0;
    bool     sink_card_init_  = false;

    // FP16 snapshot of dims 0..63 for rollover (post-RoPE capture).
    uint32_t fp16_sink_size_  = 0;
    uint32_t fp16_card_size_  = 0;
};

} // namespace evictor

#endif // LLAMA_EVICTOR_H
