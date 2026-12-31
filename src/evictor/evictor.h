#ifndef LLAMA_EVICTOR_H
#define LLAMA_EVICTOR_H

#include "ikv_adapter.h"

#include <cstdint>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace evictor {

// Hard caps.
static constexpr uint32_t SINK_CAP        = 4;
static constexpr uint32_t CARD_CAP        = 1536;
static constexpr uint32_t RECENT_CAP      = 1024;
static constexpr uint32_t MAX_CHUNK_TOK   = 192;
static constexpr uint32_t REPLY_RESERVE_R = 512;
static constexpr float    EPS_MIN         = 1e-4f;

// Maximum mem_attn layers tracked for multi-layer NestedKV stats.
static constexpr uint32_t MAX_MEM_LAYERS = 6;

// FP64 sufficient statistics per (layer, head) for NestedKV scoring.
struct AnchorStats {
    double   sum[6][2][192] = {};     // per-dim K sum, frozen at seal
    double   count[6][2]    = {};     // number of (cell, layer) pairs with r > 0
    double   mu[6][2][192]  = {};     // running mean (L2-normalised per-token K)
    bool     dirty          = false;  // stats need recompute after seal
    uint32_t n_layers       = 0;      // number of mem_attn layers with data
    uint32_t n_heads        = 2;      // KV heads (unit0, unit1)
};

// One sealed chunk of history cells with NestedKV sufficient stats.
struct Chunk {
    uint32_t start           = 0;     // first cell index
    uint32_t n               = 0;     // token count
    uint32_t token_count     = 0;
    float    raw_score[6][2] = {};    // per-layer, per-head raw score (Stage C)
    float    recent_sum      = 0.0f;  // running sum for recency boost
    float    pending_s_c     = 0.0f;  // pending score contribution
    float    sum_k0[256]     = {};    // per-dim K sum (unit0, frozen at seal)
    float    sum_k1[256]     = {};    // per-dim K sum (unit1)
    float    r_max0          = 0.0f;
    float    r_max1          = 0.0f;
    uint64_t tokens          = 0;  // entity bonus accumulator
    bool     stats_valid     = false;
    Modality modality        = Modality::TEXT;
    Role     role            = Role::USER;
};

// Logit-gate scorer: single-pass numerically stable entropy/surprisal.
struct LogitGateStats {
    float entropy_nats = 0.0f;
    float nll_nats     = 0.0f;
    float ppl          = 1.0f;
};

static inline LogitGateStats compute_logit_gate(const float * logits, int n_vocab, int32_t target_id) {
    LogitGateStats out{0.0f, 0.0f, 1.0f};
    if (n_vocab <= 0 || !logits) return out;
    double m = (double) logits[0];
    double Z = 1.0;
    double S = 0.0;
    for (int i = 1; i < n_vocab; ++i) {
        const double z = (double) logits[i];
        if (!std::isfinite(z)) continue;
        if (z > m) {
            const double d = m - z;
            const double r = std::exp(d);
            S = r * (S + d * Z);
            Z = r * Z + 1.0;
            m = z;
        } else {
            const double d = z - m;
            const double e = std::exp(d);
            Z += e;
            S += d * e;
        }
    }
    const double logZ = std::log(Z);
    const double H    = std::max(0.0, logZ - (S / Z));
    out.entropy_nats = (float) H;
    if (target_id >= 0 && target_id < n_vocab && std::isfinite(logits[target_id])) {
        double nll = std::max(0.0, (m + logZ) - (double) logits[target_id]);
        out.nll_nats = (float) nll;
        out.ppl      = (float) std::exp(std::min(nll, 80.0));
    }
    return out;
}

// KeyMem bucket with capacity and token tracking.
struct Bucket {
    uint32_t id          = 0;
    uint32_t capacity    = 0;
    uint32_t token_count = 0;
    uint32_t min_turn    = 0;
    uint32_t max_turn    = 0;
    bool     sealed      = false;
};

// KeyMem tier: ordered deque of buckets.
struct Tier {
    uint32_t            max_buckets = 0;
    std::vector<Bucket> buckets;

    uint32_t used_tokens() const {
        uint32_t t = 0;
        for (const auto & b : buckets) {
            t += b.token_count;
        }
        return t;
    }
};

// KeyMem chain: modality-scoped bucket tiers (TextChain or VisChain).
struct Chain {
    Modality    mod;
    Tier        tiers[4];
    AnchorStats global_stats;
};

// KeyMem bucket accounting across chains.
struct KeyMemBuckets {
    static constexpr uint32_t TEXT_BUCKETS            = 4;
    static constexpr uint32_t VIS_BUCKETS             = 4;
    static constexpr uint32_t TEXT_CAPS[TEXT_BUCKETS] = { 1792, 1280, 1024, 768 };
    static constexpr uint32_t VIS_CAPS[VIS_BUCKETS]   = { 192, 192, 192, 192 };
    static constexpr uint32_t TEXT_NOM                = 4864;
    static constexpr uint32_t VIS_NOM                 = 768;

    uint32_t used_text[TEXT_BUCKETS] = {};
    uint32_t used_vis[VIS_BUCKETS]   = {};

    void reset() {
        for (auto & u : used_text) {
            u = 0;
        }
        for (auto & u : used_vis) {
            u = 0;
        }
    }

    // Bidirectional idle-lend: reclaim slack across chains.
    bool lend(uint32_t & text_used, uint32_t text_cap, uint32_t & vis_used, uint32_t vis_cap);
};

// FP64 Welford sufficient statistics per (layer, head_v) for DeltaS normalization.
struct WelfordStat {
    double   mean      = 0.0;
    double   m2        = 0.0;
    double   alpha_ema = 0.9;
    uint64_t count     = 0;

    void update(double x, double alpha_t) {
        ++count;
        const double d1 = x - mean;
        mean += d1 / double(count);
        const double d2 = x - mean;
        m2  += d1 * d2;
        alpha_ema = 0.995 * alpha_ema + 0.005 * alpha_t;
    }

    float z_score(double x) const {
        if (count < 32) return 0.0f;  // burn-in guard
        const double var = m2 / double(count - 1);
        const double std = std::max(std::sqrt(var), 1e-5);
        return float((x - mean) / std);
    }
};

struct EvictorConfig {
    // Ablation toggles (one variable at a time; see CLI flags --evictor-*).
    enum class DimsMode { k64_255, full_256 };
    enum class PoolMode { blend, p90 };
    enum class HeadFusion { max, weighted };
    enum class KQuant   { q8_0, q4_0 };
    enum class Mode     { compact, drop, deltas, logitgate };

    uint32_t   n_ctx                 = 8196;
    uint32_t   sink_cap              = SINK_CAP;
    uint32_t   card_cap              = CARD_CAP;
    uint32_t   recent_cap            = RECENT_CAP;
    uint32_t   max_chunk_tok         = MAX_CHUNK_TOK;
    DimsMode   nestedkiv_dims        = DimsMode::k64_255;
    PoolMode   nestedkiv_pool        = PoolMode::blend;
    HeadFusion nestedkiv_head_fusion = HeadFusion::max;
    float      rp_entity_bonus       = 0.0f;
    float      user_turn_mult        = 1.0f;
    KQuant     kv_quant              = KQuant::q8_0;
    Mode       mode                  = Mode::compact;
    bool       force_random          = false;
    float      eps_min               = EPS_MIN;

    // DeltaS (GDN state-drift rescue) config. Only used when mode == Mode::deltas.
    float      lambda_delta          = 0.0f;   // positive-only additive rescue boost weight
    float *    deltas_trace          = nullptr; // side-channel trace [n_layers * max_ctx * H_v]
    int        deltas_max_ctx        = 0;       // max context tokens
    int        deltas_h_v            = 0;       // num value heads
    int        deltas_n_layers       = 0;       // number of GDN layers

    // Logit-gate config. Only used when mode == Mode::logitgate.
    enum class GateMetric { NONE = 0, ENTROPY = 1, NLL = 2, PPL = 3 };
    GateMetric kv_gate_mode          = GateMetric::NONE;
    float      kv_gate_thresh        = 0.0f;   // nats (entropy/nll) or log(ppl)
    int        kv_gate_span_expand   = 0;      // 0 = strict immediate drop
    int        kv_gate_keep_local    = 0;      // 0 = pop right after decode
    bool       kv_gate_prefill_logits= false;  // gate user text too
    bool       kv_gate_protect_special = true;
    std::string kv_gate_fallback     = "keymem-nestedkv"; // random|keymem-nestedkv
    float      kv_gate_adaptive_q    = 0.0f;   // 0 = fixed threshold
};

class Evictor {
  public:
    explicit Evictor(const EvictorConfig & cfg, IKVAdapter & adapter);
    ~Evictor();

    // Record a newly decoded batch (cells + parallel token ids).
    void record_batch(const std::vector<uint32_t> & cells, const std::vector<int32_t> * tokens = nullptr);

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

    // DeltaS: process trace tokens from the last decode (call after llama_decode).
    void deltas_update_tokens(uint32_t n_new_tokens, uint32_t tok_start, Modality mod);
    float  deltas_lambda() const { return cfg.lambda_delta; }
    bool   deltas_enabled()  const { return cfg.mode == EvictorConfig::Mode::deltas && cfg.lambda_delta > 0.0f; }
    bool   logitgate_enabled() const { return cfg.mode == EvictorConfig::Mode::logitgate; }
    // Record saved metric (entropy/nll) for a cell (used by hard-cap fallback).
    void   kv_gate_record(uint32_t cell, float val) {
        if (cell >= kv_gate_saved_.size()) kv_gate_saved_.resize(cell + 1, 0.0f);
        kv_gate_saved_[cell] = val;
    }
    const std::vector<float> & kv_gate_saved() const { return kv_gate_saved_; }
    // Logit-gate config accessors.
    EvictorConfig::GateMetric kv_gate_mode() const { return cfg.kv_gate_mode; }
    float  kv_gate_thresh() const { return cfg.kv_gate_thresh; }
    int    kv_gate_span_expand() const { return cfg.kv_gate_span_expand; }
    int    kv_gate_keep_local() const { return cfg.kv_gate_keep_local; }
    bool   kv_gate_protect_special() const { return cfg.kv_gate_protect_special; }
    bool   kv_gate_prefill_logits() const { return cfg.kv_gate_prefill_logits; }
    float  kv_gate_adaptive_q() const { return cfg.kv_gate_adaptive_q; }

    const std::vector<Chunk> & t0() const { return t0_; }

    const std::vector<Chunk> & t1() const { return t1_; }

    const std::vector<Chunk> & t2() const { return t2_; }

    const std::vector<Chunk> & t3() const { return t3_; }

    const std::vector<Chunk> & chains() const { return t0_; }

    const KeyMemBuckets & buckets() const { return buckets_; }

    // Test hooks.
    void test_set_logical_tokens(uint32_t v);
    void test_clear();
    void test_add_hist(uint32_t n);

  private:
    void  ensure_stats(Chunk & c, uint32_t cell);
    float chunk_score(const Chunk & c) const;
    void  semantic_split(const std::vector<uint32_t> & cells);
    void  sink_card_init();

    IKVAdapter &  adapter_;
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
    uint32_t fp16_sink_size_ = 0;
    uint32_t fp16_card_size_ = 0;

    // DeltaS: per-token z-scored innovation (4 B/tok), indexed [tok - rollover_base_].
    std::vector<float> deltas_tok_;
    std::vector<float> kv_gate_saved_;  // per-cell saved entropy/nll for logit-gate hard-cap fallback
    // Welford stats per (layer_gdn, head_v): [deltas_n_layers * deltas_h_v].
    std::vector<WelfordStat> deltas_stats_;
    uint32_t deltas_tok_count_ = 0;  // tokens written into deltas_tok_ so far
};

}  // namespace evictor

#endif  // LLAMA_EVICTOR_H
