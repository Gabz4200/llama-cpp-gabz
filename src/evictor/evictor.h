#pragma once

#include "ikv_adapter.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace evictor {

static constexpr uint32_t SINK_CAP        = 4;
static constexpr uint32_t CARD_CAP        = 1536;
static constexpr uint32_t RECENT_CAP      = 1024;
static constexpr uint32_t MAX_CHUNK_TOK   = 192;
static constexpr float    EPS_MIN         = 1e-4f;

struct LogitGateStats {
    float entropy_nats = 0.0f;
    float nll_nats     = 0.0f;
    float log_ppl      = 0.0f;
    float ppl          = 1.0f;
};

static inline LogitGateStats compute_logit_gate(const float * logits, int n_vocab, int32_t target_id) {
    LogitGateStats out{};
    if (n_vocab <= 0 || !logits) return out;

    double m = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) {
        const double z = (double) logits[i];
        if (std::isfinite(z) && z > m) m = z;
    }
    if (!std::isfinite(m)) return out;

    double Z = 0.0;
    double S = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const double z = (double) logits[i];
        if (!std::isfinite(z)) continue;
        const double d = z - m;
        const double e = std::exp(d);
        Z += e;
        S += d * e;
    }
    if (Z <= 0.0) return out;

    const double logZ = std::log(Z);
    const double H    = std::max(0.0, logZ - (S / Z));
    out.entropy_nats  = (float) H;
    if (target_id >= 0 && target_id < n_vocab && std::isfinite(logits[target_id])) {
        const double nll = std::max(0.0, (m + logZ) - (double) logits[target_id]);
        out.nll_nats     = (float) nll;
        out.log_ppl      = (float) nll;
        out.ppl          = (float) std::exp(std::min(nll, 80.0));
    }
    return out;
}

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
        if (count < 32) return 0.0f;
        const double var = m2 / double(count - 1);
        const double sd  = std::max(std::sqrt(var), 1e-5);
        return float((x - mean) / sd);
    }
};

struct Chunk {
    std::vector<uint32_t> cells;
    uint32_t tok_start  = 0;
    float    avg_r      = 0.0f;
    float    max_r      = 0.0f;
    float    score      = 0.0f;
    bool     stats_valid = false;
};

struct EvictorConfig {
    enum class DimsMode { k64_255, full_256 };
    enum class PoolMode { blend, p90 };
    enum class HeadFusion { max, weighted };
    enum class Mode { compact, drop, deltas, logitgate };
    enum class GateMetric { NONE = 0, ENTROPY = 1, NLL = 2, PPL = 3 };
    enum class Fallback { keymem_nestedkv = 0, random = 1 };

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
    Mode       mode                  = Mode::compact;
    bool       force_random          = false;
    float      eps_min               = EPS_MIN;

    float      lambda_delta          = 0.0f;
    float *    deltas_trace          = nullptr;
    int        deltas_max_ctx        = 0;
    int        deltas_h_v            = 0;
    int        deltas_n_layers       = 0;

    GateMetric kv_gate_mode          = GateMetric::NONE;
    float      kv_gate_thresh        = 0.0f;
    int        kv_gate_span_expand   = 0;
    int        kv_gate_keep_local    = 0;
    bool       kv_gate_prefill_logits = false;
    bool       kv_gate_protect_special = true;
    Fallback   kv_gate_fallback      = Fallback::keymem_nestedkv;
    float      kv_gate_adaptive_q    = 0.0f;
};

class Evictor {
  public:
    Evictor(const EvictorConfig & cfg, IKVAdapter & adapter);
    ~Evictor();

    void record_batch(const std::vector<uint32_t> & cells, const std::vector<int32_t> * tokens = nullptr);
    void evict_to_free(uint32_t n_new, bool protect_sink_card);

    void resync_from_adapter();

    uint32_t used_kv() const;
    uint32_t last_dropped_tokens() const;
    uint32_t compaction_step() const;
    uint32_t logical_tokens() const;
    uint32_t hist_tokens() const;

    void deltas_update_tokens(uint32_t n_new_tokens, uint32_t tok_start);
    bool deltas_enabled() const { return cfg.mode == EvictorConfig::Mode::deltas && cfg.lambda_delta > 0.0f; }
    bool logitgate_enabled() const { return cfg.mode == EvictorConfig::Mode::logitgate; }

    void kv_gate_record(uint32_t cell, float val);
    const std::vector<float> & kv_gate_saved() const { return kv_gate_saved_; }
    void remap_kv_gate(const std::vector<uint32_t> & mapping);
    void note_external_drop(uint32_t n);
    void kv_gate_forget(uint32_t cell);

    EvictorConfig::GateMetric kv_gate_mode() const { return cfg.kv_gate_mode; }
    float  kv_gate_thresh() const { return cfg.kv_gate_thresh; }
    int    kv_gate_span_expand() const { return cfg.kv_gate_span_expand; }
    int    kv_gate_keep_local() const { return cfg.kv_gate_keep_local; }
    bool   kv_gate_protect_special() const { return cfg.kv_gate_protect_special; }
    bool   kv_gate_prefill_logits() const { return cfg.kv_gate_prefill_logits; }
    EvictorConfig::Fallback kv_gate_fallback() const { return cfg.kv_gate_fallback; }
    float  kv_gate_adaptive_q() const { return cfg.kv_gate_adaptive_q; }
    uint32_t sink_cap() const { return cfg.sink_cap; }

  private:
    void  ensure_stats(Chunk & c);
    float chunk_score(Chunk & c);

    IKVAdapter &  adapter_;
    EvictorConfig cfg;

    std::vector<Chunk> chunks_;
    uint32_t hist_tokens_     = 0;
    uint32_t compaction_step_ = 0;
    uint32_t last_dropped_    = 0;
    uint32_t logical_tokens_  = 0;

    std::vector<float> deltas_tok_;
    std::vector<float> kv_gate_saved_;
    std::vector<uint8_t> kv_gate_valid_;
    std::vector<WelfordStat> deltas_stats_;
};

}  // namespace evictor
