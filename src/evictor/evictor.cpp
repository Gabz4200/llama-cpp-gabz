#include "evictor.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace evictor {

// ---------- KeyMemBuckets ----------

bool KeyMemBuckets::lend(uint32_t &, uint32_t, uint32_t &, uint32_t) {
    return false;  // no-op: lending tracked but not auto-applied
}

// ---------- Evictor ----------

Evictor::Evictor(const EvictorConfig & cfg, IKVAdapter & adapter) : adapter_(adapter), cfg(cfg) {
    if (cfg.mode == EvictorConfig::Mode::deltas && cfg.deltas_n_layers > 0 && cfg.deltas_h_v > 0 && cfg.deltas_max_ctx > 0) {
        deltas_tok_.resize(static_cast<size_t>(cfg.deltas_max_ctx), 0.0f);
        deltas_stats_.resize(static_cast<size_t>(cfg.deltas_n_layers) * static_cast<size_t>(cfg.deltas_h_v));
    }
}

Evictor::~Evictor() = default;

void Evictor::record_batch(const std::vector<uint32_t> & cells, const std::vector<int32_t> * tokens) {
    if (cells.empty()) {
        return;
    }

    semantic_split(cells);
    logical_tokens_ += static_cast<uint32_t>(cells.size());
}

void Evictor::deltas_update_tokens(uint32_t n_new_tokens, uint32_t tok_start, Modality mod) {
    if (!deltas_enabled() || cfg.deltas_trace == nullptr || n_new_tokens == 0) {
        return;
    }

    const int n_layers = cfg.deltas_n_layers;
    const int h_v      = cfg.deltas_h_v;
    const int max_ctx  = cfg.deltas_max_ctx;

    // Process each new token: read raw DeltaS per (layer, head), update Welford
    // stats (score against pre-token baseline), then store z-scored pooled value.
    for (uint32_t t = 0; t < n_new_tokens; ++t) {
        const uint32_t abs_tok = tok_start + t;
        if (abs_tok >= (uint32_t) max_ctx) continue;

        float * tok_raw = cfg.deltas_trace + (size_t) abs_tok * (size_t) h_v;  // [h_v] for layer 0
        // Note: trace is [n_layers * max_ctx * H_v]; for a single token we need all layers.
        // We process per-layer below.

        float z_sum = 0.0f;
        float z_w   = 0.0f;

        for (int l = 0; l < n_layers; ++l) {
            const float * layer_raw = cfg.deltas_trace + (size_t) l * (size_t) max_ctx * (size_t) h_v +
                                      (size_t) abs_tok * (size_t) h_v;

            for (int h = 0; h < h_v; ++h) {
                const size_t idx = (size_t) l * (size_t) h_v + (size_t) h;
                const double x   = double(layer_raw[h]);
                WelfordStat & st = deltas_stats_[idx];
                const float z = st.z_score(x);   // score vs pre-token baseline
                st.update(x, 1.0);               // alpha_ema not tracked without forget_slot
                z_sum += z;
                z_w   += 1.0f;
            }
        }

        const float z_pooled = (z_w > 0.0f) ? z_sum / z_w : 0.0f;
        // Store clamped pooled z for this token (used later by chunk_score).
        if (abs_tok < deltas_tok_.size()) {
            deltas_tok_[abs_tok] = std::clamp(z_pooled, 0.0f, 3.0f);  // positive-only rescue
        }
    }
    deltas_tok_count_ += n_new_tokens;
}

void Evictor::semantic_split(const std::vector<uint32_t> & cells) {
    uint32_t i = 0;
    while (i < cells.size()) {
        uint32_t take = std::min<uint32_t>(MAX_CHUNK_TOK, static_cast<uint32_t>(cells.size()) - i);
        Chunk    c;
        c.start       = cells[i];
        c.n           = take;
        c.token_count = take;
        c.modality    = Modality::TEXT;
        c.role        = Role::USER;
        c.stats_valid = false;
        t0_.push_back(std::move(c));
        i += take;
    }
}

void Evictor::ensure_stats(Chunk & c, uint32_t cell) {
    if (c.stats_valid) {
        return;
    }

    // Stage A: per-token stat accumulation across all mem_attn layers.
    // Read K stats from each mem_attn layer, accumulate per-dim sums.
    const auto & layer_ids = adapter_.mem_attn_layer_ids();
    uint32_t     n_layers  = static_cast<uint32_t>(layer_ids.size());
    if (n_layers == 0) {
        // Single-layer fallback (legacy path).
        float unit[256] = {};
        float r         = adapter_.read_k_unrot_cell(0, cell, cfg.eps_min, unit);
        if (r > cfg.eps_min) {
            for (uint32_t d = 0; d < 256; ++d) {
                c.sum_k0[d] += unit[d];
            }
            c.r_max0      = std::max(c.r_max0, r);
            c.stats_valid = true;
        }
        return;
    }

    // Multi-layer accumulation into AnchorStats-compatible layout.
    // We track sum_k0/sum_k1 as aggregated per-dim sums across layers.
    for (uint32_t li = 0; li < n_layers; ++li) {
        float unit[256] = {};
        float r         = adapter_.read_k_unrot_cell(static_cast<int32_t>(li), cell, cfg.eps_min, unit);
        if (r > cfg.eps_min) {
            for (uint32_t d = 0; d < 256; ++d) {
                c.sum_k0[d] += unit[d];
            }
            c.r_max0 = std::max(c.r_max0, r);
        }
    }
    c.stats_valid = true;
}

float Evictor::chunk_score(const Chunk & c) const {
    // Stage A: per-layer, per-head raw scores are already in c.raw_score[6][2]
    // (computed during ensure_stats/seal). Aggregate across layers/heads.

    float layer_scores[6] = {};
    for (uint32_t li = 0; li < 6; ++li) {
        float head_sum = 0.0f;
        for (uint32_t hi = 0; hi < 2; ++hi) {
            head_sum += c.raw_score[li][hi];
        }
        layer_scores[li] = head_sum / 2.0f;
    }

    // Stage B: pooling across dims (blend or p90).
    float pooled = 0.0f;
    if (cfg.nestedkiv_pool == EvictorConfig::PoolMode::p90) {
        // P90-ish: take max across layers as conservative estimate.
        pooled = layer_scores[0];
        for (uint32_t li = 1; li < 6; ++li) {
            pooled = std::max(pooled, layer_scores[li]);
        }
    } else {
        // Blend: mean of layer scores.
        float    sum = 0.0f;
        uint32_t cnt = 0;
        for (uint32_t li = 0; li < 6; ++li) {
            if (layer_scores[li] > 0.0f) {
                sum += layer_scores[li];
                cnt++;
            }
        }
        pooled = cnt > 0 ? sum / static_cast<float>(cnt) : 0.0f;
    }

    // Stage C: head fusion (max or weighted), entity bonus, user-turn mult.
    float score = pooled;
    if (cfg.nestedkiv_head_fusion == EvictorConfig::HeadFusion::weighted) {
        score = 0.6f * score + 0.4f * std::max(c.r_max0, c.r_max1);
    } else {
        score = std::max(score, std::max(c.r_max0, c.r_max1));
    }

    // Entity bonus.
    if (cfg.rp_entity_bonus > 0.0f) {
        score += static_cast<float>(c.tokens) * cfg.rp_entity_bonus;
    }

    // User-turn multiplier.
    score *= cfg.user_turn_mult;

    // DeltaS positive-only additive rescue boost (Step 9, v1).
    // Pooled per chunk with anti-dilution: 0.5*mean + 0.5*top3, clamped [0,3].
    if (cfg.mode == EvictorConfig::Mode::deltas && cfg.lambda_delta > 0.0f && !deltas_tok_.empty()) {
        std::vector<float> tok_deltas;
        tok_deltas.reserve(c.n);
        for (uint32_t i = 0; i < c.n; ++i) {
            const uint32_t abs_tok = c.start + i;
            if (abs_tok < deltas_tok_.size()) {
                tok_deltas.push_back(deltas_tok_[abs_tok]);
            }
        }
        if (!tok_deltas.empty()) {
            std::sort(tok_deltas.begin(), tok_deltas.end(), std::greater<float>());
            const size_t k = std::min<size_t>(3, tok_deltas.size());
            float mean_all = 0.0f, mean_top = 0.0f;
            for (float v : tok_deltas) mean_all += v;
            for (size_t i = 0; i < k; ++i) mean_top += tok_deltas[i];
            const float delta_c = 0.5f * (mean_all / float(tok_deltas.size())) +
                                  0.5f * (mean_top / float(k));
            const float boost   = std::clamp(delta_c, 0.0f, 3.0f);
            score += cfg.lambda_delta * boost;
        }
    }

    return score;
}

/// Main eviction entry: free at least n_new cells, respecting hard cap n_ctx.
/// Drops lowest-scoring chunks across T1/T2/T3 tiers, with burst-guard on T0.
/// Phases: cascade promote → score & sort → try drop weakest tier → T3 merge-pair backstop → hard-ceiling termination loop.
/// Complexity: O(total_chunks log total_chunks) due to sorting, with bounded tier passes.
void Evictor::evict_to_free(uint32_t n_new, bool protect_sink_card) {
    // Logit-gate hard-cap fallback: evict cells with smallest saved entropy/PPL.
    if (cfg.mode == EvictorConfig::Mode::logitgate) {
        uint32_t used = adapter_.used_kv();
        if (used == 0) return;
        uint32_t need = n_new;
        if (need > used) need = used;
        std::vector<uint32_t> idx(used);
        for (uint32_t i = 0; i < used; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [this](uint32_t a, uint32_t b) {
            float va = (a < kv_gate_saved_.size()) ? kv_gate_saved_[a] : 0.0f;
            float vb = (b < kv_gate_saved_.size()) ? kv_gate_saved_[b] : 0.0f;
            return va < vb;
        });
        std::vector<uint32_t> to_drop(idx.begin(), idx.begin() + need);
        adapter_.drop_cells(to_drop);
        logical_tokens_ = (logical_tokens_ > need) ? logical_tokens_ - need : 0;
        hist_tokens_ = (hist_tokens_ > need) ? hist_tokens_ - need : 0;
        last_dropped_ = need;
        compaction_step_++;
        return;
    }

    // Under-budget gate: if total usage is already at/below cap, no drops.
    if (used_kv() <= cfg.n_ctx) {
        return;
    }

    // T-tier cascade: T0 -> T1 -> T2 -> T3.
    cascade_promote();

    // Recompute hist_tokens_ after cascade trim.
    hist_tokens_ = 0;
    for (const auto & c : t1_) {
        hist_tokens_ += c.n;
    }
    for (const auto & c : t2_) {
        hist_tokens_ += c.n;
    }
    for (const auto & c : t3_) {
        hist_tokens_ += c.n;
    }

    uint32_t sink_card_recent = cfg.sink_cap + cfg.card_cap + cfg.recent_cap;
    uint32_t target_hist      = cfg.n_ctx > sink_card_recent ? cfg.n_ctx - sink_card_recent : 0;

    uint32_t t0_tokens = 0;
    for (const auto & c : t0_) {
        t0_tokens += c.n;
    }
    uint32_t need_drop = hist_tokens_ + t0_tokens - target_hist;
    if (need_drop == 0) {
        return;
    }

    // Score all chunks across t1_/t2_/t3_ (t0_ protected by burst guard).
    std::vector<const Chunk *> scored;
    for (auto & c : t1_) {
        scored.push_back(&c);
    }
    for (auto & c : t2_) {
        scored.push_back(&c);
    }
    for (auto & c : t3_) {
        scored.push_back(&c);
    }

    buckets_.reset();
    std::sort(scored.begin(), scored.end(),
              [this](const Chunk * a, const Chunk * b) { return chunk_score(*a) < chunk_score(*b); });

    // Normal pass: drop from weakest first, never T0 newest.
    uint32_t dropped            = 0;
    std::vector<uint32_t> dropped_cells;
    auto     try_drop_tier = [&](std::vector<Chunk> & tier) -> uint32_t {
        uint32_t d = 0;
        while (!tier.empty() && dropped < need_drop) {
            if (tier.size() == 1) {
                break;  // burst guard: keep newest
            }
            auto weakest = std::min_element(tier.begin(), tier.end(), [this](const Chunk & a, const Chunk & b) {
                return chunk_score(a) < chunk_score(b);
            });
            // Record physical cells being dropped before erasing the chunk.
            for (uint32_t cell = weakest->start; cell < weakest->start + weakest->n; ++cell) {
                dropped_cells.push_back(cell);
            }
            dropped += weakest->n;
            d += weakest->n;
            tier.erase(weakest);
        }
        return d;
    };

    dropped += try_drop_tier(t3_);
    dropped += try_drop_tier(t2_);
    dropped += try_drop_tier(t1_);

    // T3 merge-pair backstop: merge weakest pairs, drop lower-scored.
    while (dropped < need_drop && t3_.size() >= 2) {
        auto w1 = std::min_element(t3_.begin(), t3_.end(), [this](const Chunk & a, const Chunk & b) {
            return chunk_score(a) < chunk_score(b);
        });
        t3_.erase(w1);
        auto    w2       = std::min_element(t3_.begin(), t3_.end(), [this](const Chunk & a, const Chunk & b) {
            return chunk_score(a) < chunk_score(b);
        });
        Chunk & survivor = *w2;
        for (uint32_t d = 0; d < 256; ++d) {
            survivor.sum_k0[d] += w1->sum_k0[d];
            survivor.sum_k1[d] += w1->sum_k1[d];
        }
        survivor.n += w1->n;
        survivor.r_max0 = std::max(survivor.r_max0, w1->r_max0);
        survivor.r_max1 = std::max(survivor.r_max1, w1->r_max1);
        dropped += w1->n;
    }

    // Hard-ceiling termination loop: drop absolute weakest incl. newest
    // as guaranteed last resort. Bounded by remaining chunks to ensure
    // termination even if scoring returns equal values.
    if (dropped < need_drop) {
        std::vector<const Chunk *> all;
        for (auto & c : t1_) {
            all.push_back(&c);
        }
        for (auto & c : t2_) {
            all.push_back(&c);
        }
        for (auto & c : t3_) {
            all.push_back(&c);
        }
        std::sort(all.begin(), all.end(),
                  [this](const Chunk * a, const Chunk * b) { return chunk_score(*a) < chunk_score(*b); });
        size_t idx = 0;
        while (dropped < need_drop && idx < all.size()) {
            // Record physical cells being dropped before erasing the chunk.
            for (uint32_t cell = all[idx]->start; cell < all[idx]->start + all[idx]->n; ++cell) {
                dropped_cells.push_back(cell);
            }
            dropped += all[idx]->n;
            auto erase_from = [&](std::vector<Chunk> & tier) {
                tier.erase(
                    std::remove_if(tier.begin(), tier.end(), [ptr = all[idx]](const Chunk & c) { return &c == ptr; }),
                    tier.end());
            };
            erase_from(t1_);
            erase_from(t2_);
            erase_from(t3_);
            ++idx;
        }
    }

    last_dropped_ = dropped;
    hist_tokens_ -= dropped;
    compaction_step_++;

    // Drop mode: literally free the dropped cells instead of compacting survivors.
    if (cfg.mode == EvictorConfig::Mode::drop) {
        if (!dropped_cells.empty()) {
            adapter_.drop_cells(dropped_cells);
        }
        return;
    }

    // Physical compaction via adapter.
    std::vector<CellSpan> survivors;
    for (const auto & tier : { &t0_, &t1_, &t2_, &t3_ }) {
        for (const auto & c : *tier) {
            survivors.push_back({ c.start, c.n });
        }
    }
    std::sort(survivors.begin(), survivors.end(),
              [](const CellSpan & a, const CellSpan & b) { return a.cell < b.cell; });

    if (!survivors.empty() && adapter_.compact_keep_ranges(survivors)) {
        uint32_t offset = 0;
        for (auto & tier : { &t0_, &t1_, &t2_, &t3_ }) {
            for (auto & c : *tier) {
                c.start = offset;
                offset += c.n;
            }
        }
    }
}

void Evictor::cascade_promote() {
    promote_t0_to_t1();
    promote_t1_to_t2();
    promote_t2_to_t3();
}

void Evictor::promote_t0_to_t1() {
    if (t0_.empty()) {
        return;
    }
    while (t0_.size() > 1) {
        Chunk c = std::move(t0_.front());
        t0_.erase(t0_.begin());
        c.n           = c.n - c.n / 4;  // approx floor(n * 0.75)
        c.token_count = c.n;
        t1_.push_back(std::move(c));
    }
}

void Evictor::promote_t1_to_t2() {
    while (!t1_.empty()) {
        Chunk c = std::move(t1_.front());
        t1_.erase(t1_.begin());
        t2_.push_back(std::move(c));
    }
}

void Evictor::promote_t2_to_t3() {
    while (!t2_.empty()) {
        Chunk c = std::move(t2_.front());
        t2_.erase(t2_.begin());
        t3_.push_back(std::move(c));
    }
}

void Evictor::merge_t3_pair() {
    if (t3_.size() < 2) {
        return;
    }
    auto w1 = std::min_element(t3_.begin(), t3_.end(),
                               [this](const Chunk & a, const Chunk & b) { return chunk_score(a) < chunk_score(b); });
    t3_.erase(w1);
    auto    w2 = std::min_element(t3_.begin(), t3_.end(),
                                  [this](const Chunk & a, const Chunk & b) { return chunk_score(a) < chunk_score(b); });
    Chunk & survivor = *w2;
    for (uint32_t d = 0; d < 256; ++d) {
        survivor.sum_k0[d] += w1->sum_k0[d];
        survivor.sum_k1[d] += w1->sum_k1[d];
    }
    survivor.n += w1->n;
    survivor.r_max0 = std::max(survivor.r_max0, w1->r_max0);
    survivor.r_max1 = std::max(survivor.r_max1, w1->r_max1);
}

void Evictor::rollover_if_needed() {
    fp16_sink_size_ = cfg.sink_cap;
    fp16_card_size_ = cfg.card_cap;
    rollover_base_  = logical_tokens_;
}

void Evictor::resync_from_adapter() {
    hist_tokens_ = adapter_.used_kv();
}

uint32_t Evictor::used_kv() const {
    uint32_t u = cfg.sink_cap + cfg.card_cap;
    for (const auto & c : t0_) {
        u += c.n;
    }
    for (const auto & c : t1_) {
        u += c.n;
    }
    for (const auto & c : t2_) {
        u += c.n;
    }
    for (const auto & c : t3_) {
        u += c.n;
    }
    return u;
}

uint32_t Evictor::last_dropped_tokens() const {
    return last_dropped_;
}

uint32_t Evictor::compaction_step() const {
    return compaction_step_;
}

uint32_t Evictor::logical_tokens() const {
    return logical_tokens_;
}

uint32_t Evictor::rollover_base() const {
    return rollover_base_;
}

uint32_t Evictor::fp16_sink_size() const {
    return fp16_sink_size_;
}

uint32_t Evictor::fp16_card_size() const {
    return fp16_card_size_;
}

uint32_t Evictor::hist_tokens() const {
    return hist_tokens_;
}

void Evictor::test_set_logical_tokens(uint32_t v) {
    logical_tokens_ = v;
}

void Evictor::test_clear() {
    t0_.clear();
    t1_.clear();
    t2_.clear();
    t3_.clear();
    buckets_.reset();
    hist_tokens_     = 0;
    compaction_step_ = 0;
    last_dropped_    = 0;
    rollover_base_   = 0;
    logical_tokens_  = 0;
    sink_card_init_  = false;
}

void Evictor::test_add_hist(uint32_t n) {
    Chunk c;
    c.start       = 0;
    c.n           = n;
    c.token_count = n;
    c.modality    = Modality::TEXT;
    c.role        = Role::USER;
    c.stats_valid = false;
    t0_.push_back(std::move(c));
    hist_tokens_ += n;
    logical_tokens_ += n;
}

}  // namespace evictor
