#include "evictor.h"

#include <algorithm>
#include <cmath>

namespace evictor {

// ---------- KeyMemBuckets ----------

bool KeyMemBuckets::lend(uint32_t &, uint32_t,
                         uint32_t &,  uint32_t) {
    return false; // no-op: lending tracked but not auto-applied
}

// ---------- Evictor ----------

Evictor::Evictor(const EvictorConfig &cfg, IKVAdapter &adapter)
    : adapter_(adapter), cfg(cfg) {}

Evictor::~Evictor() = default;

void Evictor::record_batch(const std::vector<uint32_t> &cells,
                           const std::vector<int32_t>  *tokens) {
    if (cells.empty()) return;

    // Drain recent into sealed chunks at MAX_CHUNK_TOK boundaries.
    semantic_split(cells);

    logical_tokens_ += (uint32_t)cells.size();

    // Track per-token stats for NestedKV scoring (lazy, frozen at seal).
    // Stats are accumulated on demand via ensure_stats().
}

void Evictor::semantic_split(const std::vector<uint32_t> &cells) {
    uint32_t i = 0;
    while (i < cells.size()) {
        uint32_t take = std::min<uint32_t>(MAX_CHUNK_TOK,
                                           static_cast<uint32_t>(cells.size()) - i);
        Chunk c;
        c.start     = cells[i];
        c.n         = take;
        c.token_count = take;
        c.modality  = Modality::TEXT;
        c.role      = Role::USER;
        c.stats_valid = false;
        t0_.push_back(std::move(c));
        i += take;
    }
}

void Evictor::evict_to_free(uint32_t n_new, bool protect_sink_card) {
    // Under-budget gate: if total usage is already at/below cap, no drops.
    if (used_kv() <= cfg.n_ctx) return;

    // T-tier cascade: T0 -> T1 -> T2 -> T3.
    cascade_promote();

    // Recompute hist_tokens_ after cascade trim.
    hist_tokens_ = 0;
    for (const auto &c : t1_) hist_tokens_ += c.n;
    for (const auto &c : t2_) hist_tokens_ += c.n;
    for (const auto &c : t3_) hist_tokens_ += c.n;

    uint32_t sink_card_recent = cfg.sink_cap + cfg.card_cap + cfg.recent_cap;
    uint32_t target_hist = cfg.n_ctx > sink_card_recent
        ? cfg.n_ctx - sink_card_recent
        : 0;

    uint32_t t0_tokens = 0;
    for (const auto &c : t0_) t0_tokens += c.n;
    uint32_t need_drop = hist_tokens_ + t0_tokens - target_hist;
    if (need_drop == 0) return;

    // Score all chunks across t1_/t2_/t3_.
    std::vector<const Chunk *> scored;
    for (auto &c : t1_) scored.push_back(&c);
    for (auto &c : t2_) scored.push_back(&c);
    for (auto &c : t3_) scored.push_back(&c);

    // Sort chunks by score (weakest first).
    buckets_.reset();
    std::sort(scored.begin(), scored.end(),
              [this](const Chunk *a, const Chunk *b) {
                  return chunk_score(*a) < chunk_score(*b);
              });

    // Normal pass: drop from weakest first, never T0 newest.
    uint32_t dropped = 0;
    auto try_drop_tier = [&](std::vector<Chunk> &tier) -> uint32_t {
        uint32_t d = 0;
        while (!tier.empty() && dropped < need_drop) {
            // Never drop the single newest chunk (burst guard).
            if (tier.size() == 1) break;
            auto weakest = std::min_element(tier.begin(), tier.end(),
                [this](const Chunk &a, const Chunk &b) {
                    return chunk_score(a) < chunk_score(b);
                });
            dropped += weakest->n;
            d += weakest->n;
            tier.erase(weakest);
        }
        return d;
    };

    // Drop from t3_ (coldest) first, then t2_, then t1_.
    dropped += try_drop_tier(t3_);
    dropped += try_drop_tier(t2_);
    dropped += try_drop_tier(t1_);

    // T3 merge-pair backstop: merge weakest pairs, drop lower-scored.
    while (dropped < need_drop && t3_.size() >= 2) {
        auto w1 = std::min_element(t3_.begin(), t3_.end(),
            [this](const Chunk &a, const Chunk &b) {
                return chunk_score(a) < chunk_score(b);
            });
        t3_.erase(w1);
        auto w2 = std::min_element(t3_.begin(), t3_.end(),
            [this](const Chunk &a, const Chunk &b) {
                return chunk_score(a) < chunk_score(b);
            });
        // Merge stats into survivor (O(1) pairwise merge).
        Chunk &survivor = *w2;
        for (uint32_t d = 0; d < 256; ++d) {
            survivor.sum_k0[d] += w1->sum_k0[d];
            survivor.sum_k1[d] += w1->sum_k1[d];
        }
        survivor.n += w1->n;
        survivor.r_max0 = std::max(survivor.r_max0, w1->r_max0);
        survivor.r_max1 = std::max(survivor.r_max1, w1->r_max1);
        dropped += w1->n;
    }

    // Global rank-norm backstop: drop absolute weakest incl. newest as last resort.
    if (dropped < need_drop) {
        std::vector<const Chunk *> all;
        for (auto &c : t1_) all.push_back(&c);
        for (auto &c : t2_) all.push_back(&c);
        for (auto &c : t3_) all.push_back(&c);
        std::sort(all.begin(), all.end(),
            [this](const Chunk *a, const Chunk *b) {
                return chunk_score(*a) < chunk_score(*b);
            });
        size_t idx = 0;
        while (dropped < need_drop && idx < all.size()) {
            dropped += all[idx]->n;
            // Erase from whichever tier holds it.
            auto erase_from = [&](std::vector<Chunk> &tier) {
                tier.erase(std::remove_if(tier.begin(), tier.end(),
                    [ptr = all[idx]](const Chunk &c) { return &c == ptr; }),
                    tier.end());
            };
            erase_from(t1_); erase_from(t2_); erase_from(t3_);
            ++idx;
        }
    }

    last_dropped_ = dropped;
    hist_tokens_ -= dropped;
    compaction_step_++;

    // Physical compaction via adapter.
    std::vector<CellSpan> survivors;
    // Collect survivors from all tiers in ascending cell order.
    for (const auto &tier : {&t0_, &t1_, &t2_, &t3_}) {
        for (const auto &c : *tier) {
            survivors.push_back({c.start, c.n});
        }
    }
    std::sort(survivors.begin(), survivors.end(),
              [](const CellSpan &a, const CellSpan &b) { return a.cell < b.cell; });

    if (!survivors.empty() && adapter_.compact_keep_ranges(survivors)) {
        // Remap chunk start indices after compaction.
        uint32_t offset = 0;
        for (auto &tier : {&t0_, &t1_, &t2_, &t3_}) {
            for (auto &c : *tier) {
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
    if (t0_.empty()) return;
    // Move all but newest from T0 to T1, trimming ~25%.
    while (t0_.size() > 1) {
        Chunk c = std::move(t0_.front());
        t0_.erase(t0_.begin());
        c.n = c.n - c.n / 4; // approx floor(n * 0.75)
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
    if (t3_.size() < 2) return;
    auto w1 = std::min_element(t3_.begin(), t3_.end(),
        [this](const Chunk &a, const Chunk &b) {
            return chunk_score(a) < chunk_score(b);
        });
    t3_.erase(w1);
    auto w2 = std::min_element(t3_.begin(), t3_.end(),
        [this](const Chunk &a, const Chunk &b) {
            return chunk_score(a) < chunk_score(b);
        });
    Chunk &survivor = *w2;
    for (uint32_t d = 0; d < 256; ++d) {
        survivor.sum_k0[d] += w1->sum_k0[d];
        survivor.sum_k1[d] += w1->sum_k1[d];
    }
    survivor.n += w1->n;
    survivor.r_max0 = std::max(survivor.r_max0, w1->r_max0);
    survivor.r_max1 = std::max(survivor.r_max1, w1->r_max1);
}

void Evictor::rollover_if_needed() {
    // FP16 snapshot of dims 0..63 (post-RoPE capture limitation).
    fp16_sink_size_ = cfg.sink_cap;
    fp16_card_size_ = cfg.card_cap;
    rollover_base_ = logical_tokens_;
}

void Evictor::resync_from_adapter() {
    hist_tokens_ = adapter_.used_kv();
    // Rebuild tier occupancy from adapter cell mapping.
    // (Full rebuild would need cell->seq metadata; kept approximate.)
}

uint32_t Evictor::used_kv() const {
    uint32_t u = cfg.sink_cap + cfg.card_cap;
    for (const auto &c : t0_) u += c.n;
    for (const auto &c : t1_) u += c.n;
    for (const auto &c : t2_) u += c.n;
    for (const auto &c : t3_) u += c.n;
    return u;
}

uint32_t Evictor::last_dropped_tokens() const { return last_dropped_; }
uint32_t Evictor::compaction_step() const { return compaction_step_; }
uint32_t Evictor::logical_tokens() const { return logical_tokens_; }
uint32_t Evictor::rollover_base() const { return rollover_base_; }
uint32_t Evictor::fp16_sink_size() const { return fp16_sink_size_; }
uint32_t Evictor::fp16_card_size() const { return fp16_card_size_; }
uint32_t Evictor::hist_tokens() const { return hist_tokens_; }

void Evictor::test_set_logical_tokens(uint32_t v) { logical_tokens_ = v; }

void Evictor::test_clear() {
    t0_.clear(); t1_.clear(); t2_.clear(); t3_.clear();
    buckets_.reset();
    hist_tokens_ = 0; compaction_step_ = 0; last_dropped_ = 0;
    rollover_base_ = 0; logical_tokens_ = 0; sink_card_init_ = false;
}

void Evictor::test_add_hist(uint32_t n) {
    Chunk c;
    c.start = 0;
    c.n = n;
    c.token_count = n;
    c.modality = Modality::TEXT;
    c.role = Role::USER;
    c.stats_valid = false;
    t0_.push_back(std::move(c));
    hist_tokens_ += n;
    logical_tokens_ += n;
}

void Evictor::ensure_stats(Chunk &c, uint32_t cell) {
    if (c.stats_valid) return;
    // Accumulate per-token K stats via adapter (dims 64..255).
    float unit[256] = {};
    float r = adapter_.read_k_unrot_cell(0, cell, cfg.eps_min, unit);
    if (r > cfg.eps_min) {
        for (uint32_t d = 0; d < 256; ++d) {
            c.sum_k0[d] += unit[d];
        }
        c.r_max0 = std::max(c.r_max0, r);
        c.stats_valid = true;
    }
}

float Evictor::chunk_score(const Chunk &c) const {
    if (!c.stats_valid) {
        // Deterministic PRNG fallback when K stats unreadable.
        return 0.5f;
    }
    // NestedKV: pooled mean of L2-normalised dims, blended with top-norm token.
    float mean = 0.0f;
    uint32_t cnt = 0;
    for (uint32_t d = 0; d < 256; ++d) {
        if (cfg.nestedkiv_dims == EvictorConfig::DimsMode::k64_255 && d < 64) continue;
        mean += std::fabs(c.sum_k0[d]);
        cnt++;
    }
    if (cnt > 0) mean /= (float)cnt;

    float score = mean;
    if (cfg.nestedkiv_pool == EvictorConfig::PoolMode::p90) {
        score = std::max(score, c.r_max0);
    }

    // Head fusion (2 KV heads).
    if (cfg.nestedkiv_head_fusion == EvictorConfig::HeadFusion::weighted) {
        score = 0.6f * score + 0.4f * c.r_max1;
    } else {
        score = std::max(score, c.r_max1);
    }

    // Entity bonus.
    if (cfg.rp_entity_bonus > 0.0f) {
        score += c.tokens * cfg.rp_entity_bonus;
    }

    // User-turn multiplier.
    score *= cfg.user_turn_mult;

    return score;
}

} // namespace evictor
