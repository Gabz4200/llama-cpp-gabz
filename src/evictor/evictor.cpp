#include "evictor.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>

namespace evictor {

Evictor::Evictor(const EvictorConfig & cfg, IKVAdapter & adapter) : adapter_(adapter), cfg(cfg) {
    if (cfg.mode == EvictorConfig::Mode::deltas && cfg.deltas_n_layers > 0 && cfg.deltas_h_v > 0 && cfg.deltas_max_ctx > 0) {
        deltas_tok_.assign((size_t) cfg.deltas_max_ctx, 0.0f);
        deltas_stats_.resize((size_t) cfg.deltas_n_layers * (size_t) cfg.deltas_h_v);
    }
    kv_gate_saved_.assign(adapter_.n_cells(), 0.0f);
    kv_gate_valid_.assign(adapter_.n_cells(), 0);
}

Evictor::~Evictor() = default;

void Evictor::record_batch(const std::vector<uint32_t> & cells, const std::vector<int32_t> * tokens) {
    (void) tokens;
    if (cells.empty()) return;

    if (cfg.mode != EvictorConfig::Mode::logitgate) {
        const uint32_t max_chunk = std::max<uint32_t>(1, cfg.max_chunk_tok);
        size_t i = 0;
        while (i < cells.size()) {
            const size_t take = std::min<size_t>(max_chunk, cells.size() - i);
            Chunk c;
            c.cells.assign(cells.begin() + (ptrdiff_t) i, cells.begin() + (ptrdiff_t) (i + take));
            c.tok_start = logical_tokens_;
            chunks_.push_back(std::move(c));
            logical_tokens_ += (uint32_t) take;
            i += take;
        }
        hist_tokens_ += (uint32_t) cells.size();
    } else {
        logical_tokens_ += (uint32_t) cells.size();
        hist_tokens_ = adapter_.used_kv();
    }
    if (kv_gate_saved_.size() < adapter_.n_cells()) kv_gate_saved_.resize(adapter_.n_cells(), 0.0f);
    if (kv_gate_valid_.size() < adapter_.n_cells()) kv_gate_valid_.resize(adapter_.n_cells(), 0);
}

void Evictor::deltas_update_tokens(uint32_t n_new_tokens, uint32_t tok_start) {
    if (!deltas_enabled() || cfg.deltas_trace == nullptr || n_new_tokens == 0) return;
    const int n_layers = cfg.deltas_n_layers;
    const int h_v      = cfg.deltas_h_v;
    const int max_ctx  = cfg.deltas_max_ctx;
    if (n_layers <= 0 || h_v <= 0 || max_ctx <= 0) return;
    if (deltas_stats_.size() != (size_t) n_layers * (size_t) h_v) {
        deltas_stats_.resize((size_t) n_layers * (size_t) h_v);
    }
    if (deltas_tok_.size() != (size_t) max_ctx) deltas_tok_.assign((size_t) max_ctx, 0.0f);

    for (uint32_t t = 0; t < n_new_tokens; ++t) {
        const uint32_t abs_tok = tok_start + t;
        if (abs_tok >= (uint32_t) max_ctx) continue;

        float z_sum = 0.0f;
        float z_w   = 0.0f;
        for (int l = 0; l < n_layers; ++l) {
            const float * layer_raw = cfg.deltas_trace +
                (size_t) l * (size_t) max_ctx * (size_t) h_v +
                (size_t) abs_tok * (size_t) h_v;
            for (int h = 0; h < h_v; ++h) {
                const size_t idx = (size_t) l * (size_t) h_v + (size_t) h;
                WelfordStat & st = deltas_stats_[idx];
                const double x = (double) layer_raw[h];
                if (!std::isfinite(x)) continue;
                const float z = st.z_score(x);
                st.update(x, 1.0);
                z_sum += z;
                z_w   += 1.0f;
            }
        }
        const float z_pooled = z_w > 0.0f ? z_sum / z_w : 0.0f;
        deltas_tok_[abs_tok] = std::clamp(z_pooled, 0.0f, 3.0f);
    }
}

void Evictor::ensure_stats(Chunk & c) {
    if (c.stats_valid) return;

    const int n_layers = (int) adapter_.mem_attn_layer_ids().size();
    const int dim0 = cfg.nestedkiv_dims == EvictorConfig::DimsMode::full_256 ? 0 : 64;
    const int dim1 = 256;
    double sum_r = 0.0;
    uint32_t count = 0;
    float max_r = 0.0f;

    for (uint32_t cell : c.cells) {
        if (n_layers == 0) {
            float unit[256] = {};
            const float r = adapter_.read_k_unrot_cell(0, cell, dim0, dim1, cfg.eps_min, unit);
            if (r > cfg.eps_min) { sum_r += r; max_r = std::max(max_r, r); ++count; }
        } else {
            for (int li = 0; li < n_layers; ++li) {
                float unit[256] = {};
                const float r = adapter_.read_k_unrot_cell((uint32_t) li, cell, dim0, dim1, cfg.eps_min, unit);
                if (r > cfg.eps_min) { sum_r += r; max_r = std::max(max_r, r); ++count; }
            }
        }
    }
    c.avg_r = count > 0 ? (float) (sum_r / count) : 0.0f;
    c.max_r = max_r;
    c.stats_valid = true;
}

float Evictor::chunk_score(Chunk & c) {
    ensure_stats(c);

    float base = cfg.nestedkiv_pool == EvictorConfig::PoolMode::p90
               ? c.max_r
               : c.avg_r;
    if (cfg.nestedkiv_head_fusion == EvictorConfig::HeadFusion::weighted) {
        base = 0.6f * base + 0.4f * c.max_r;
    } else {
        base = std::max(base, c.max_r);
    }
    float score = base;
    score += (float) c.cells.size() * cfg.rp_entity_bonus;
    score *= cfg.user_turn_mult;

    if (cfg.mode == EvictorConfig::Mode::deltas && cfg.lambda_delta > 0.0f && !deltas_tok_.empty()) {
        std::vector<float> tok_deltas;
        tok_deltas.reserve(c.cells.size());
        for (size_t i = 0; i < c.cells.size(); ++i) {
            const uint32_t abs_tok = c.tok_start + (uint32_t) i;
            if (abs_tok < deltas_tok_.size()) tok_deltas.push_back(deltas_tok_[abs_tok]);
        }
        if (!tok_deltas.empty()) {
            std::sort(tok_deltas.begin(), tok_deltas.end(), std::greater<float>());
            const size_t k = std::min<size_t>(3, tok_deltas.size());
            float mean_all = 0.0f, mean_top = 0.0f;
            for (float v : tok_deltas) mean_all += v;
            for (size_t i = 0; i < k; ++i) mean_top += tok_deltas[i];
            const float delta_c = 0.5f * (mean_all / (float) tok_deltas.size()) +
                                  0.5f * (mean_top / (float) k);
            score += cfg.lambda_delta * std::clamp(delta_c, 0.0f, 3.0f);
        }
    }
    c.score = score;
    return score;
}

void Evictor::evict_to_free(uint32_t n_new, bool protect_sink_card) {
    const uint32_t used = adapter_.used_kv();
    if (used == 0 || n_new == 0) return;
    const uint32_t need = std::min(n_new, used);
    uint32_t dropped = 0;

    if (cfg.mode == EvictorConfig::Mode::logitgate) {
        std::vector<uint32_t> ids = adapter_.used_cell_ids();
        std::sort(ids.begin(), ids.end());
        const uint32_t protect_prefix = (protect_sink_card && cfg.kv_gate_protect_special)
                                            ? std::min<uint32_t>(cfg.sink_cap, ids.size()) : 0;
        std::vector<uint32_t> candidates;
        candidates.reserve(ids.size());
        for (uint32_t i = protect_prefix; i < ids.size(); ++i) candidates.push_back(ids[i]);

        std::vector<float> score(candidates.size(), 0.0f);
        std::vector<uint8_t> score_valid(candidates.size(), 0);
        for (size_t i = 0; i < candidates.size(); ++i) {
            const uint32_t cell = candidates[i];
            if (cell < kv_gate_valid_.size() && kv_gate_valid_[cell]) {
                score[i] = cell < kv_gate_saved_.size() ? kv_gate_saved_[cell] : 0.0f;
                score_valid[i] = 1;
            }
        }
        if (cfg.kv_gate_fallback == EvictorConfig::Fallback::keymem_nestedkv && !cfg.force_random) {
            const int n_layers = (int) adapter_.mem_attn_layer_ids().size();
            const int dim0 = cfg.nestedkiv_dims == EvictorConfig::DimsMode::full_256 ? 0 : 64;
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (score_valid[i]) continue;
                double sum = 0.0;
                uint32_t cnt = 0;
                const int layers = std::max(1, n_layers);
                for (int li = 0; li < layers; ++li) {
                    float unit[256] = {};
                    const float r = adapter_.read_k_unrot_cell((uint32_t) li, candidates[i], dim0, 256, cfg.eps_min, unit);
                    if (r > cfg.eps_min) { sum += r; ++cnt; }
                }
                score[i] = cnt > 0 ? (float) (sum / cnt) : 0.0f;
            }
        }
        std::vector<size_t> order(candidates.size());
        std::iota(order.begin(), order.end(), 0);
        uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t) candidates.size();
        for (uint32_t c : candidates) seed = seed * 6364136223846793005ULL + c + 1;
        std::mt19937 rng((uint32_t) (seed ^ (seed >> 32)));
        std::shuffle(order.begin(), order.end(), rng);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (score_valid[a] != score_valid[b]) return score_valid[a] > score_valid[b];
            return score[a] < score[b];
        });

        const uint32_t drop_n = std::min<uint32_t>(need, (uint32_t) order.size());
        std::vector<uint32_t> to_drop;
        to_drop.reserve(drop_n);
        for (uint32_t i = 0; i < drop_n; ++i) to_drop.push_back(candidates[order[i]]);
        if (!to_drop.empty()) adapter_.drop_cells(to_drop);
        for (uint32_t cell : to_drop) {
            if (cell < kv_gate_saved_.size()) kv_gate_saved_[cell] = 0.0f;
            if (cell < kv_gate_valid_.size()) kv_gate_valid_[cell] = 0;
        }
        dropped = (uint32_t) to_drop.size();
        logical_tokens_ = logical_tokens_ > dropped ? logical_tokens_ - dropped : 0;
        hist_tokens_ = adapter_.used_kv();
        last_dropped_ = dropped;
        ++compaction_step_;
        return;
    }

    std::vector<uint8_t> drop_cell(adapter_.n_cells(), 0);
    std::vector<uint8_t> drop_chunk(chunks_.size(), 0);
    std::vector<uint32_t> dropped_cells;
    dropped_cells.reserve(need);

    if (!chunks_.empty()) {
        std::vector<size_t> order(chunks_.size());
        std::iota(order.begin(), order.end(), 0);
        for (size_t idx : order) chunk_score(chunks_[idx]);
        std::sort(order.begin(), order.end(), [this](size_t a, size_t b) {
            if (chunks_[a].score != chunks_[b].score) return chunks_[a].score < chunks_[b].score;
            return a > b;
        });

        const size_t newest = chunks_.size() - 1;
        auto take_chunk = [&](size_t idx) {
            if (drop_chunk[idx]) return;
            drop_chunk[idx] = 1;
            for (uint32_t cell : chunks_[idx].cells) {
                if (cell < drop_cell.size() && !drop_cell[cell]) {
                    drop_cell[cell] = 1;
                    dropped_cells.push_back(cell);
                    ++dropped;
                }
            }
        };

        for (size_t idx : order) {
            if (dropped >= need) break;
            if (protect_sink_card && chunks_.size() > 1 && idx == newest) continue;
            take_chunk(idx);
        }
        if (dropped < need) {
            for (size_t idx : order) {
                if (dropped >= need) break;
                take_chunk(idx);
            }
        }
    }

    uint32_t extra_dropped = 0;
    if (dropped < need) {
        const uint32_t rem = need - dropped;
        extra_dropped = adapter_.drop_oldest(rem, protect_sink_card ? 1u : 0u);
        dropped += extra_dropped;
    }

    logical_tokens_ = logical_tokens_ > dropped ? logical_tokens_ - dropped : 0;

    if (cfg.mode == EvictorConfig::Mode::drop) {
        if (!dropped_cells.empty()) adapter_.drop_cells(dropped_cells);
        if (extra_dropped > 0) {
            resync_from_adapter();
        } else {
            std::vector<Chunk> kept;
            kept.reserve(chunks_.size());
            for (size_t i = 0; i < chunks_.size(); ++i) {
                if (!drop_chunk[i]) kept.push_back(std::move(chunks_[i]));
            }
            chunks_.swap(kept);
            hist_tokens_ = 0;
            for (const auto & c : chunks_) hist_tokens_ += (uint32_t) c.cells.size();
        }
        last_dropped_ = dropped;
        ++compaction_step_;
        return;
    }

    std::vector<uint32_t> keep_cells = adapter_.used_cell_ids();
    keep_cells.erase(std::remove_if(keep_cells.begin(), keep_cells.end(), [&](uint32_t c) {
        return c < drop_cell.size() && drop_cell[c];
    }), keep_cells.end());
    std::sort(keep_cells.begin(), keep_cells.end());

    std::vector<uint32_t> mapping = adapter_.compact_keep_cells(keep_cells);
    if (mapping.empty()) {
        if (!dropped_cells.empty()) adapter_.drop_cells(dropped_cells);
        resync_from_adapter();
        last_dropped_ = dropped;
        ++compaction_step_;
        return;
    }

    std::vector<Chunk> kept;
    kept.reserve(chunks_.size());
    for (size_t i = 0; i < chunks_.size(); ++i) {
        if (drop_chunk[i]) continue;
        Chunk c = std::move(chunks_[i]);
        std::vector<uint32_t> mapped;
        mapped.reserve(c.cells.size());
        for (uint32_t cell : c.cells) {
            if (cell < mapping.size() && mapping[cell] != UINT32_MAX) mapped.push_back(mapping[cell]);
        }
        if (!mapped.empty()) {
            c.cells.swap(mapped);
            c.stats_valid = false;
            kept.push_back(std::move(c));
        }
    }
    chunks_.swap(kept);
    remap_kv_gate(mapping);
    hist_tokens_ = 0;
    for (const auto & c : chunks_) hist_tokens_ += (uint32_t) c.cells.size();
    last_dropped_ = dropped;
    ++compaction_step_;
}

void Evictor::resync_from_adapter() {
    chunks_.clear();
    hist_tokens_ = adapter_.used_kv();
    logical_tokens_ = hist_tokens_;
    if (kv_gate_saved_.size() < adapter_.n_cells()) kv_gate_saved_.resize(adapter_.n_cells(), 0.0f);
    if (kv_gate_valid_.size() < adapter_.n_cells()) kv_gate_valid_.resize(adapter_.n_cells(), 0);
}

uint32_t Evictor::used_kv() const {
    return adapter_.used_kv();
}

uint32_t Evictor::last_dropped_tokens() const { return last_dropped_; }
uint32_t Evictor::compaction_step() const { return compaction_step_; }
uint32_t Evictor::logical_tokens() const { return logical_tokens_; }
uint32_t Evictor::hist_tokens() const { return hist_tokens_; }

void Evictor::kv_gate_record(uint32_t cell, float val) {
    if (cell >= adapter_.n_cells()) return;
    if (cell >= kv_gate_saved_.size()) kv_gate_saved_.resize(cell + 1, 0.0f);
    if (cell >= kv_gate_valid_.size()) kv_gate_valid_.resize(cell + 1, 0);
    kv_gate_saved_[cell] = val;
    kv_gate_valid_[cell] = 1;
}

void Evictor::remap_kv_gate(const std::vector<uint32_t> & mapping) {
    std::vector<float> next(adapter_.n_cells(), 0.0f);
    std::vector<uint8_t> next_valid(adapter_.n_cells(), 0);
    for (size_t old_cell = 0; old_cell < mapping.size() && old_cell < kv_gate_saved_.size(); ++old_cell) {
        const uint32_t dst = mapping[old_cell];
        if (dst != UINT32_MAX && dst < next.size()) {
            next[dst] = kv_gate_saved_[old_cell];
            next_valid[dst] = old_cell < kv_gate_valid_.size() ? kv_gate_valid_[old_cell] : 0;
        }
    }
    kv_gate_saved_.swap(next);
    kv_gate_valid_.swap(next_valid);
}

void Evictor::note_external_drop(uint32_t n) {
    logical_tokens_ = logical_tokens_ > n ? logical_tokens_ - n : 0;
    hist_tokens_ = adapter_.used_kv();
}

void Evictor::kv_gate_forget(uint32_t cell) {
    if (cell < kv_gate_saved_.size()) kv_gate_saved_[cell] = 0.0f;
    if (cell < kv_gate_valid_.size()) kv_gate_valid_[cell] = 0;
}

}  // namespace evictor
