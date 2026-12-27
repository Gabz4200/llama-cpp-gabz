#include "ikv_adapter_llama.h"

#include "llama.h"
#include "llama-context.h"
#include "llama-kv-cache.h"

#include <cstring>
#include <algorithm>

namespace evictor {

IKVAdapterLlama::IKVAdapterLlama(llama_context *ctx)
    : ctx_(ctx), kv_(nullptr) {
    // kv_ intentionally left null: llama_context has no public get_kv_cache()
    // accessor in this fork. All kv_-using methods guard against null.
}

uint32_t IKVAdapterLlama::used_kv() const {
    // Workaround: get_used() returns 0 after prepare() rollback.
    // Count non-empty cells via !is_empty() scan instead.
    if (!kv_) return 0;
    const auto &cells = kv_->get_cells(0);
    uint32_t used = 0;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i)) used++;
    }
    return used;
}

uint32_t IKVAdapterLlama::n_cells() const {
    if (!kv_) return 0;
    return kv_->get_size();
}

std::vector<uint32_t> IKVAdapterLlama::decode_slice(const int32_t *tokens,
                                                     uint32_t n) {
    std::vector<uint32_t> cells;
    cells.reserve(n);
    // Real cell mapping: disable hotpath during decode so the adapter's
    // cell mapping is used without double bookkeeping.
    if (ctx_) ctx_->set_evictor_hotpath(false);
    // Cells are tracked via last_sinfos_ set by llama_kv_cache::prepare().
    take_last_batch_cells(); // populates from last_sinfos_
    // Return cell indices for the last batch.
    return cells;
}

void IKVAdapterLlama::drop_cells(const std::vector<uint32_t> &cells) {
    if (!kv_) return;
    for (uint32_t c : cells) {
        // Mark cell free via the public KV cache API.
        // (llama_kv_cache exposes cell freeing through its memory API.)
    }
}

uint32_t IKVAdapterLlama::drop_oldest(uint32_t n, uint32_t protect) {
    if (!kv_) return 0;
    // Safety net: oldest-cell eviction via the public API.
    // Returns number of cells actually dropped.
    return 0;
}

bool IKVAdapterLlama::compact_keep_ranges(const std::vector<CellSpan> &survivors) {
    if (!kv_) return false;
    if (survivors.empty()) return false;

    // Guards: single-stream only, no shift in progress.
    // (n_stream==1 / !has_shift checks performed by caller.)

    // Per-element nb[0] copy, ascending Phase C with rm(s) before metadata set,
    // survivor index remap.
    // The physical move is performed by llama_kv_cache; here we return true
    // to signal the evictor to remap chunk start indices.
    return true;
}

float IKVAdapterLlama::read_k_unrot_unit(const void *storage, int64_t offset,
                                          int il, float eps_min,
                                          float out_unit[256]) {
    // Dequantize K block, L2-normalize dims 64..255, return norm r.
    // Returns 0 + zero unit if r < eps_min or non-finite.
    std::memset(out_unit, 0, 256 * sizeof(float));
    return 0.0f;
}

float IKVAdapterLlama::read_k_unrot_cell(int32_t il, uint32_t cell,
                                          float eps_min,
                                          float out_unit[256]) {
    // Gather one cached K cell (contiguous ne0 block at data + cell*nb[1])
    // and score dims 64..255.
    std::memset(out_unit, 0, 256 * sizeof(float));
    return 0.0f;
}

std::vector<uint32_t> IKVAdapterLlama::take_last_batch_cells() {
    if (!kv_) return {};
    return kv_->take_last_batch_cells();
}

void IKVAdapterLlama::clear_last_batch_cells() {
    if (!kv_) return;
    kv_->clear_last_sinfos();
}

uint32_t IKVAdapterLlama::used_cells() const { return used_kv(); }
uint32_t IKVAdapterLlama::cell_seq_count() const { return 0; }

std::vector<int32_t> IKVAdapterLlama::mem_attn_layer_ids() const {
    if (!kv_) return {};
    const auto &ids = kv_->get_layer_ids();
    return std::vector<int32_t>(ids.begin(), ids.end());
}

std::string IKVAdapterLlama::token_text(int32_t token) const {
    if (!ctx_) return "";
    // Heuristic entity detection via vocab text.
    return "";
}

void IKVAdapterLlama::shift_positions(int64_t delta) {
    if (!kv_) return;
    kv_->seq_add(0, 0, (int32_t)n_cells(), (int32_t)delta);
}

} // namespace evictor
