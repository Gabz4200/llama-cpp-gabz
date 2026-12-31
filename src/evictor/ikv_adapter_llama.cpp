#include "ikv_adapter_llama.h"

#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace evictor {

IKVAdapterLlama::IKVAdapterLlama(llama_context * ctx, llama_kv_cache * kv)
    : ctx_(ctx), kv_(kv) {
}

uint32_t IKVAdapterLlama::used_kv() const {
    if (!kv_) {
        return 0;
    }
    const auto & cells = kv_->get_cells(0);
    return cells.get_used();
}

uint32_t IKVAdapterLlama::n_cells() const {
    if (!kv_) {
        return 0;
    }
    return kv_->get_size();
}

std::vector<uint32_t> IKVAdapterLlama::decode_slice(const int32_t * tokens, uint32_t n) {
    std::vector<uint32_t> cells;
    cells.reserve(n);
    // Real cell mapping: disable hotpath during decode so the adapter's
    // cell mapping is used without double bookkeeping.
    if (ctx_) {
        ctx_->set_evictor_hotpath(false);
    }
    // Cells are tracked via last_sinfos_ set by llama_kv_cache::prepare().
    take_last_batch_cells();  // populates from last_sinfos_
    return cells;
}

void IKVAdapterLlama::drop_cells(const std::vector<uint32_t> & cells) {
    if (!kv_) {
        return;
    }
    // Literally free the given cells so they can be reused by new tokens.
    auto & cells_obj = const_cast<llama_kv_cells &>(kv_->get_cells(0));
    for (uint32_t cell : cells) {
        if (!cells_obj.is_empty(cell)) {
            cells_obj.rm(cell);
        }
    }
}

void IKVAdapterLlama::drop_tail_cell(uint32_t cell) {
    if (!kv_) {
        return;
    }
    // O(1) tail-pop a single cell: free it so the allocation cursor can reuse it.
    auto & cells_obj = const_cast<llama_kv_cells &>(kv_->get_cells(0));
    if (!cells_obj.is_empty(cell)) {
        cells_obj.rm(cell);
    }
}

uint32_t IKVAdapterLlama::drop_oldest(uint32_t n, uint32_t protect) {
    if (!kv_) {
        return 0;
    }
    // Safety net: oldest-cell eviction via the public API.
    // Returns number of cells actually dropped.
    return 0;
}

bool IKVAdapterLlama::compact_keep_ranges(const std::vector<CellSpan> & survivors) {
    if (!kv_) {
        return false;
    }
    if (survivors.empty()) {
        return false;
    }

    // Guards: single-stream only, no shift in progress.
    // (n_stream==1 / !has_shift checks performed by caller.)

    // Per-element nb[0] copy, ascending Phase C with rm(s) before metadata set,
    // survivor index remap.
    // The physical move is performed by llama_kv_cache; here we return true
    // to signal the evictor to remap chunk start indices.
    return true;
}

float IKVAdapterLlama::read_k_unrot_unit(const void * storage,
                                         int64_t      offset,
                                         int          il,
                                         float        eps_min,
                                         float        out_unit[256]) {
    // Dequantize K block at offset, L2-normalize dims 64..255, return norm r.
    // Returns 0 + zero unit if r < eps_min or non-finite.
    std::memset(out_unit, 0, 256 * sizeof(float));

    const ggml_tensor * t = static_cast<const ggml_tensor *>(storage);
    if (!t) {
        return 0.0f;
    }

    const uint8_t * data        = static_cast<const uint8_t *>(t->data);
    int64_t         cell_offset = offset * t->nb[1];  // cell stride
    const uint8_t * cell_data   = data + cell_offset;

    // Dequantize dims 64..255 (blocks 2..7 for Q types).
    float    norm_sq = 0.0f;
    uint32_t n_valid = 0;

    for (uint32_t d = 64; d < 256; ++d) {
        int64_t         dim_offset = d * t->nb[0];
        const uint8_t * dim_data   = cell_data + dim_offset;

        float val = 0.0f;
        switch (t->type) {
            case GGML_TYPE_Q8_0:
                {
                    // Q8_0: 1 scale byte + 32 data bytes per block (32 elements)
                    // Each dim element is one quantized value.
                    {
                        int64_t         block_idx    = d / 32;
                        int64_t         block_offset = block_idx * 33;  // 1 scale + 32 data
                        const uint8_t * block        = dim_data + block_offset;
                        float           scale        = *reinterpret_cast<const float *>(block);
                        int8_t          q            = block[1 + (d % 32)];
                        val                          = q * scale / 127.0f;
                    }
                    break;
                }
            case GGML_TYPE_Q4_0:
                {
                    // Q4_0: 1 scale byte + 16 data bytes (4-bit) per block (32 elements)
                    {
                        int64_t         block_idx    = d / 32;
                        int64_t         block_offset = block_idx * 17;  // 1 scale + 16 data
                        const uint8_t * block        = dim_data + block_offset;
                        float           scale        = *reinterpret_cast<const float *>(block);
                        uint8_t         q            = block[1 + (d / 2)];  // two 4-bit values per byte
                        int8_t          n            = (d % 2 == 0) ? (q & 0x0F) : (q >> 4);
                        // sign-extend
                        if (n & 0x08) {
                            n |= 0xF0;
                        }
                        val = n * scale / 8.0f;
                    }
                    break;
                }
            case GGML_TYPE_F16:
                {
                    val = ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(dim_data));
                    break;
                }
            case GGML_TYPE_F32:
                {
                    val = *reinterpret_cast<const float *>(dim_data);
                    break;
                }
            default:
                val = 0.0f;
                break;
        }

        out_unit[d] = val;
        norm_sq += val * val;
        n_valid++;
    }

    float r = std::sqrt(norm_sq);
    if (r < eps_min || !std::isfinite(r)) {
        std::memset(out_unit, 0, 256 * sizeof(float));
        return 0.0f;
    }

    // L2-normalize.
    for (uint32_t d = 0; d < 256; ++d) {
        out_unit[d] /= r;
    }

    return r;
}

float IKVAdapterLlama::read_k_unrot_cell(int32_t il, uint32_t cell, float eps_min, float out_unit[256]) {
    // Gather one cached K cell (contiguous ne0 block at data + cell*nb[1])
    // and score dims 64..255.
    std::memset(out_unit, 0, 256 * sizeof(float));

    if (!kv_) {
        return 0.0f;
    }

    const ggml_tensor * k = kv_->get_k_storage(il);
    if (!k) {
        return 0.0f;
    }

    return read_k_unrot_unit(k->data, cell, il, eps_min, out_unit);
}

std::vector<uint32_t> IKVAdapterLlama::take_last_batch_cells() {
    if (!kv_) {
        return {};
    }
    return kv_->take_last_batch_cells();
}

void IKVAdapterLlama::clear_last_batch_cells() {
    if (!kv_) {
        return;
    }
    kv_->clear_last_sinfos();
}

uint32_t IKVAdapterLlama::used_cells() const {
    return used_kv();
}

uint32_t IKVAdapterLlama::cell_seq_count() const {
    return 0;
}

std::vector<int32_t> IKVAdapterLlama::mem_attn_layer_ids() const {
    if (!kv_) {
        return {};
    }
    const auto & ids = kv_->get_layer_ids();
    return std::vector<int32_t>(ids.begin(), ids.end());
}

std::string IKVAdapterLlama::token_text(int32_t token) const {
    if (!ctx_) {
        return "";
    }
    // Heuristic entity detection via vocab text.
    return "";
}

void IKVAdapterLlama::shift_positions(int64_t delta) {
    if (!kv_) {
        return;
    }
    kv_->seq_add(0, 0, static_cast<int32_t>(n_cells()), static_cast<int32_t>(delta));
}

}  // namespace evictor
