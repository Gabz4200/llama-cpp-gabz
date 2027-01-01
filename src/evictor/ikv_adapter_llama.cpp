#include "ikv_adapter_llama.h"

#include "ggml-backend.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace evictor {

namespace {

struct block_q8_0_l {
    ggml_fp16_t d;
    int8_t      qs[32];
};

struct block_q4_0_l {
    ggml_fp16_t d;
    uint8_t     qs[16];
};

static_assert(sizeof(block_q8_0_l) == 34, "Q8_0 block size");
static_assert(sizeof(block_q4_0_l) == 18, "Q4_0 block size");

}  // namespace

IKVAdapterLlama::IKVAdapterLlama(llama_context * ctx, llama_kv_cache * kv)
    : ctx_(ctx), kv_(kv) {
    if (kv_) {
        const auto ids = kv_->get_layer_ids();
        layer_ids_.assign(ids.begin(), ids.end());
    }
}

uint32_t IKVAdapterLlama::used_kv() const {
    if (!kv_) return 0;
    return kv_->get_cells(0).get_used();
}

uint32_t IKVAdapterLlama::n_cells() const {
    return kv_ ? kv_->get_size() : 0;
}

std::vector<uint32_t> IKVAdapterLlama::used_cell_ids() const {
    std::vector<uint32_t> out;
    if (!kv_) return out;
    const auto & cells = kv_->get_cells(0);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i)) out.push_back(i);
    }
    return out;
}

void IKVAdapterLlama::drop_cells(const std::vector<uint32_t> & cells) {
    if (!kv_) return;
    auto & cells_obj = const_cast<llama_kv_cells &>(kv_->get_cells(0));
    for (uint32_t cell : cells) {
        if (cell < cells_obj.size() && !cells_obj.is_empty(cell)) {
            cells_obj.rm(cell);
        }
    }
    const_cast<llama_kv_cache *>(kv_)->reset_stream_heads(0);
}

void IKVAdapterLlama::drop_tail_cell(uint32_t cell) {
    drop_cells({cell});
}

uint32_t IKVAdapterLlama::drop_oldest(uint32_t n, uint32_t protect) {
    if (!kv_ || n == 0) return 0;
    auto & cells = const_cast<llama_kv_cells &>(kv_->get_cells(0));
    std::vector<std::pair<llama_pos, uint32_t>> order;
    order.reserve(cells.get_used());
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i)) order.emplace_back(cells.pos_get(i), i);
    }
    std::sort(order.begin(), order.end());
    uint32_t dropped = 0;
    for (size_t i = protect; i < order.size() && dropped < n; ++i) {
        const uint32_t cell = order[i].second;
        if (!cells.is_empty(cell)) {
            cells.rm(cell);
            ++dropped;
        }
    }
    if (dropped > 0) const_cast<llama_kv_cache *>(kv_)->reset_stream_heads(0);
    return dropped;
}

void IKVAdapterLlama::copy_row(ggml_tensor * t, uint32_t src, uint32_t dst) {
    if (!t || src == dst) return;
    const size_t row_bytes = t->nb[1];
    if (row_bytes == 0) return;
    const uint8_t * base = (const uint8_t *) t->data;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        std::memmove((uint8_t *) t->data + (size_t) dst * row_bytes,
                     base + (size_t) src * row_bytes, row_bytes);
    } else {
        std::vector<uint8_t> tmp(row_bytes);
        ggml_backend_tensor_get(t, tmp.data(), (size_t) src * row_bytes, row_bytes);
        ggml_backend_tensor_set(t, tmp.data(), (size_t) dst * row_bytes, row_bytes);
    }
}

std::vector<uint32_t> IKVAdapterLlama::compact_keep_cells(const std::vector<uint32_t> & keep_cells) {
    if (!kv_ || kv_->get_n_stream() != 1 || kv_->get_has_shift() || keep_cells.empty()) {
        return {};
    }
    auto & cells = const_cast<llama_kv_cells &>(kv_->get_cells(0));
    const uint32_t ncells = cells.size();
    std::vector<uint32_t> keep = keep_cells;
    std::sort(keep.begin(), keep.end());
    keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
    if (keep.size() > ncells) return {};
    for (uint32_t c : keep) {
        if (c >= ncells || cells.is_empty(c)) return {};
    }

    std::vector<uint32_t> mapping(ncells, UINT32_MAX);
    for (size_t i = 0; i < keep.size(); ++i) mapping[keep[i]] = (uint32_t) i;

    std::vector<uint8_t> is_keep(ncells, 0);
    for (uint32_t c : keep) is_keep[c] = 1;
    for (uint32_t i = 0; i < ncells; ++i) {
        if (!cells.is_empty(i) && !is_keep[i]) cells.rm(i);
    }

    std::vector<ggml_tensor *> tensors;
    for (int32_t il : layer_ids_) {
        if (ggml_tensor * k = kv_->get_k_storage(il)) tensors.push_back(k);
        if (ggml_tensor * v = kv_->get_v_storage(il)) tensors.push_back(v);
    }

    for (uint32_t j = 0; j < keep.size(); ++j) {
        const uint32_t src = keep[j];
        if (src == j) continue;
        for (ggml_tensor * t : tensors) copy_row(t, src, j);
        llama_kv_cells tmp = cells.cp(src, 1);
        cells.rm(src);
        cells.set(j, tmp);
    }
    const_cast<llama_kv_cache *>(kv_)->reset_stream_heads(0);
    return mapping;
}

float IKVAdapterLlama::read_k_unrot_cell(uint32_t layer_index, uint32_t cell_id,
                                         int dim0, int dim1, float eps_min,
                                         float out_unit[256]) {
    std::memset(out_unit, 0, 256 * sizeof(float));
    if (!kv_ || layer_index >= layer_ids_.size() || cell_id >= kv_->get_size()) return 0.0f;
    ggml_tensor * t = kv_->get_k_storage(layer_ids_[layer_index]);
    if (!t || !t->data) return 0.0f;

    const int n_dims = (int) std::min<int64_t>(t->ne[0], 256);
    const int d0 = std::max(0, std::min(dim0, n_dims));
    const int d1 = std::max(d0, std::min(dim1, n_dims));
    if (d0 >= d1) return 0.0f;

    const uint8_t * row = (const uint8_t *) t->data + (size_t) cell_id * t->nb[1];
    float vals[256] = {};

    switch (t->type) {
        case GGML_TYPE_F32:
            for (int d = 0; d < n_dims; ++d) vals[d] = ((const float *) row)[d];
            break;
        case GGML_TYPE_F16:
            for (int d = 0; d < n_dims; ++d) vals[d] = ggml_fp16_to_fp32(((const ggml_fp16_t *) row)[d]);
            break;
        case GGML_TYPE_Q8_0: {
            const int nb = (n_dims + 31) / 32;
            for (int b = 0; b < nb; ++b) {
                block_q8_0_l blk;
                std::memcpy(&blk, row + (size_t) b * sizeof(blk), sizeof(blk));
                const float d = ggml_fp16_to_fp32(blk.d);
                for (int j = 0; j < 32 && b * 32 + j < n_dims; ++j) {
                    vals[b * 32 + j] = d * (float) blk.qs[j];
                }
            }
            break;
        }
        case GGML_TYPE_Q4_0: {
            const int nb = (n_dims + 31) / 32;
            for (int b = 0; b < nb; ++b) {
                block_q4_0_l blk;
                std::memcpy(&blk, row + (size_t) b * sizeof(blk), sizeof(blk));
                const float d = ggml_fp16_to_fp32(blk.d);
                for (int j = 0; j < 16; ++j) {
                    const int v0 = (blk.qs[j] & 0x0F) - 8;
                    const int v1 = (blk.qs[j] >> 4) - 8;
                    const int i0 = b * 32 + j;
                    const int i1 = b * 32 + j + 16;
                    if (i0 < n_dims) vals[i0] = d * (float) v0;
                    if (i1 < n_dims) vals[i1] = d * (float) v1;
                }
            }
            break;
        }
        default:
            return 0.0f;
    }

    double norm_sq = 0.0;
    for (int d = d0; d < d1; ++d) norm_sq += (double) vals[d] * vals[d];
    const float r = (float) std::sqrt(norm_sq);
    if (r < eps_min || !std::isfinite(r)) return 0.0f;
    for (int d = d0; d < d1; ++d) out_unit[d] = vals[d] / r;
    return r;
}

std::vector<uint32_t> IKVAdapterLlama::take_last_batch_cells() {
    return kv_ ? kv_->take_last_batch_cells() : std::vector<uint32_t>{};
}

void IKVAdapterLlama::clear_last_batch_cells() {
    if (kv_) kv_->clear_last_sinfos();
}

std::vector<int32_t> IKVAdapterLlama::mem_attn_layer_ids() const {
    return layer_ids_;
}

}  // namespace evictor
