#ifndef LLAMA_EVICTOR_IKV_ADAPTER_LLAMA_H
#define LLAMA_EVICTOR_IKV_ADAPTER_LLAMA_H

#include "ikv_adapter.h"

#include <cstdint>
#include <vector>

class llama_context;
class llama_kv_cache;

namespace evictor {

// Concrete adapter binding the evictor seam to llama.cpp internals.
// Provides real cell mapping from llama_kv_cache for the hot path.
class IKVAdapterLlama : public IKVAdapter {
  public:
    explicit IKVAdapterLlama(llama_context * ctx, llama_kv_cache * kv);

    // --- core seam ---
    uint32_t              used_kv() const override;
    uint32_t              n_cells() const override;
    std::vector<uint32_t> decode_slice(const int32_t * tokens, uint32_t n) override;
    void                  drop_cells(const std::vector<uint32_t> & cells) override;
    void                  drop_tail_cell(uint32_t cell) override;
    uint32_t              drop_oldest(uint32_t n, uint32_t protect) override;
    bool                  compact_keep_ranges(const std::vector<CellSpan> & survivors) override;

    // --- K stats for NestedKV scoring ---
    float read_k_unrot_unit(const void * storage, int64_t offset, int il, float eps_min, float out_unit[256]) override;
    float read_k_unrot_cell(int32_t il, uint32_t cell, float eps_min, float out_unit[256]) override;

    // --- batch cell mapping (hot path) ---
    std::vector<uint32_t> take_last_batch_cells() override;
    void                  clear_last_batch_cells() override;
    uint32_t              used_cells() const override;
    uint32_t              cell_seq_count() const override;

    // --- mem_attn layer ids for multi-layer stats ---
    std::vector<int32_t> mem_attn_layer_ids() const override;

    // --- token text for entity bonus ---
    std::string token_text(int32_t token) const override;

    // --- rollover position shift ---
    void shift_positions(int64_t delta) override;

  private:
    llama_context *  ctx_;
    llama_kv_cache * kv_;
};

}  // namespace evictor

#endif  // LLAMA_EVICTOR_IKV_ADAPTER_LLAMA_H
