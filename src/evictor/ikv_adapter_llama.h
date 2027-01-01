#pragma once

#include "ikv_adapter.h"

#include <vector>

struct ggml_tensor;
struct llama_context;
class llama_kv_cache;

namespace evictor {

class IKVAdapterLlama : public IKVAdapter {
  public:
    IKVAdapterLlama(llama_context * ctx, llama_kv_cache * kv);

    uint32_t used_kv() const override;
    uint32_t n_cells() const override;
    std::vector<uint32_t> used_cell_ids() const override;
    void drop_cells(const std::vector<uint32_t> & cells) override;
    void drop_tail_cell(uint32_t cell) override;
    uint32_t drop_oldest(uint32_t n, uint32_t protect) override;
    std::vector<uint32_t> compact_keep_cells(const std::vector<uint32_t> & keep_cells) override;
    float read_k_unrot_cell(uint32_t layer_index, uint32_t cell_id,
                            int dim0, int dim1, float eps_min,
                            float out_unit[256]) override;
    std::vector<uint32_t> take_last_batch_cells() override;
    void clear_last_batch_cells() override;
    std::vector<int32_t> mem_attn_layer_ids() const override;

  private:
    void copy_row(ggml_tensor * t, uint32_t src, uint32_t dst);

    llama_context * ctx_;
    llama_kv_cache * kv_;
    std::vector<int32_t> layer_ids_;
};

}  // namespace evictor
