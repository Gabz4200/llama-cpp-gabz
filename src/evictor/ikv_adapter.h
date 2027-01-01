#pragma once

#include <cstdint>
#include <vector>

namespace evictor {

class IKVAdapter {
  public:
    virtual ~IKVAdapter() = default;

    virtual uint32_t used_kv() const = 0;
    virtual uint32_t n_cells() const = 0;
    virtual std::vector<uint32_t> used_cell_ids() const = 0;

    virtual void drop_cells(const std::vector<uint32_t> & cells) = 0;
    virtual void drop_tail_cell(uint32_t cell) = 0;
    virtual uint32_t drop_oldest(uint32_t n, uint32_t protect) = 0;

    // Move keep_cells to cells [0, keep_cells.size()) in ascending cell order.
    // Returns old->new mapping; empty on failure.
    virtual std::vector<uint32_t> compact_keep_cells(const std::vector<uint32_t> & keep_cells) = 0;

    virtual float read_k_unrot_cell(uint32_t layer_index, uint32_t cell_id,
                                    int dim0, int dim1, float eps_min,
                                    float out_unit[256]) = 0;

    virtual std::vector<uint32_t> take_last_batch_cells() { return {}; }
    virtual void clear_last_batch_cells() {}
    virtual std::vector<int32_t> mem_attn_layer_ids() const { return {}; }
};

}  // namespace evictor
