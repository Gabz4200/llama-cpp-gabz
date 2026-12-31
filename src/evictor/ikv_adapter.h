#ifndef LLAMA_EVICTOR_IKV_ADAPTER_H
#define LLAMA_EVICTOR_IKV_ADAPTER_H

#include <cstdint>
#include <string>
#include <vector>

namespace evictor {

// Modality of the source tokens behind a KV cell.
enum class Modality {
    TEXT,
    VIS,
    AUDIO,
    SILENCE,
};

// Role of the message a KV cell belongs to.
enum class Role {
    SYSTEM,
    CARD,
    USER,
    ASSISTANT,
};

// Contiguous span of cells in the adapter's cell space.
struct CellSpan {
    uint32_t cell;  // start cell index
    uint32_t len;
};

// Abstract seam over KV cache state. Concrete adapters (e.g. backed by a
// llama_context) implement the pure virtual methods; query helpers carry
// safe default implementations.
class IKVAdapter {
  public:
    virtual ~IKVAdapter() = default;

    // Number of KV entries currently in use.
    virtual uint32_t used_kv() const = 0;

    // Total number of cells the adapter tracks.
    virtual uint32_t n_cells() const = 0;

    // Decode n cells starting at the given cell ids into a list of cell ids.
    virtual std::vector<uint32_t> decode_slice(const int32_t * cell_ids, uint32_t n) = 0;

    // Drop the given cells from the adapter.
    virtual void drop_cells(const std::vector<uint32_t> & cells) = 0;
    virtual void drop_tail_cell(uint32_t cell) = 0; // O(1) tail-pop single cell

    // Drop the n oldest cells within the given budget. Returns the number
    // of cells actually dropped.
    virtual uint32_t drop_oldest(uint32_t n, uint32_t budget) = 0;

    // Keep only the given survivor spans. Returns true on success.
    virtual bool compact_keep_ranges(const std::vector<CellSpan> & survivors) = 0;

    // Read the unrotated K unit for a cell into out_unit[256]. Returns norm.
    virtual float read_k_unrot_unit(const void * k_data,
                                    int64_t      offset,
                                    int          head,
                                    float        scale,
                                    float        out_unit[256]) = 0;

    // Read the unrotated K for cell at a seq index into out_unit[256].
    // Returns the norm/r value.
    virtual float read_k_unrot_cell(int32_t layer_id, uint32_t cell_id, float scale, float out_unit[256]) = 0;

    // Cells added in the last batch. Default: none.
    virtual std::vector<uint32_t> take_last_batch_cells() { return {}; }

    // Clear the record of last-batch cells. Default: no-op.
    virtual void clear_last_batch_cells() {}

    // Number of used cells. Default: used_kv().
    virtual uint32_t used_cells() const { return used_kv(); }

    // Number of sequence entries per cell. Default: 0.
    virtual uint32_t cell_seq_count() const { return 0; }

    // Layer ids that use memory attention. Default: none.
    virtual std::vector<int32_t> mem_attn_layer_ids() const { return {}; }

    // Shift positions by delta. Default: no-op.
    virtual void shift_positions(int64_t delta) {}

    // Text associated with a cell. Default: empty string.
    virtual std::string token_text(int32_t cell_id) const { return ""; }
};

}  // namespace evictor

#endif  // LLAMA_EVICTOR_IKV_ADAPTER_H
