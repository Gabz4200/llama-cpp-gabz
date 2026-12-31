# KV Cache Evictor (fork)

The gabz fork adds a KV cache evictor with nested-KV scoring and per-chunk pooling, plus a set of
phase-6 ablation flags to tune scoring behavior at runtime.

## Flags

```
--defrag-thold                 N
                                        KV cache defragmentation threshold (DEPRECATED, no longer necessary)
                                        (env: LLAMA_ARG_DEFRAG_THOLD)
--evictor-kv-quant             MODE
                                        KV quant with active eviction: 'q8_0' or 'q4_0'
                                        (informational; set with -ctk/-ctv; default: 'q8_0')
                                        (env: LLAMA_ARG_EVICTOR_KV_QUANT)
--evictor-nestedkiv-dims       MODE
                                        NestedKV K dims scored per token: '64-255' (dims 64..255) or
                                        'full-256' (all 256; default: '64-255')
                                        (env: LLAMA_ARG_EVICTOR_NESTEDKIV_DIMS)
--evictor-nestedkiv-pool       MODE
                                        per-chunk pooling: 'blend' (0.5*mean + 0.5*top3_mean) or 'p90'
                                        (default: 'blend')
                                        (env: LLAMA_ARG_EVICTOR_NESTEDKIV_POOL)
--evictor-nestedkiv-head-fusion MODE
                                        2 KV heads fusion: 'max' (max(z_h0,z_h1)) or 'weighted'
                                        (0.6*max+0.4*min; default: 'max')
                                        (env: LLAMA_ARG_EVICTOR_NESTEDKIV_HEAD_FUSION)
--evictor-rp-entity-bonus      VALUE
                                        sigma boost for entity-like tokens (digits/proper nouns): '0'
                                        (off), '0.10', '0.20' (default: '0')
                                        (env: LLAMA_ARG_EVICTOR_RP_ENTITY_BONUS)
--evictor-user-turn-mult       VALUE
                                        user-turn score multiplier: '1.0' or '1.15' (default: '1.0')
                                        (env: LLAMA_ARG_EVICTOR_USER_TURN_MULT)
```

These flags live in `common/arg.cpp` and are server-oriented
(`set_examples({LLAMA_EXAMPLE_SERVER})`). They are custom to this fork and are not in upstream
prismml/prism. They are also visible in `llama-cli --help` (added `LLAMA_EXAMPLE_CLI`).

Defaults:
- `evictor_nestedkiv_dims`   = `"64-255"`
- `evictor_nestedkiv_pool`   = `"blend"`
- `evictor_nestedkiv_head_fusion` = `"max"`
- `evictor_rp_entity_bonus`  = `"0"`
- `evictor_user_turn_mult`   = `"1.0"`
- `evictor_kv_quant`         = `"q8_0"` (informational only)

Implementation: `src/evictor/evictor.cpp`, `src/evictor/evictor.h`, `src/evictor/ikv_adapter_llama.cpp`.

## Logit-gate mode (new)

Uses the LLM's own raw pre-sampler logits to score each token with predictive
entropy (H_t) or surprisal/NLL (I_t) or PPL, and drops low-scoring tokens from
the 6 full-attention KV layers (mem_attn) after llama_decode. GDN (mem_recr)
still sees every token. Mutually exclusive with compact/drop/deltas modes.

Flags:

    --kv-gate-mode MODE               none (default) | entropy | nll | ppl
    --kv-gate-thresh FLOAT            nats for entropy/nll, log(ppl) for ppl
    --kv-gate-span-expand INT         subword protection span (0 = strict, 2-4 recommended)
    --kv-gate-keep-local INT          delay drop until exiting recent_buf (0 = pop right after decode)
    --kv-gate-prefill-logits 0|1      gate user text during prefill (default 0)
    --kv-gate-protect-special 0|1     protect SINK/CARD/VIS/boundary tokens (default 1)
    --kv-gate-fallback MODE           random | keymem-nestedkv (hard-cap fallback)
    --kv-gate-adaptive-q FLOAT        0 = fixed threshold, 0.5 = keep top 50%

Implementation: src/evictor/evictor.h (compute_logit_gate, LogitGateStats),
src/evictor/ikv_adapter_llama.cpp (drop_tail_cell).
Status: fully wired. Inline tail-drop (generation), adaptive quantile ring buffer,
hard-cap fallback (evicts smallest saved entropy/PPL), and prefill gating via
post-decode compaction (monotonic forward copy, pos_t unchanged, mem_recr untouched)
are all implemented and verified. Default fast path keeps --kv-gate-prefill-logits 0.
