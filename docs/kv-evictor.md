# KV Cache Evictor (fork)

The gabz fork adds an opt-in KV cache evictor for the attention KV cache. GDN/recurrent
layers are not evicted. Defaults disable everything (`--evictor-mode none`,
`--kv-gate-mode none`). Eviction requires a single-stream KV cache; multi-stream contexts
log a warning and run without the evictor.

When enabled, the context clamps its sequence length target to 8196 cells (or the cache
cell count if smaller). Hard-cap enforcement drops cells before decode can exceed this cap.

## Modes

`--evictor-mode MODE`:

- `none`: disabled (default)
- `compact`: score chunks with NestedKV / pooling flags and compact the KV cache
- `drop`: same scoring, drop evicted cells
- `deltas`: `drop` plus DeltaS GDN-trace rescue scoring (needs `--evictor-lambda-delta > 0`)

`--kv-gate-mode MODE`:

- `none`: disabled (default)
- `entropy`: score with predictive entropy
- `nll`: score with surprisal/NLL
- `ppl`: score with `log(ppl)`

`--evictor-mode` and `--kv-gate-mode` are mutually exclusive when both are non-none.
Values are validated by the argument parser.

## Evictor flags

```
--evictor-mode MODE                  none (default) | compact | drop | deltas
--evictor-nestedkiv-dims MODE        64-255 (default) | full-256
--evictor-nestedkiv-pool MODE        blend (default) | p90
--evictor-nestedkiv-head-fusion MODE max (default) | weighted
--evictor-rp-entity-bonus F32        entity bonus >= 0 (default: 0)
--evictor-user-turn-mult F32         user-turn multiplier > 0 (default: 1.0)
--evictor-lambda-delta F32           DeltaS rescue weight >= 0 (default: 0)
```

The dead informational `--evictor-kv-quant` flag was removed; set KV quant with
`-ctk`/`-ctv` as usual.

## Logit-gate flags

```
--kv-gate-mode MODE                  none (default) | entropy | nll | ppl
--kv-gate-thresh F32                 nats for entropy/nll, log(ppl) for ppl (default: 0)
--kv-gate-span-expand N              span protection after a spike >= 0 (default: 0)
--kv-gate-keep-local N               recent cells kept before tail-drop >= 0 (default: 0)
--kv-gate-prefill-logits BOOL        gate prefill tokens too (default: false)
--kv-gate-protect-special BOOL       protect sink/card/visual/boundary cells (default: true)
--kv-gate-fallback MODE              keymem-nestedkv (default) | random
--kv-gate-adaptive-q F32             adaptive quantile in [0,1) (default: 0: fixed threshold)
```

After decode, logit-gate scores tokens from the previous token's raw logits, protects the
configured sink prefix and recent window, and either keeps or drops cells. Adaptive
quantile uses a 1024-entry ring buffer. Hard-cap eviction prefers the lowest saved score,
falls back to NestedKV/random for unscored cells, and protects sink cells.

With `--kv-gate-prefill-logits`, prefill gating runs post-decode: it keeps all cells except
dropped batch cells, compacts in place, and remaps saved gate state.

## DeltaS trace

`--evictor-mode deltas` with `--evictor-lambda-delta > 0` enables a bounded per-token,
per-layer value-head trace from GDN layers. The op takes the trace buffer plus allocated
`max_ctx` and `h_v` dimensions, and the CPU kernel bounds-checks token index and head
index before writing. Trace allocation is sized from model layers and `ssm_dt_rank`.

## Implementation

- `src/evictor/evictor.cpp`, `src/evictor/evictor.h`
- `src/evictor/ikv_adapter.h`, `src/evictor/ikv_adapter_llama.h`, `src/evictor/ikv_adapter_llama.cpp`
- `src/llama-context.cpp` gating, hard cap, compaction, trace plumbing
- `common/arg.cpp` parsing and validation
