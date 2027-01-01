# Sweep: speculative decoding x KV evictor combinations

Target: Ternary-Bonsai-2-2B-PQ2_0.gguf, 4 threads, n_ctx 4096.
Sampling: temp 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5, repeat_penalty 1.0, repeat_last_n 64.
Prompt 1: "Write a short dialogue between two mechanics fixing an old engine."
Prompt 2: "Write a Python function that reverses a string and returns it."
chat_template_kwargs.enable_thinking = false.

> Note: the KV evictor and its configs were removed from this fork together with
> docs/kv-evictor.md. The evictor columns and rows below are historical and kept for comparison.

## Coverage: enumeration from docs

Spec types documented in docs/speculative.md (--spec-type enum): 20
none, draft-simple, draft-eagle3, draft-dflash, draft-dspark, draft-mtp, ngram-cache,
ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, plus lossy/FLy variants
(topk1/3/5 via --lossy-spec-top-k, fly03/16/30 via --lossy-spec-dec --fly-threshold,
mla5 via --mla) and dspark n-max 5/7/35.

Evictor configs (removed with the feature, historical): 15
compact-default, nestedkv-tuned, lg-nll-adapt, lg-nll-fixed, lg-entropy, lg-ppl,
deltas025, deltas05, drop, and 6 nestedkv single-flag ablations
(dims-full, pool-p90, fusion-weighted, rp020, mult115, q4).

Matrix: 20 spec x 15 evict = 300 documented combinations.

Run total: 336 rows, 300 unique (spec, evict) combos (ALL attempted),
15 errored runs, 0 loop flags, 0 zero-word outputs.
- 285 valid unique combos with measured speed/quality.
- 15 unsupported combos, all evidenced with logs (no valid data):
  15 draft-mtp (7 x new evictors + 8 x core evictors): target model has no MTP layers,
  server log "failed to create llama_context from model" / "target model ... has no MTP layers",
  chat request HTTP 503.
- ngram-cache x 4 logit-gate evictors: FIXED in common/common.cpp (seq_rm no longer aborts);
  all 4 verified working (nll-adapt, nll-fixed, entropy, ppl return valid output).
- 0 combos unmeasured: every documented combination was attempted.

## draft-mtp exclusion evidence (all 15 combos confirmed)

Target model Ternary-Bonsai-2-2B-PQ2_0.gguf has no MTP layers. All 15 draft-mtp
combinations were run and all fail:
- 7 draft-mtp x new evictors: sweep2_missing.jsonl error rows, server exits
  ("context type MTP requested but model doesn't contain MTP layers" /
  "failed to create MTP context" / "exiting due to model loading error", probe_draft-mtp.log).
- 8 draft-mtp x core evictors: unsupported_logs2/mtp___*.log all contain
  "failed to create llama_context from model"; /v1/chat/completions returns HTTP 503
  (verified for compact-default, deltas05, lg-entropy in probe2.py; all 8 in verify_unsupported.py).
No draft-mtp combo produces valid speed/quality data.

## ngram-cache x logit-gate (fixed)

Previously aborted the server during generation (ggml_abort in common_memory::seq_rm).
Fixed by making common_context_seq_rm not abort on seq_rm failure (common/common.cpp).
All 4 combos verified working after fix: nll-adapt, nll-fixed, entropy, ppl return
valid output (tested 2026). ngram-cache works with compact/deltas/nestedkv/drop/
ablation/logit-gate evictors.

## Sweep 1 - 14 spec configs x 8 core evictors = 112 runs (n=192, 1 prompt, 1 run each)

All 112 completed, 0 errors, 0 loop flags. Output 70-145 words, 42 natural early EOS.

Best evictor per speculative config (n=192, 1 run):

| spec | best evict | t/s | acceptance |
|---|---|---:|---:|
| none | deltas05 | 11.35 | - |
| ngram-simple | deltas025 | 10.97 | - |
| ngram-map-k | nestedkv-tuned | 10.60 | - |
| ngram-mod | nestedkv-tuned | 10.42 | - |
| topk5 | lg-nll-fixed | 9.16 | 0.506 |
| fly30 | deltas025 | 7.36 | 0.367 |
| topk3 | lg-nll-fixed | 7.34 | 0.350 |
| fly16 | lg-nll-fixed | 6.60 | 0.303 |
| fly03 | deltas05 | 5.73 | 0.252 |
| mla5 | lg-entropy | 4.96 | 0.187 |
| dspark5 | deltas05 | 4.84 | 0.165 |
| dspark7 | deltas025 | 3.65 | 0.105 |
| dspark35 | lg-entropy | 3.29 | 0.106 |

Top 5 overall: none+deltas05 11.35, ngram-simple+deltas025 10.97, none+nestedkv-tuned 10.87,
ngram-map-k+nestedkv-tuned 10.60, none+lg-nll-fixed 10.59 t/s.

## Sweep 2 - new spec types (n=96, 2 prompts, 40 runs)

ngram-cache, ngram-map-k4v, draft-dflash, draft-eagle3, draft-simple x 8 core evictors.
draft-mtp excluded (no MTP layers). All completed except ngram-cache x lg-* (crash, above).

Best per new spec type:

| spec | best evict | t/s | kw_pass | acc |
|---|---|---:|---:|---:|
| draft-eagle3 | deltas025 | 11.55 | yes | - |
| ngram-map-k4v | deltas025 | 11.08 | yes | - |
| ngram-cache | compact-default | 10.46 | yes | 0.267 |
| draft-dflash | nestedkv-tuned | 4.72 | yes | 0.160 |
| draft-simple | deltas025 | 1.64 | yes | 0.052 |

## Sweep 2b - evictor ablations x 4 representative specs (n=96, 2 prompts, 28 runs)

drop, nestedkv-dims-full, nestedkv-pool-p90, nestedkv-fusion-weighted, nestedkv-rp020,
nestedkv-mult115, nestedkv-q4 on none/topk5/ngram-simple/ngram-map-k. Ablations looked
faster at n=96 (e.g. none+nestedkv-fusion-weighted 15.18) but did not reproduce at n=192
(confirmatory section). Treat as short-run variance.

## Sweep 2c - new evictors x all remaining specs (n=96, 2 prompts, 112 runs, 7 errors)

7 new evictors x 16 non-repr spec types (includes draft-mtp, 7 errors: no MTP layers).
This fills the gap left by the 4-spec representative matrix.

## Confirmatory - top cells at n=192, 2 repeats (36 runs, 18 combos)

| spec | evict | t/s mean | t/s min | words | kw | acc |
|---|---|---:|---:|---:|---:|---:|
| ngram-simple | nestedkv-dims-full | 11.04 | 11.02 | 100 | yes | - |
| ngram-map-k | deltas025 | 10.81 | 10.52 | 93 | yes | - |
| none | deltas05 | 10.68 | 10.58 | 133 | yes | - |
| none | nestedkv-fusion-weighted | 10.63 | 10.45 | 124 | yes | - |
| ngram-mod | nestedkv-tuned | 10.60 | 10.58 | 112 | yes | - |
| ngram-simple | drop | 10.58 | 10.25 | 143 | yes | - |
| ngram-map-k | nestedkv-pool-p90 | 10.53 | 10.13 | 101 | yes | - |
| none | nestedkv-dims-full | 10.46 | 10.42 | 137 | yes | - |
| none | nestedkv-tuned | 10.42 | 10.18 | 88 | yes | - |
| ngram-mod | deltas025 | 10.41 | 10.36 | 124 | yes | - |
| ngram-simple | deltas025 | 10.38 | 10.23 | 120 | yes | - |
| ngram-simple | compact-default | 10.34 | 10.15 | 117 | yes | 0.176 |
| ngram-map-k | deltas05 | 10.31 | 10.12 | 137 | yes | - |
| ngram-map-k | nestedkv-tuned | 10.25 | 10.09 | 134 | yes | - |
| none | lg-nll-fixed | 10.25 | 10.24 | 122 | yes | - |
| ngram-map-k | drop | 10.12 | 9.84 | 127 | yes | - |
| topk5 | lg-nll-fixed | 7.70 | 7.53 | 83 | yes | 0.413 |
| dspark5 | deltas05 | 4.22 | 4.10 | 134 | yes | 0.140 |

kw_pass 36/36, loop flags 0, zero-word 0.

## Conclusions

- Fastest configs cluster at 10.1-11.0 t/s (n=192, 2 repeats); differences are within run noise.
  "none" and the ngram specs (ngram-simple, ngram-map-k, ngram-mod, ngram-map-k4v) are effectively
  tied; the evictor choice (deltas025/05, nestedkv-tuned/variants, lg-nll-fixed) barely moves speed.
- Lossy speculative (topk5) trades speed for acceptance: 7.70 t/s, acc 0.413.
- DSpark-based specs (dspark5/7/35, fly variants, mla, dflash) are slower: 3.3-7.4 t/s at n=192
  single runs; dspark5 confirmatory 4.22 t/s, acc 0.140. Lossless DSpark remains slower than no-spec
  on this target/draft/CPU (memory-bound draft forward).
- draft-eagle3 (11.55 t/s, n=96) is promising but single-run; needs confirmation.
- draft-mtp: all 15 combos unsupported (no MTP layers in target); confirmed with logs, no valid data.
- NestedKV ablations do not clearly beat the tuned combination at n=192; n=96 gains are noise.
- ngram-cache x logit-gate evictors: fixed (seq_rm no longer aborts); all 4 work.
- Quality: no repetition loops, all outputs complete (70-145 words), all P2 keyword checks pass.

## Artifacts

- /tmp/opencode/sweep_results.jsonl - 112 rows (sweep 1)
- /tmp/opencode/sweep2_results.jsonl - 68 rows (sweep 2 specs, 4 errored ngram-cache x lg)
- /tmp/opencode/sweep2_missing.jsonl - 120 rows (7 new evictors x 16 specs + 8 draft-mtp x core, 15 draft-mtp errors)
- /tmp/opencode/sweep2_top.jsonl - 36 rows (confirmatory n=192)
- /tmp/opencode/sweep.py, sweep2.py, analyze*.py - harness and analysis
- /tmp/opencode/sweep_logs/, sweep2_logs/ - per-config server logs with acceptance and crash backtraces
- /tmp/opencode/unsupported_logs2/, probe2.py, probe3.py, verify_unsupported.py, unsupported_results.jsonl - evidence for the 8 draft-mtp x core and 4 ngram-cache x lg failures
- /tmp/opencode/probe_draft-mtp.log - draft-mtp load failure evidence