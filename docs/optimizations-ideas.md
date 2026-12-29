# Optimization ideas (gabz fork)

Working notes on remaining tok/s headroom for Q2_0, Q2_K, Q4_K_M, PQ2_0, PTQ1_0 on the
i5-8250U (4C/8T, AVX2+FMA+BMI2, no AVX-512/VNNI, 15W, thermally throttles).

Target: ~20 tok/s gen + double prefill. Current secured: ternary ~12.4 tg / ~42 pp
(PTQ1_0/PQ2_0), Q2_0 ~11.6 tg. Large models (Q4_K_M ~5.6 tg, Q2_K ~5.5 tg) near ceiling.

Hardware notes: thermal dominates. Any <5% number needs interleaved r>=3 + 25s cooldown;
r=1 is +/-30% noise. Do not compare absolute numbers across thermal states.

## Ideas (todo, not in this session)

### Fixed 8-column ternary gemv (address the OOB, benchmark r3+cooldown)

- The earlier 8-column compute change (`a06ebafb8`) reverted: it regressed PTQ1_0 ~2x with a
  remainder-loop OOB for `nc % 8 != 0`.
- Question: was the regression purely the OOB (crash/wrong result on non-multiple shapes), or
  the 8-column path itself (register pressure / occupancy)? Ternary hidden sizes are typically
  divisible by 8, so the OOB may never have triggered on those shapes.
- Plan: fix the remainder/tail handling so every `nc` is correct, then benchmark r3 interleaved
  + cooldown on Ternary-Bonsai-2-2B (PTQ1_0 / PQ2_0 / Q2_0). Ternary is compute/latency-bound
  (PTQ1_0 ~ PQ2_0 tie despite size difference), so a clean 8-column win is the one untested
  compute idea that could move the compute-bound ternary past ~12.4 tg.
- Risk: 8-column previously regressed ~2x. Revert immediately if it regresses or fails
  correctness (Paris, evictor ON, -n 512). No commit without authorization.

### Q2_0 kernel gap (11.60 vs PTQ1_0/PQ2_0 ~12.37)

- Cause is format-intrinsic, confirmed by reading both kernels:
  - PQ2_0 gemv: 1 scale, 1 `sumq`, per column ONE `__q2_0_dot4_avx2` + ONE `fmadd`.
  - Q2_0 gemv: 2 scales (`d[0]/d[1]`), 2 sums (`sql/sqh`), per column TWO
    `__q2_0_dot2_avx2` + TWO `fmadd`.
- Q2_0 stores 2 scales per 64 (finer); PQ2_0 stores 1 scale per 128. The 2x dot2/fmadd is
  inherent to Q2_0's format, not a bug.
- Fix options, both not free wins:
  - Requant Q2_0 -> PQ2_0x4 and dispatch to the fast PQ2_0 kernel (PTQ1_0 mechanism). Only
    codes on disk (no floats), group 64 vs 128 -> lossy double-quant, accuracy cost. Not a
    clean win.
  - Risky compute rewrite (8-column / extended-prefetch both regressed). Revert if worse.
- Status: treated as a format/accuracy ceiling, not pursued as a safe win.

## Explored and rejected (do not redo blindly)

- Prefetch on 4-column kernels: tuned optimum is 3 prefetches at l+4 `_MM_HINT_T0`
  (+4% PQ2_0/Q2_0 ternary). 9-prefetch extended version regressed (PTQ1_0 11.95 vs 15.99).
- Prefetch on 8x8 complex kernels (Q4_K, Q2_K): neutral (Q4_K pp 29.97 vs 29.89; Q2_K
  tg 5.19/5.85 both NEW and BASE rounds).
- 8-column compute (a06ebafb8): regressed ~2x with OOB (see above).
- f32 / lm_head hypothesis: refuted everywhere (F32 <0.2% all models); tied embeddings mean
  `token_embd.weight` is the largest tensor, no separate lm_head.
- Q6_K: no custom kernel in repack.cpp.
- Large models (Q4_K_M, Q2_K): near hardware ceiling — 15W thermal + 8x8 compute +
  effective ~6-7 GB/s. ~20 tg on 1.2 GiB needs ~24 GB/s, not reachable on this 15W chip.

## Key files

- `ggml/src/ggml-cpu/arch/x86/repack.cpp` — custom AVX2 kernels (PQ2_0/PTQ1_0 gemv ~6889-7039,
  gemm; Q2_0 gemv ~7289-7363, gemm ~7368+). Prefetch edits at ~6993/7219/7318/7426.
- `ggml/src/ggml-cpu/repack.cpp` — repack conversions (`repack_ptq1_0_to_pq2_0_4_bl` ~4525,
  `make_block_pq2_0x4` ~3558, `make_block_q2_0x4` ~3593, `repack_q2_0_to_q2_0_4_bl` ~4490).
- `ggml/src/ggml-cpu/repack.h` — `block_q2_0x4` layout (2 scales per 128).
- Models: `Models/Ternary-Bonsai-2-2B/{PTQ1_0,PQ2_0,Q2_0}.gguf`,
  `Models/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct.Q2_K.gguf`,
  `Models/Qwen3.5-2B-Q4_K_M/Qwen3.5-2B-Q4_K_M.gguf`.
- Baseline binary (pre-Q2_K-prefetch): `/tmp/opencode/llama-bench-baseline`.
