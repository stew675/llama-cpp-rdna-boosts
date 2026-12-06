# qwen4-decode-r434 — PROMOTED at r441 (2026-12-06); this is the campaign record, not a live WIP

> **PROMOTED (r441, 2026-12-06) as part of contributor PR #437 (`@briansp2020`)**: the four patches below are now
> amendments to the delivery's LAYER blocks, with the code placed in the block that owns each line --
> `0010` (the BF16 `GGML_OP_HC_MIX` rank-256 admission and the shared-expert gate fold inside the combine + mix),
> `0012` (the PLE conv's `from_concat` window and the minimum-ubatch change), `0011` (the merged `ssm_beta_alpha`
> gate/beta fold, whose mmvq row-scoped picker, include block and `try_fuse` dispatcher hook all first exist at that
> rung) and `0016` (the two `graph_optimize` alloc-dep registrations, which live in that block's loop).  The
> promotion was verified on gfx1201 3x R9700, gfx1100 and gfx1151: text and prefill logits byte-identical on three
> model classes, `-0.000000` mean KLD at `--ub 1/4/8` with each arm's max equal to its own run-to-run floor; `tg128`
> +3.1 % (Qwen4 Q8_0, 3x gfx1201), +14.3 % (all-BF16-hc rank-256, 3x gfx1201) and +25.0 % (that class on one
> gfx1100 card at `-ncmoe 24`), Flash-Next rank 320 flat.  Shipping knobs and censuses: `DIAGNOSTIC.md` §45;
> engineering facts: `INVARIANTS.md` r441; the gates: `gate-ple-conv.sh` (gate 57) plus the new arms in
> `gate-hc-fusions.sh` and `gate-gdn-epi.sh`; the per-block notes: `patches/README.md` blocks
> `0010`/`0011`/`0012`/`0016`; credit: `CONTRIBUTORS.md` (PR #437, `register`).  The `logs/` tree below is the
> contributor's own evidence (their boxes, their GGUFs) and was NOT reproduced here -- the delivery's numbers are
> in `WORKLOG.md` 261206.004.  The patches are kept **verbatim as submitted** (they apply to the r434 tree and are
> the record of what was reviewed); they are NOT the shipped form -- the shipped form is the blocks.

# wip/qwen4-decode-r434: cuda -- Qwen4-35B-A3B decode: the fused BF16 hc mixer at low rank 256, the PLE conv from its concat (decode too), the shared-expert gate in the hc combine + mix, the merged ssm_beta_alpha gate / beta in one launch (bit-identical)

Thank you for r432, and for the review you added on top of mrkucuk's #433: the `HC_UP_CENSUS` line, the 2048/4/256 op cases and the `WARP_REDUCE_UPSTREAM` fallback. Thank you also to mrkucuk for #433, which covers the same two changes we had been working on (a rank-256 rows path and the combine→mixer step over the weight VIEWs). We're glad to build on their version, so this PR leaves both out.

What's left is four patches for Qwen4-35B-A3B decode that r432 doesn't cover. Each is bit-identical and has a `=0` switch.

The patches apply in order on stock r434 (`4e8c7a6b4`, tree `8e669436875a`, the `release.json` tree). They also apply together with our GDN replay PR (#436), in either order (`logs/apply-check.log`). Nothing is urgent on our side; we run them in our own build in the meantime.

**0001** (4 files, +47/-24): the fused BF16 hc mixer at low rank 256.
- The BF16 `HC_MIX` arm (three launches: the norm, the down + inject rows, and the up rows with the gated collapse) matches the unfused chain only at rank 320, so at other ranks it declines. A BF16-hc Q4_K_M GGUF of Qwen4-35B-A3B therefore runs the unfused chain for all 80 mixes per token.
- The up kernels replay the mmvf block for K = hc_lr, which the mmvf launcher picks from K alone: 160 threads for 320, 128 for 256.
  - `hc_mix_bf16_up_collapse` and `_collapse2` take that block as a template value.
  - The second butterfly of `_collapse2` is `(w0 + w2) + (w1 + w3)` at 4 virtual warps, the same xor tree as the 5-warp form.
- The norm, the down + inject kernel and the collapse are unchanged. They match the chain while n_embd >= 1024 and hc_dim % 512 == 0, which the graph gate, `supports_op` and the launcher now also require.
- Rank 320 launches exactly as before.
- `test-backend-ops` gains BF16 2048/4/256 `HC_MIX` cases (nt 1-8, 12, 16, with and without inject).

**0002** (3 files, +56/-10): the PLE conv reads its window from the concat; decode too.
- On Qwen4-35B-A3B the conv-state update CPY writes the state buffer before the first tap, so `ple_conv_check` declined. When that is the only hazard, the match is now `from_concat`.
  - The tail writer fills the whole concat at the CONCAT node, before the state CPY in graph order.
  - The kernel reads its window from the concat, with the same zero bound.
- The T >= 256 limit had no correctness reason (the window's zero guard covers T < H + 1), so the shortest ubatch is now `GGML_CUDA_PLE_CONV_MIN_T`, default 1.
- It widens only this pattern: H 9, four tap CONTs, one sequence. The rs_replay verify graph stores a view of x, so it keeps declining.
- A BF16 conv weight is accepted too: the chain's BF16 -> F32 cast and the kernel's load are the same widening.
- `GGML_CUDA_PLE_CONV_FROM_CONCAT=0` turns it off.

**0003** (5 files, +257/-28): the shared-expert gate in the hc combine + mix.
- Qwen4's shared-expert gate, `MUL_MAT(ffn_gate_inp_shexp, hc_mixed) -> SIGMOID -> MUL -> ADD(moe_out)`, is one `mul_mat_vec_f` launch per layer, and its ADD is the block_out that the next `HC_COMBINE` + `HC_MIX` fusion reads.
- When that is the case, the launch is dropped. The combine kernels recompute the gate in each block as that launch's own 256-thread block (same loop, same butterflies), then form `moe_out + shexp * sig` with contraction off, as the `sig_mul_add` epilogue does.
- It declines, falling back to the same launch:
  - when the ADD has another reader or is an output;
  - when the replaced block is not 256 threads on wave32 (`ggml_cuda_mmvf_block_size` is now the one picker for both);
  - when shapes broadcast;
  - when the BF16 hc streams (`LLAMA_HC_BLK16` / `LLAMA_HC_RES16`) are on.
- `GGML_CUDA_FUSE_HC_SHEXP_GATE=0` turns it off. `GGML_CUDA_HC_SHEXP_LOG=1` prints one line per band when it folds.

**0004** (6 files, +167/-3): the merged `ssm_beta_alpha` gate / beta in one launch.
- qwen4exp merges the GDN beta and alpha projections into one `[K, 2H]` weight, so its chain escaped the separate-weight gate / beta folds: MUL_MAT, a VIEW each, ADD(dt), SOFTPLUS, MUL(ssm_a), SIGMOID.
- `ggml_cuda_gate_beta_merged_try_fuse` runs the existing folds over the two row halves:
  - Q8_0 through `ggml_cuda_op_ssm_gate_beta`;
  - BF16 / F32 through the `mul_mat_vec_f` gate_beta arm, with a new `gb_beta_sig` epilogue.
- Each row is the row the plain launch computes, with the same block shape and the same dispatch predicates.
- Both outputs stay materialized for the rs_replay store.
- `GGML_CUDA_FUSE_GATE_BETA_MERGED=0` turns it off.

**Exactness.** Every patch keeps the same values and the same order of operations, and every greedy comparison below is byte-identical.
- **Greedy replies, gfx1100, stock r434 vs r434 + 0001-0004** (`logs/gfx1100-r434.log`). All byte-identical, 0 GPU faults:

  | model | 2K prompt | 30K prompt | short prompt |
  |---|---|---|---|
  | Qwen4-35B-A3B UD-Q4_K_XL | `722b0a7ca2ea` | `27ee898233f1` | `1029b9bceaff` (plain, and MTP-2 with acceptance 141/226) |
  | Qwen4-35B-A3B Q4_K_M | `939eb8834e0d` | `d000f65572ef` | `ca95ad2ccbbf` |
  | Qwen3.8-27B MXFP4 | `a995e5f9cebd` | `8d17de7434f3` | |
- **test-backend-ops (gfx1100, r434 + 0001-0004):** `HC_MIX` 52/52, `HC_COMBINE_MIX` 18/18, `HC_COMBINE` 20/20.
- **0001, on our build (2 x R9700, `-sm tensor`, Q4_K_M):**
  - Greedy text equals the chain (`LLAMA_HC_MIX_BF16=0`): short prompt, ~22K prompt, and with the MTP drafter.
  - `llama-perplexity` with 8-token ubatches, fused vs chain: mean KLD 0, max 5.8e-5. The non-zero max is the noise floor between two runs of the unfused chain; the fused arm doesn't move it. Same top token 100 %.
- **Greedy replies, R9700** (2 x R9700, `-sm tensor`, stock r434 vs 0001-0004; `logs/r9700-r434.log`). All byte-identical, 0 GPU faults:
  - Qwen4-35B-A3B Q4_K_M, `llama-cli`: short `d72f1e67e3a1` and ~22K `e1c004899882`, each with and without MTP;
  - the same model under `llama-server` with MTP-3: short `51f8f0ab29f7` (acceptance 232/497), 512-token decode `97e3a173925c`, 3K prompt `9c135e8dbcd2`, 47K prompt `8adb718a4cfd`;
  - Flash-Next GSQ IQ3_S in your pool config (`--n-cpu-moe 47 -lme 47 --load-mode dio --lazy-mode auto`, MTP-3): short `c74123bcb468` (257/423), 512-token decode `c59812e33b68`, 4.4K prompt `a348a8256beb`.

**Results.** RX 7900 XTX (gfx1100), stock r434 vs r434 + 0001-0004, `llama-bench -fa 1 -r 5`, warm-up then alternating arms, CPU below 45 C at the start (`logs/gfx1100-r434.log`):

| tg128 | stock r434 | + 0001-0004 |
|---|---|---|
| Qwen4-35B-A3B Q4_K_M (BF16 hc) | 97.72 / 99.01 / 99.49 = 98.74 | 121.22 / 121.62 / 122.02 = 121.62 (**+23.2 %**) |
| Qwen4-35B-A3B UD-Q4_K_XL (Q8_0 hc) | 111.41 / 112.94 / 113.24 = 112.53 | 115.81 / 116.53 / 116.62 = 116.32 (**+3.4 %**) |

- On our own build, the Q4_K_M gain was mostly 0001. UD's hc weights are Q8_0, so 0001 doesn't act there and r432's path already serves it.
- Launches per decode token (UD, tg32): 981 -> 893. Kernel time: 6.56 -> 6.42 ms per token.
- Server decode, UD, one 256-token reply, 2 alternating rounds:
  - plain 122.7 / 122.6 -> 120.4 / 123.5 t/s (flat);
  - MTP-2 144.3 / 150.8 -> 154.9 / 148.8 t/s (+2.9 %, noisy).

  On UD the `llama-bench` gain holds in each of the three rounds, but the server rounds are within their spread, so we don't claim a server gain there.

2 x R9700 (gfx1201, `-sm tensor`), stock r434 vs 0001-0004, one run per arm (`logs/r9700-r434.log`):

| decode, t/s | stock r434 | + 0001-0004 |
|---|---|---|
| Qwen4 Q4_K_M `llama-bench` tg128 | 101.72 ± 1.74 | 120.48 ± 1.72 (+18.4 %) |
| Qwen4 Q4_K_M `llama-cli`, short / ~22K | 102.2 / 95.4 | 123.2 / 112.5 (+20.5 % / +17.9 %) |
| Qwen4 Q4_K_M `llama-cli` MTP-3, short / ~22K | 131.9 / 130.5 | 155.7 / 149.9 (+18.0 % / +14.9 %) |
| Qwen4 Q4_K_M server MTP-3, 512 tokens | 186.8 | 221.0 (+18.3 %) |
| Flash-Next IQ3_S server MTP-3, 512 tokens | 116.2 | 117.3 (flat, within one run's spread) |

- We ran Flash-Next in your pool config with IQ3_S, because our usual IQ4_XS doesn't fit the pinned pool there.
- Prefill (Flash-Next IQ3_S, 4.4K-token prompts, two runs per arm in alternating order, `logs/r9700-r434-prefill.log`): flat, 2136 -> 2153 t/s (+0.8 %).

The per-patch steps in the commit messages were measured on our own build (r427 with our other patches), not on stock r434, and are labelled that way.

**Defaults.** All four patches only match qwen4exp shapes: rank 256 BF16 hc, the H 9 PLE conv, a shared-expert gate feeding a fused combine, and a merged `ssm_beta_alpha`. They only match these shapes and keep the arithmetic, so they're on for every arch; we measured gfx1100 and gfx1201. Each has a `=0` switch.

We're glad to rebase onto whatever you're on, to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.**
- `logs/gfx1100-r434.log`: stock r434 vs 0001-0004 on the 7900 XTX: greedy hashes, launches per token, tg128 rounds (UD and Q4_K_M), server decode, and the test-backend-ops suites.
- `logs/apply-check.log`: the four patches on stock r434, alone and with the GDN replay PR, with the resulting trees.
- `logs/r9700-r434.log` (+ `r9700-pr434ab.sh`) and `logs/r9700-r434-prefill.log` (the prefill order check): the R9700 greedy hashes and decode rates and a first prefill pass for stock r434, the GDN replay PR and these patches.
