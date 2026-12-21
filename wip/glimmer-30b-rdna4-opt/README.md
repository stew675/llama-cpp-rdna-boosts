# wip/glimmer-30b-rdna4-opt — optimise Muse-Glimmer 1.5 30B + DFlash2 on RDNA4

**Status:** OPEN, seeded 2026-12-21 after r584.  Nothing in `patches/`; this is a follow-up optimisation campaign,
not a correctness campaign.  Predecessor (closed): [`archive/work/issue-592/`](../../archive/work/issue-592/README.md).

## Goal

Make the delivery **faster than upstream base** on the reporter's exact model/drafter on gfx1201 (RDNA4), rather
than merely recovering the r583 regression to parity.  Target: close the remaining target-only gap (~1-2 %) and
push the reporter's decode/draft arm above the base snapshot.

Model/drafter (reporter's files, local copies):

- `/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  (dense `muse-glimmer`, 52 layers, n_embd 6656, n_ff 19968, n_head 32, n_head_kv 2 (GQA 16), head_dim 128,
  SWA 2048, q4_K weights; **no MoE, no GDN/SSM, no QSA/indexer, no MTP head**).
- `/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  (DFlash2 draft, 5 layers, n_embd 6656, n_ff 19968, n_head 32, n_head_kv 8 (GQA 4), head_dim 128, SWA 2048,
  block_size 16, causal=false).

Why this model is hard for the delivery: most delivery wins target MoE/host-expert, GDN/recurrent, qwen4exp/QSA,
MTP and other architectures.  This is a plain dense Q4_K model with short-window iSWA attention at W=1 decode and
W=16 draft/verify.  Upstream already has the few-row WMMA kernel that r584 restored, so that buys back parity, not
an advantage over base.

## Current baseline state (2026-12-21, after r584)

- Delivery repo `~/llama-cpp-rdna-boosts/`: `main` at r584 release + release-actions records
  (`117280f1`), tag `v20-6a72ead81-r584`, release tree `c66b4121efffc0724ba2bbae68e40d321e570e42`.
- Working fork `~/llama.cpp`: branch `rdna-boosts` @ `e02fdd77c` (applied r584 tree); the earlier working branch
  `fix-592` remains at `b6f74208e` on the same tree.  `~/llama.cpp/build-rocm` is built from r584 (all targets).
- Comparison snapshot: `~/llama.cpp/build-base` is the upstream base `6a72ead81` (no delivery patches) build
  (`libllama`, `llama-cli`, `llama-bench`, `test-backend-ops`); rebuild requires checking out `6a72ead81` in a
  separate tree.  Base snapshot was configured with
  `GGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;bf16-bf16;f16-f16'` (not the full delivery pair set).
- Previous campaign artifacts (handover diff, scripts, logs): `archive/work/issue-592/`.

### Baseline measurements (gfx1201, ROCm 10.2, 1 GPU, q8_0 K/V, FA on, idle box)

| arm | upstream base `6a72ead81` | r583 (pre-fix) | r584 |
|---|---:|---:|---:|
| target `llama-bench -p 16 -n 0 -r 20` | 368.0-368.4 t/s | 342.8-343.1 | 360.7-363.2 |
| target `llama-bench -p 16 -n 0 -d 4096 -r 10` | 342.8-346.6 | — | 334.2-337.8 |
| reporter quick decode n=128 (1 GPU, c8192, prose) | 68.67-68.77 t/s | 41-52 | 67.79-68.21 |
| reporter quick draft timer (ms/call) | ~8.5 | — | ~10.0 (timer overlaps queued work; total eval is the reliable arm) |

r584 correctness/verification already done: width probe W=1..8 PASS maxdiff 0, `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl
484/484, same-seed greedy text identical to base plain + `draft-dflash2 n_max 15` (`14b7cfe8...`), canonical
prefill-logit 0.000000 / 100.000 %.  Details: `archive/work/issue-592/README.md`,
`benchmarks/2026-12-21-issue-592-glimmer-dflash2.md`.

## First leads / hypotheses (ranked, not yet proven)

1. **Dense `output.weight` (202048 x 6656 Q4_K) at W=1 uses delivery ksplit MMVQ and is slower than base's plain
   MMVQ.**  In the pp16 rocprof trace, base `mul_mat_vec_q<12,1,...>` on 6465536 grid read ~1.52 ms/pass vs r584
   `mul_mat_vec_q_ksplit<12,...>` ~2.14 ms/pass (3 passes), about 0.6 ms/pass (~1.4 % of pp16).  Inspect
   `ggml/src/ggml-cuda/mmvq.cu` and `mmvq-rdna-params.cuh` for large-row/long-K Q4_K dense decode; check
   row-scoped `nwarps`, `rows_per_block`, grid stall pad and whether a dedicated output-weight config or avoiding
   ksplit for this shape beats upstream.  Op-level: `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` at
   m=202048,k=6656,n=1 and m=6656,k=202048.
2. **W=16 target verify and draft attention shape differences vs base.**  Target verify uses
   `flash_attn_ext_f16<128,128,4,16,... q8_0>` with a derived mask; draft call uses
   `flash_attn_ext_f16<128,128,16,4,... q8_0>` maskless GQA4 at n_kv ~2304.  Capture uses native q8_0 when the
   staging arena is unavailable; `GGML_CUDA_FA_KV_NATIVE=0` moved the draft timer while total eval stayed within
   noise (1831 vs 1839 ms), so separate graph-replay kernel timing from CPU timer overlap.  Compare per-kernel time
   r584 vs base on both shapes (rocprofv3 on a short run or `test-backend-ops perf -o FLASH_ATTN_EXT` at the model
   shapes), and check the new r583 GQA16 prefill WMMA / band h128 / native policy on the 52-layer iSWA target and
   5-layer draft.
3. **Per-layer dense ops and fusions (norm / mul / rope / GLU / residual).**  The model has no MoE or GDN path, so
   dense norm/rope/activation and graph fusion overhead dominate relative share.  Diff the kernel census between
   base and r584 at pp16 and in the reporter quick arm (rocprofv3); handover toggles already ruled out on pp16:
   `GGML_HIP_FA_GQA16_WMMA=0`, `LLAMA_KQ_MASK_DERIVED=0`, `GGML_HIP_FA_BAND_WMMA=0`, `GGML_CUDA_FA_KV_NATIVE=0`,
   `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1`, `GGML_CUDA_GRAPH_MAX_TOKENS=8`, `GGML_CUDA_DISABLE_FUSION=1`,
   `GGML_CUDA_MMB=0`, `GGML_CUDA_MMVF=0`, `GGML_CUDA_MMQ=0`, `GGML_CUDA_GRID_STALL_PAD=0`,
   `LLAMA_ATTN_ROT_DISABLE=1`, norm/rope/fwht fusions off, `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`.  Also measured
   after r584: `GGML_PAIR_DENSE_OFF=1` no longer bypasses few-row; `GGML_CUDA_FA_KV_NATIVE=0` total eval parity.
4. **Dense pair fusion itself.**  r584 makes `ggml_cuda_mul_mat_q_pair_try_fuse()` stand down for few-row shapes
   (required for correctness of the restored WMMA path).  A follow-up could evaluate whether a fused few-row pair
   launch or better quantize reuse beats two separate few-row WMMA launches at W=16, without breaking the width
   purity contract (W=1..8 one family).
5. **Check whether any delivery-specific dispatch hurts dense iSWA.**  `GGML_CUDA_QK_ROTATE`/`SQ_...` are 1-token
   only; W=16 verify uses pair/graph paths that differ from base.  Re-run rocprof after r584 to list the top
   kernel-time deltas base vs r584 on both pp16 and quick n=128 instead of relying on the pre-fix trace.

## Reproduction / tools

All commands pin `HIP_VISIBLE_DEVICES=0`, never run benchmarks in parallel, and `llama-cli` always gets
`--single-turn` (scripted output also `--no-display-prompt`).  `llama-bench`/`llama-cli` model paths above.

```bash
# target-only pp16 and pp16 at depth 4096 (alternate base vs r584 two or three times)
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-base/bin/llama-bench   -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   -p 16 -n 0 -r 20 -fa on -ctk q8_0 -ctv q8_0
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-base/bin/llama-bench   -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   -p 16 -n 0 -d 4096 -r 10 -fa on -ctk q8_0 -ctv q8_0

# reporter quick arm (base via BIN=~/llama.cpp/build-base/bin/llama-cli)
BIN=/home/stew675/llama.cpp/build-rocm/bin/llama-cli   ./scripts/quick.sh r584-new

# width purity / op correctness
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-rocm/bin/test-logits-width-probe   /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   /home/stew675/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 256 512
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-rocm/bin/test-backend-ops test -o MUL_MAT   -p 'type_a=(q4_K|q5_K|q6_K|iq4_nl)'
```

Kernel profile (bounded run; write output under /tmp, not a huge repo artifact):

```bash
mkdir -p /tmp/prof-r584 && cd /tmp/prof-r584
HIP_VISIBLE_DEVICES=0 rocprofv3 --kernel-trace --output-format csv -o r584 --   /home/stew675/llama.cpp/build-rocm/bin/llama-bench   -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   -p 16 -n 0 -r 2 -fa on -ctk q8_0 -ctv q8_0
```

Useful existing helper scripts: `scripts/quick.sh` (copy of the predecessor's quick592n),
`archive/work/issue-592/scripts/bench592.sh` and `bench592v.sh` for the 512-token / reporter arm.

## Rules / handoff

- This is **experimental work only**: never apply anything from `wip/` to the fork or delivery, and do not file a
  TODO item without the maintainer's explicit approval (AGENTS.md).  A validated fix is promoted into an existing
  block (or a new block only with maintainer approval) with the relevant gates (`scripts/validate-set.sh`,
  width probe, `MUL_MAT`, same-seed greedy text, prefill-logit/KLD, and gfx1100/gfx1151 checks as applicable).
- Keep every hypothesis measurement first: same-seed greedy text / acceptance and op-level or kernel-level timing
  before any end-to-end claim; a green text gate alone cannot see a per-op regression or a decode/verify family
  change.
- No new TODO handle taken; the forward-looking record is this directory.  Close out by moving the campaign to
  `archive/work/` and recording in `WORKLOG.md`/`INVARIANTS.md`/`patches/README.md` when a fix ships.
