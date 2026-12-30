# RESOLUTION — `rdna4-few-row-wmma-fix` (PR #691) — DECLINED, closed as not planned (r698, 2026-12-30)

**Outcome:** not integrated; no delivery patch, `release.json`, block or environment-variable change.  The
submitter's files are preserved here whole (no `wip/` stub was created).  The PR was closed with an explanation
and the re-entry conditions below.

## What the PR proposed

PR #691 (`@tmiland`, branch `fix/rdna4-few-row-wmma`, based on the applied `v20-96585a55b-r692` tree) adds a
`wip/rdna4-few-row-wmma-fix/` write-up and a one-commit patch for `ggml/src/ggml-cuda/mmq-few.cu`:

* symptom: 9..16-token prefill batches produce repeated punctuation (`!!!!...`, `>>>>...`) on gfx1201 with a
  Qwen4-35B-A3B hybrid REAP checkpoint, while 3..8 and 17+ tokens work;
* claimed root cause: the RDNA4 9..16-column few-row WMMA `MUL_MAT` kernel computes wrong results;
* proposed fix: return 0 for RDNA4 in `ggml_cuda_mmq_few_min_ncols()`, with a new
  `GGML_CUDA_MMQ_FEW_RDNA4=1` escape for A/B.

## Independent assessment on the current tree (`v20-96585a55b-r698`)

The PR predates **r698**, which integrated PR #689 and fixed the actual root cause of this symptom in the same
file: `ggml_cuda_mul_mat_q_few_wmma()` passed the constant `layout=2` to `q8_1_cache_get()` while the cached
Q8_1 activation stores sums as DS4 for Q4_K/Q5_K and D4 for Q6_K/IQ4_NL.  A graph mixing both families on one
`src1` tensor (e.g. attention projections sharing the norm output) let the second launch read the first
layout's sums.  r698 keys the cache by `2 + mmq_few_ds_layout(src0->type)` and added the gate-85 mixed-layout
text arm.  The r698 record (`WORKLOG.md` 261230.003) reproduced the old failure on r697 (`Qwen3.8-27B Q4_K_M`
16-token prompt wrote `3333333333333333`) and verified the fixed tree.

Checks run on the current r698 build (gfx1201, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`):

* **Mixed-layout few-row text, default vs disabled.**  `Qwen3.8-27B-UD-Q4_K_M`, 16-token prompt
  `The capital of France is the city of`, `-c 4096 -fa on -ctk q8_0 -ctv q8_0 --temp 0 --seed 42 -n 24`:
  the default arm's `-lv 4` census (`GGML_CUDA_RDNA_FEW_WAVES_LOG=1`) shows `mmq_few_wmma` for `q4_K`, `q5_K`,
  `q6_K` and `iq4_nl` (`max_waves=9/9/6/9`) and `mmq_few_multi n=2 ncols=16` for `q4_K`/`q5_K`/`iq4_nl`; default
  and `GGML_CUDA_RDNA_FEW_WAVES=0` read identical normal reasoning text.  This is the DS4+D4 shared-`src1` case
  that fails on a pre-r698 tree.
* **Op matrix.**  `test-backend-ops test -o MUL_MAT -p type_a=<t>` on gfx1201:
  `q4_K` 231/231, `q5_K` 162/162, `q6_K` 135/135, `iq4_nl` 104/104, including the few-row cases at
  `n = 3, 4, 8, 9, 16` (`17408x5120`, `5120x17408`, `10240x5120`).  The kernel arithmetic is correct.
* **Qwen4 local models.**  Local Qwen4-35B-A3B `UD-Q4_K_XL` and `Q4_K_M` short prompts produce normal text
  with default == few-waves-off.  The local `UD-Q4_K_XL` dense weights are Q5_K/Q8_0/Q6_K/IQ4_NL and its
  16-token graph does not even launch `mmq_few_wmma`, so the proposed guard is inert on it; the reporter's
  exact hybrid REAP checkpoint is not local.

## Why declined

Declining the whole RDNA4 9..16-column few-row path by default would remove a validated, bit-exact matmul
band (`mmq_few_wmma` plus `GGML_CUDA_MMQ_FEW_MULTI`) for a correctness problem that no longer exists on r698,
with no demonstrated kernel arithmetic defect.  That is a performance regression on a beneficial default-on
feature, and it would add a new environment variable without the documented register/gate work.  The real
defect was the Q8_1 cache key, already fixed and regression-gated at r698.

## What would reopen it

1. Re-test on r698 or later with the exact Qwen4 hybrid REAP model and server arguments.
2. If the symptom persists there, supply a minimal reproducible report: the model file / tensor types of the
   dense projections, the exact prompt and token count, the `GGML_CUDA_RDNA_FEW_WAVES_LOG=1 -lv 4` census
   showing the few-row path is actually taken, and an op-level oracle (a failing `test-backend-ops -o MUL_MAT`
   case or an isolated few-row kernel vs CPU reference at n = 9..16) — and check default vs
   `GGML_CUDA_RDNA_FEW_WAVES=0`.
3. For a confirmed kernel bug, prefer fixing the kernel; any guard must be cut against the current tree,
   document any new env var in `ENVIRONMENT.md`/`DIAGNOSTIC.md`, and pass the relevant gates (gate 80, gate 85,
   `gate-prefill-logits.sh`, coherence) under the repo's default-on policy.
