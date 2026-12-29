# PR #672 resolution -- F16 K/V decode/verify-width sparse attention uses the sparse tile kernel (r671, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0012`.  No block added, renumbered or retired; no new
environment variable, CLI option, `#define` or `TODO.md` item.  The PR branch was merged into `main`
for the formal merged-PR acknowledgement, then its change was adapted onto the current tree and folded into
block `0012`; the submission directory moved whole here (no stub).

## What the PR proposed and what was adapted

The contributor's 5-line patch was cut against r665 and added the F16 K/V check inside the r657 dense-fallback
`else` branch, setting `attn_n_kv_max = n_top` when `n_tokens / k->ne[3] <= 8 && k->type == F16 && v->type == F16`.
On r670 that branch is only reached when `LLAMA_NEMOCHONK_DECODE_SPARSE=0`, because r667 had already promoted
decode/verify-width sparse attention for every KV type through the `kv_rows` + compact-mask form.  The PR's
mechanism was therefore **superseded as a location, but not as a kernel choice**: an A/B on the current tree showed
the sparse tile kernel over the dense top-k mask faster than the `kv_rows` form on F16 K/V at every measured depth
and width.

Integration adapted the idea to the r670 graph structure:

- F16 K/V at decode/verify width (`n_tokens / k->ne[3] <= 8`) is routed to the dense top-k mask branch with
  `attn_n_kv_max = n_top`, so the FA chooser selects the F16-only sparse tile kernel and gathers only the visible
  cells.  Non-F16 KV types keep the r667 `kv_rows` + compact-mask path unchanged.
- `LLAMA_NEMOCHONK_DECODE_SPARSE=0` still restores the dense top-k mask + dense attention fallback for **every** KV
  type (the gate is inside the shared decode-sparse enable check), preserving the documented kill switch.
- The dense mask stays exact if the chooser prefers a dense kernel (softcap/bias/shape ineligible).
- Comments in `llama_nemochonk_decode_sparse_enabled()` and the decode branch state the F16 route and the switch.

## A/B on the current tree (r670 default vs adapted PR route)

NemoChonk Nano UD-Q4_K_XL, 2x R9700 (`-sm tensor`), ROCm 10.2, `-c 262144 -np 4 -kvu -ub 1024`, F16 KV,
MTP-3 (`--spec-type draft-mtp --spec-draft-n-max 3`), greedy, `ROCBLAS_USE_HIPBLASLT=0`, one fresh server per arm;
prompts `archive/work/nemochonk-followup/prompts/prompt-{32768,131072,261000}.txt`.

| arm | shape | r670 default (`kv_rows`) | adapted PR (sparse tile) | delta |
|---|---|---:|---:|---:|
| MTP-3 | 32K, n=128 | 23.23 ms/step, 84.58 t/s | 22.35 ms/step, 91.02 t/s | -3.8 % ms, +7.6 % t/s |
| MTP-3 | 131K, n=512 | 27.90 ms/step, 99.43 t/s | 25.20 ms/step, 110.50 t/s | -9.7 % ms, +11.1 % t/s |
| MTP-3 | 261K, n=256 | 32.12 ms/step, 85.90 t/s | 27.62 ms/step, 100.99 t/s | -14.0 % ms, +17.6 % t/s |
| plain | 32K, n=256 | 14.08 ms/token, 70.75 t/s | 13.17 ms/token, 75.62 t/s | +6.9 % t/s |
| plain | 131K, n=256 | 14.59 ms/token, 68.27 t/s | 14.23 ms/token, 70.00 t/s | +2.5 % t/s |

Draft acceptance was near-identical at 131K/261K (mean len 2.78 vs 2.79; 2.77 vs 2.80); at 32K it differed
(1.98 vs 2.05) because the kernel family changes the greedy text.  Mechanism census
(`LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 -lv 4`, 32K prompt): the adapted arm logs decode-width
`n_tokens=1/3/4, ncols1=1, ncols2=8, n_kv_max=2048` sparse-FA lines; the r670 default logs none at that width.

## Numeric point and text anchors

- `gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_SPARSE=0"` on NemoChonk Q8_K_XL, F16 KV,
  `--ctx 4096 --chunks 1 --ub 1 --extra "-ncmoe 40 -lme mirror"`, pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`:
  base PPL 7.2074, candidate mean KLD **0.000054**, same-top-p **99.805 %** PASS (within the 0.005 / 98.0 % limits;
  no same-kernel ubatch control exists at ub=1).  New register row `r671-nemochonk-decode-sparse-f16`,
  `GREEDY-PURITY.md` §134.
- F16 8K anchor (`-n 20`, pinned): default **`110 chars sha=c9756d944848`**, nospares **`105 chars sha=6dc6594e5d70`**
  (the kill switch reaches F16 arithmetic).  Gate 91 `scripts/gate-nemochonk-decode.sh` gains the F16 arms and their
  decode-width sparse-FA census non-vacuity.  Existing q8_0 gate arms and anchors unchanged.

## Validation

Filled by the release record in `WORKLOG.md` 261227.028/261227.029.  Key tree:
`v20-9c6a37dab-r671`, base `9c6a37dab`, tree `8b4ac82239faef45f4552023ac3dd6e746aa4314`, derived tip `74c351302`.
