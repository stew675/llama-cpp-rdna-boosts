# 2026-12-27 — PR #672: F16 K/V decode/verify-width sparse attention uses the sparse tile kernel (r671)

**`WORKLOG.md` 261227.028/261227.029** + [`archive/work/pr-672-nemochonk-f16-sparse-decode-r665/RESOLUTION.md`](../archive/work/pr-672-nemochonk-f16-sparse-decode-r665/RESOLUTION.md).
Contributor PR #672 (`@briansp2020`, `register`) folded into block `0012` (no block added or renumbered; no new env
var, option, define or `TODO` item).  The contributor's 5-line patch was cut against r665, where the r657 dense
fallback was the decode-width path; by r670 the r667 decode-sparse promotion had already moved every KV type to the
`kv_rows` + compact-mask form, so the patch's location was stale but its kernel choice still won an A/B for F16.
Integration routes **F16 K/V** at `n_tokens / k->ne[3] <= 8` to the dense top-k mask branch with
`attn_n_kv_max = n_top`, selecting the F16-only sparse tile kernel; non-F16 KV types keep the `kv_rows` path and
`LLAMA_NEMOCHONK_DECODE_SPARSE=0` still restores the dense fallback for every type.

## Box and pinned state

2x Radeon AI PRO R9700 (`gfx1201`, 32 GiB), ROCm 10.2, `-sm tensor`, `-c 262144 -np 4 -kvu -ub 1024`, F16 KV,
NemoChonk Nano UD-Q4_K_XL + MTP draft (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`),
greedy (`temperature 0`, `top_k 1`), `ROCBLAS_USE_HIPBLASLT=0`, one fresh `llama-server` per arm, prompts
`archive/work/nemochonk-followup/prompts/prompt-{32768,131072,261000}.txt`.

## A/B: r670 default (`kv_rows`) vs adapted PR (sparse tile), F16 KV

| arm | shape | r670 default | adapted PR | delta |
|---|---|---:|---:|---:|
| MTP-3 | 32K, n=128 | 23.23 ms/step, 84.58 t/s | 22.35 ms/step, 91.02 t/s | -3.8 % ms/step, +7.6 % t/s |
| MTP-3 | 131K, n=512 | 27.90 ms/step, 99.43 t/s | 25.20 ms/step, 110.50 t/s | -9.7 % ms/step, +11.1 % t/s |
| MTP-3 | 261K, n=256 | 32.12 ms/step, 85.90 t/s | 27.62 ms/step, 100.99 t/s | -14.0 % ms/step, +17.6 % t/s |
| plain | 32K, n=256 | 14.08 ms/token, 70.75 t/s | 13.17 ms/token, 75.62 t/s | +6.9 % t/s |
| plain | 131K, n=256 | 14.59 ms/token, 68.27 t/s | 14.23 ms/token, 70.00 t/s | +2.5 % t/s |

Draft acceptance was near-identical at 131K/261K (mean len 2.78 vs 2.79; 2.77 vs 2.80); at 32K it differed (1.98 vs
2.05) as the kernel family changes the greedy text.  Prefill was unchanged in both arms (32K 3658/3655 t/s,
131K 2677/2666 t/s, 261K 2010/2014 t/s).

## Mechanism census (non-vacuity)

`LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1 -lv 4` on the 32K prompt + 4 tokens:
the adapted arm logs decode-width `sparse FA census: n_kv=32768 n_tokens=4 top_k=2048 n_kv_max=2048 ncols1=1
ncols2=8 lists=4 ...` (and n_tokens 1/3 lines); the r670 default logs no decode-width sparse-FA line (its decode
path is `kv_rows`, `use_sparse=0`), only prefill-width lines.

## Numeric point and text anchors

- `gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_SPARSE=0"` on NemoChonk Q8_K_XL, F16 KV,
  `--ctx 4096 --chunks 1 --ub 1 --extra "-ncmoe 40 -lme mirror"`, pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`:
  base PPL 7.2074, candidate **0.000054 / 99.805 %** PASS; register row `r671-nemochonk-decode-sparse-f16`,
  `GREEDY-PURITY.md` §134.
- F16 8K anchor (`-n 20`, pinned, no `-lv`): default **`110 chars sha=c9756d944848`**; nospares
  **`105 chars sha=6dc6594e5d70`** (kill switch reaches F16 arithmetic).  Existing q8_0 anchors preserved:
  short `6ef84c3c8334`, 8K `c9756d944848`, 131K n=64 `271c568b23d5`, 131K n=512 `efaa7f631349` vs `09e9ab7224e3`.
- Gate 91 `scripts/gate-nemochonk-decode.sh` extended with the F16 8K default/nospares text anchors and the
  decode-width sparse-FA census arms; PASS (33 checks).
