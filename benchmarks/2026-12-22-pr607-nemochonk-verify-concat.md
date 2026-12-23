# 2026-12-22 — PR #607 NemoChonk / RDNA4 verify-width row concat and GDN verify folds (r601)

Linux gfx1201 / ROCm 10.2 measurements for contributor PR #607 (`@briansp2020`, register), promoted in
`v20-6a72ead81-r601` (tree `2ee74f17d90fae648c1410a148828ae14ddc107f`, derived tip `52d344e3d`).
The contributor's Windows/gfx1201 arms and their own timings remain theirs (`archive/work/pr-607-nemochonk-verify-concat-r601/`).

## Assessment

Sound and accurate; accepted with integration polish.  The three submitted commits are bit-identical
with their switches on or off, as claimed.  On this box the NemoChonk MTP-3 gain reproduced at **+4.8 %**
(the contributor measured +4.8 % on their 2× R9700 box; absolute rates differ by machine).

## NemoChonk MTP-3 (UD-Q4_K_XL + Q8_0 MTP head, 2 × R9700 `-sm tensor`)

`llama-server -fa on -np 1 -ub 2048`, `--spec-type draft-mtp --spec-draft-n-max 3`, greedy seed 42, three
256-token chats per load, pinned `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`; load order default,
all-switches-off, default.

| arm | chat 1 | chat 2 | chat 3 | text |
|---|---:|---:|---:|---|
| default | 123.0 | 126.6 | 126.5 | `1078 chars sha=84fbe95e4ca1` |
| `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0` + `_Q8=0` + `_FOLDS=0` + `GGML_CUDA_GDN_QKVZ_REORDER=0` | 122.1 | 121.1 | 121.0 | `1078 chars sha=84fbe95e4ca1` |
| default (second load) | 128.5 | 126.9 | 127.2 | `1078 chars sha=84fbe95e4ca1` |

Mean default = 126.85 t/s vs 121.0 switches-off = **+4.8 %**.  `llama-cli` greedy n=128 reads the same
`704 chars sha=c5b81e2f3319` on default, all-off and the r600 stock build.

Census (`GGML_CUDA_GDN_EPI_LOG=1`, 2-device tensor, MTP):
`row_concat_verify: q8_0 rows 768 12 36 tokens 2`, `gdn_epi: verify concat q8_0 rows 12 K 3072 tokens 2`,
`row_concat_cat: rows 1536 4608 2304 into one concat, tokens 2`.  `VERIFY_Q8=0`, `VERIFY_FOLDS=0` and
`VERIFY=0` each stand down their own lines; `VERIFY_FOLDS=0` keeps `row_concat_verify: q8_0`.

## Exactness and width purity

- `gate-prefill-logits.sh --model Qwen3.8-27B Q6_K --ub 4 --chunks 4 --pin ROCBLAS_USE_HIPBLASLT=0 --ab "<four switches off>"`:
  **mean KLD -0.000000 / 100.000 %**, base PPL 5.7838.  Census on this model:
  `qkvz_reorder: attn_qkv rows 10240 attn_gate rows 6144 tokens 2`,
  `row_concat_verify: q6_K rows 6144 10240 tokens 2`, so the Q6_K graph reorder and verify concat fired.
- same on Qwen3.8-27B Q8_0: **0.000000 / 100.000 %**, base PPL 5.7844.
- canonical `gate-prefill-logits.sh` (Qwen3.8-27B Q8_0): **0.000000 / 100.000 %**.
- `test-logits-width-probe` P=4096 (flat) and boundary P=4348 on Qwen3.5-4B Q8_0: **PASS, worst maxdiff 0**.
- Qwen3.6-35B-A3B UD-Q4_K_M (`llama-cli` greedy n=128, draft-mtp n3): default == all-off
  `597 chars sha=f3a360ea2744`.
- MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `-n 3000`, draft-mtp n3:
  `none == draft-mtp` all axes — R `9416 sha=9fb18591ceb1`, P `5678 sha=3a40aac83d3b`,
  C `12771 sha=f8763d74aa88`, K `2173 sha=b99f18798b64`; prose acceptance 0.75637
  (0.877, 0.760, 0.632 per position).

## Gates and cross-arch

- `scripts/gate-nemochonk-tensor-split.sh` (gate 74) **PASS** with the new verify-width arms and the
  Qwen3.8-27B Q6_K arm (default == all-off `d6b95785f1b4`), GPU journal clean.
- `scripts/gate-gdn-verify-folds.sh` (gate 70) **PASS** (Qwen4 MTP default == all-off `6b43ef5bffed`;
  Flash-Next F32 `69fa796f489b`).  The gate's `ng0` check was corrected to count verify-width
  (`tokens > 1`) `gdn_ng:` lines, because `GGML_CUDA_GDN_NG_REPLAY=0` governs the replay scan and the
  decode `tokens 1` line legitimately remains (pre-existing assertion bug, not a code regression).
- `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`,
  3-device tensor); `llama-batched-bench -npl 1,4,8` rc 0 (TG 36.97 / 138.50 / 234.45 t/s).
- coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`; cross-arch carrier builds rc 0 on gfx1100
  (`fingon`, 9B `116 chars sha=0fcee4e7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`).

## Integration polish

- Folded by line ownership into existing blocks `0000` (`mm.cuh`, `mmvq.cu`, `mmvq.cuh`? see patches README),
  `0003` (`mmvq.cuh` declaration + static_assert), `0005` (GDN epilogue condition, direct-form shape,
  `nemochonk.cpp`), `0007` (`mmvq-ksplit-body.inc` column stride), `0011` (concat elision), `0016`
  (graph reorder); no block added, renumbered or retired.
- Moved `<cstring>` to the sorted system-include block; updated the `mm.cuh` comment for Q8_0; added
  `GGML_CUDA_GDN_EPI_LOG` census lines `row_concat_verify:` and `qkvz_reorder:` so the default-on
  paths are observable; kept the `GGML_MMVQ_RDNA4_WEIGHT_RPB == 4` static_assert in block `0003`
  (where the macro lands) so closure stays at 4.
