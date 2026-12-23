# 2026-12-23 — `wip/glimmer-30b-rdna4-boosts` W1 refuted on the current r612 tree

**Models actually present under `/llm/models/Glimmer-1.5/30B/`** (tensor-type census by `gguf`):
`Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` = 418 Q4_K + 313 F32 (no Q6_K);
`Q4_K_M/Muse-Glimmer-1.5-30B-Q8_0.gguf` = 418 Q8_0 + 313 F32 (no Q6_K).  The campaign's
`GSQ-RCO-IQ3_S` and `Q5_K_XL` Glimmer paths do not exist; the measurements in its PLAN/README
appear to belong to the Qwen3.8-27B files instead.

**W1 patch** = `wip/glimmer-30b-rdna4-boosts/preliminary/0001-q6k-dense-cublas-route-min-t-1024.patch`
(`ggml/src/ggml-cuda/mmq.cu`, Q6_K dense hipBLASLt floor `ne11 >= 1024` while Q4_K stays 1536).
Applied cleanly to the r612 `~/llama.cpp` tree and built; measured with
`llama-bench -m <model> -p 1024 -n 0 -r 3 -fa on -ctk q8_0 -ctv q8_0 -ub 1024 -ngl 99`,
`HIP_VISIBLE_DEVICES=0`, interleaved arms:

| model | route off (`GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`) | W1 | delta | plan claim |
|---|---:|---:|---:|---:|
| Qwen3.8-27B Q6_K | 1181.97 / 1182.10 / 1182.90 / 1183.46 t/s | 1179.00 / 1186.64 / 1204.76 / 1187.85 t/s | ~flat (+0.4 % best, within noise) | +6.0 % |
| Qwen3.8-27B UD-Q5_K_XL | 1305.77 / 1306.74 / 1316.92 t/s | 1275.25 / 1281.53 / 1290.81 t/s | **-2.1 %** | +7.8..9.5 % |
| Qwen3.8-27B UD-Q4_K_XL | 1468.36 t/s | 1454.46 t/s | **-0.95 %** | -2.9 % control |
| Muse-Glimmer Q4_K_XL | 1469.99 t/s | 1467.98 t/s | flat (no-op: all Q4_K) | — |

The r483 floor sanity check on the same box: Qwen3.8-27B Q6_K route-on vs route-off at pp1536
1374.63 vs 1171.27 t/s (+17.4 %), pp2048 1428.58 vs 1146.14 (+24.6 %).  W1 fails its exit
criteria (+6 % Q6_K, +7.8 % Q5_K_XL, Q4_K control not regressed) and misses Glimmer entirely.
Campaign archived at `archive/work/glimmer-30b-rdna4-boosts/`; no delivery change made.
