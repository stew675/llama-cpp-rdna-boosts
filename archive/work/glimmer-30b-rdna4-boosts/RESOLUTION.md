# RESOLUTION — `wip/glimmer-30b-rdna4-boosts` retired (2026-12-23, r614)

**Status: REFUTED / MIS-SEEDED, archived without promotion.**  The campaign was seeded
2026-12-22 against two Muse-Glimmer 1.5 30B quantisations that do not exist on this box:
`/llm/models/Glimmer-1.5/30B/GSQ-RCO-IQ3_S/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` and
`/llm/models/Glimmer-1.5/30B/Q5_K_XL/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`.  The actual
local files are `Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (418 Q4_K
weights + F32) and `Glimmer-1.5/30B/Q4_K_M/Muse-Glimmer-1.5-30B-Q8_0.gguf` (418 Q8_0
weights + F32).  Neither carries a Q6_K weight, so the preliminary **W1** patch (RDNA4 dense
Q6_K hipBLASLt word floor 1536 -> 1024) is a **no-op on both real Glimmer models**, and the
campaign's W2/W3/W5 targets (IQ/Q_K types) do not apply to Glimmer either.

**W1 measured on the current r612 tree** (gfx1201, ROCm 10.2, 1x R9700,
`llama-bench -p 1024 -n 0 -r 3 -fa on -ctk q8_0 -ctv q8_0 -ub 1024`, candidate vs
`GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` / route off):

| model | route off | W1 | delta | PLAN claim |
|---|---:|---:|---:|---:|
| Qwen3.8-27B Q6_K | 1182-1183 t/s | 1180-1188 t/s | ~flat (+0.4 % best) | +6.0 % |
| Qwen3.8-27B UD-Q5_K_XL | 1306-1307 t/s | 1275-1282 t/s | -2.1 % | +7.8 % |
| Qwen3.8-27B UD-Q4_K_XL | 1468.4 t/s | 1454.5 t/s | -0.95 % | -2.9 % control |
| Muse-Glimmer Q4_K_XL | 1470.0 t/s | 1468.0 t/s | flat (no-op) | — |

The existing r483 route still reads the recorded value at its shipped floor (Qwen3.8-27B Q6_K
pp1536 1171 -> 1375 t/s, pp2048 1146 -> 1429 t/s), so the negative result is W1's, not the box's.
W1 also failed its own exit criteria and its source comment quoted the non-existent
"Muse-Glimmer-1.5-30B UD-Q5_K_XL" model.

**Action.**  Nothing entered `patches/`, no block was created or amended, no TODO handle was
taken.  The campaign directory was moved here whole (no stub) and its `wip/CAMPAIGNS.md` row
removed.  Record: `benchmarks/2026-12-23-glimmer-w1-refuted.md`, `WORKLOG.md` 261223.020.
