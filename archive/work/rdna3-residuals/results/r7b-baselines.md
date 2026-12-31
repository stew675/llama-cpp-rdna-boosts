# R7b — baseline/census harness + fresh halo baselines — CLOSED 2026-12-30

**Harness:** `archive/work/rdna3-residuals/harness/baseline-census.sh` (+ `README.md` usage/packs).  Campaign-side
only — not in `scripts/`, not in `patches/`, not applied by any release.  For one model pack on the box it
runs on it records: box/arch/served-device count, build id, release/tree, model path/size; prompt
(`prompts/prose-rdna-boosts.txt`) bytes/sha256 and the pins (`HIP_VISIBLE_DEVICES`,
`ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`); the **greedy text anchor** (`-f
prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`, q8_0 KV, `-b 2048 -ub 512`, no `-lv`, through
`scripts/extract-generated.py`); a **mechanism census** arm (`-p "The capital of France is" -n 4 -lv 4`,
`GGML_CUDA_MMB_LOG=1 GGML_CUDA_CONV_DEBUG=1 GGML_CUDA_Q4KW_CENSUS=1`, known census lines grep-listed); and a
short **llama-bench** baseline (`-p 512 -n 64 -r 2`, exclusive).

**Fresh baselines captured on both boxes, r707 tree `1174918da9fd52e1664c9b64548d4e37985e3d44`, build
`b13762-41c967993`** — full records `r7b-baselines-halo.txt` and `r7b-baselines-fingon.txt` (each has the
census lines too):

| pack | box | text anchor (prose, n16) | pp512 t/s | tg64 t/s |
|---|---|---|---:|---:|
| Qwen4-35B-A3B GSQ-RCO-IQ3_S | halo gfx1151 | 90 chars `705847fd24a5` | 790.46 | 55.80 |
| Qwen4-35B-A3B GSQ-RCO-IQ3_S | fingon gfx1100 | 101 chars `0c2176f046ff` | 2579.73 | 145.03 |
| Glimmer 1.5 30B UD-Q4_K_XL | halo | 65 chars `ffae1bf513fd` | 488.50 | 14.17 |
| Glimmer 1.5 30B UD-Q4_K_XL | fingon | 65 chars `ffae1bf513fd` | 1144.18 | 48.32 |
| Flash-Next GSQ-IQ3_XXS | halo (`-ot per_layer_token_embd.*=CPU`) | 82 chars `7a8734a9f1a6` | 550.36 | 32.71 |
| Flash-Next GSQ-IQ3_XXS | fingon (`-ncmoe 48 -ot PLE --load-mode dio --lazy-mode on`) | 82 chars `7a8734a9f1a6` | 262.47 | 46.62 |
| NemoChonk GSQ-RCO-IQ3_S | halo (GPU-resident) | 82 chars `5c2362c3baa6` | 984.46 | 48.39 |
| NemoChonk MXFP4 | fingon (`-ncmoe 40 --host-experts auto -lm dio`) | 86 chars `03538c6bf922` | 545.26 | 39.87 |

Every anchor reproduces the parent campaign's recorded value for its box (Qwen4 GSQ halo
`705847fd24a5` / fingon `0c2176f046ff`, Glimmer `ffae1bf513fd`, Flash-Next `7a8734a9f1a6`, NemoChonk GSQ
halo `5c2362c3baa6`, NemoChonk MXFP4 fingon `03538c6bf922`) — the harness is consistent with the ad-hoc
arms it replaces.  All four packs ran with rc 0 on both boxes; censuses show `MMB_CFG`, `GDN_CONV_DIRECT`,
`PLE_CONV_DIRECT`, `MMB_ROUTED_EXACT_CENSUS` (NemoChonk/halo), etc. in the `.txt` records.  Fingon's
Flash-Next arm is the I9 load shape (`-ncmoe 48 --load-mode dio --lazy-mode on`, 70.62 GiB), which works on
the 64 GiB box.

Note for future timings: both boxes wake in a low clock state; use a warm-up (and `llama-bench` reports
± 0.00 at `-r 1`, so use `-r 2` as the harness does) before comparing arms — the `halo` clocks were seen at
600 MHz cold -> 2488 MHz after a pp4096 warm-up, which made a 3-pair comparison swing by ~2x.
