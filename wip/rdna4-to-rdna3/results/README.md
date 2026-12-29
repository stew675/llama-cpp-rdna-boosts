# rdna4-to-rdna3 — seed measurement logs

Unless noted, on `fingon` (gfx1100, 1x RX 7900 XTX 24 GiB, ROCm 10.2), r690 build `62296b893`, one job at a
time, `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, `-ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`.
Qwen4 model path is the scratch shard symlink pair
`~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`.

| file | arm | notes |
|---|---|---|
| `qwen4-gsq-fingon-baseline.md`, `-qsa3.md`, `-idx4wmma.md`, `-alwaysqsa.md` | first single-run sweep | **superseded** — first run was low on clocks; use the interleaved/deep files below |
| `qwen4-gsq-fingon-ab.md` | base / idx4wmma / qsa3 / base2 / shortcut-off, pp512+pp4096, `-r 2` | early interleaved evidence |
| `qwen4-gsq-fingon-deep.md` | base / qsa3 / scorewmma / qsa3+scorewmma, pp4096/16384/32768, `-r 1` | first QSA3 depth table |
| `qwen4-gsq-fingon-qsa3-64k.md` | base / qsa3 / base / qsa3 at pp4096/16384/32768/65536, `-r 1` | **primary S1 perf evidence**: +6.6 / +9.9 / +8.9 / +8.0 % at 4K/16K/32K/64K |
| `qwen4-gsq-fingon-qsa3-kld.log` | family-switch gate record (without `--allow-control-pass`) | candidate 0.013602 / 94.786 % vs control 0.015607 / 94.449 %, base PPL 5.8650 control 5.8730; notes the §46 calibration |
| `qwen4-gsq-fingon-qsa3-kld-pass.log` | family-switch gate compare with `--allow-control-pass` | **PASS** (same numbers) |
| `qwen4-gsq-fingon-q8idx-patched.md` | patched `k_q8` tree (RDNA3\|\|RDNA4) env off / idxwmma / idxwmma+qsa3 | S2 refutation: flat vs unpatched |
| `qwen4-gsq-fingon-text-base.log`, `-text-qsa3.log` | greedy text, `prompts/prose-rdna-boosts.txt`, `-n 16 --seed 42 --temp 0`, no `-lv` | both `90 chars sha=705847fd24a5` |
| `nemochonk-mxfp4-fingon-baseline.md` | NemoChonk MXFP4, `-ncmoe 40 --host-experts auto -lm dio`, `-p 512 -n 64 -r 1` | pp512 494.96, tg64 36.65 t/s |
| `nemochonk-gsq-fingon-baseline.md` | NemoChonk GSQ-RCO-IQ3_S, same shape | pp512 820.52, tg64 52.20 t/s |
| `glimmer-q4kxl-fingon-baseline.md` | Glimmer 1.5 30B Q4_K_XL, `-p 512,4096 -n 128 -r 2` | pp512 1143.8, pp4096 1148.5, tg128 48.52 t/s |
| `flashnext-gsq-halo-qsa3.md` | Qwen3.8 Flash-Next GSQ-IQ3_XXS on `halo` (gfx1151), QSA3 on vs off, pp4096 | on 791.1 / 794.6 vs off 682.7 / 699.9 t/s (+14..16 %) |

`test-backend-ops -o FLASH_ATTN_QSA` with `GGML_CUDA_QSA3=1` on gfx1100: 53/53 tests passed (recorded in
WORKLOG 261229.015).

The Q8_0-key indexer pilot patch lives at `../patches/2026-12-29-q8-indexer-wmma4.diff`, the Q4KW RDNA4 snapshot
at `../patches/2026-12-29-q4kw-prefill-optin.patch`, and the validated QSA3 RDNA3 default diff at
`../patches/2026-12-29-qsa3-rdna3-default.diff`.
