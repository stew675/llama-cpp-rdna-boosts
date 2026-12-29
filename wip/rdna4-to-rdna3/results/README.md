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
| `qwen4-gsq-fingon-text-base.log`, `-text-qsa3.log` | greedy text, `prompts/prose-rdna-boosts.txt`, `-n 16 --seed 42 --temp 0`, no `-lv` | both `90 chars sha=705847fd24a5` — **corrected**: the `-text-qsa3.log` arm did not have QSA3 enabled; see the r691 logs below |
| `r691-qsa-opmatrix-gfx1100.txt`, `r691-qsa-qsa3-kld-pass.log`, `r691-qsa-multiseq-purity.log` | r691 tree `dc92f5d8` (build `a8e423a6d`) gates | op matrix 53/53; family-switch KLD PASS under `--allow-control-pass` (0.013602/94.786 % vs control 0.015607/94.449 %, base PPL 5.8650) ; multiseq purity 12/12 PASS |
| `r691-text-default.log`, `r691-text-qsa3off.log`, `r691-text-qsa3on-explicit.log`, `r691-text-default-repeat.log`, `r691-text-qsa3off-repeat.log` | r691 greedy text arms (q8_0 KV, `-n 16`) | default and explicit `GGML_CUDA_QSA3=1`: **97 chars `sha=01bd36d716b0`**; `GGML_CUDA_QSA3=0`: **90 chars `sha=705847fd24a5`**; repeats identical |
| `r691-qsa-flip-logprobs.txt` | r691 flip investigation: `/v1/chat/completions` top-logprobs for QSA3=0/1 on the CLI prompt | divergence at token 13 is a 0.141-nat near-tie (`' RD'` vs `' patch'`); token 15 gap 0.0016 nats; VEC `-ub 1024` flips too |
| `r691-validate-set.log` | first candidate-fold `validate-set.sh` (on r690 base, not released) | PASS on provisional tree `dc92f5d8`; superseded by the r691-based fold |
| `r692-qsa-opmatrix-gfx1100.txt`, `r692-qsa-qsa3-kld-pass.log` | candidate build `36f57a32e` (tree `78a5a0f9`, r691 base + I1 fold) gates | op matrix 53/53; family-switch KLD PASS under `--allow-control-pass` (0.013602 / 94.786 % vs control 0.015607 / 94.449 %, base PPL 5.8650) |
| `r692-validate-set.log` | local branch `rdna4-to-rdna3` candidate `validate-set.sh` (r691 base + I1 fold) | **PASS** on candidate tree `78a5a0f9` (87-row numeric register, row `r692-qsa3-rdna3` `exception`) |
| `nemochonk-mxfp4-fingon-baseline.md` | NemoChonk MXFP4, `-ncmoe 40 --host-experts auto -lm dio`, `-p 512 -n 64 -r 1` | pp512 494.96, tg64 36.65 t/s |
| `nemochonk-gsq-fingon-baseline.md` | NemoChonk GSQ-RCO-IQ3_S, same shape | pp512 820.52, tg64 52.20 t/s |
| `glimmer-q4kxl-fingon-baseline.md` | Glimmer 1.5 30B Q4_K_XL, `-p 512,4096 -n 128 -r 2` | pp512 1143.8, pp4096 1148.5, tg128 48.52 t/s |
| `flashnext-gsq-halo-qsa3.md` | Qwen3.8 Flash-Next GSQ-IQ3_XXS on `halo` (gfx1151), QSA3 on vs off, pp4096 | on 791.1 / 794.6 vs off 682.7 / 699.9 t/s (+14..16 %) |
| `r692-routed-exact-iq-gfx11.md` | **I3 pilot record** (folded into block `0016`, shipped in r692): routed exact INT8-WMMA `IQ3_S`/`IQ3_XXS`/`Q2_0`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` on gfx11 (source diff `../patches/2026-12-29-routed-exact-iq-gfx11.diff`) — oracles, census, timings, pool-LIFO fix, residuals | Qwen4 GSQ gfx1100 prefill +2.7..+4.8 %, Flash-Next gfx1151 pp4096 **+15.4..+16.3 %**, KLD 0.000000/100 %, text identical, NemoChonk GSQ host-expert flat |
| `r692-routed-iq-opmatrix-{gfx1100,halo}-<type>.txt` | `test-backend-ops -o MUL_MAT_ID -p type_a=<t>` with `GGML_CUDA_MMB_MIN_T=1` + `GGML_CUDA_MMB_LOG=1` for `iq3_s`/`iq3_xxs`/`q2_0`/`iq2_s`/`iq2_xs`/`iq2_xxs` on both boxes | all pass (27/14/79/14/19/88), new kernels fire in the `MMB_ROUTED_EXACT_CENSUS` |
| `r692-routed-iq-qwen4-kld.meta`, `r692-routed-iq-flashnext-kld.meta` | prefill-logit gate base metadata (all six switches OFF = stock MMQ arm) for the I3 pilot KLD points | Qwen4 gfx1100 base PPL 5.8642 (candidate `-0.000010 / 100.000 %`), Flash-Next gfx1151 base PPL 3.5218 (candidate `-0.000000 / 100.000 %`) |

`test-backend-ops -o FLASH_ATTN_QSA` with `GGML_CUDA_QSA3=1` on gfx1100: 53/53 tests passed (recorded in
WORKLOG 261229.015).

The Q8_0-key indexer pilot patch lives at `../patches/2026-12-29-q8-indexer-wmma4.diff`, the Q4KW RDNA4 snapshot
at `../patches/2026-12-29-q4kw-prefill-optin.patch`, and the QSA3 RDNA3 source diffs at
`../patches/2026-12-29-qsa3-rdna3-default.diff` / `...-folded.diff` (both QSA3 and the I3 IQ/Q2_0 work are folded
and shipped in `v20-96585a55b-r692`; the release `patches/` are the source of truth).
