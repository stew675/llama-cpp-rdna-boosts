# PR #679 resolution -- RDNA4 4-head lightning-indexer kernels and Q8_0 KV/indexer decode paths (r680, 2026-12-28)

**Outcome:** accepted and integrated into existing blocks `0000` (FA tile sparse loader + op matrix) and `0012`
(RDNA4 indexer kernels, NemoChonk Q8_0 indexer/attention routing, helper declaration).  No block added, renumbered
or retired; no CLI option or `#define` added.  The PR branch was merged into `main` (`6112f8f5`) for the formal
merged-PR acknowledgement, then adapted and folded; the submission directory moved whole here (no stub).

## What the PR proposed and what was adapted

Three patches on r674:
- **0001** adds two RDNA4 arms (`qsa_indexer_gfx12_batch` keeps key tiles in registers across token tiles;
  `qsa_indexer_gfx12_pack` holds 4 tokens x 4 heads in one WMMA tile below 17 tokens, 128-bit loads/stores,
  `TH_STORE_RT_NT` score store) replacing `qsa_indexer_wmma16_keyreg` on gfx12.  Bit-identical on F16/F32 keys;
  integrated unchanged in block `0012`.
- **0002** lets the sparse tile FA kernel read Q8_0 K/V rows of the raw cache at decode/verify width on RDNA4
  (`use_rows` in `flash_attn_tile_load_tile_native`, `Q->ne[1] <= 8`, `GGML_CUDA_FA_TILE_Q8_SPARSE=0` dense) and
  adds 72 FLASH_ATTN_EXT cases.  Integrated in blocks `0000` (kernel/test) and `0012` (graph routing), with the
  graph helper using `llama_hint_device_rdna4(model.dev_layer(il))` instead of the scheduler's first device.
- **0003** puts Q8_0 indexer keys on the 4-head WMMA kernel on RDNA4 and disables the fused filtered op for Q8_0
  keys at **all** widths.  **Adaptation:** the dense Q8_0 path applies at decode/verify width (`tokens <= 8`) only;
  prefill keeps the fused filtered op.  The PR's prefill half materialised a dense `[n_kv, tokens]` score matrix:
  measured **+1.7 GiB** peak VRAM at `-ub 1024` (2x R9700 262144-context Q8_0 KV peak 29697 -> 31400 MiB) and a
  hard **OOM at startup with `-ub 2048`** (MTP draft compute buffer 883 MiB failed on device 1), while the PR's own
  table reported no prefill speed change.  Prefill dense WMMA measured +4.2 % at 131K here, not worth an OOM.
  The `LLAMA_NEMOCHONK_FILTERED_INDEXER=1` overload was dropped: `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` (or the
  existing `GGML_CUDA_LIGHTNING_INDEXER4_GFX1201=0`) restores the filtered/generic path cleanly.

## Independent assessment (gfx1201, ROCm 10.2)

- **0001 bit-identity:** lix harness 110/110 F16/F32 hashes identical to r679; Q8 hashes match the PR log.  F16
  KLD two-build A/B on Nano Q8_K_XL (`--ctx 4096 --chunks 1`, `-ncmoe 40 -lme mirror`, pins): **0.000000 / 100.000 %**
  at `-ub 1024` (base PPL 7.2096) and `-ub 16` (-0.000001 / 100.000 %).  F16 KV 131K prefill 2851 -> 3002 t/s
  (+5.3 %), 32K 3850 -> 3892 (+1.1 %), decode flat (111.8 vs 112.8 t/s, identical acceptance).
- **0002 + 0003 (Q8_0 KV), Nano UD-Q4_K_XL 2x R9700 `-sm tensor -c 262144 -np 4 -kvu -ub 1024` MTP-3:**
  131K prefill 2851 -> 2984 t/s; decode 95.8 -> 108.9 t/s, ms/step 28.14 -> 24.37 (-13.4 %); 32K decode
  106.3 -> 114.0 t/s, ms/step 23.44 -> 21.84 (-6.8 %).  Isolated: `FA_TILE_Q8_SPARSE=0` 26.28 ms/step and
  `LIGHTNING_INDEXER4_Q8=0` 26.63 ms/step at 131K (both switches off 27.48), so both mechanisms contribute.
- **Adapted build (`tokens <= 8`):** prefill stays baseline (2844 vs 2851 at 131K; 3868 vs 3883 at 32K), VRAM
  returns to baseline (29682/30129 MiB at 131K; 30010/30270 MiB at `-ub 2048`, which now loads), decode keeps the
  win (116.4 t/s / 24.88 ms/step at 131K; 111.3 t/s / 22.29 ms/step at 32K).

## Numeric points and gates

- `r680-rdna4-indexer-kernels` (`exact`): F16 two-build KLD 0.000000 / 100.000 % (ub1024 ub16).
- `r680-q8-sparse-tile` (`family-switch`): `gate-prefill-logits.sh --record --ab "GGML_CUDA_FA_TILE_Q8_SPARSE=0"
  --family-switch --ub 8 --control-ub 4 --kv q8_0 --ctx 4096 --chunks 1` on Nano Q8_K_XL: base PPL 7.2090,
  control PPL 7.2101, candidate **0.000569 / 99.218 %** (control 0.000620 / 98.779 %), PASS.
- `r680-q8-wmma-indexer` (`family-switch`): `--record --ab "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0" --family-switch
  --ub 4 --control-ub 2 --kv q8_0 --ctx 4096 --chunks 1`: base/control PPL 7.2181, candidate **0.000447 /
  99.072 %** (control -0.000000 / 99.951 %), PASS.
- `test-backend-ops -o LIGHTNING_INDEXER` **374/374**, `-o FLASH_ATTN_EXT` **8167/8167** (72 new Q8_0 sparse cases).
- `scripts/gate-nemochonk-decode.sh` (gate 91) extended and **PASS** (37 checks: r667 filtered decode-indexer
  census pinned behind `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`, RDNA4 default Q8_0 WMMA no decode-indexer census,
  Q8_0 sparse-FA census default vs `GGML_CUDA_FA_TILE_Q8_SPARSE=0`, all existing 8K/131K/F16 anchors unchanged).
- `scripts/gate-spec-purity.sh --no-probe` **PASS** (q8_0/bf16 3-device tensor plain == draft-mtp + four axes).
- Whole-set build, validate-set, coherence and cross-arch builds recorded in `WORKLOG.md` 261228.008/009.
