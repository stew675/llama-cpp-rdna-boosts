# r692 — I5: NemoChonk sparse attention + derived-mask indexer on gfx11 (RDNA3 / RDNA3.5)

Date: 2026-12-29 (session 5). Delivery tree: `v20-96585a55b-r692` (tree
`527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`, base `96585a55b`).
Experimental builds: clean r692 + the campaign diff on `fingon` (gfx1100, RX 7900 XTX 24 GiB)
and `halo` (gfx1151, Radeon 8060S, 123 GiB unified).  **Experimental only:** all patches are
campaign backups under [`../patches/`](../patches/README.md); nothing is folded into the delivery,
committed, pushed, tagged or released, and no new env / option / block / TODO handle was created.
After the experiments both boxes were restored to clean r692 `e0e7ee1df` and rebuilt.

## Patches (all against clean r692; sha256)

| file | what | status |
|---|---|---|
| `2026-12-29-i5-direct-sparse-prefill-rdna3.diff` | **A: direct sparse prefill** on AMD WMMA (RDNA3 + RDNA4): the graph's `direct_sparse` arch check and `fattn.cu`'s head-256 `ncols1=8/ncols2=8` sparse MMA admission / chooser preference accept `gfx>=0x1100` (RDNA3/3.5) as well as RDNA4 | **recommended candidate**, validated both boxes; sha256 `7cb8d15b9aa0d86a9ad73b50520f2a38735eb25868773568cc2ca836aacd8a1a` |
| `2026-12-29-i5-derived-indexer-rdna3.diff` | **B: derived-mask + dense-parts prefill indexer** on gfx11: `qsa_indexer_wmma16_keyreg<block_q8_0>` accepts the derived kq state (`cell_pos`/`tok_lo`/`tok_hi`) instead of the packed mask; `supports_indexer4` admits derived on RDNA3 and Q8_0 keys on RDNA3 (opt-in `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` still gates RDNA3_0); `nemochonk.cpp` `dense_parts` / `q8_dense` admit RDNA3 (RDNA3_0 needs the existing opt-in) | **recommended candidate**, validated both boxes (RDNA3_5 default-on via the existing indexer4 enablement); sha256 `add6f7999efae77ce211ed51a76bbf7e9ee6b67c14145e0cffa9d9160def4015` |
| `2026-12-29-i5-direct-sparse-and-derived-indexer-rdna3.diff` | recommended combination **A + B** (applies cleanly to r692) | sha256 `84dfdde85dfe3cdb446069139ce0d36237e51a2c1a3f631bab0569534da931bc` |
| `2026-12-29-i5-q8-sparse-decode-rdna3.diff` | **C: Q8_0 sparse-tile decode** on RDNA3 (graph `tile_q8_sparse`, tile `use_sparse`, `gqa_min` admit RDNA3); applies on top of A (shares the RDNA3 arch helper) | **experimental / NOT recommended** — marginal win (+0.6 % at 32K, flat 8K), decode-width family-switch KLD gate FAILED (see below); sha256 `21bfe004dbaaf1c6ce5176f6e473b44ce3a190be75346131237c4e8c15f793ee` |
| `2026-12-29-i5-all-rdna3.diff` | A + C + B (the full tree used for combined halo checks) | sha256 `16c6ab67dc446cc5249ea63e35c9883f32d5cd5b9ebaf51649390afcba50e314` |

No arithmetic is changed on RDNA4: the arch predicates only admit RDNA3/3.5 and the derived-mask
branch is taken only when the packed mask is absent.  Existing kill switches, no new env:
`LLAMA_NEMOCHONK_SPARSE_ATTN=0` (dense top-k mask fallback), `GGML_CUDA_FA_TILE_Q8_SPARSE=0`
(row-list decode fallback), `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` and
`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0`.

## A — direct sparse prefill

Graph side (`src/llama-graph.cpp`): `direct_sparse` (head 256, GQA-8 fold `ncols1=ncols2=8`,
prefill width, no ALiBi/softcap, >=4096 cells) now accepts RDNA3/RDNA3.5 (`gfx >= 0x1100`) as
well as RDNA4.  Backend side (`ggml/src/ggml-cuda/fattn.cu`): `shall_use_sparse` and the
`get_best_fattn_kernel` preference accept AMD WMMA on RDNA3/3.5 for the same head-256 prefill
shape.  The head-256 GQA-16 prefill MMA kernel/sparse gather already existed and compiles on gfx11;
the decode/verify band stays dense width-pure.

* **Census (`LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1`, 8K prompt, GSQ)** — default:
  `sparse FA census: n_kv=8448 n_tokens=8188 top_k=2048 n_kv_max=8448 ncols1=8 ncols2=8 lists=1024
  union_total=3072446 union_mean=3000.4 ... mask=0.0 MiB derived=1` (fingon) and
  `union_total=3072317 ... mask=0.0 MiB derived=1` (halo); `LLAMA_NEMOCHONK_SPARSE_ATTN=0` logs no
  sparse census (dense top-k mask path).  Logs
  `r692-i5-direct-sparse-fingon-{on,off}.log`, `r692-i5-halo-{census,text}-{on,off}.log`.
* **Greedy text (no `-lv`)** — identical on/off: 8K prompt `-n 16` fingon `85 chars
  sha=6d9bca79be09`, halo `84 chars sha=ed881badde75`; campaign prose anchor `-n 16` unchanged
  (NemoChonk GSQ/MXFP4 fingon `86 chars sha=03538c6bf922`, GSQ halo `03538c6bf922`; Qwen4 fingon
  `97 chars sha=01bd36d716b0`, halo `90 chars sha=705847fd24a5`; Flash-Next halo `82 chars
  sha=7a8734a9f1a6`).
* **Prefill-logit family switch (`--ab "LLAMA_NEMOCHONK_SPARSE_ATTN=0"`, ctx 8192, chunks 1, ub
  1024, q8_0, GSQ)** — PASS:
  * fingon (host-expert shape): candidate **0.001271 mean KLD / 98.364 % same-top-p** vs same-kernel
    `-ub 256` control **0.001412 / 98.413 %** (base PPL 6.7986, control 6.7970) — within the absolute
    limits; logs `r692-i5-direct-sparse-kld-8192-fingon.log` + `.meta`.
  * halo (GPU-resident): candidate **0.001345 / 98.266 %** vs control **0.001377 / 98.242 %** (base
    PPL 6.7867); logs `r692-i5-direct-sparse-kld-8192-halo.log` + `.meta`.
  * halo combined A+B: candidate **0.001282 / 98.486 %** vs control **0.001377 / 98.242 %** (base PPL
    6.7867), PASS; `r692-i5-combined-kld-8192-halo.log` + `.meta`.
* **Performance** (`llama-bench`, `-fa on -ctk/-ctv q8_0 -b 2048 -ub 2048 -n 0 -r 1`, 2 interleaved
  rounds; default vs `SPARSE_ATTN=0`):

| model (box) | pp8192 | pp16384 | pp32768 |
|---|---:|---:|---:|
| NemoChonk GSQ (`halo`, GPU-resident) | 925 / 844 + 928 / 850 → **+9.3..+11.1 %** | 855 / 683 + 853 / 686 → **+24.3..+25.6 %** | 789 / 512 + 788 / 512 → **+53.8..+54.1 %** |
| NemoChonk MXFP4 (`halo`, GPU-resident) | 1020 / 919 + 1012 / 922 → **+9.7..+10.9 %** | 930 / 727 + 929 / 720 → **+27.9..+29.1 %** | 850 / 538 + 854 / 537 → **+58.0..+59.0 %** |
| NemoChonk GSQ (`fingon`, host experts `-ncmoe 40 --host-experts auto -lm dio`) | 1868 / 1814 + 1869 / 1814 → **+2.9..+3.0 %** | 1739 / 1550 + 1744 / 1548 → **+12.2..+12.7 %** | 1620 / 1223 + 1623 / 1221 → **+32.6..+32.9 %** |

  Combined A+B halo GSQ (1 round, default vs `SPARSE_ATTN=0`): pp8192 935.07 vs 842.20 (+11.0 %),
  pp16384 863.96 vs 682.75 (+26.5 %), pp32768 805.69 vs 509.55 (+58.1 %).  Logs
  `r692-i5-halo-bench-{gsq,mxfp4}-r{1,2}-{default,off}.log`,
  `r692-i5-direct-sparse-bench-fingon-r{1,2}-{default,off}.log`,
  `r692-i5-halo-combined-bench-{default,off}.log`.
* Decode is unchanged (direct sparse is prefill width only).

## B — derived-mask + dense-parts prefill indexer

`ggml/src/ggml-cuda/lightning-indexer.cu`: the gfx11 WMMA4 keyreg kernel gained the derived kq
visibility branch (`cell_pos` / `tok_lo` / `tok_hi`, -INF for invisible cells) alongside the packed
mask path; `supports_indexer4` admits the derived form on RDNA3/3.5 and Q8_0 keys on RDNA3
(previously both RDNA4-only).  `src/models/nemochonk.cpp`: the `dense_parts` prefill probe and
`q8_dense` admit RDNA3/RDNA3.5 (`gfx >= 0x1100`); the decay-band `q8_dense` path is still
RDNA4-only.  On **RDNA3.5** (`halo`) this becomes default-on because the WMMA4 indexer is already
default-enabled there; on **RDNA3.0** (`fingon`) it stays behind the existing opt-in
`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1` (the gfx1100 WMMA4 indexer default is an I2 decision, not
changed here).

* **Census (`LLAMA_NC_TP_CENSUS=1`, 8K prompt)**: with the entry enabled,
  `NemoChonk indexer prefill: derived=1 tokens=8192 devs=1 split=0 rows_max=512 parts=16` fires on
  both boxes (fingon with `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1`, halo by default); with the
  entry disabled (`GFX1100=0` on fingon, `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` on halo) no indexer
  prefill line is logged (filtered/streamed path).  Logs
  `r692-i5-dense-parts-census-fingon-{on,off}.log`, `r692-i5-halo-dense-parts-census-{on,off}.log`.
* **Greedy text**: identical on/off (8K prompt `-n 16`: fingon `6d9bca79be09`, halo
  `6d9bca79be09`); Qwen4 gfx1100 with `GFX1100=1` still `97 chars sha=01bd36d716b0`; Qwen4 halo
  `705847fd24a5` and Flash-Next halo `7a8734a9f1a6` unchanged both ways.  Logs
  `r692-i5-dense-parts-text-fingon-{on,off}.log`, `r692-i5-halo-dense-parts-text-{on,off}.log`,
  `r692-i5-qwen4-idx4-fingon-{default,on}.log`, `r692-i5-halo-qwen4-text-{default,off}.log`,
  `r692-i5-halo-flashnext-text-{default,off}.log`.
* **Prefill-logit family switch** (ctx 8192, chunks 1, ub 1024, q8_0, GSQ):
  * fingon (host-expert), base `GFX1100=0` vs candidate `GFX1100=1`: candidate **0.000583 / 98.828 %**
    vs control **0.001385 / 98.364 %** (base PPL 6.7924); PASS.  Log
    `r692-i5-dense-parts-kld-fingon.log` + `.meta`.
  * halo (GPU-resident), base `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` vs default: candidate
    **0.001320 / 98.559 %** vs control **0.001374 / 98.242 %** (base PPL 6.7894); PASS.  Log
    `r692-i5-dense-parts-kld-halo.log` + `.meta`.
* **Performance** (2 interleaved rounds, `-b 2048 -ub 2048 -p 8192,16384,32768 -n 0 -r 1`):
  * fingon GSQ host-expert (`GFX1100=1` vs `=0`): pp8192 +0.3..0.6 %, pp16384 +0.5..1.2 %, pp32768
    +1.8..2.0 %.  Logs `r692-i5-dense-parts-bench-fingon-r{1,2}-{on,off}.log`.
  * halo GSQ GPU-resident (default vs `INDEXER4_Q8=0`): pp8192 +1.0..1.2 %, pp16384 +1.0..1.3 %,
    pp32768 +2.2..2.8 %.  Logs `r692-i5-halo-dense-parts-bench-gsq-r{1,2}-{on,off}.log`.
* **Op matrix**: `test-backend-ops -o LIGHTNING_INDEXER` **373/373** (fingon) and **374/374**
  (halo); `-o FLASH_ATTN_EXT` **8129/8129** on both boxes.  Files
  `r692-i5-lightning-indexer-opmatrix-{fingon,halo}.txt`,
  `r692-i5-flash-attn-opmatrix-{fingon,halo}.txt`.
* **Shared code / hygiene**: `check-shlib-symbols.sh` 16/16 on both boxes; GPU kernel journals clean
  (`check-gpu-faults.sh`).

## C — Q8_0 sparse-tile decode (experimental, not promoted)

`fattn-tile.cuh` admits the Q8_0 sparse-tile decode at `Q <= 8` on RDNA3/3.5;
`llama-graph.cpp` `llama_nemochonk_tile_q8_sparse` and `fattn.cu` `gqa_min` admit RDNA3; the
decode-band graph then builds the dense top-k mask and the tile kernel gathers the top-k rows
instead of the row-list (`kv_rows` + compact mask) MMA form used by r667 on RDNA3.

* **Census**: decode-width `sparse FA census: n_kv=8448 n_tokens=1 top_k=2048 n_kv_max=2048
  ncols1=1 ncols2=8 lists=1 union_total=2048 ... mask=0.0 MiB derived=0` fires by default on both
  boxes (fingon `r692-i5-q8tile-decode-census-fingon-default.log`, halo
  `r692-i5-halo-q8tile-census-default.log`) and is absent with `GGML_CUDA_FA_TILE_Q8_SPARSE=0`.
* **Greedy text moved at 8K prompt `-n 64`** (family switch): fingon default `328 chars
  sha=16cfe97ecb2b` vs off `329 chars sha=62677d9b0673`; halo `325 chars sha=615ef25df2bd` vs
  `312 chars sha=569a10d7083e` (anchors at the standard prose `-n 16` are unchanged).
* **Decode-width family-switch KLD — FAIL** (halo, GSQ, ctx 4096 chunks 1 `-ub 8`, control
  `-ub 7`, base `GGML_CUDA_FA_TILE_Q8_SPARSE=0`): candidate **0.001494 mean KLD / 97.997 %
  same-top-p** vs same-kernel control **0.001703 / 98.095 %**.  The absolute same-top-p floor
  (98.0 %) is missed by 0.003 % and the candidate is slightly worse than the control on top-p
  (better on KLD).  Log `r692-i5-q8tile-decode-kld-halo.log` + `.meta`.  (gfx1100 not KLD-tested:
  the halo gate already failed and the perf win is marginal.)
* **Performance** (halo GSQ GPU-resident, `-p 0 -d <depth> -n <tokens> -r 1`, 2 interleaved rounds):
  `tg512 @ d8192` 41.97/41.99 vs 41.92/41.93 (**flat, +0.14 %**); `tg256 @ d32768` 41.57/41.58 vs
  41.34/41.26 (**+0.56..+0.77 %**).  Logs `r692-i5-halo-q8tile-bench-gsq-r{1,2}-{default,off}.log`,
  `r692-i5-halo-q8tile-bench32k-gsq-r{1,2}-{default,off}.log`.

**Decision:** keep A and B as the I5 fold candidate (recommended combination patch
`2026-12-29-i5-direct-sparse-and-derived-indexer-rdna3.diff`); C is backed up as an instrument only
— marginal decode win and a red decode-width fidelity gate.

## Residuals / open questions

* Folding any patch into delivery `patches/` is a maintainer decision (no delivery block/release/
  commit touched this session).
* B's RDNA3_0 default: on gfx1100 NemoChonk derived-indexer dense-parts needs the existing opt-in
  `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1`.  Flipping that default (also Qwen4's F16 WMMA4 indexer
  path on gfx1100) is the separate I2 indexer-policy decision; the measured NemoChonk gain there is
  +0.3..2.0 % prefill and Qwen4 was flat in the S2 pilot, with Qwen4 text/KLD still needing a
  dedicated check if the default is flipped.
* Halo's `q8_dense` decode/verify-band indexer remains filtered (RDNA4-only), as before; porting
  that decode indexer to RDNA3_5 is an open I2/I5 item.
* Direct sparse prefill requires `n_kv >= max(4096, 2*top_k)` (2048 top-k => 4096), so shorter
  prompts continue on the dense top-k mask path; sparse thresholds/tuning at intermediate depths
  (e.g. 4K..8K) were not retuned here.
* NemoChonk MXFP4/GSQ were the only I5 models measured; Flash-Next/Qwen4 cross-family anchors were
  re-checked unchanged, but no Qwen4/Flash-Next sparse-attention arm exists (they do not use this
  top-k path).
