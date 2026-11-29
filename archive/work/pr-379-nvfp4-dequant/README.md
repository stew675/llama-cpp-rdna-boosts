# PR #379 — the NVFP4 MMB dequant with the E2M1 table in registers, and its block prefetched in `load_regs`

**Promoted into block 06 at r382** (`WORKLOG.md` 261129.012).  This directory is the assessment record: the
harness the PR's claims were re-run with, and the numbers.  The code itself is not here — it ships in
`patches/0006-*.patch`, and the block's own note (`patches/README.md`, block 06, the r382 amendment) is the
reference for what it does.  The kill switch is `GGML_CUDA_MMB_FP4_PERM=0` (`DIAGNOSTIC.md` 10.3).

Thanks to `@briansp2020` (sponsor of PR #379), who also supplied the exactness argument; the checks below
re-derive it independently rather than taking it.

## What is here

* `microtest.cpp` — the exactness harness (the only thing that proves the two patches are bit-identical)
* `ab-bench.sh`, `text-arm.sh`, `mtp-4axis.sh`, `mtp-text.sh` — the gfx1201 arms
* `fingon-run.sh` / `fingon2.sh` (gfx1100) and `halo-run.sh` / `halo2.sh` (gfx1151) — the two default-on rows
* `logs/` — the `llama-bench` rows, the KLD point and the MTP summaries
* `contributor/` — **the contributor's own tree exactly as it arrived in PR #379** (`README.md`, the two
  `.patch` files, `logs/`), moved out of `wip/` untouched when the PR was merged

## What was asked, and what was found

| claim | verdict |
|---|---|
| the register E2M1 table equals `kvalues_fp4` | **holds** — all 16^4 nibble combinations, gfx1201 / gfx1100 / gfx1151 |
| `mmb_pack2_exact` equals `mmb_pack2` (the rounding adds are a no-op) | **holds** — 256 scale codes x 256 value pairs, all three arches |
| the branchless UE4M3 equals `ggml_cuda_ue4m3_to_fp32` | **holds** — all 256 codes bit for bit against the *software* branch HIP/RDNA compiles |
| bit-identical end to end | **holds** — prefill-logit KLD `-0.000000 / 100.000 %` over the two arms, and identical same-seed text with 3 repeats per side |
| decode is not touched | **holds** — `mmb_min_t` = 512; `tg128` 11.30 +- 0.00 in both arms on gfx1151 |
| RDNA4 is unchanged by default | **holds** — RDNA4's weight-type mask excludes `nvfp4`; `MMB_DENSE` prints no `nvfp4` line, and pp/tg are noise-identical |
| +13..26 % prefill where it is reachable | **holds on three arches** (see below) |
| 8-9 more VGPRs on the large tiles, none on the small, no spills | **directionally right, not reproduced exactly on gfx1201/ROCm 10.2** — only the RDNA4 256x128 dense tile moves (241 -> 247); every other NVFP4 instantiation is unchanged; no new spills |

## Measurements (27B NVFP4 (Q8_0 ftype), 1 GPU, `llama-bench -fa 1 -ub 512 -ctk/-ctv q8_0 -r 3`)

| platform | NVFP4 takes MMB by default? | pp512 old -> new | pp2048 old -> new |
|---|---|---:|---:|
| gfx1201 (R9700), **forced** (`MMB_TYPES=nvfp4 MMB_DENSE_TYPES=nvfp4`) | no | 1150.63 -> 1348.30 (+17.2 %) | 1144.85 -> 1336.76 (+16.8 %) |
| gfx1100 (`fingon`, 7900 XTX) | yes | 1117.40 -> 1266.15 (+13.3 %) | 1052.29 -> 1180.27 (+12.2 %) |
| gfx1151 (`halo`, Strix Halo) | yes | 473.97 -> 559.58 (+18.1 %) | 477.08 -> 544.49 (+14.1 %) |

The kill-switch arm on gfx1201 reads 1145.56 / 1135.04, i.e. the old code's rate, so the restructuring is free
when it is off.  `logs/bench-*.log` has the `llama-bench` rows, `logs/kld-mmb-vs-mmq.log` the family-switch point
below, `logs/mtp-*-summary.log` the MTP four-axis arms.

## Re-running it

```sh
# the exactness harness (any of the three arches; ~20 s to compile, 2 s to run)
/opt/rocm-10.2.0-gfx120X/lib/llvm/bin/clang++ -x hip --offload-arch=gfx1201 -O3 -o microtest microtest.cpp
HIP_VISIBLE_DEVICES=0 ./microtest             # prints "MICROTEST: all claims hold"

# the prefill A/B (needs the stock and patched builds side by side, see ab-bench.sh's $B)
bash ab-bench.sh                              # gfx1201: stock/patched x forced/fallback/default
bash text-arm.sh                              # the same-seed text arm, 3 repeats per side
bash mtp-4axis.sh ; bash mtp-text.sh          # the MTP four-axis acceptance + clean-text arms
bash fingon-run.sh / fingon2.sh / halo-run.sh / halo2.sh   # the gfx1100 / gfx1151 rows (run there)
```

`ab-bench.sh` and the fingon/halo scripts assume the build pairs they name (`build-rocm/bin-r381` kept from the
previous release, `build-rocm/bin` at the candidate); the paths are the ones the session used.

## The one thing not taken

With the patch, the NVFP4 MMB arm beats RDNA4's default MMQ on this model (pp512 1348 vs 1140, +18 %) and the
family-switch point is inside the absolute limits — mean KLD **0.000523 / same-top-p 98.980 %**, versus the
same-kernel `-ub 256` control's **0.000545 / 98.873 %**.  So adding `nvfp4` to RDNA4's weight-type mask is a
measured candidate.  It moves RDNA4's default output for every NVFP4 model, so it is a per-type mask decision and
was **not** taken with this release.
