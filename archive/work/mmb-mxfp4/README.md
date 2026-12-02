# PR #395 — the MXFP4 MMB dequant with the E2M1 table in registers

**Promoted into block `0006` at r409** (`WORKLOG.md` 261202.012).  This directory is the assessment record: the
harness the PR's claims were re-run with, the numbers, and the raw logs.  The code itself is not here — it ships in
`patches/0006-*.patch` (with the hunks that belong to `0012`/`0016`'s own lines in those blocks), and
`patches/README.md`'s block `0006` note is the reference for what it does.  The kill switch is
`GGML_CUDA_MMB_FP4_PERM=0` (`DIAGNOSTIC.md` 10.3) — the same one r382 added for NVFP4.

Thanks to `@briansp2020` (PR #395), who supplied the exactness argument as well as the patch; the checks below
re-derive it independently on the release tree rather than taking the numbers from the PR's own branches.

## What is here

* `microtest/mxfp4-microtest.cpp` — the exactness harness (the only thing that *proves* the two arms are
  bit-identical).  Built from the delivered code copied verbatim on the reference side (`mmb_dq_row_mxfp4`,
  `mmb_pack2`, `kvalues_mxfp4`) and the PR's on the candidate side (`mmb_dq_row_mxfp4_perm`, `mmb_fp4_lut4`,
  `mmb_pack2_exact`), so it also checks the PR's *reading* of the delivered code.
* `microtest/microtest-gfx1201|gfx1100|gfx1151.txt` — its output on the three arches.
* `bench/bench-gfx1201.txt` (forced: dense + gpt-oss routed), `bench-gfx1151.txt`, `bench-gfx1100.txt` (both in the
  arch's own **default** env, where MXFP4 really does take MMB) — the record round, two readings per arm.
* `census/census-gfx1201-{default,new,old}.txt` — the reach claim and the non-vacuity check (`GGML_CUDA_MMB_LOG=1`).
* `text/` — the same-seed text arms: `text/mx-*` (gfx1201: r408 / new / old, forced and default, with and without
  the `ROCBLAS_USE_HIPBLASLT` pin), `text/gfx1151-t-*` and `text/gfx1100-t-*` (3 repeats per side, default env).
* `contributor/` — **the contributor's own tree exactly as it arrived in PR #395** (`README.md`, the `.patch`,
  `logs/`), moved out of `wip/` untouched when the PR was merged.

## What was asked, and what was found

| claim | verdict |
|---|---|
| the register E2M1 table equals `kvalues_mxfp4` | **holds** — all 16^4 nibble combinations, gfx1201 / gfx1100 / gfx1151 |
| `mmb_pack2_exact` equals `mmb_pack2` for an E8M0 x E2M1 product | **holds** — all **256 E8M0 codes x 256 value pairs**, all three arches, *including* the fp32-subnormal products at `e = 0/1` and the `inf`/NaN edges at `e = 255` |
| bit-identical end to end | **holds** — prefill-logit KLD **0.000000 / 100.000 %** over the two arms, and identical same-seed text (3 repeats per side on gfx1151/gfx1100, 2 on gfx1201) |
| the old code kept under a separate template value | **holds** — `WTYPE 20`, not a new weight format; `GGML_CUDA_MMB_FP4_PERM=0` selects it at all **seven** MXFP4 dispatch sites (audited: the only `WTYPE`-keyed decisions that needed 20 are the two `wrow_bytes` chains, the `tile_gemm`/`tile_gemm_glu` dispatch and the launch sites; `load_regs` needs nothing because `WTYPE >= 6` is the no-prefetch arm) |
| RDNA4 is unchanged by default | **holds** — 0 `type=mxfp4` MMB launches in the default arm, text and rates identical |
| "+4.4 % dense on gfx1100, +8.7..10 % routed on R9700" | **direction reproduced on the release tree** (their model and their r368 branch differ; see the tables) |
| decode is not touched | **holds** — `mmb_min_t` = 512, so MMB never sees a decode batch |

One claim in the PR's prose was **not** reproduced as written, and that is a *good* outcome for it: the r382
`INVARIANTS.md` entry said an `E8M0 x E2M1` pair packed this way "must keep the rounding pack".  It does not have
to — an E8M0 scale has no significand at all — and that entry is corrected in place at r409 with the exhaustive
check behind it.

## Measurements (1 GPU, `llama-bench -fa 1 -ub 512 -r 3`; old = `GGML_CUDA_MMB_FP4_PERM=0`)

Model: `Qwen3.5-4B-FFN(mxfp4)` — a 4B whose FFN `gate/up/down` are quantized to MXFP4 with
`llama-quantize --tensor-type "ffn_(down|up|gate)=mxfp4"` (so the dense tile and the routed GLU both have MXFP4
weights to dequantize); `gpt-oss-20B-MXFP4_MOE` for the routed shape.

| platform | arm | pp512 old -> new | pp2048 old -> new |
|---|---|---:|---:|
| gfx1151 (`halo`, Strix Halo) | **default** (MXFP4 is in the mask) | 2528/2611 -> 3135/3141 (**+20..24 %**) | 2546/2573 -> 3109/3133 (**+22..23 %**) |
| gfx1100 (`fingon`, 7900 XTX) | **default** | 6809/6769 -> 7018/6945 (+2.6..4.6 %) | 7244/7242 -> 7483/7458 (**+3.0..3.3 %**) |
| gfx1201 (R9700) | **forced** (`MMB_TYPES=mxfp4 MMB_DENSE_TYPES=mxfp4`) | 6590 -> **7681 (+16.6 %)** | 6560 -> **7580 (+15.5 %)** |
| gfx1201 | **forced routed** (gpt-oss-20B, `MMB_ROUTED=1`) | 5064 -> **5790** | 5222 -> **5898 (+12.9 %)** |
| gfx1201 | **default** (MMQ) | 8499 -> 8492 (noise) | 8378 -> 8369 (noise) |

An assessment round taken earlier in the same session reads the same way (gfx1151 2498/2594 -> 3161/3154 pp512,
gfx1100 7244/7236 -> 7457/7449 pp2048, gfx1201 forced 6481 -> 7487 / routed 5155 -> 5790); the spread of the two
rounds is the spread of the box, and both rounds are inside the same percentages.

**Do not read the forced RDNA4 row as an argument for the mask.**  Adding `mxfp4` to RDNA4's weight-type set would
move every MXFP4 model's default output, and the dense tile still loses to the delivery's MMQ there on the
contributor's own 27B measurement (MMQ 1709 vs MMB 1509 after this change).  The mask decision was not part of this
promotion and was not taken.

## The integration, and why the hunks sit in three blocks

The PR's patch is cut against the release tree and touches one file, but after the r383 layer restructure the lines
it edits are owned by three blocks, so the amendment was cut per owning block (`BASELINE.md` → "How the patches are
cut"; measured, not assumed — the re-cut chain's tree equals `tip + the PR's patch` bit for bit):

* `0006` — `mmb_dq_row_mxfp4_perm` itself, and the five launch sites it owns (`mmb_dense_launch_t`'s MXFP4 case and
  the dense / routed / routed-GLU big+small dispatches);
* `0012` — the `mmb_tile_gemm` WTYPE 14 dispatch line, the three `wrow_bytes` chains and the `tile_gemm_glu` dequant
  calls, i.e. the code that block introduces (the same reason the r382 NVFP4 prefetch hook lives there);
* `0016` — the `GGML_CUDA_MMB_FP4_PERM` comment line it repaired (`NVFP4 and MXFP4 … WTYPE 15 / 14 … 19 / 20`).

## Re-running it

```sh
# the exactness harness (any arch; ~20 s to build, ~2 s to run)
/opt/rocm-10.2.0-gfx120X/bin/hipcc --offload-arch=gfx1201 -O2 -Wno-unused-value \
    -o mxfp4-microtest microtest/mxfp4-microtest.cpp && HIP_VISIBLE_DEVICES=0 ./mxfp4-microtest
# -> "MICROTEST: all claims hold"

# the two arms of the same build (no rebuild needed: the kill switch selects the old kernel)
export GGML_CUDA_MMB_FP4_PERM=0     # old (WTYPE 20)
unset  GGML_CUDA_MMB_FP4_PERM       # new (WTYPE 14, the default)

# a 4B MXFP4-FFN model to exercise the dense tile (no MXFP4 dense model ships with this repo's test set)
llama-quantize --allow-requantize --tensor-type "ffn_(down|up|gate)=mxfp4" \
    Qwen3.5-4B-Q8_0.gguf Qwen3.5-4B-FFNmxfp4.gguf Q8_0 16

# the gate (on gfx1201 the arm must be forced; on gfx1100/gfx1151 the default env already reaches it)
./scripts/gate-prefill-logits.sh --model /llm/models/Qwen3.5/4B/MXFP4/Qwen3.5-4B-FFNmxfp4.gguf --ub 512 \
    --pin "GGML_CUDA_MMB_TYPES=mxfp4,GGML_CUDA_MMB_DENSE_TYPES=mxfp4" --ab "GGML_CUDA_MMB_FP4_PERM=0" --record
```
