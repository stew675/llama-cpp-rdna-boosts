# HANDOVER → the S3 session (prefill through the ring, and the link's arbitration)

Read this, then `PROGRESS.md` (everything S0-S2 measured, including the arms this handover quotes), then
`DESIGN-overlapped-kv.md` §4 S3 and §6/§7 (the correctness contract and the ladder).  Do **not** re-derive the
design decisions or re-measure S2’s numbers.

## The state you inherit

| | |
|---|---|
| delivery repo | `~/llama-cpp-rdna-boosts`, branch **`wip/adaptive-kv-stage`**, pushed to `origin` |
| fork tree | `~/llama.cpp`, branch **`wip/adaptive-kv-stage`** — S0 + S1 + S2 are three commits on top of the r412 tip `7a1ca31e1` |
| the whole feature, as one file | `archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch` (see *Travel kit* in `PROGRESS.md` for its sha256 and the tree it produces; it applies cleanly to a clean r412 base) |
| build | `~/bin/build-llama-rocm` → `build-rocm` (ROCm 10.2, gfx1201); a `GGML_HIP_NO_VMM=ON` tree lives in `build-rocm-novmm` |
| this box | **ONE** R9700.  There is no second/third device: a `-sm tensor` arm here is a single-device split (see the correction in `PROGRESS.md`) |
| `main` | clean; `patches/`, `release.json`, `TODO.md`, `rdna-boosts-all.patch` are **untouched**, and block `0014` is **not** amended |
| probe binaries | `probes/captureprobe` (built), the other probes build with the `hipcc` line in their header |

`PROGRESS.md` is the record: S0 (plumbing, `n_stage` 0), S1 (the `thp` pinned mirror), S2 (the ring — the win),
the S2 corrections, the second-pass arms (q4_0, bf16, MTP, Flash-Next, host CPU), and the travel kit.

## What S2 established, in one paragraph

The windowed KV’s spill is now read from a **2-slot device ring** that the copy engine fills one KV layer ahead
from a pinned `mmap`+`hipRegister` mirror; the attention reads a **prefix** from the ring and the rest from the
region, and the bytes are identical (`KLD 0.000000`, same-seed text identical on every arm).  At 63 k on the 27B
decode goes **15.3 → 24.7 t/s** (+61 %, 88 % of resident), at 136 k **9.0 → 12.5**, with MTP **42.1 → 63.0**
(92 % of resident) and the plain greedy text.  The fill runs at 55.3 GB/s against a ~2.2 ms gap, so the arm is
link-bound, and neither `LLAMA_KV_STAGE_AHEAD` nor more slots helps.  A staged KV **declines graph capture**
(measured: 20.0 t/s captured vs 24.7 direct).  Prefill is untouched — **that is S3**, and the stage is now
deliberately not engaged at prefill at all.

## What S3 must fix — and the measurement that reframes it

`DESIGN` §4 S3 says “nothing new should be needed … confirm the prefill arm stops paying the −3.0 %”.  **That is
wrong**, and the reason is structural: at prefill `native_width` is false

* `fattn-common.cuh:2447-2448` — `prefill_stages = !GGML_CUDA_CC_IS_RDNA3_5(cc)` (true on gfx1201) and
  `native_width = Q->ne[1] <= 8 || !prefill_stages`, so a prefill launch (Q rows > 8) is **not** native;

so the launcher converts the whole K/V prefix into the F16 arena and the kernel reads *that*:
`fattn-common.cuh:2613-2646` (whole-prefix `to_fp16_cuda`/`to_fp16_nc_cuda`) and, when the chunked ring is on
(`GGML_CUDA_FA_STAGE_CHUNK=<rows>`), `fattn-common.cuh:3140-3200` with the region reads at `:3189`/`:3192`.
Both read the region VA — i.e. the spill — **over PCIe, unhidden, from a kernel**.  The stage ring is not
consulted (and since this session, `launch_fattn` does not even engage it when neither operand is native:
`fattn-common.cuh:3270-3282`).

**Why it matters more than the 27B’s −2 % suggests.**  Flash-Next `GSQ-IQ3_XXS` with host experts
(`-ncmoe 48 -lme mirror`, `-n 8`, greedy) — this is the shape where a small KV residence is supposed to buy a
bigger expert arena:

| `-c` | `--kv-window` | spilled | prefill t/s |
|---|---|---:|---:|
| 32768 | 0 | none | 914.6 |
| 32768 | 8192 | ~13 k cells | **633.6** |
| 32768 | 16384 | ~5 k cells | **660.7** |
| 8192 | 0 | none | 943.8 |
| 8192 | 4096 | ~1.2 k cells | **633.7** |
| 8192 | 8192 | **none** (window buft taken, nothing spills) | 960.0 |

Read it carefully, because it changes the question:

* **Any** spill costs ~30-33 %, on this model.  **No** spill costs nothing — even with the window's VMM buffer
  type taken (`-c 8192 -W 8192`), which rules out “the region buft is slower” as such.
* The cost is **not proportional to the spill**: 1.2 k spilled cells cost the same as 13 k.
* The 27B dense model pays only ~2 % at prefill with a window (1044 vs 1067 t/s), so this is a
  qwen4exp / host-expert shape phenomenon.

So the penalty is triggered by the **presence of host-mapped pages inside the KV’s VA**, not by the volume read
from them, and there are two candidate mechanisms to separate before writing code:

1. **The read path once the VA contains host pages** — the convert kernel’s reads over a range that is partly
   host-location VMM may take a much slower route *for the whole range*, which is exactly the “fixed cost,
   independent of volume” shape above.  Fixable in S3 (read the spill from a device stage) and fully removed by
   S4 (never map host pages into the KV VA).
2. **Link sharing with the expert transport** (the maintainer’s hypothesis): the expert fills are streaming H2D
   over the same x16 link during prefill, and the window changes how much of it happens.  A *tiny* spill
   producing the full penalty would then have to be a threshold effect (e.g. a staging/slab decision that flips
   when the KV has any host mapping).

`PROGRESS.md`’s S2 section already records that the stage’s own fills are **not** the cause: the
`LLAMA_KV_STAGE=0` arm (no fills at all) shows the same 633-648 t/s.

## The plan, in the order it should be tried

1. **Separate mechanisms 1 and 2 first — they are cheap, and they decide the whole phase.**
   * Graduated `-ncmoe` on Flash-Next at 21 k with `W=4096` (a *tiny* spill): if the penalty tracks the expert
     volume, it is link sharing; if it is unchanged from `-ncmoe 48` to `-ncmoe 40`, it is the read path.
   * `LLAMA_KV_REGION_SPILL_SKIP=<all tensor indices>` gives “window buft, zero spill” a second way (the
     `-c 8192 -W 8192` cell above is the first — reproduce it, it is the load-bearing control).
   * `LLAMA_KV_REGION_DEBUG=1` prints the spill boundary, the VRAM watermark and the calibrated in-place rate
     per grow; use it to compute what the spill *should* cost and compare with the measured delta.
2. **Prototype the two-span read in the CHUNKED ring first** (`GGML_CUDA_FA_STAGE_CHUNK=<rows>`,
   `fattn-common.cuh:3140-3200`).  It is already a prefill ring with a per-chunk convert loop, and a chunk that
   lies **entirely** inside the staged prefix can read the stage with no kernel change at all: per chunk, if
   `k1 <= n_stage` read the stage, else read the region.  Prove the win there before touching the whole-prefix
   path.
3. **Then the whole-prefix convert** (`:2613-2646`): split it into `[0, n_stage)` from the stage and
   `[n_stage, n_kv)` from the region.  `to_fp16_nc_cuda` already takes a base pointer and strides, so this is
   two calls with adjusted `ne[1]`, not a new kernel.
4. **Only then** consider filling the ring at prefill: the fill must be per (layer, ubatch) and is 1.75 GiB per
   63 k ubatch at q8_0 — measure it before assuming it is free.  Prefill already reads the same bytes once
   through the convert, so the question is whether the copy engine + a device-side convert beats
   kernel-reads-region.  (A pure copy cannot replace the convert: the mirror holds q8_0 and the arena holds F16.
   Do not try to “just memcpy the arena” — it is a dead end for every quantized KV type.)
5. **Do not** re-enable graph capture for a staged KV, and **do not** expect `LLAMA_KV_STAGE_AHEAD`/more slots to
   help: both are measured (see `PROGRESS.md`).

## Gates

S3’s own row (`DESIGN` §7.2 S3): **C1 + C2 + C3 with a prefill-shaped prompt**, `gate-prefill-logits.sh`’s default
arm still `0.000000`, and `gate-spec-purity.sh` if a speculator is on the shape.  Concretely, before any number is
quoted:

* default arm text and speed unchanged; windowed text identical to `LLAMA_KV_STAGE=0`;
* `gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256" --ctx 512` → KLD `0.000000`
  (the base re-records itself, ~45 s);
* the census must show prefill **staging** when it is supposed to (`staged`/`fills` grow during prefill, and the
  `-lv 4` fill line prints the prefill row counts) — a silent decline reads identical text, so the census is the
  only evidence the mechanism ran;
* `--kv-window 61440` on the 27B (empty spill) must still read exactly the resident rate, and
  `LLAMA_KV_STAGE_MIRROR_FAULT=1` must still decline to today’s path with identical text.

**Carried over from S2, and owed on the multi-GPU box** (they are listed in `PROGRESS.md` → *Travel kit*): the
tensor split (Meta decline, per-child ring cost, a `-sm tensor` text claim), park/defrag, state save/restore,
the pool arm, `gate-kv-residency.sh`, and the 21 k depth point.

## Rules that bite here (measured, not stylistic)

* `llama-cli` needs `--single-turn` + `--no-display-prompt`; everything blocking goes in `timeout`.
* **`-lv`**: none on a rate/text arm, **`-lv 4`** for the census, never `-lv 3`.  `scripts/extract-generated.py`
  is what hashes text — a `-lv 4` log is not a text arm.
* Pin `HIP_VISIBLE_DEVICES=0`.  `ROCBLAS_USE_HIPBLASLT=0` on any fresh-process A/B.
* One arm at a time, never parallel.  Two runs per arm where a number will be quoted; the prefill deltas here are
  large (30 %), so one run + one confirmation is enough.
* `prompts/prose-rdna-boosts.txt` × 1 / 4 / 12 / 26 = 5.2 k / 21 k / 63 k / 136 k tokens through this model’s
  tokenizer; a shipped prompt is never edited in place.
* Commit on `wip/adaptive-kv-stage` in **both** trees as you go; regenerate
  `archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch` whenever the fork changes (`git diff 7a1ca31e1
  HEAD`), and update its sha256/tree in `PROGRESS.md`.
* **Report findings before any delivery-affecting change**, and do not propose a block amendment: block `0014` is
  the eventual target, and the promotion decision is the maintainer’s, taken after the multi-GPU work.

## Instruments you will need

```bash
# the mechanism census (staged/fills/slots/fill GB/s) — the non-vacuity evidence
LLAMA_KV_STAGE_DEBUG=1 HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli … --kv-window 8192 -lv 4 | grep "KV stage"

# the window's own state: spill boundary, VRAM watermark, calibrated in-place rate
LLAMA_KV_REGION_DEBUG=1 … | grep -E "spill boundary|grow#"

# keep N tensors fully resident (the "window buft, no spill" control and a bisect tool)
LLAMA_KV_REGION_SPILL_SKIP=0,1,2,… … | grep -E "stay fully resident"

# exactness, and the text/hash arm
./scripts/gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256" --ctx 512
scripts/extract-generated.py LOG ; scripts/textbasin.sh --help

# faults / RAM
./scripts/check-gpu-faults.sh LOG ; grep -E "MemFree|MemAvailable|Memlocked" /proc/meminfo
```
