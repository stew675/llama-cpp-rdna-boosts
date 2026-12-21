# llama: KV streaming (`--kv-stream`): the KV cache in host memory, resident pages on the GPU (r583) [wip]

You declined kv-stream on 2026-12-18 because `--kv-window` is already your long-context path. That was fair, since
we had not compared the two. So this resubmission stands on a head-to-head with `--kv-window` on one binary, on your
tree, with the exactness, quality and test results beside it. On the machine below, kv-stream decodes faster than
`--kv-window` from 96K up on both Qwen3.8 and Qwen3.6, and level at 16K. These are measurements of one machine; on
another (faster memory, another PCIe link, more RAM) the gaps will sit elsewhere. The commands are in this folder,
so you can rerun the comparison on your own cards.

## Credits

The KV streaming design comes from Raymond Huang's (@RaymondHuang210129) adaptive KV streaming for CUDA
(`github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming`, which you compared in
`archive/work/adaptive-kv-stream-comparison/`). Achyudh Ram (@achyudh) re-implemented it for ROCm and gfx1201:
the page map, the paged K/V op, the copy engine, the RDNA4 paged decode and prefill kernels and the streaming itself
(27 commits, from `github.com/achyudh/llama.cpp`, branch `feature/adaptive-kv-stream-rocm`). His code is in other
files than Raymond Huang's (`kv-stream-*.cu` there, `fattn-paged-decode*` and `llama-kv-stream.*` here).

Our part (David, @katalystnord): the port onto your tree and its KV cache, the log-sum-exp output and the CPU's
grouped-query decode path (the split), q4_0 K, the GQA 8 decode kernel (Qwen3.6, Qwen4), `-ncmoe` with a fixed
resident size, the narrow and derived KQ masks in the paged kernels, `--fit` accounting, the tests, and the
measurements.

The six patches keep this authorship: a patch whose lines are mostly Achyudh's is his, with us as co-author, and the
other way round (counted with `git blame` on the added lines). Proposed CONTRIBUTORS rows are at the end.

## What it does

`--kv-stream --kv-resident-mib N` keeps the attention cache in pinned host memory and `N` MiB of it on the GPU. Each
layer's cells live in pages of 256; a page map tracks which are resident. The others stream through device slots on
a copy engine (an SDMA engine through ROCr, beside HIP's), and the next decode step's first layers are prefetched
while the current one computes. `--kv-resident-mib-decode N` lets the pool take the compute memory between prefills.
With host-resident experts (`-ncmoe`) the resident size is fixed, since the expert slab does not release memory.

It needs `-fa on`, head size 256, the same K/V width in every layer, one sequence or a unified cache, and q8_0 K
with q4_0 or q8_0 V, or q4_0 K with q4_0 V. It refuses `--kv-window` and `--kv-attendance-pool` and a backend whose
attention does not take the paged op. Draft and MTP contexts do not stream, and two-lane prefill stays single lane.
`--kv-stream` without `--kv-resident-mib` is an error.

## Packaging

- Base: `v20-6a72ead81-r583` (fork tip `a6cfdf590`). Not part of the default set; a wip campaign.
- `git am --whitespace=error` of the six patches on `a6cfdf590` (strict, no `-3`): clean, and the tree equals the
  built branch (`265e0e7b0acc`).

| patch | author | co-author | files | lines |
|---|---|---|---|---|
| `0001` ggml : FLASH_ATTN_EXT reads paged K/V, writes its log-sum-exp, and takes a narrow mask | David | Achyudh Ram | `ggml.h`, `ggml.c`, `ggml-impl.h`, Vulkan (declines the new sources) | +263 -6 |
| `0002` ggml-cpu : flash attention writes the log-sum-exp, and a grouped-query decode path | David | Achyudh Ram | `ggml-cpu/` | +953 -2 |
| `0003` ggml-cuda : copy engine for host to device copies beside the compute stream | Achyudh Ram | David | `ggml-copy-engine.h`, `copy-engine.cu`, `ggml-cuda.cu`, HIP CMake (hsa-runtime64) | +304 -1 |
| `0004` ggml-cuda : paged decode and paged prefill attention for RDNA4 | Achyudh Ram | David | `fattn-paged-decode*`, `fattn-prefill-rdna4*`, `fattn.cu` | +1281 -36 |
| `0005` llama : KV streaming (`--kv-stream`) [EXPERIMENTAL] | Achyudh Ram | David | `src/` (`llama-kv-stream.*`, KV cache, context, graph, memory), `common/`, generated tool READMEs | +2354 -49 |
| `0006` tests : paged FLASH_ATTN_EXT in test-backend-ops, and test-fa-lse | David | | `tests/test-backend-ops/attention.cpp`, `tests/test-fa-lse.cpp` | +711 |

Graphs that do not use kv-stream are unchanged. On ROCm the paged kernels are taken only for paged K/V, so a normal
cache keeps the stock kernels (two opt-ins below put the decode kernel on a normal cache, for comparisons).

## The machine

Linux, ROCm 10.2. AMD Ryzen 9 5900X (12 cores), 64 GB DDR4, ASUS ROG STRIX B550-I, one Sapphire Radeon RX 9070
16 GB (gfx1201) on PCIe 4.0 x16. At least 1.5 GB of VRAM stays free for the desktop: an arm that loads below that
is skipped.

## Trees

The speed and quality runs (2026-12-21) are on r580 (`08a0c5e7e`) with the same 68 commits before the fold (source
`b61152440`). Rebased onto r583 the patches' added and removed lines are identical (5960 lines, diffed), but your
r581-r583 changes around them (the IQ3_S MMVQ and the GQA-16 prefill among them) are not in those numbers.
`--kv-window` ran on the same binary, and once more on plain r579 with only the test-only #589 on top.

## Speed: kv-stream against `--kv-window`

Decode and prefill tokens/s at 16K / 96K / 160K / 240K, 256 tokens generated per depth, the text grown by one
request per depth on the same slot (`client_depth.py`), 2 interleaved rounds, a fresh server per arm and round.
Rounds agreed within 0.5 %.

Qwen3.8-27B GSQ-RCO IQ3_S, `-c 262144 -ctk q4_0 -ctv q4_0 -b 2048 -ub 512`, MTP + ngram-mod drafts:

| arm | 16K | 96K | 160K | 240K |
|---|---|---|---|---|
| kv-stream (`--fit off --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1600`) | 69.6 | 58.7 | 44.9 | 24.0 |
| `--kv-window auto`, `--fit on -fitt 3584` | 66.3 | 43.8 | 33.1 | 15.7 |
| kv-stream ahead by | +5 % | +34 % | +36 % | +53 % |
| prefill, kv-stream | 1144 | 807 | 554 | 433 |
| prefill, `--kv-window` | 1089 | 666 | 407 | 299 |

Qwen3.6-35B-A3B UD-Q4_K_M, `-ncmoe 22 -t 12 -c 262144 -ctk q8_0 -ctv q8_0`, DFlash drafts (n 7):

| arm | 16K | 96K | 160K | 240K |
|---|---|---|---|---|
| kv-stream (`--fit off --kv-stream --kv-resident-mib 1024`) | 62.6 | 45.2 | 33.9 | 28.3 |
| `--kv-window auto`, `--fit on -fitt 5120` (window 22304 cells) | 62.9 | 32.2 | 23.2 | 15.4 |
| `--kv-window 90112`, `--fit off` (1 round) | 62.7 | 43.7 | 31.6 | 18.9 |
| kv-stream against the 90K window | level | +3 % | +7 % | +50 % |
| prefill, kv-stream | 1004 | 763 | 547 | 428 |
| prefill, `--kv-window auto` | 1023 | 823 | 625 | 510 |

On Qwen3.6 kv-stream's prefill is behind `--kv-window` at depth (-7 / -12 / -16 %); on Qwen3.8 it is ahead.

`--kv-window` on plain r579 gives the same numbers as on this branch (Qwen3.8 66.3 / 43.8 / 32.7 / 15.7, Qwen3.6
62.6 / 32.1 / 23.2 / 15.3), so the patches leave your path alone.

Draft acceptance is close between the arms (Qwen3.8 0.48-0.50 against 0.43-0.56, Qwen3.6 0.22-0.34 against
0.24-0.35, per depth); the texts differ, so it is not identical.

### Notes on the runs

- `--fit` does not seem to count the drafter. With `-fitt 2048`, Qwen3.8 + MTP planned 2048 MiB free and had 489 MiB
  after load (window 130748 cells); Qwen3.6 + DFlash fell about 2.9 GB short of its plan at `-fitt 3584` (646 MiB
  free). So the arms above use `-fitt 3584` (2531 MiB free) and `-fitt 5120` (3441 MiB free), and the 90K window is
  set by hand (2665 MiB free). Details: `results/r580/kv-window-fit.txt`.
- Qwen3.6 kv-stream at `--kv-resident-mib 1600` with the DFlash drafter left 1168 MiB, under the floor, so it ran at
  1024 (1632 MiB free). Whether 1600 without the drafter is faster is not measured here.
- Free VRAM after load for every arm: `results/r580/runs-free-vram.txt`.

## Exactness

kv-stream's text is not byte-identical to the stock attention path, and the cause is the kernels' arithmetic, not
the paging:

- Qwen3.8, `reasoning.txt`, 512 tokens with logprobs, `-c 32768`: kv-stream (`c8a5c9d0cbff`) differs from stock
  (`5f42b5cf407a`) from the first generated token (logprob 4.65e-06 apart). Stock attention with the paged decode
  kernel on a normal cache (`GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1 GGML_CUDA_RDNA4_K_Q4_0=1`, no paging, no streaming)
  gives exactly kv-stream's text, `c8a5c9d0cbff`. A fixed resident size and the prefill/decode trade give the same
  text too.
- Switch off: without `--kv-stream` the branch's text equals plain stew on 4 prompts (512 tokens), Qwen3.8 and
  Qwen3.6, on r580 (`r580-kvspr-check.sh`) and again on r583 against plain r583 (`r583-check.sh`).
- Re-run on r583 (the six patches on `a6cfdf590`): stock `5f42b5cf407a`, the paged decode kernel on a normal cache
  `c8a5c9d0cbff`, kv-stream `c8a5c9d0cbff`: the same three texts as on r580.

## Quality at depth

Same arms as the speed runs (Qwen3.8 kv-stream with resident 450 / decode 1600, Qwen3.6 with 1600 and no drafter):

| | Qwen3.8 | Qwen3.6 |
|---|---|---|
| next-token agreement with a dense reference at 90K (192 steps, `client_agree.py`) | 188 / 192, 97.9 % | 190 / 192, 99.0 % |
| needles at 98K (3) and 246K (5) (`client_needle.py`) | 8 / 8 | 8 / 8 |

The dense references are older: Qwen3.8's from a dense run on r555 (`results/r580/ref-q38-dense-90k.jsonl`),
Qwen3.6's from a dense `-ncmoe 21` run on r578 (`ref-q36-dense-90k.jsonl`).

## Tests

- `test-backend-ops -o FLASH_ATTN_EXT` on the RX 9070: GQA 8 cases 240 / 240, GQA 6 548 / 548, on r580 and again
  on r583 (`results/r580/`, `results/r583/tbo-gqa*.txt`).
- `test-fa-lse` on r583: all passed. The CPU kernels' log-sum-exp against a double-precision reference and halves
  merged against the whole, 10 cases; on the GPU the 3 cases the paged decode kernel takes (its output and
  log-sum-exp against the CPU's, and a GPU part merged with a CPU part); the 7 cases that run stock kernels, which
  do not write the log-sum-exp, are skipped as the test intends (`results/r583/test-fa-lse.txt`).
- The r583 tree builds (HIP gfx1201), with `test-backend-ops`, `test-fa-lse` and `llama-gen-docs`; the generated
  tool READMEs match.
- Each prefix builds on its own (`0001`, `0001-0002`, ... `0001-0006`), HIP gfx1201 with Vulkan on, `llama-server`
  and `test-backend-ops`. In one incremental build folder `0004` needs a fresh cmake configure: it adds `.cu` files
  without a CMake change, and `ggml-hip` globs `ggml-cuda/*.cu` at configure time.
- Your repo checks on the applied r583 tree (and before on r580): `check-tree-hygiene` and `check-shlib-symbols` rc 0.

## Switches (rows for `DIAGNOSTIC.md` §17 / `ENVIRONMENT.md` §17, as a new 17.3, if this lands)

| variable | default | class | what it does |
|---|---|---|---|
| `--kv-stream` | off | opt-in | the KV cache in pinned host memory, `--kv-resident-mib` of it on the GPU |
| `--kv-resident-mib N` | none (required) | opt-in | GPU MiB for the resident pages; at least 8 pages must fit |
| `--kv-resident-mib-decode N` | `--kv-resident-mib` | tuning | GPU MiB for pages and slots between prefills, when the compute buffers shrink to decode size |
| `LLAMA_KV_SPLIT` | unset = off | opt-in | `auto` or a fraction 0..1: in decode the CPU attends the oldest non-resident pages in place; `auto` measures the share on the running machine |
| `LLAMA_KV_SPLIT_THREADS` | 2/3 of the hardware threads | tuning | the CPU worker's threads for the split |
| `GGML_CUDA_COPY_ENGINE_SDMA` | the highest host-to-device SDMA engine | tuning | a mask of the SDMA engines the copy engine may use |
| `GGML_CUDA_PAGED_DECODE_CONTIGUOUS` | unset = off | opt-in | `1` lets a normal (contiguous) cache take the paged decode kernel; for comparisons |
| `GGML_CUDA_RDNA4_K_Q4_0` | unset = off | opt-in | `1` lets a contiguous q4_0 K cache take the RDNA4 decode and prefill kernels (paged K/V always does) |
| `GGML_CUDA_DISABLE_PAGED_DECODE` | unset | kill-switch (presence) | a contiguous cache never takes the paged decode kernel, over `_CONTIGUOUS` |
| `GGML_CUDA_PREFILL_CHUNK` | 6144 | tuning | already yours; the paged prefill's parts use the same key count |
| `GGML_FA_GQA_RIL` | on | kill-switch | `0` turns off the CPU grouped-query decode's rows-in-lanes block |
| `GGML_FA_GQA_PREFETCH` | on | kill-switch | `0` turns off that block's prefetch |
| `LLAMA_KV_STREAM_TIMEOUT` | 30 (seconds) | diagnostic | how long a wait for the copy engine may stall before the state is logged and the process aborts |
| `LLAMA_KV_STREAM_DEBUG` | unset | test hook | `rotate`: every step evicts and reloads every page through rotated slots (needs a pool that holds the context), to test the streaming path on a short context |
| `LLAMA_KV_SPLIT_DEBUG` | unset | diagnostic | per 32 ubatches, the split worker's wait and attend times |
| `LLAMA_KV_SPLIT_NOOP` | unset | test hook | the CPU's part is skipped, so the output is wrong; the speed ceiling of a share |
| `FA_LSE_CPU_ONLY` | unset | test hook | `test-fa-lse` skips the GPU checks |

## Files

- `0001`-`0006`: the patches (`git am` in order).
- `commands/`: the eval kit (`lib.sh`, `models.env`, the clients) and `r580/`: `r580-kvw.sh` (speed),
  `r580-kvw36.sh` (Qwen3.6 kv-stream at 1024), `r580-kvprep.sh` / `-kvprep2.sh` / `-kvprep3.sh` (exactness, quality,
  window probes), `r580-kvspr-check.sh` (switch off, tests).
- `prompts/`: the four short prompts, and `longtext.txt.xz`, the long text (9.3 MB unpacked, sha256
  `29fe4865b98fd7b9406848937c44d41a4268564b940e175f0448fb70aadf5229`; source files of an r55x tree, concatenated).
- `results/r580/`: every run's JSON lines, the references, the test output and the two excerpts above.
- `commands/r583/r583-check.sh` and `results/r583/`: the r583 re-run (switch off, exactness, `test-backend-ops`,
  `test-fa-lse`); `results/prefix-builds-r583.txt` and `commands/prefix583.sh`: the per-prefix builds.

## Proposed CONTRIBUTORS rows (for when it lands; the block is yours to pick)

| contributor | contribution | landed in | evidence | credit |
|---|---|---|---|---|
| [@achyudh](https://github.com/achyudh) (`Achyudh Ram <mail@achyudh.me>`) | **KV streaming for ROCm / RDNA4** (`--kv-stream`), his re-implementation of Raymond Huang's ([@RaymondHuang210129](https://github.com/RaymondHuang210129)) adaptive KV streaming for gfx1201: the page map for the attention cache, paged K/V and cross-queue sync for FLASH_ATTN_EXT, the ROCr SDMA copy engine beside the compute stream, the RDNA4 paged decode kernel (q8_0 K / q4_0 V, verify batches up to 8) and the chunked paged prefill merged by log-sum-exp, slots sized to the streamed pages, prefetch of the next step's first layers, the decode budget and the pool's trade with the compute memory | block `____` | `wip/kv-stream-r583/` | **author** (patches 0003-0005), **Co-authored-by** (0001, 0002) |
| [@katalystnord](https://github.com/katalystnord) (David, `david@katalystnord.com`) | **KV streaming on the delivery tree**: the port onto its KV cache and context, the per-row log-sum-exp output (CPU and the paged decode kernel), the CPU grouped-query decode path and the CPU/GPU split with `auto` share, q4_0 K, the GQA 8 paged decode kernel, `-ncmoe` with a fixed resident size, the narrow and derived KQ masks in the paged kernels, `--fit` accounting, `test-fa-lse` and the paged cases in `test-backend-ops`, and the head-to-head with `--kv-window` | block `____` | `wip/kv-stream-r583/` | **author** (0001, 0002, 0006), **Co-authored-by** (0003-0005) |

_Written with Claude Opus 5.5_
