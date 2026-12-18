# RX 9070 (gfx1201, 16 GB): four RDNA4 pieces, cut against r551

- **Target baseline**: `v20-c4b6890f8-r551` (llama.cpp fork point `c4b6890f8`, tip `859a17783`, canonical tree
  `9361097f5c14fa28a1c5788d1a18365171f092aa`, rebuilt here with `git am` of `patches/*.patch` and checked against
  `release.json`).
- **Patched tree** (`git am --whitespace=error` verified): `7b56091406030688d7f3de63b937ea9065b4181c`.
- **Patches** (apply in order; 1176 lines added, 4 removed, 9 files):
  - `0001-ggml-cuda-mmq-int32-sums-to-float-without-v_cvt-on-R.patch` (5426 bytes, SHA-256 `9cb18bdfb913b665dd9be19cf02b2da660d999e37c8158ed4256e3d87e279b57`)
  - `0002-ggml-cuda-narrow-mmq-tiles-for-weights-of-a-few-row-.patch` (3156 bytes, SHA-256 `e46d6a5c5bd2bb3d07e3e3f90b7805ba02db925b7a1e62ccb3e8ef518f77b194`)
  - `0003-ggml-cuda-RDNA4-GQA-6-prefill-attention-over-q8_0-K-.patch` (32483 bytes, SHA-256 `8da94b79ef2ea8d8a29a429f4dfa00b2cbbcc490e84a93df19b906361b7a2f87`)
  - `0004-ggml-cuda-exact-hi-lo-bf16-chunked-gated-delta-net-p.patch` (29190 bytes, SHA-256 `f065b3285603605c2febb948acc1f7175550a0dc622c62b8115fdd5f3ef3e66a`)
- **Hardware**: one RX 9070 (gfx1201, 16 GB, PCIe 4.0 x16 slot), ROCm 10.2, Linux. The card also drives the desktop, so
  every run kept at least 1.5 GB VRAM free.

## Where this comes from

We run a downstream port on this card every day (your series r401 plus a KV streaming fork). These are the
pieces of it that still apply and still help on your series. Pieces your series or upstream have caught up with were
dropped, and one that measured slower on r546 (dense MMQ row tiles innermost on RDNA4) was dropped too.

## The pieces, measured on r546, rechecked on r551

The speed and KLD numbers were measured on r546, the release current when we ran them. r551 changes none of the files
these patches touch except `mmq.cu`, where it adds one include and an early return in the pair-fusion function, away
from the tile choice of 0001/0002. On r551 the patches were rebuilt and the correctness run below repeated: `test-backend-ops -b ROCm0` against the CPU, r551 / patched with both switches / patched without: MUL_MAT 3068 / 3068 / 3068, FLASH_ATTN_EXT 7814 / 7835 / 7835, GATED_DELTA_NET 118 / 118 / 118, no failures (the same counts as on r546).

All numbers: RX 9070, `llama-bench -fa 1`, Qwen3.8-27B IQ3_S unless named, alternating rounds against r546 itself.
Exactness: `llama-perplexity --kl-divergence` against fixed reference logits (8 chunks x 4096 tokens, q8_0 K/V),
your release gate (mean KLD <= 0.005, same top >= 98 %).

| Patch | Switch | Speed on r546 | Exactness |
|---|---|---|---|
| 0001 + 0002 MMQ: int32 sums to float without v_cvt; narrow tiles for weights of a few row tiles | none (RDNA4 only) | pp512 +2.5 % (1244.6 -> 1275.1), pp2048 +2.5 %; Devstral-Small-2-24B IQ4_XS +2.8 / +2.9 %; Qwen3-8B Q8_0 level; tg128 unchanged | output identical: KLD 0.000958, same top 99.03 %, as r546 |
| 0003 GQA-6 prefill attention, q8_0 K / q8_0 V (head 256, 6 q heads per KV head) | `GGML_CUDA_PP_ATTN=1` | q8_0 K/V: pp4096 +1.7 %, pp16384 +3.3 % | KLD 0.000908, same top 99.09 % |
| 0004 exact hi/lo bf16 chunked GDN prefill | `GGML_CUDA_GDN_HILO=1` | pp4096 -0.9 % (an exactness tool, not a speed one) | about 1e-6 against the f32 sequential kernel (bf16 kernel about 1e-3) |

`test-backend-ops -b ROCm0` against the CPU, r546 / patched with both switches on / patched with them off:
MUL_MAT 3068 / 3068 / 3068, FLASH_ATTN_EXT 7814 / 7835 / 7835 (0003 adds 21 prompt-batch cases for its shape; the 21
q4_0-V ones are skipped, see below), GATED_DELTA_NET 118 / 118 / 118 (its f32 head-128 cases of 127 to 2048 tokens reach
0004). No failures.

Notes:
- 0003 also reads q4_0 V, but r546 does not accept q8_0 K with q4_0 V on the device (supports_op), so that path is
  unreachable on your base unless the pair is added. It is RDNA4 WMMA; your `fattn-tile-gqa6-fold` is the RDNA3 tile
  path for the same head layout, so they do not overlap.
- 0003 and 0004 are opt-in because that is how we ran them; whether either should be a default is your call.
- KLD build: the KLD row for 0001 + 0002 was measured with a third MMQ change also applied (the dropped row-tile
  order); all three change only the order of independent tiles or replace a convert by an exact subtraction, and the
  result was identical to r546 to six digits.

## Not included, for discussion: KV streaming on a 16 GB card

Not a patch: a comparison, and a question whether you would want it in the series. Our port runs a paged KV cache
whose pages live in host RAM, with a fixed decode pool of pages in VRAM, page copies on an SDMA engine one layer ahead,
and attention kernels that read the resident pages in place (the base is an older adaptive KV streaming fork for
ROCm). Against your windowed KV with the r421 stage, on the same card and the same settings: Qwen3.8-27B IQ3_S with
MTP drafting (draft-mtp + ngram-mod), q8_0 K/V, 98304 context, one slot, 512 tokens written, our decode pool 1200 MiB
against your --kv-window 2048, both with speculative checkpoints in host RAM. Prompt reading / writing, t/s, rounds
listed:

| Task, prompt | streamed pages (ours) | your window (r545-era branch, base 8e821c729) |
|---|---|---|
| summary 16K | 960 / 77.4 (*) | 990 / 61.5 |
| summary 65K | 849 / 60.2, 850 / 60.2 | 777 / 34.5, 762 / 31.9 |
| summary 90K | 790 / 42.6, 790 / 42.6 | 687 / 28.3, 690 / 21.7 |
| copy 16K | 981 / 260.9 (*) | 789 / 214.9 |
| copy 65K | 848 / 55.8 (*) | 751 / 53.5, 776 / 61.8 |
| copy 90K | 778 / 64.5, 763 / 62.7 | 664 / 44.3, 691 / 45.4 |

(*) only measured with the CPU attention share described below switched on; the other rows of ours are with it off.

In the rows measured with the CPU share off (65K and 90K) the streamed pages write 1.4 to 2.0x the window on this card (PCIe 4.0 x16, so every byte the window reads
over the link costs more than on a 5.0 slot). One honest caveat from the same night: a CPU share of the attention in our
port (split attention, an auto-tuned fraction of the oldest pages attended on the CPU and merged by log-sum-exp) made
things worse, not better, on this setup (4x slower writing at 90K copy, and a transient 1.4 GB VRAM peak), so our
rows above are with it off unless marked. Porting the stream onto your blocks is several days of work, and it touches
your KV cache and FA dispatch, so we would rather ask first: is a page-pool KV in the series something you would
consider, as an optional block next to the window? We can share the design notes and test on this card either way.

## Disclosure

Written with Claude Opus 5.5 (Anthropic). Every change was reviewed, built and measured on the card above; each patch
carries an `Assisted-by:` trailer.
