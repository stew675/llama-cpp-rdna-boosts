# RDNA3: opt-in Q4_K strips for the writing pass, redone on r722 (Glimmer + DFlash-2: 6-12 % less time per pass on gfx1100)

Thank you for the clear list of what would reopen #690, and for keeping the submission in the archive. This is the same idea cut against r722 and measured the way you described. No hurry with it, and if it still doesn't fit, that's fine too.

**What it does.** With `GGML_CUDA_Q4K_STRIPS=1` (off by default), large dense Q4_K matrices are repacked in place after loading, into strips of 16 rows. It is separate from Q4KW and targets the widths Q4KW leaves alone: the 1 to 8 token draft-and-verify pass.

| tokens | kernel |
|---|---|
| 1 to 8 | `sudot4`, one row per lane |
| 9 to 127 | `v_wmma_i32_16x16x16_iu8`, 16 tokens at a time |
| 128 and up | the tile r722 picks for Q4_K, with a loader for the new layout (same bits) |

**Results.** r722, 7900 XTX (303 W limit), Linux, ROCm 10.1, Muse-Glimmer-1.5-30B UD-Q4_K_XL, q8_0 KV, no MMB settings. Runs were in mirrored order; the drafter table shows both runs.

Time per writing pass with the DFlash-2 drafter (Q4_K_M), n-max 7, probabilistic drafting. A pass is generation time / (generated tokens - accepted draft tokens), per slot:

| | r722 | r722 + `Q4KW=1` | r722 + strips | strips vs r722 |
|---|---|---|---|---|
| 1 slot, greedy | 32.4 / 32.7 ms | 32.7 / 33.0 ms | 30.4 / 30.6 ms | -6 % |
| 1 slot, sampled | 32.7 / 33.2 ms | 33.2 / 33.4 ms | 30.0 / 30.2 ms | -9 % |
| 2 slots, sampled | 40.5 / 41.3 ms | 41.1 / 41.3 ms | 35.9 / 35.9 ms | -12 % |

In these runs tokens per second per slot went from 143.7 to 154.6, from 100.4 to 105.5 and from 97.3 to 107.2 (means). That also depends on how many drafts happen to be accepted, so the time per pass is the cleaner number.

`llama-bench`, `-ub 2048`, no drafter, mean of the two runs, t/s:

| | r722 | r722 + `Q4KW=1` | r722 + strips | strips + `Q4KW=1` |
|---|---|---|---|---|
| pp64 | 705 | 726 | 765 | 766 |
| pp512 | 1072 | 1244 | 1112 | 1113 |
| pp2048 | 1156 | 1308 | 1196 | 1196 |
| pp4096 | 1119 | 1265 | 1154 | 1156 |
| tg128 | 48.7 | 48.7 | 49.0 | 49.0 |

**The main limitation: it does not combine with Q4KW.** A repacked matrix no longer has the Q4_K layout that Q4KW reads, so with both set, Q4KW does nothing for it. For long prompts Q4KW alone is the better choice (+13 % against +3 % at pp2048 and pp4096); strips pay mainly when most of the time goes into writing with a drafter, or in small batches (pp64). tg128 shows almost no gain because the saving is in passes of several tokens.

**Checks**, against the points in your RESOLUTION.md
- **KLD**, reference r722 at `-ub 1024`:

  | `-ub` | r722 | strips | `Q4KW=1` |
  |---|---|---|---|
  | 1024 | reference | 0.000000 | 0.000390 |
  | 256 | 0.000460 | 0.000460 | |
  | 8 | 0.000413 ± 0.000020 | 0.000427 ± 0.000024 | |

- **Op level:** `test-backend-ops` can't create this type, so there is a small standalone test, `test-q4k-strips.cpp`. It compares Q4_K and strips with the exact product for 5 shapes and 20 widths (100 comparisons): error the same as Q4_K or within 3 % of it, and identical bits from 128 tokens up. It also checks, once per shape, that a matrix with one non-uniform block is refused and left unchanged: 105 / 105 in all. I can turn it into a `tests/` target if you prefer.
- **Same-seed greedy text:** repeatable from run to run, but different from stock. Below 128 tokens it is not bit-identical to stock.
- `test-logits-width-probe`: PASS at 256 and 4096 tokens. `test-backend-ops -o MUL_MAT`: 4132 / 4132 (existing paths only). No GPU faults. VRAM is the same.

**The new type.** `GGML_TYPE_Q4_K_STRIPS` exists only in memory, and GGUF files with that number are refused. I kept a type rather than a flag because every kernel that reads weights already checks the type: a path that doesn't know the layout declines or stops with an assert, where a missed flag would read wrong values. If you would rather not have another type in `ggml.h`, I can try a flag on the tensor instead.

**Scope.** One RDNA3_0 GPU, K >= 4096, at least 16M weights, and only files where the 8 scales and 8 mins within each super-block are equal. Glimmer has that in all 339 large matrices (313 in the model, 26 in the drafter); I don't know how many other files do. Any other matrix stays as it is, and one log line gives the count. Not tried on gfx1151 or RDNA4.

**Attribution.** The layout follows kazuho's [citri-museglimmer15-rx7900xtx](https://github.com/kazuho/citri-museglimmer15-rx7900xtx) (MIT, Copyright (c) 2026 Kazuho Oku); the kernels are our own. The licence text is included for `third_party/`, and any layout credit in `CONTRIBUTORS.md` should go to kazuho.

One commit on r722, tree `dde18b77f21f` -> `8608aad55fe4`. The code is the same as in #690 except for one condition adapted to r722. Logs are in `logs/`. Happy to run other models, write the `ENVIRONMENT.md` row or a cost-record gate, or change the switch.

## Server command for the drafter table

Environment: `GPU_MAX_HW_QUEUES=2 HSA_NO_SCRATCH_RECLAIM=1 LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0 LLAMA_SERVER_LAZY_IDLE_SLOTS=0 GGML_CUDA_POOL_MIN_FREE_MIB=1536 LLAMA_SERVER_KV_ADMIT_RESERVE=16384`, plus `GGML_CUDA_Q4KW=1` or `GGML_CUDA_Q4K_STRIPS=1` for those arms.

```
llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -fa on -ngl 99 \
  -c 524288 -np 2 --kv-unified -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --cache-ram 20480 --reasoning-budget 4096 \
  --spec-draft-n-max 7 --spec-draft-sampling probabilistic --spec-type draft-dflash2,ngram-mod \
  --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 15 --jinja
```

## Op test

```
g++ -O2 -std=c++17 -Iggml/include test-q4k-strips.cpp -o test-q4k-strips -Lbuild/bin -lggml -lggml-cpu -lggml-base
./test-q4k-strips 6656 19968     # K and rows, one shape per process
```
