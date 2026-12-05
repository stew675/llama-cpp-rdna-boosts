<!-- Archived: the campaign was PROMOTED into blocks 0011 (the three Inkling decode fusions and their kernels),
     0003 (the two RDNA3_0 mmvq items) and 0001 (the wave-band pad helper) at r430 (PR #429), so the wip/ copy is
     gone.  The record is here: the contributor's README, the five patches as submitted, and the logs behind their
     measurements.  The delivery's own numbers and the promotion's changes (the two censuses, the kernel's move to
     inkling2.cu, <climits>, and the RDNA3_5 depth-mix default) are `WORKLOG.md` 261204.016, `INVARIANTS.md` r430,
     `DIAGNOSTIC.md` §43 and `scripts/gate-inkling-decode.sh`. -->

# wip/inkling-decode-r420: cuda -- Inkling 2 decode on RDNA3 / RDNA4: the depth mix with its loads up front, the loop controller reading its message in place, the sinks FILL and bias PAD in one launch, Q8_0 two rows per block and a dispatch-stall pad on gfx1100 (bit-identical)

Thank you for taking #417 into r415. Your two notes on it shaped this one:
- **Census lines.** You added the `L2_CLIP_KV` census because a bit-identical fusion can't be told from a matcher that stopped matching. Each fusion here has its own `GGML_CUDA_FUSE_TRACE` line.
- **Patch size.** You said small, self-contained patches land faster. So these are five separate patches, one change each. Each applies alone on stock r420 `2ffd479a8`, and all five apply stacked. They also apply alone and stacked on r422, which changes none of the files they touch except new declarations in `common.cuh`.

The headline numbers below were measured on stock r420. The per-patch steps and the 0004 gemma note come from our own build, and are labelled that way. Nothing is urgent on our side; we run these in our own build in the meantime.

**What we saw.** On r420, Inkling-2-Mini decode on gfx1100 runs 3170 kernels per token. Many are small launches around the loop: the depth mix, the cross-pass message copies, the sinks fill and the bias pad. Some short-K Q8_0 GEMVs also sit in a gfx1100 dispatch stall. With the series it is 3079 launches and 12.10 ms of kernel time per token, against 13.19 ms (`logs/gfx1100-r420.log`).

**0001** (1 file, +187): the depth mix with the loads issued up front. A decode step runs the depth mix as one to four 256-thread blocks, and each lane waited on memory once per element it summed.
- `depth_mix_pre_f32` is `depth_mix_f32` with every lane reading its elements of all rows before it adds them: at most 12 per lane, for n <= 3072. The weighted sum works the same way.
- Same lanes, same per-lane order, same warp and block sums, same softmax.
- It is used for T <= 8 (decode and verify); prefill keeps `depth_mix_f32`.
- `GGML_CUDA_DEPTH_MIX_PRE`: unset means on for RDNA3_0 and RDNA4, `=1` on for every arch, `=0` off.
- Census: `FUSE_TRACE DEPTH_MIX_PRE`.

**0002** (3 files, +92/-16): the loop controller reads its message column in place. Each cross-pass message is a column of the depth mix output, `[Q, n, T]`, and it was copied out with CONT(VIEW) before the fused loop controller read it.
- The controller kernels now take the message as a pointer with element and token strides. A CONT(VIEW) followed, past views only, by the controller that reads it is folded into the controller, and the copy is skipped.
- It declines in three cases:
  - the copy or its reshape has another reader, or is a graph output;
  - the view is not a `[1, n, T]` F32 column;
  - the controller's gate or output overlaps the view.
- `GGML_CUDA_LOOP_CTRL_MSG_VIEW=0` turns it off. Census: `FUSE_TRACE LOOP_CTRL_MSG_VIEW`.

**0003** (1 file, +82): one launch for a FILL and the independent PAD after it. Each Inkling attention layer fills its zero sinks and then pads the relative-bias table with one zero row.
- A FILL followed, past views only, by a PAD that appends zeros on the right now runs as one kernel. The PAD must have no left pad and no wrap, an F32 contiguous output, and nothing shared with the FILL.
- The kernel writes the constant as `fill_kernel` does, and the copy and the zeros as `pad_f32` does.
- In the Inkling dispatch, its FILL case sits after SCALE, so 0003 does not depend on 0002.
- `GGML_CUDA_FUSE_FILL_PAD=0` turns it off. Census: `FUSE_TRACE FILL_PAD`.

**0004** (1 file, +23/-1): Q8_0 two rows per block on RDNA3_0 too.
- The RDNA4 rule (two rows of a short-K Q8_0 GEMV per block) now also applies on RDNA3_0, up to 4096 rows. The dense GLU gate/up launch keeps one row per block. Rows are independent.
- The mmvq row concat predicts the launcher's rows per block from the total row count. So on RDNA3_0, while the rule is on, a short-K Q8_0 concat of 1024-4096 rows needs every segment even, as on RDNA4; other concats run as before.
- It passes `test-backend-ops` sibling cases 513+511, 512+255+257, 1025+1023, 512+512, 1536+512 and 3071+1025, with the rule on and off.
- `GGML_MMVQ_RDNA3_TWO_ROWS=0` turns it off; the launcher and the row concat both read it. It changes a launch shape and fuses nothing, so it has no census line.

**0005** (2 files, +42): pad gfx1100 GEMV grids past the full-load dispatch stall. Our own #397 (r413) made the grid-stall pad RDNA4-only, and with it we dropped the gfx1100 case without noticing. This patch puts gfx1100 back, at the sizes where it stalls.
- On the 7900 XTX (48 WGPs, 3072 wave32 slots), a launch whose total wave count falls in [slots - 32, slots] waits about 10 us before it runs.
  - Q8_0 mmvq at K 2304, 380-384 rows of 8-warp blocks: 13.4 us, against 1.4-1.6 us on either side.
  - 3056-3072 single-warp rows: 12.8 us, against 3.4 / 4.9 us.
  - The RDNA4 rule (multiples of 256 blocks or 65536 work-items) does not cover these sizes.
- `ggml_cuda_rdna3_wave_stall_pad` returns how many blocks take the wave count past the band. The mmvq ksplit launch adds them as empty blocks; the kernel already stops at `nrows_loop`.
- Only the first full load is padded.
  - At one load, the padded launch was equal or faster at every K we measured (2304 to 17408).
  - At two loads, a long-K launch loses: 6144 rows at K 8192 go 24.8 -> 27.6 us, and Qwen3.8-27B's 6144-row GEMV 30.0 -> 35.5 us.
- RDNA3_0 only. `GGML_CUDA_RDNA3_WAVE_PAD=0` turns it off.

**Defaults.**
- 0001 is on by default only on the two archs where we measured it, RDNA3_0 and RDNA4; `=1` turns it on everywhere.
- 0002 and 0003 only remove a copy and a launch, with the arithmetic unchanged, so they are on for every arch. Each has a `=0` switch.
- 0004 and 0005 are RDNA3_0 only. On gfx1201 they change nothing: the launch shapes are the same.
- gfx1151 (RDNA3.5) keeps stock behaviour for 0001 unless `GGML_CUDA_DEPTH_MIX_PRE=1` is set; we did not measure 0001 there.

**Exactness.** Every patch keeps the same values and the same order of operations, so outputs are byte-identical.
- **Greedy replies, gfx1100:** Inkling-2-Mini UD-IQ4_XS, stock r420 against r420 + 0001-0005, is byte-identical:
  - 2K prompt `24b4892dd75a`;
  - 22K prompt `bc257cbefa41`;
  - multi-turn `12976b9370ec`;
  - 0 GPU faults (`logs/gfx1100-r420.log`). gemma-4-26B-A4B and Qwen3.8-27B MXFP4 replies at 2K and 30K are byte-identical too.
- **Greedy replies, R9700:** multi-turn replies are identical between stock and the series for Inkling-2-Mini, gemma-4-26B-A4B, Qwen3.8-27B-NVFP4-QAD and Llama-3.2-1B (`logs/r9700-pr420ink.log`). The Inkling prefill-logit KLD of the series against stock (wikitext-2, 16K x 2) is 0.000000, with the same top token 100 %.
- **Depth mix (0001, on our r415 build):** a per-call byte compare against `depth_mix_f32` over 7,000+ Inkling decode calls (B 1-4, Q 1/3/4), plus the 22 `DEPTH_MIX` test-backend-ops shapes (`logs/gfx1100-vmm-r415.log`): 0 mismatches. The per-call compare is not in these logs.
- **VMM build (on r415):** after your pool-order find on #417, we built r415 + 0001-0005 with `-DGGML_HIP_NO_VMM=OFF` (our build sets it ON, which is also the default in `ggml/CMakeLists.txt`). All suites pass, with no pool abort (`logs/gfx1100-vmm-r415.log`). We have not repeated it on r420:

  | suite | passed |
  |---|---|
  | `MUL_MAT` | 2876/2876 |
  | `MUL_MAT_ID` | 1097/1097 |
  | `DEPTH_MIX` | 22/22 |
  | `LOOP_CTRL` | 4/4 |
  | `SITU` | 4/4 |
  | `L2_CLIP` | 16/16 |
  | `SHORT_CONV` | 70/70 |
  | `PAD` | 37/37 |
  | `FILL` | 10/10 |

  test-backend-ops runs one node per graph, so it can't show pool state across ops. We also ran Inkling decode on that build: tg128 58.98, no abort.
- **Census (on our r415 build, not in these logs):** `llama-bench` silences `GGML_LOG`, so the census lines show only under `llama-server` or `llama-cli`. There, all three new lines fire at T = 1, 2 and 4:
  - `DEPTH_MIX_PRE n=2304 B=1..4 Q=1/3/4`;
  - `LOOP_CTRL_MSG_VIEW ne=2304`;
  - `FILL_PAD fill=24 pad=16x1025`.

**Results.**

RX 7900 XTX (gfx1100), Inkling-2-Mini UD-IQ4_XS, `llama-bench -r 5`, warm-up then alternating arms (`logs/gfx1100-r420.log`):

| tg128 | rounds | mean |
|---|---|---|
| stock r420 | 54.67 / 55.16 / 55.22 / 55.74 | 55.20 |
| r420 + 0001-0005 | 58.86 / 59.41 / 59.43 / 59.79 | 59.37 (**+7.6 %**) |

The per-patch steps in the commit messages were measured on our own build, not on stock r420. On the 7900 XTX they read: 0001 +3.3 %, 0002 +2.4 %, 0003 +1.1 %, 0004 +3.7 %, 0005 +1.2 %.

One R9700 (gfx1201, ROCm 10.2), `llama-bench -fa 1 -ub 2048 -r 3`, arms in ABBA order (stock, series, series, stock; `logs/r9700-pr420ink.log`). On gfx1201 only 0001-0003 act.

| tg128, t/s | depth 0 | 16K | 32K |
|---|---|---|---|
| UD-IQ4_XS stock | 56.84 | 53.34 | 50.94 |
| UD-IQ4_XS series | 60.83 (+7.0 %) | 56.89 (+6.6 %) | 54.18 (+6.4 %) |
| UD-Q8_K_XL stock | 43.23 | 41.19 | 39.73 |
| UD-Q8_K_XL series | 45.11 (+4.3 %) | 42.89 (+4.1 %) | 41.32 (+4.0 %) |

On #417 you saw a smaller gain than we did and put it down to your Q8_0 files being more bandwidth-bound. The Q8_K_XL rows are that case. The gain is smaller there too, about two thirds of the IQ4_XS one, but it holds at every depth. pp2048 is flat in both models (one stock Q8_K_XL depth-0 run read 1906 ± 23; the other three arms read 1953-1956).

- **Other models (gfx1100):** 0004 and 0005 change the shared mmvq path on RDNA3_0, so we ran two more models, stock r420 vs the series, 4 alternating tg128 pairs (`logs/gfx1100-r420.log`):
  - Qwen3.8-27B MXFP4: 44.36 -> 44.44 (+0.2 %).
  - gemma-4-26B-A4B MXFP4: 124.90 -> 124.51 (-0.3 %, every pair). Its 2816-row Q8_0 GEMV is slower as 1408 two-row blocks. Happy to look at a better row rule for that shape separately, if useful.
- **Prefill.** 0001 applies only for T <= 8, 0004 only to single-token GEMVs, and 0005 only to mmvq launches, which serve small batches. 0002 and 0003 are shape matches with no token limit. On the R9700, pp2048 is unchanged for both models. We did not re-measure prefill on gfx1100 for this run.

We're glad to rebase onto r422 or whatever you're on, to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.**
- `logs/gfx1100-r420.log`: stock r420 vs series on the 7900 XTX: greedy hashes, launches per token, tg128 rounds for Inkling, gemma and Qwen3.8-27B.
- `logs/gfx1100-vmm-r415.log`: the VMM build on r415 (`-DGGML_HIP_NO_VMM=OFF`), the test-backend-ops suites and an Inkling decode run.
- `logs/apply-check.log`: the five patches applied alone and stacked on stock r420 and r422, with the resulting trees.
- `logs/r9700-pr420ink.log` (+ `r9700-pr420ink.sh`, `ink4b.sh`, `ink5k.sh`): the R9700 multi-turn hashes, the KLD and the llama-bench ABBA rounds. The `1 err` on the KLD line is the script's count of lines matching `error`; the one match is an expert-cache stats line reading `0 copy-error`.
