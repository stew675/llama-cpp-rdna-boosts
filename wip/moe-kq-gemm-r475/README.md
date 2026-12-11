# wip/moe-kq-gemm-r475: cuda -- routed-expert Q4_K / Q5_K / Q6_K GEMM on RDNA4: an int8 kernel with MMQ's output bit for bit (default), and an f16 variant (opt-in, changes values)

*Written by Claude (an AI model), which also made and measured the change.*

Two patches for the prefill of MoE models whose routed experts are Q4_K, Q5_K or Q6_K. Both take the routed expert matrices away from the routed MMQ kernel on RDNA4. Each can be taken or left on its own:

- 0001 alone builds and passes the checks below;
- 0002 needs 0001 (it extends 0001's census).

They apply in order on stock r475 (release `v19-8e821c729-r475`, tree `be75d2448`), and everything below was measured there. r476 differs from r475 only in `common/speculative.cpp`, and both patches apply to it unchanged with `git am`.

## 0001: the int8 kernel (bit-identical, on by default)

6 files, +697: `mmq-moe-kq.cu` / `.cuh` (new), a hook in `launch_mul_mat_q` (`mmq.cuh`), the census in `common.cuh` / `ggml-cuda.cu`, test cases.

- **What it replaces:** `mul_mat_q_routed_compact` at J = 32 with `GGML_PREC_Q8` activations, for Q4_K, Q5_K and Q6_K expert matrices. That is the launch the routed batch of a 256-expert, 8-per-token model takes at `-ub 2048` (about 64 rows per expert).
- **Same arithmetic:** the weights are unpacked and scaled as `load_tiles_q4_K` / `_q5_K` / `_q6_K` do, and the dot products are those of `vec_dot_q8_1_q8_1_mma` / `vec_dot_q6_K_q8_1_mma`, with the same roundings in the same order. So dst is the same as MMQ's, bit for bit.
- **What differs is data movement:**
  - each wave reads its own weight rows straight into the WMMA A registers, with no LDS for the weights or their scales (the scales move between lanes by DPP);
  - a workgroup covers 256 rows for the same 32 tokens;
  - a lane writes its 8 consecutive rows of a token with two 16-byte stores.
- **When it leaves the launch to MMQ:**
  - another J, or Q4 activations;
  - more than one sample;
  - an in-place expert source (`routed_src.on`; nothing sets it in r475);
  - not RDNA4;
  - more than one device.
- **With the expert cache** (host experts): the cache hands MMQ either the staged table or an arena-backed copy with the remapped routing. This kernel reads the same `mmq_args` as MMQ, so it runs there too, with the same bits (measured below).
- **Switches:**
  - `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`: off (the kill switch).
  - `GGML_CUDA_MOE_KQ_GEMM_CHECK=1`: a diagnostic. MMQ runs, then this kernel runs into a NaN-filled copy of dst, and the values that differ bit for bit are counted. A log line is written for the first 8 calls, for every call with a difference and for every 200th call. Only the columns an expert writes are compared; the slots no expert writes are counted and reported, not compared. It is slow.
  - `GGML_CUDA_MOE_KQ_CENSUS=1`: when the context is freed, one `MOE_KQ_CENSUS` line counts the launches the kernel took and why it left the others to MMQ (`mmq_j`, `mmq_q4`, `mmq_in_place`, `mmq_other`). These are host-side counts, so a replayed graph adds nothing.

## 0002: the f16 variant (changes values, off by default)

7 files, +514 / -7: `mmq-moe-kq-f16.cu` / `.cuh` (new), two hooks in `mmq.cu`, the census extended, two test comments.

- **What it replaces:** the q8_1 quantize and the routed MMQ kernel for the same expert types, in both MUL_MAT_ID paths: the single one and the gate / up pair.
- **How it computes:**
  - **Weights:** each wave reads its own weight rows into registers and turns them into f16 there.
    - A Q4_K / Q5_K value goes into the mantissa of the half 1024 + q (`0x6400 | q`). The weight is then `q * (d*sc) + (-dmin*m)` in one packed half fma, with the scale pair computed in half as `load_tiles_q4_K` does.
    - A Q6_K value is `(q - 32) * (d*sc)` in half.
  - **Activations:** the f32 rows of src1, rounded once to f16 when they are staged in LDS. For gate / up, where src1 is one row per token, a small f16 pre-pass does this instead.
  - **Accumulation:** f16 WMMA, accumulating in f32 over the whole row. There is no per-sub-block scaling of integer dot products.
- **Why it is opt-in:** the values change, so the text changes. On our own branch (not stock), on the activations of a real run, it was closer to the f32 product than MMQ: the normalized mean squared error against f32 was 1.3e-7 to 5.1e-7, against 0.9e-4 to 4.7e-4 for MMQ. Qwen4-35B-A3B's KLD against an all-f32 reference stayed within the noise floor, as MMQ's does.
- **Switch:** `GGML_CUDA_MOE_KQ_F16=1` turns it on. It takes over before MMQ is reached, so 0001 does not run for the matrices it takes.
- **When it declines:** other types; an expert count outside 8 to 1024; K not a multiple of 256; the SWIGLU-into-MMQ fold; native FP4; the fused-gate paths; not RDNA4.
- **Census:** the `MOE_KQ_CENSUS` line gains `f16` (calls taken) and `f16_declined`.

## Exactness

One R9700 (gfx1201), Linux, ROCm 10.0, r475. `ROCBLAS_USE_HIPBLASLT=0` and `GGML_CUDA_MOE_KQ_CENSUS=1` in every run.

**`test-backend-ops -o MUL_MAT_ID`** (`logs/test-backend-ops.txt`):

| build | default | `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` | `GGML_CUDA_MOE_KQ_F16=1` |
|---|---|---|---|
| stock r475 | 1506 / 1506 | — | — |
| + 0001 | 1515 / 1515 (int8 took 18 launches) | 1515 / 1515; 18 launches checked, 0 differ | — |
| + 0001 + 0002 | 1515 / 1515 (same census as 0001 alone) | 1515 / 1515; 18 launches checked, 0 differ | 1515 / 1515 (f16 took 42 calls) |

- The nine extra cases are 0001's: Qwen4-35B-A3B's routed shapes (256 experts, 8 per token, 512 tokens) for each of the three types. They cover gate / up 2048 -> 512, per slot and with src1 broadcast, and down 512 -> 2048.
- The check logs its first 8 calls, every call with a difference and every 200th. A launch with any differing value is always logged, so the census count is the number of launches compared.

**`llama-server`, greedy** (`logs/run.log`; one fresh process per arm, two decodes of 256 tokens per arm). In every configuration below, the 0001 arms read the same text as stock: both patches at their default (`V`), the check arm (`C`), and in the first configuration also 0001 alone (`V1`). The f16 arm reads a different text, as expected.

| configuration | decode text (sha1) | int8 launches per arm (census) | check arm |
|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL, the model's 8 experts, GPU only | `ea42df1d1eaf`, `826630cf5b01` | 4,095 (234 more at J != 32) | 4,095 compared, 0 differ |
| Qwen3.6-35B-A3B UD-Q4_K_M, GPU only | `4f1db3f798f5`, `0becac60518b` | 4,095 (234) | 4,095 compared, 0 differ |
| Qwen4, `-ncmoe 20`, `MOE_EXPERT_HEATMAP=load`, auto arena (10,984 MiB: every host expert resident) | `ea42df1d1eaf`, `826630cf5b01` | 1,521 (234) | 1,521 compared, 0 differ |
| the same with `MOE_EXPERT_CACHE_MIB=3072` (a partial arena) | `ea42df1d1eaf`, `826630cf5b01` | 1,521 (234) | 1,521 compared, 0 differ |
| Qwen4, `-np 2`: a 2.5K and a 4K prompt in one request, prefilled in one batch | `22d658b06bc9`, `53cc8332b01d` | 351 (351) | — |
| Qwen4, `--spec-type draft-mtp --spec-draft-n-max 3`, 4K-token prompts | `93e2b4afdc25`, `a8ff2e4299e6`; acceptance 144/329 and 152/307 in every arm | 480 | 480 compared, 0 differ |

- The top-10 of the first token after three 2K-token prompts (prefill logits only, `n_probs 10`) is identical between stock and 0001 in the GPU-only and host-expert configurations.
- With 1K-token prompts (`draft-mtp`, run first) no launch reaches J = 32, so 0001 did not run there (census `int8=0`). That is why the MTP row above uses 4K-token prompts.

## Results

GPU only, `-ngl 99 -fa on -np 1 -ub 2048 -b 2048`, f16 KV, no draft, the `--fit` context; Qwen4 with `-ot per_layer_token_embd=CPU`.

- **Each arm:** a fresh server, then one discarded 4K prompt. Then three 4K prompts, two 8K and one 32K, from a Chinese text with `cache_prompt` off. Then two decodes of 256 greedy tokens after 1K-token prompts from an English text.
- **Rounds:**
  - Qwen4: a stock warm-up, then S V F F V S S F V, then C and V1 (V1 = 0001 alone, one round).
  - Qwen3.6: a stock warm-up, then S V F F V S, then C.
- **Reported:** prefill t/s (the mean over every prompt of a size) and decode ms per token.

**Qwen4-35B-A3B UD-Q4_K_XL** (S, V, F three rounds each):

| | stock r475 (S) | + 0001 alone (V1) | + 0001 + 0002, default (V) | + `GGML_CUDA_MOE_KQ_F16=1` (F) |
|---|---|---|---|---|
| prefill 4K, t/s | 4,614 | 4,826 (+4.6 %) | 4,819 (+4.4 %) | 4,920 (+6.6 %) |
| prefill 8K, t/s | 4,888 | 5,117 (+4.7 %) | 5,088 (+4.1 %) | 5,249 (+7.4 %) |
| prefill 32K, t/s | 5,073 | 5,322 (+4.9 %) | 5,329 (+5.0 %) | 5,473 (+7.9 %) |
| decode, ms per token | 9.78 | 9.70 | 9.75 | 9.75 |

**Qwen3.6-35B-A3B UD-Q4_K_M** (two rounds each):

| | stock r475 (S) | + 0001 + 0002, default (V) | + `GGML_CUDA_MOE_KQ_F16=1` (F) |
|---|---|---|---|
| prefill 4K, t/s | 6,856 | 7,287 (+6.3 %) | 7,568 (+10.4 %) |
| prefill 8K, t/s | 7,098 | 7,547 (+6.3 %) | 7,858 (+10.7 %) |
| prefill 32K, t/s | 6,052 | 6,384 (+5.5 %) | 6,591 (+8.9 %) |
| decode, ms per token | 8.83 | 8.82 | 8.86 |

- Decode is flat as expected: one token per step does not reach the routed GEMM.
- **Host experts:** we make no speed claim. Decode per token came out at one of two levels depending on the process (about 10 to 13 ms, or 25 to 29 ms), in stock and patched arms alike. The prefill rates are in `logs/run.log`.

## Not covered

- **More than one GPU:** not run. That is why 0001 turns itself off with several devices. 0002 has no device-count check and is unmeasured under `-sm layer` or `-sm tensor`.
- **Other architectures:** RDNA4 only. Both kernels use gfx12 WMMA, and RDNA3 is not enabled.
- **Other J:** 0001 runs only where MMQ picks J = 32, which is about 64 rows per expert. Short prompts give fewer rows (a 1K-token prompt gave J != 32 above). More experts per token give more rows: with `--override-kv <arch>.expert_used_count=int:17`, about 136 rows per expert, MMQ picks J = 128. In both cases 0001 does not run, and the census reports it as `mmq_j`.
- **Windows:** not built.

## Logs

- `logs/run.log`: every run above, with one line per arm and round (prefill rates, decode text hashes, census, check counts) and the summaries.
- `logs/test-backend-ops.txt`: the six `test-backend-ops` runs (summary, check lines, census, the nine added cases).
- `logs/mkqcheck.py`: the server driver (one configuration per call); its header lists the configurations and the environment it reads.
