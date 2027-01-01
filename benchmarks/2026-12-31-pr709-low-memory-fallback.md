# PR #709 -- ggml-cuda device-memory fail-soft (r722, 2026-12-31)

**Submission.**  `@briansp2020` PR #709 (`wip/low-memory-r720`): QSA3 prefill scratch falls back to the
no-scratch VEC kernel when the workspace cannot be allocated and retries the packed kernel after 1024 launches;
graph instantiation OOM releases the context's other captured graphs and cached pool blocks not used by the
current capture, then retries once; legacy pool OOM after its own flush releases cached blocks held by other
legacy pools whose contexts last computed on the same thread, then retries once.  No new switch or env var.
Archived at `archive/work/pr-709-low-memory-r722/RESOLUTION.md` with the contributor's README, two patches and
logs, plus this session's low-memory repro scripts/logs.

**Contributor's report (gfx1100, Linux, ROCm 10.1, legacy pool, Qwen4-35B-A3B UD-IQ4_XS, `-c 262144
--kv-window 196608 -np 2 --kv-unified`, q8_0 KV, MTP drafter; recorded as theirs, not reproduced here on that
ROCm line):** with another program taking the last free VRAM the server aborts on stock; commit 2 alone still
aborts; both commits pass the 30 MiB-free mixed arm 4/4, and with `HSA_NO_SCRATCH_RECLAIM=1` pass the 0 MiB
mixed 7/7, 30 MiB mixed 5/5 and 0 MiB growing 7/7 arms; the remaining "both commits" aborts are the ROCm
runtime reclaiming ~300 MiB of queue scratch and failing to reacquire it (`HSA_STATUS_ERROR_OUT_OF_RESOURCES`
in `flash_attn_ext_f16`).  Contributor checks with memory to spare: same greedy text/speed as stock;
`test-backend-ops` `FLASH_ATTN_QSA` 59/59 and `FLASH_ATTN_EXT` 8165/8165; `test-thread-safety` (4 contexts x 4
threads) 2/2.  Only gfx1100 one GPU was tested by them; commit 2 and the cached-block release are legacy-pool
only (`GGML_HIP_NO_VMM=ON`).

**Delivery validation (gfx1201 `soar`, ROCm 10.2; legacy build `build-rocm-alt` configured
`GGML_HIP_NO_VMM=ON GGML_HIP_RCCL=OFF`).**  Low-memory harness: Qwen4-35B-A3B Q4_K_M, 1 GPU, `-c 131072
-b/-ub 4096 -fa on -ctk q8_0 -ctv q8_0 --fit on`, warm request 1201 tokens, then
`utilities/ballast/gpu-ballast --leave-free 0.10` and a 40 001-token request.

| arm | result |
|---|---|
| default VMM build | WARN `no memory for the scratch at 4096 K/V cells, using the slower kernel without scratch for now`; request completes 2889.5 t/s prompt; server alive |
| legacy `NO_VMM` build | same WARN; request completes 2793.1 t/s prompt; server alive |
| legacy `NO_VMM` + MTP sidecar (`--spec-type draft-mtp --spec-draft-n-max 3`) | `ROCm pool[0]: out of memory for 33.65 MiB, released 18.32 MiB cached by the other pools on the device, retrying` (later 266.87 / 17.97 MiB releases), QSA3 WARN, then a later unrelated `ggml_cuda_try_fuse` OOM abort at 0.10 GiB free (also with `HSA_NO_SCRATCH_RECLAIM=1` on ROCm 10.2; the contributor's no-shortfall pass is ROCm 10.1) |

**Unchanged default-path checks on tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`.**  `validate-set.sh` PASS;
whole-set `all` builds rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh` 16/16 all three;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 env-exempt); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `test-backend-ops -o FLASH_ATTN_QSA` 59/59 on all three; `test-thread-safety` PASS;
`gate-graph-replay-width.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0
`94d1f9071ec4`, bf16 `9fde951db8b9`); `gate-host-pool.sh` 64/64 (`156 chars sha=83d058e8af9c`); MTP four-axis
Protocol A `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K
`2167 5ebd156073f6`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 32.81 / 144.01 / 237.03 t/s);
coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), fingon 9B `116 chars sha=0fcee4c7c9cb`,
halo 4B `111 chars sha=7e6229b260f6`; GPU journals clean.  **Not run:** NVIDIA/CUDA; the contributor's full
`FLASH_ATTN_EXT` matrix and their ROCm 10.1 no-shortfall arms are recorded as theirs.

**Contributor follow-up (2027-01-01, PR #709 comment 8281851520).**  2x R9700 `-sm tensor` (ROCm 10.2, legacy
pool, NemoChonk Nano 384K): ~400 MiB free per card passed 4/4; at 24-47 MiB free the next 100K prompt completed then
4/4 aborted in early tool calls with rocBLAS `CUBLAS_STATUS_ALLOC_FAILED` (outside PR #709; `TODO` #515);
`HSA_NO_SCRATCH_RECLAIM=1` made no difference either way; `hipMemGetInfo` read 0 free while sysfs
`mem_info_vram_used` showed ~400 MiB available.  Contributor arms, not re-run here.
