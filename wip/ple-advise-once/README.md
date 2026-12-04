# wip/ple-advise-once: qwen4exp -- madvise each host PLE page once, again after reclaim

*Written by Claude (an AI model), which also made and measured the change.*

## What

`llm_graph_input_ple::set_input()` (qwen4exp, host-table path) calls `madvise(MADV_WILLNEED)` once for every gathered row. A 2,048-token prompt ubatch gathers about 33k rows. Once their pages are resident, those calls change nothing and cost about 24 ms of host time per ubatch on this machine.

The patch adds a bitmap on `llama_model_qwen4exp` (one bit per page of the table, `std::atomic<uint64_t>` words, about 336 KiB for the 10.7 GiB table) and uses it as follows:

- **Prompt-sized batches** (4,096 rows or more): each page goes to `madvise` only the first time it is gathered.
- **After reclaim:** a page given once can be reclaimed later. So the marks are forgotten whenever `/proc/vmstat` reports file-page reclaim since the previous batch: `pgsteal_file` (or the `pgsteal_*` sum on an older kernel) plus `drop_pagecache`. They are also forgotten when the file cannot be read, and on non-Linux systems. Under memory pressure the gather therefore takes the per-row path again.
- **Smaller batches** (decode steps) keep the per-row call. Their few rows cost less than reading `/proc/vmstat`.
- **Unchanged:** the gathered bytes, the Windows `PrefetchVirtualMemory` branch, and the managed lazy-reader path.

Switches and files:

- `LLAMA_PLE_ADVISE_ONCE=0`: the per-row call everywhere (kill switch).
- `LLAMA_PLE_CENSUS=1`: prints madvise calls, skipped rows and resets when the model is freed.
- Files: `src/models/qwen4exp.cpp` (the POSIX branch of the gather and `ple_reclaim_count()`) and `src/models/models.h` (the bitmap and the census counters).

## Relation to `wip/ple-residency`

That campaign found the per-row `madvise` loop **load-bearing on a box short of RAM**: removing it cost 40 % of prefill. It also found that a conversation touches a small fraction of the table.

This patch does not remove the loop:

- A page is skipped only if it was given in an earlier batch and no reclaim of any file page has happened since.
- Every page that may have left the page cache still goes through WILLNEED.
- It does not change any residency policy (`--lazy-mode`, `mlock`, a row store), so it is independent of that campaign's open decisions.

An earlier version marked pages once for the whole run, in every batch size, and was withdrawn before submission. Under memory pressure it lost 2.5–3.5 % of decode, because pages reclaimed after their first WILLNEED were faulted back one at a time (table below).

## Why it shows up

The gather runs on the host in `set_inputs`, before the graph is submitted. Without a draft, the previous ubatch's GPU time mostly hides it.

With `--spec-type draft-mtp` the host waits for the target after every prompt ubatch before the drafter runs. The next ubatch's input preparation then sits on the critical path while the GPU idles. Host timers on our own branch (r415 plus our patches, not stock) put about 31 ms of that preparation on the PLE input, of which about 24 ms was `madvise`. The draft context's own PLE input pays the same cost.

## Measurements

Stock `v18-81a22ceb7-r421` against r421 plus this patch, on Linux with one R9700 (gfx1201) and ROCm 10.0.

- **Model and flags:** Qwen4-35B-A3B UD-Q4_K_XL, `-ot per_layer_token_embd=CPU -ngl 99 -fa on -c 65536 -ub 2048 -b 2048`, f16 KV, `cache_prompt` off.
- **Per arm:** a fresh server, a warm-up, four chat requests, two 8,192-token prompts, one 32,768-token prompt, then 256 greedy tokens after a 1,024-token prompt.
- **Order:** stock and patched arms interleaved.
- **Reported:** the second 8K prompt and the 32K prompt (ms), and decode (t/s).

**Enough RAM** (the table's pages warm from earlier arms; with `-np 4` a 32K prompt does not fit a slot of `-c 65536`; for the `-ncmoe` rows the `.moe-heatmap` file was restored from one snapshot before each arm, which otherwise drifts with run order):

| Configuration | Stock 8K | Patched 8K | Stock 32K | Patched 32K |
|---|---|---|---|---|
| `draft-mtp` n3, `-np 1` | 2,396 / 2,424 | 2,319 / 2,339 (−3.4 %) | 10,122 | 9,886 / 9,928 (−2.2 %) |
| no draft, `-np 1` | 2,074 | 2,025 (−2.4 %) | 8,509 | 8,475 |
| `draft-mtp` n3, `-np 4`, four prompts in one request | 2,424 | 2,352 (−3.0 %) | — | — |
| no draft, `-np 4`, four prompts in one request | 2,078 | 2,024 (−2.6 %) | — | — |
| `draft-mtp` n3, `-ncmoe 20`, `MOE_EXPERT_CACHE_MIB=3072` | 3,039 / 3,040 | 2,947 / 2,950 (−3.0 %) | 12,277 | 12,106 / 12,106 (−1.4 %) |
| no draft, `-lzm off` (table resident in RAM) | 2,072 | 2,022 (−2.4 %) | 8,484 | 8,456 |

**Short of RAM:** the server runs in a user systemd scope with `MemoryMax` and `MemorySwapMax=0`.

- The scope's anonymous memory is 2.91 GiB, so the table's page cache gets the rest of the limit.
- Before each arm, `posix_fadvise(DONTNEED)` drops the table file's cached pages. Every arm therefore starts cold and its pages are charged to its own scope.
- The kernel reclaimed about 314k (3,600M) and 401k (3,300M) file pages per arm.

| Limit | Build | 8K | 32K | Decode |
|---|---|---|---|---|
| 3,600M | stock | 2,410 / 2,418 | 11,445 / 11,491 | 67.0 / 66.9 |
| | earlier version (withdrawn) | 2,325 / 2,326 | 11,296 / 11,308 | 65.3 / 65.5 |
| | this patch | 2,325 / 2,335 | 11,345 / 11,356 | 67.1 / 67.0 |
| 3,300M | stock | 2,399 / 2,422 | 11,684 / 11,716 | 66.9 / 66.8 |
| | earlier version (withdrawn) | 2,324 / 2,347 | 11,544 / 11,679 | 65.0 / 64.2 |
| | this patch | 2,323 / 2,344 | 11,588 / 11,655 | 66.0 / 65.5 |

- Under pressure the patch forgot its marks 5 times (3,600M) and 8 times (3,300M) in a run, and kept about 3 % of the 8K gain.
- Its decode takes the same code path as stock. The 3,300M pair is 1–2 % lower, which we read as page-cache composition after the prompt phase or noise; the 3,600M pair matches stock.

**Census**, no draft, enough RAM, the same requests:

| Arm | madvise calls | rows skipped |
|---|---|---|
| `LLAMA_PLE_ADVISE_ONCE=0` | 848,864 | 0 |
| patched | 420,626 | 428,238 (1 reset: the first batch) |

## Correctness

- Every arm above produces the same greedy text in stock and patched: the four chats, the 256-token decode, and each concurrent output. The tool-call request matches except for the random tool-call id.
- Draft acceptance is also identical, including per prompt in the `-np 4` arms.
- The bitmap is shared by the target and draft contexts. The `draft-mtp` arms cover that, including `-np 4`.

## Not covered

- **Windows:** not built or run. That branch is unchanged.
- **Machines and models:** one machine, one drive, one GGUF (UD-Q4_K_XL). The page logic does not depend on the table's type. No other model takes this path.
- **Reclaim that the counters do not see:** for example, `MADV_PAGEOUT` from another process on the same file. The marks would not be reset, and a page dropped that way would be faulted in by the gather threads instead of the WILLNEED batch.
- **Memory pressure:** only emulated, with a cgroup limit on this one box, not with the 26.8 GiB table of `wip/ple-residency` on a machine at its RAM ceiling.
