# `gpu-multi/logs/` — the rocprofv3 evidence behind the tensor-split finding

These four traces are what `README.md` → *"Why the tensor-split stage LOSES"* and `PROGRESS.md` §S4 are read from
(the per-launch FA / all-reduce / `mul_mat_vec_q_ksplit` table, the copy-engine busy figure, the exposed-fill
number).  They are **evidence, not a deliverable**: nothing here is applied, built or read by the delivery.

**They are FILTERED and COMPRESSED** (2026-12-04, the maintainer's ruling).  The raw traces were 85.7 + 84.8 +
38.6 + 37.7 MiB of CSV (≈247 MiB, two of them over GitHub's 50 MiB warning on the first push of this record).
Each file below keeps the **last 2.0 s of its trace** — the steady-state window the tables are sampled from —
and carries a `.gz` suffix.  What was dropped is the model load, the prefill and the early decode, none of which
any quoted number uses.

| file | what it is | full trace | kept |
|---|---|---|---|
| `rp64-stage_kernel_trace.csv.gz` | dense 27B, `-n 64`, 63 k, 2 devices (0,2), `--split-mode tensor`, `--kv-window 8192`, stage ENGAGING (the fan-out) | 218 730 rows / 85.7 MiB / 50.5 s | 65 046 rows / 1.6 MiB |
| `rp64-off_kernel_trace.csv.gz` | the same arm with the fan-out declined (the in-place read; `Generation: 17.8` vs `15.7` t/s) | 216 246 rows / 84.8 MiB / 49.6 s | 74 952 rows / 1.6 MiB |
| `rp-ts-stage_kernel_trace.csv.gz` | as `rp64-stage`, at `-n 8` (the short arm) | 101 130 rows / 38.6 MiB / 46.9 s | 19 238 rows / 0.5 MiB |
| `rp-ts-off_kernel_trace.csv.gz` | as `rp64-off`, at `-n 8` | 98 646 rows / 37.7 MiB / 46.4 s | 19 154 rows / 0.4 MiB |
| `rp64-*_memory_copy_trace.csv.gz`, `rp-ts-*_memory_copy_trace.csv.gz` | the copy-engine side of the same four runs (H2D fills), same filter | 8.9-13.8 k rows each | 72-2 042 rows each |
| `*.out` | the `rocprofv3` stdout of each run: the exact command line, the rocprof timing summary and the run's `Prompt:` / `Generation:` footer | — | verbatim |

The exact command line of each arm is line 2 of its `.out` (so a re-run needs no reconstruction from prose): all
four are the dense `Qwen3.8-27B-UD-Q4_K_XL`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 131072 --kv-window 8192
-temp 0 --seed 42 -lm mmap -ub 4096 -b 4096 --split-mode tensor`, the prompt `prose12.txt` (63 015 tokens),
`-n 64` (`rp64-*`) or `-n 8` (`rp-ts-*`), with `HIP_VISIBLE_DEVICES=0,2`.

## Reading them back

```bash
gunzip -c rp64-stage_kernel_trace.csv.gz > /tmp/rp64-stage_kernel_trace.csv
python3 ../../lm/decodewin.py /tmp/rp64-stage_kernel_trace.csv   # per-kernel totals over the decode window
zcat rp64-stage_memory_copy_trace.csv.gz | awk -F, 'NR>1 {d+=$8-$7; n++} END {print n" copies, "d/1e6" ms"}'
```

The filter was: `Start_Timestamp >= max(End_Timestamp) - 2e9` (ns), header preserved, quoting preserved
(`csv.QUOTE_ALL`, the rocprofv3 form).  A re-analysis of a *slot* inside those 2 s reproduces the published
table; a re-analysis of the prefill is not possible from these files and was never quoted.
