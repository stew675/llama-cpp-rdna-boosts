# `lm/` — the `--load-mode` A/B harness (the S3.7 session)

Three tools and their logs.  **Read `../PROGRESS.md` §S3.7 first**: it holds the result (the loss is in the
RECURRENT-layer kernels, not in the stage or in any buffer) and the reason this directory is parked until r417.

```bash
# one arm, one process, ~1.5-2 min at 63 015 tokens / -n 64.  Never two at once (AGENTS.md rule 7).
./probe.sh none-r1 -lm none                    # rate + a /proc + sysfs sample every 2 s
./probe.sh c-none -lm none -lv 4               # census arm (-lv 4 only; never -lv 3, never on a rate arm)
N=64 WINDOW=0 ./probe.sh resident-mmap -lm mmap         # the resident control
LLAMA_KV_STAGE=0 ./probe.sh off-none -lm none           # the stage-off control
```

| tool | what it answers |
|---|---|
| `probe.sh <name> [llama-cli args]` | run ONE arm and sample `/proc/<pid>/status`, `/proc/<pid>/smaps_rollup` and `mem_info_gtt_used`/`mem_info_vram_used` every `SAMPLE_S` seconds into `logs/<name>.samples`.  The columns are the mechanical fingerprint: a rate difference with equal columns is **not** a memory-provenance effect.  `MODEL PROMPT N CTX WINDOW SAMPLE_S CARD LLAMA` are env |
| `decodewin.py TRACE.csv` | aggregate a `rocprofv3 --kernel-trace` over the **decode window only**, starting at the first decode-shaped `flash_attn_ext_f16<256, 256, 4, 8, …> gx=128` dispatch, so the 63 k prefill (which dominates a whole-trace aggregate) is excluded.  This is the instrument that found the GDN kernels |
| `overlap.py TRACE.csv COPY.csv` | **the one that named the defect**: copy-engine busy, kernel busy, and the length of their *intersection* inside the decode window — i.e. how much of the fill time is hidden behind compute.  `mmap` 86.6 % hidden, `none` 62.7 % |
| `idlebucket.py TRACE.csv [ms]` | union-idle per time bucket: where in the window the GPU is starved (the `none` arm's ~12 ms per 40 ms bucket) |
| `gaps.py` / `streamgap.py` / `gapcorr.py` | the hole census: how many gaps, which stream, which kernel pairs, and which HIP API call the host was inside — `gapcorr.py` plus `apidecode.py` is how "the host is inside a sync" was separated from "the host is starving the queue" |
| `timeline.py TRACE.csv COPY.csv [start_ms] [span_ms]` | an interleaved kernel + copy slice, for reading one step by eye |
| `apidecode.py HIP.csv TRACE.csv` | the HIP API calls inside the decode window, by total duration, count and mean — the call *counts* are the code-path fingerprint (they are identical between the two arms) |
| `rpsum.py TRACE.csv [COPY.csv]` | a 0.5 s bucket table of kernel-busy vs H2D-copy time plus the whole-run kernel families — for checking that copy-engine volume and overlap are equal between arms |
| `kfdstat.sh <name> [args]` | `sudo`-samples `/sys/kernel/debug/kfd/proc/<pid>/` **during** a run — on this kernel it exposes only `pasid_*` queue ids, so rocm #12528's `evicted_ms` is not readable here |

```bash
# the profile (both modes; ~2 min each, ~110 MB of CSV per arm -- prune them after summarising)
HIP_VISIBLE_DEVICES=0 rocprofv3 --kernel-trace --memory-copy-trace -f csv -o logs/rp-none -- \
  ~/llama.cpp/build-rocm/bin/llama-cli -m /llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 131072 -n 8 -f ~/.cache/rdna-boosts/s3prompts/prose12.txt \
  --kv-window 8192 --temp 0 --seed 42 --no-display-prompt --single-turn -lm none
python3 decodewin.py logs/rp-none_kernel_trace.csv
```

The traces are **not** committed (216 MB of CSV, reproducible from the command above); the summaries that back
§S3.7 are `logs/decode-*.txt` and `logs/tail-*.txt`.  The rate arms' logs and samples are committed because the
per-arm numbers in §S3.7's tables come from them.

## Pins that make an arm in this directory readable

```bash
# the arm that excludes the mirror's registration kind (r417 pass, PROGRESS.md §S3.8)
LLAMA_KV_STAGE_HOSTALLOC=1 ./probe.sh ha-none -lm none
# its non-vacuity check: AnonHugePages and VmLck are 2162688 kB at the default and 0 with the arm
tail -2 logs/ha-none.samples logs/none-r1.samples
```

Same `s3/README.md` six pins apply where they apply (`-ub` matters only for prefill; the heatmap pin is a
Flash-Next MoE concern).  For **this** A/B the ones that actually bite are: `HIP_VISIBLE_DEVICES=0`, no `-lv` on a
rate arm, one arm at a time, two runs within 2 %, and — the new one — **`GGML_CUDA_DISABLE_GRAPHS=1` for any
event-based timing**, because decode is captured and every event recorded inside a captured launch measures the
capture iteration (that is what made an earlier `WAIT EXPOSURE` reading meaningless).
