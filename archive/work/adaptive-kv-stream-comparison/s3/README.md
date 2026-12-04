# `s3/` — the S3 harness, and the recipe a readable rate needs on this shape

Two scripts and a record of the measurement pins.  **Read `run.sh`'s header and this file before quoting any
number from this directory**: on Qwen3.8-Flash-Next a rate arm is unreadable unless every pin below is in place,
and each of them was added because an arm was wrong without it.

```bash
# one arm, one process, ~1-3 min.  Never two at once (AGENTS.md rule 7).
cd archive/work/adaptive-kv-stream-comparison/s3
P12=~/.cache/rdna-boosts/s3prompts/prose12.txt          # 63 015 tokens (prose-rdna-boosts.txt x 12)
CTX=131072 UB=4096 B=4096 WINDOW=8192 ./run.sh arm-name "$P12" 2000
# WINDOW=0 is the resident control; WINDOW=<cells> the windowed arm.  MODEL/CTX/NCMOE/LME are env too.

./sweep-ub.sh                # the ubatch sweep (ub x {default, forced gather, forced stage})
```

## The six pins (all of them, or the number is not a number)

| # | pin | what it fixes | the signature without it |
|---|---|---|---|
| 1 | **`-ub/-b 4096`** | the graph width. Prefill is 938 (`ub 512`) / 1 850 (`2048`) / **2 321** (`8192`) t/s at 21 k — the `llama-cli` default is 512, i.e. 40 % of the shape | every prefill rate in this campaign before 2026-12-03 was a `ub 512` number |
| 2 | **`MOE_EXPERT_HEATMAP=load`** (the harness sets it) | the expert-residency PRIOR. The family **writes its `.moe-heatmap` sidecar back at teardown** (measured: mtime advanced on every arm), so the W=0 arm and the W=8192 arm seed different expert sets and the second run starts from what the first learned | a 9-19 % spread between identical arms, and a window cost that read −6 % instead of −16 % |
| 3 | **the sidecar is `chmod 444`** | the same prior, against a run that forgets the env var. `MOE_EXPERT_HEATMAP=load` is honoured (load + seed, never write) and a read-only file is "honoured as frozen at open time" | `sha256` of the map moves during the session; verify with `sha256sum` before/after an arm |
| 4 | **`-lm dio -lzm mlockr`** | the HOST residency of the 71 GB model on a 93 GB box. The host-expert pool fills on demand from a *pageable* hole set; without these, an expert miss is served from a page cache that is evicting the model | **bimodal decode, 45.0 vs 50.6 t/s, with IDENTICAL hit/reach counters (2775156/2882530) and an identical arena** — the work is bit-identical, only the host read latency moves |
| 5 | **`-n 2000`, and repeat** | Flash-Next decode is dominated by expert streaming: `-n 8` or `-n 32` is noise (the 1 M ceiling arm read 37.6 at `-n 8` and **61.9** at `-n 2000`) | arms "differ" by 20-50 % that does not reproduce; two runs of one arm land 12 % apart |
| 6 | **`HIP_VISIBLE_DEVICES=0`** (the harness exports it) | device selection. This box has ONE R9700; an unpinned `-sm tensor` arm is a single-device split | a `-sm tensor` arm reported as "3-device" (the S2 correction) |

Two more habits, from the delivery's `AGENTS.md`: no `-lv` on a rate arm (`-lv 4` only when the census is the
subject — it costs 1-3 %), and `ROCBLAS_USE_HIPBLASLT=0` on a fresh-process A/B (not needed on this ROCm 10.2
line, where hipBLASLt offers ONE candidate per call — `scripts/check-hipblaslt-lottery.sh`).

## Is this arm readable?  (check before quoting)

1. **Two runs, ≤2 % apart.** If they are not, find the pin that is missing — do not average them.
2. **The transport decision is named** if prefill is the subject: `-lv 4` and `grep 'transport: fill'` → the
   `ratio` and `gather|STAGE`. Two arms on different transports differ by 22-43 % and the KV is not the reason.
3. **The arena is named** (`-lv 4`, `grep 'arena [0-9.]+ MiB of'`): the window's whole point is that this number
   GROWS, and a decode difference is often the arena rather than the KV.
4. **The heatmap did not move**: `sha256sum <model>.moe-heatmap` before and after (`3c5106ba…` at the time of
   writing).
5. **The census is non-vacuous** where the S2/S3 mechanism is the subject: `-lv 4` and
   `grep 'KV stage'` → `staged N of M launch(es)`. On this shape it reads **staged 0 of 0** — see
   `PROGRESS.md` §S3.2/§S3.4: this model stages nothing at decode, so a "staged vs `LLAMA_KV_STAGE=0`" pair here
   is two identical arms.
6. **`GGML_CUDA_FA_STAGE_PROBE=1`** (fork `1b64cfd2a`) when the *cause* of a non-engaging stage is the question:
   it prints the dispatch (kernel family) and every operand of the engagement predicate per launch.
