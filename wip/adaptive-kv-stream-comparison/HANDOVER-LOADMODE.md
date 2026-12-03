# HANDOVER → the `--load-mode` × pinning session

> **STATUS 2026-12-03 (updated after r417): re-measured on r417 and the split is UNCHANGED — `mmap` 24.7/24.7,
> `none` 16.5/16.6 — so it is NOT the GDN rollback engine, and the loss is now pinned to a COPY-OVERLAP defect:
> the fills' copy-engine time that is hidden behind compute reads **86.6 % in `mmap` and 62.7 % in `none`**, with
> identical copy volume (269.9 ms both) and identical copy duration, and `LLAMA_KV_STAGE_NO_SERVE` shows the fills
> alone costing 7 % of step time in `mmap` vs 35 % in `none`.  Read [`PROGRESS.md`](PROGRESS.md) **§S3.8** (the
> r417 pass, with the 2x2 that puts the whole effect inside the stage path, the exclusion table and the next two
> candidates) and then **§S3.7** (the first pass: the buffer/fingerprint exclusions and the kernel localisation).
> The ladder below (§1 reproduction, §2 the exclusion table, §4 the maintainer's adapter, §5 the fallback) is
> unchanged and still owed; §S3.8 says which step is next.
>
> **Both passes' exclusions, so they are not re-derived:** §S3.7 excludes the model-buffer placement
> (`LLAMA_DEVICE_INPUT=1` leaves no host model buffer in either mode and the split survives, 24.3 vs 15.9),
> the whole process page fingerprint (RSS / `VmLck` / `VmPin` / THP / GTT / VRAM equal to the kilobyte), and
> proves with a **correct** poison arm that the kernel consumes the stage in *both* modes; §S3.8 adds the
> two-instantiation stage-off 2x2 (`mmap` 539.8 ms vs `none` 539.7 ms, 7 gaps each — the load mode does
> nothing without the stage) and the mirror-allocation arm (`LLAMA_KV_STAGE_HOSTALLOC=1`, driver host pool
> instead of a registered anon range: no change).  `LLAMA_RS_REPLAY=1` was **vacuous** on the r412 tree
> (`rs_replay = false`, `n_rs_seq = 0`) and r417 deleted the arm together with the snapshot engine, so
> "the rollback engine" is not a candidate any more — r417 measured the same split.

**One sentence:** a staged window's decode win (24.7 vs 15.3 t/s) is *silently destroyed* by
`--load-mode dio` / `none` / `mlock` (16.5 t/s), while `auto` / `mmap` / `mmap+mlock` keep it — deterministic,
four runs each way, same binary.  Load mode must be orthogonal to host pinning; it is not.  **This must be solved
(or the fallback the maintainer named must be implemented) before the 3-GPU handoff**
(`HANDOVER-3GPU.md`), because that box will multiply the same effect.

Read this, then `PROGRESS.md` §S3.6 (the measurements and three retractions) and `s3/README.md` (the measurement
recipe — every pin there exists because an arm was wrong without it).

---

## 1. The reproduction, in five minutes

```bash
cd ~/llama.cpp && ~/bin/build-llama-rocm                  # or: cmake --build build-rocm -j16
M=/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf
P=~/.cache/rdna-boosts/s3prompts/prose12.txt               # 63 015 tokens

one() { HIP_VISIBLE_DEVICES=0 timeout 900 ./build-rocm/bin/llama-cli -m $M -ngl 99 -fa on \
        -ctk q8_0 -ctv q8_0 -c 131072 -n 64 -f $P --kv-window 8192 --temp 0 --seed 42 \
        --no-display-prompt --single-turn "$@" 2>&1 | grep -oE "Generation: [0-9.]+ t/s"; }
for m in mmap mmap none none;      do printf '%-5s ' $m; one -lm $m; done   # 24.7 24.7 16.5 16.5
for m in dio none mlock;           do printf '%-5s ' $m; one -lm $m; done   # 16.5 16.5 16.5
```

`--kv-window 0` (fully resident) is 28.0 t/s in every mode; `LLAMA_KV_STAGE=0` is 15.3 t/s in every mode.  So the
*stage* is the only thing that breaks, and it breaks only when the model is not mmap'd.

## 2. What is already excluded, and with what instrument

Do not re-derive these; each was measured in both modes on the same binary.

| candidate | instrument | result |
|---|---|---|
| the fill's transfer rate | events around each fill on the copy stream, rotating 8-sample ring, read at teardown ("FILL RATE under load") | **55.3 vs 54.3 GB/s** — no difference |
| the compute stream stalling on the fill | events around `cudaStreamWaitEvent` on the **compute** stream, 8 samples ("WAIT EXPOSURE") | **0.009 vs 0.007 ms per staged launch** — no stall either way |
| the launcher's decisions | the `-lv 4` census | `staged 1023 of 1024`, `fills 1024 (114 686.25 MiB)`, `slot(s) of 168.00 MiB`, identical |
| graph capture / replay | `graphs reused` = 63 both; and `GGML_CUDA_DISABLE_GRAPHS=1` | the split **survives graphs off** — so it is not replay topology |
| the FA kernel family or the decode shape | `GGML_CUDA_FA_STAGE_PROBE=1` dispatch + launch lines | **identical** (`MMA_F16`, `Qne=[256,1,24,1]`, `Kne=[256,63232,4,1]`) |
| the mirror's huge-page backing | `/proc/<pid>/smaps` `AnonHugePages` | **2.1 GiB of THP in both** (1.42 GiB + 660 MiB + 66 MiB) |
| the mirror being reclaimable | an explicit `mlock()` of the mirror (added; `LLAMA_KV_STAGE_MLOCK=0` is the A/B arm) | **no change** — 24.7 / 16.5 unchanged |
| the ring being host memory | code | ring is `ggml_cuda_device_malloc` = plain device memory |
| the kernel not consuming the stage | `LLAMA_KV_STAGE_NO_SERVE=1` (fills run, launcher never served) | **24.7 served vs 13.9 fills-only vs 15.3 no stage** — the stage IS consumed; fills without service are *worse* than nothing |
| the spill's own in-place read | `LLAMA_KV_STAGE=0` in both modes | **15.3 both** — region reads are mode-independent |

**Two instrument traps to avoid repeating** (both bit this session):
1. Decode is graph-captured by default, so any event recorded inside the launch path measures the **capture**
   iteration only.  Use `GGML_CUDA_DISABLE_GRAPHS=1` when timing, or read counters, not events.
2. `getenv(x) != nullptr` as a boolean hook is wrong: `FOO=0` still activates it.  (An earlier "the stage is never
   consumed" reading was this bug.)  Every hook here now uses `atoi(e) != 0`.

## 3. The two candidate mechanisms from the ROCm record

* **rocm-systems #14771 — `hipHostRegister` is not a pin.**  `hipHostMalloc` returns a *shmem* mapping on the
  normal LRU (`VmLck`/`VmPin` 0); a registered **file-backed `MAP_SHARED`** range is re-read from disk after
  `MADV_PAGEOUT` (+4096 MiB `pgpgin`, `pgmajfault` ≈ 9), and the range stays mirrored after
  `hipHostUnregister`.  Registered pages are treated as *reclaimable cache*, and the kernel silently repopulates
  them.  **This is the only documented mechanism where a process's page provenance changes what a “registered”
  range does.**
* **rocm-systems #12528 — the pin path can be the slow path.**  `hsa_amd_memory_lock` creates a KFD *userptr* BO;
  under host pressure that keeps the process's queues **evicted** ~75-80 % of the wall time (`evicted_ms`
  1.0 s → 146.5 s; a single 45 s SDMA wait *after* pinning).  clr's staging path is ~5× better.
  A throughput guard is explicitly requested there.

This box does **not** expose `/sys/class/kfd/kfd/proc/*/stats` (the node exists; there is no `stats` file), so
`evicted_ms` cannot be read here.  Alternatives: `rocprofv3`/`rocprof` kernel timeline, `/sys/kernel/debug/dri/*/`,
or the 3-GPU box.

## 4. The maintainer's proposal — adapt rather than fight (the main experiment)

> `--load-mode mmap` keeps doing file-mapped loading; `--load-mode dio` (and the other non-mmap modes) should read
> into **anonymous `mmap` + `MADV_HUGEPAGE` + `mlock`** buffers instead of heap, i.e. own the allocation.

Why it is a plausible fix and not a workaround: it makes the *provenance* of the host pages ours in every mode
(anonymous, huge-page-backed, locked, page-aligned — which O_DIRECT needs anyway), so the only remaining difference
between modes is *which mapping the weights come from*, which is supposed to be irrelevant.  The delivery already
has this pattern twice: `pool_mmap_thp_alloc`/`pool_mmap_thp_pin` in `moe-expert-cache.cu:3198` (lifted once
already for the stage mirror), and the stage mirror itself in `ggml-cuda.cu`'s `ggml_cuda_kv_stage_seg_grow`.

**Where the read buffers come from today** (start here): `src/llama-model-loader.cpp` — `llama_model_loader::load_tensors`
and the `use_mmap`/`load_mode` plumbing in `common/` (`common/common.cpp`, `llama_load_mode`); the non-mmap path
`read()`s each tensor into a buffer the *backend/scheduler* owns (a `ggml_backend_buffer` in the `none`/`dio` case is
device memory — check whether the host staging buffer is `malloc`'d per tensor and freed, or retained).

**Experiments, in order of cost:**

1. **Find the actual variable.**  Run the reproduction under `strace -f -e trace=mmap,munmap,mlock,mlock2,read,pread64`
   for one `-lm mmap` and one `-lm none` arm, and diff: how much is `mlock`ed, what the *anonymous* footprint is at
   decode time (`/proc/<pid>/status` `VmRSS`, `VmLck`, `VmPin` — sample mid-decode), and whether the mirror's GUP
   succeeds identically (`hipHostRegister`'s return is already checked; add `VmPin` sampling).
   **Pass = a difference that is mechanical, not a rate.**
2. **Prove which side pays.**  In the slow arm, is the loss in the *kernel* or in the *copy*?  `rocprofv3 --kernel-trace`
   over 32 decode steps in both modes and compare the FA kernel's `DurationNs` sum.  If the FA kernel is 20 ms/step
   longer while its inputs are identical, the stage buffer's *pages* are the suspect; if the copies are, #12528.
3. **Implement the maintainer's adapter** (anonymous `mmap`+THP+`mlock` read buffers for the non-mmap modes) and
   re-run the blocked A/B.  This is the decision point:
   * restores 24.7 in every mode → **ship it** (it also removes a whole class of "pinned means pinned" surprise);
   * no change → the provenance of the *model* buffer is not the lever; go to #4.
4. **Same treatment for the three host objects we already own**, in case the lever is elsewhere: the stage mirror
   (done, `LLAMA_KV_STAGE_MLOCK`), the KV region's host spill (`hipMemCreate(HOST)` — try `mmap`+THP+register
   instead and measure the in-place read), and the `--host-experts` pool.
5. **Bisect `dio` vs `none`.**  They behave identically here (16.5), which is itself informative: `dio` =
   O_DIRECT into anon; `none` = buffered read into anon; `mmap` = file mapping.  So the axis is
   **file-backed mapping present/absent**, not O_DIRECT.  Confirm by running `-lm mmap` with the file
   `madvise(MADV_DONTNEED)`'d after load (or `vmtouch -e`), which should degrade it if page-cache residency of the
   *model file* is the lever.

## 5. The fallback (the maintainer's last resort — do not take it without sign-off)

If the interaction cannot be fixed: **when a window is active, override `dio`/`none`/`mlock` to mmap and say so in
one WARN** (the `kv_window_setup` warning is the natural place, next to the spill/decode cost message).  It is
technically easy (`llama_load_mode` is resolved in `common/`), and it must be named as a *delivery* change with its
own record.  Note the shipped Flash-Next `runme` already uses `-lm dio`, so today's consumer is *already* on the
crippled arm — that is the strongest argument for fixing the root cause rather than warning.

## 6. What "solved" means

1. The blocked A/B reads 24.7 in **every** `--load-mode`, four runs each (or a documented, mechanical explanation
   of why one mode must differ, with the WARN and the maintainer's decision).
2. The exactness arms are untouched in every mode: same-seed text identical across staged / `LLAMA_KV_STAGE=0` /
   resident, and `gate-prefill-logits.sh --ab "LLAMA_KV_STAGE_PREFILL=0" --extra "--kv-window 256"` still
   **KLD 0.000000 / top-p 100 %** (both already pass in `mmap` mode).
3. `DESIGN` §6's contract still holds; no env var added without an `ENVIRONMENT.md`/`DIAGNOSTIC.md` row (only when
   the mechanism lands in the delivery, which is still a later decision).
4. `PROGRESS.md` §S3.7 = your section; `wip/CAMPAIGNS.md` updated; fork commit + regenerated
   `overlapped-kv-stage.patch` (re-read its sha256 from the file, never from a table).

## 7. House rules that matter for this investigation

* **A header change is a ~25-TU recompile.**  Batch `fattn-common.cuh` edits; keep diagnostics in `.cu` files.
* **A `GGML_LOG_INFO` vararg mismatch segfaults inside `strlen`.**  Count them (it happened here).
* **Rates**: `-n ≥ 2000` for Flash-Next decode, `-n 64` is fine for the 27B at a fixed depth, `-ub 4096` for
  Flash-Next (its prefill is 2.5× wrong at the CLI default of 512), no `-lv` on a rate arm, never `-lv 3`.
* **The three library `mlock`-adjacent knobs are not interchangeable**: `mlock` = *no mmap* (the old
  `--no-mmap --mlock`), `mmap+mlock` = mmap + pin, `dio` = O_DIRECT into anonymous memory.  Per upstream #26110
  this axis (mmap on/off) is exactly what is being measured here — say which one you mean in every record.
* Everything stays on `wip/adaptive-kv-stage` in both trees; `patches/`, `release.json` and `TODO.md` are
  untouched; **report findings before any delivery-affecting change.**
