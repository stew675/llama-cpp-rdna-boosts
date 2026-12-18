# HANDOVER — continuation prompt for `archive/work/issue-556-mmproj-speed` (IMPLEMENTATION session, 2026-12-18 #4)

`~/llama.cpp` is a **clean r554 tree** (`base c4b6890f8`, applied tree `70a759df`, tip `75439d071`;
`~/bin/build-llama-rocm` build at `build-rocm`).  No scratch instrumentation is applied (it is saved in
`scratch-instrumentation.patch`; never put it in `patches/`).  System state restored: tracefs back to the
original 4 kprobes (`evsched`/`evq`/`rsq`/`msd`), `amdgpu` events off, `khugepaged/scan_sleep_millisecs=10000`,
no leftover `llama-server`/keeper/rawk processes.  Records current: `README.md` §10, `WORKLOG.md`
261218.009/261218.010, `wip/CAMPAIGNS.md` refreshed, GitHub issue #556 status comment posted
(<https://github.com/stew675/llama-cpp-rdna-boosts/issues/556#issuecomment-7849776724>).

---

**Implementation status (2026-12-18, sessions #5-#6): DONE, RE-CUT ON r561 (`v20-c4b6890f8-r562`).**  The
fix is amended into **block `0012`** (`moe-expert-cache.cu` only): the 2 MiB host-pool VMA alignment and the
guarded in-process KFD re-arm watchdog (`MOE_HOST_POOL_KFD_REARM`, default on, documented in `DIAGNOSTIC.md`
§1.2.1).  The working tree has `patches/` + `release.json` re-cut (tree `2e206a2f`, derived tip `91bc74788`);
validation and gate results are in README §12, `WORKLOG.md` 261218.023 and `INVARIANTS.md` r562.  Saved diff:
`archive/work/issue-556-mmproj-speed/issue-556-fix.patch`.  Committed and released as `v20-c4b6890f8-r562` (release actions in
`WORKLOG.md` 261218.024); `TODO.md` was not touched.  `gate-moe-promise.sh`'s `fault` arm still needs a >=2-R9700 box.

## 0. THE MAINTAINER'S DECISION (2026-12-18) — APPROVED

The maintainer has **explicitly approved** implementing, as a **block amendment** to the delivery, both:

1. **The guarded background re-arm thread in the ggml-cuda/HIP backend** — the validated in-process
   0.5 s poll: `open("/dev/kfd")` → `AMDKFD_IOC_CREATE_PROCESS` → `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)`
   → `close()` (README §10.3), Linux + `GGML_USE_HIP` guarded, started only when the MoE host pool is
   active, default-on with an opt-out env kill-switch (per the default-on policy), and a no-op where
   `AMDKFD_IOC_CREATE_PROCESS` is absent/ENOTTY.
2. **Rounding the host-pool `mmap` allocation/alignment up to 2 MiB**
   (`pool_mmap_thp_alloc` / `POOL_PLACE_ALIGN`, README §10.2 + prior HANDOVER §2.3) so the pool VMAs have no
   non-huge boundary PMDs for khugepaged to collapse → no SVM invalidations → no KFD queue evict/restore →
   the fast state no longer decays.

Scope of this approval: those two changes, delivered as a block amendment.  **Still ask first:** creating a
new block, renumbering blocks, moving a feature across block boundaries, promoting anything, a new
`TODO.md` item, or pushing (see Pushing policy).  Record the decision as substance/who/date — never a quote
of the maintainer's words (AGENTS.md *Editing the docs*).

---

## 1. The prompt (for the next session)

> Work in `~/llama-cpp-rdna-boosts` (delivery repo, r554) and read `archive/work/issue-556-mmproj-speed/README.md`
> **§0–§10** plus this HANDOVER (starting with §0).  `~/llama.cpp` is a clean r554 tree (tree `70a759df`,
> tip `75439d071`) and rebuilt.  The investigation is GitHub issue #556:
> `/llm/models/Qwen4/35B-A3B/Q8_0` on 1× R9700 (gfx1201) with the `runme` MoE flags
> (`-ncmoe 48 -lme mirror --kv-unified --cache-type-k/v q8_0`), greedy seed 42, prompt in `arm.py`.
>
> **THIS SESSION IMPLEMENTS THE APPROVED FIX.**  The maintainer approved (2026-12-18, §0 above) both the
> guarded background re-arm thread in the ggml-cuda/HIP backend and the 2 MiB rounding of the host-pool
> `mmap` allocation/alignment, as a block amendment.  **Do not re-derive the established base**
> (README §8–§10).  Cut the block amendment(s) the delivery needs (the re-arm is block `0009`/`0008`/`0015`
> per where the MoE host-pool init lives; the pool allocation is `moe-expert-cache.cu`, block `0009`/`0015`
> — pick the owning block by the layer map and confirm against `patches/README.md`), keep the new env var
> documented in `DIAGNOSTIC.md` (or `ENVIRONMENT.md` if it is a supported tuning value; a default-on
> beneficial feature's kill-switch belongs in `DIAGNOSTIC.md`) with default and class, and keep the change
> Windows-portable (the KFD sequence sits inside a `#if defined(__linux__) && defined(GGML_USE_HIP)` guard;
> no POSIX-only call outside it; run `scripts/check-windows-portability.sh`).
>
> **Validate the COMBINATION** (individual validations do not carry over; default khugepaged — do NOT
> pause it for the end-to-end arms): 600-token runs ×N (expect ~85–86 t/s), warm/req greedy text with
> `MOE_EXPERT_HEATMAP=load` (hashes identical to the unarmed slow run: warm `6995c0ac22918f50`, req
> `6d8e92f7eb613b1a`), GTT unchanged across many re-arm cycles (no leak), `--spec-type draft-mtp` arm, and
> the alignment check that khugepaged no longer invalidates the pools (e.g. `thp_pool_probe` + no
> `evq`/`rsq` at the 10.24 s grid, or `evicted_ms` stays 0).
>
> **Gates the amendment owes:** `scripts/gate-host-pool.sh`, `scripts/gate-moe-promise.sh`,
> `scripts/gate-moe-residency-repro.sh`, `scripts/gate-prefill-logits.sh`, `scripts/validate-set.sh`,
> `scripts/check-rung-file-sets.py`, `scripts/check-shlib-symbols.sh`, `scripts/check-windows-portability.sh`
> (and `scripts/gate-moe-cache-cli.sh` if the env/CLI surface moves), same-seed greedy text with
> `MOE_EXPERT_HEATMAP=load` (`GREEDY-PURITY.md` §89), `test-logits-width-probe` per the change table,
> `~/bin/build-llama-rocm` whole-set build `all` at the tip, `scripts/check-gpu-faults.sh`; re-cut with
> `scripts/make-patches.sh` / `scripts/make-release.sh` only after the maintainer's block decision and the
> normal re-cut flow (never hand-edit patches; regenerate from a canonical fork rebuilt at
> `release.json.base` via `scripts/apply-all.sh`).  Record the dated `WORKLOG.md` entry at the top, the
> `patches/README.md` block note, and `MANIFESTS.md` gate evidence if a gate is touched.  Report findings
> before any commit/tag/push.

---

## 2. Where the investigation ended (README §10 — read §10, this is only the index)

* **Arming action (README §10.1):** the **first MES `SET_SHADER_DEBUGGER` on a fresh KFD process context**
  (`AMDKFD_IOC_RUNTIME_ENABLE` → `kfd_dbg_set_mes_debug_mode` → `amdgpu_mes_set_shader_debugger(addr=fresh
  `pdd->proc_ctx_bo`, cntl=8 TRAP_EN=1, flags=0, trap_en=1)`, ret 0) flips a slow server 47.7 → 81.5 t/s.
  *Ruled out:* `ACQUIRE_VM`; KFD alloc/map + `amdgpu_gart_invalidate_tlb` (HDP + VMID-0 TLB flush, 5x) +
  MES `ADD_QUEUE` with `RUNTIME_ENABLE` suppressed (`no_rt.so`, 47.49); in-process `hipStreamCreate`
  (stays fast after arm, 81.55); `CREATE_PROCESS` alone (47.85); `RUNTIME_ENABLE` on the server's existing
  primary `proc_ctx` (47.88, identical msd args) and a repeat on an existing secondary `proc_ctx` (47.82);
  a new secondary re-arms (80.96); closing the secondary fd keeps fast.
* **In-process route (README §10.1/§10.3):** `open("/dev/kfd")` + `AMDKFD_IOC_CREATE_PROCESS` +
  `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` + `close`, polled every 0.5 s from a background thread in the
  server process.  **No helper process, no `--mmproj`.**
* **Validated numbers (README §10.3, default khugepaged, clean r554):** warm 85.13–85.32 t/s;
  **600 tokens: 85.40 / 85.58 / 86.57 t/s** (3 fresh runs); GTT unchanged (12 472 320 B) after 40+ cycles
  (~1 ms/cycle); greedy text identical slow vs armed (warm `6995c0ac22918f50`, req `6d8e92f7eb613b1a`);
  spec-mtp armed 121–126 t/s.  Delay 0 works (early polls are undone by a ~0.6–0.8 s startup transient, the
  first poll after it sticks); a 2 s delay also works.
* **Decay (README §10.2):** khugepaged SVM invalidation → `kfd_process_evict_queues`/`restore` (`evq`/`rsq`,
  no debug ioctl), every ~10.24 s grid; host-pool mmaps are not 2 MiB-aligned (handover §2.3).  GFXOFF ruled
  out (armed state survives 7.3 s at SCLK=0 → 81.26 t/s).
* **`--mmproj` (README §10.2):** bimodal 4/5 fast with **no** extra `kdbg`/`msd` in a clean trace;
  `--no-mmproj-offload` slow (the file-load delay alone is not the fix); mmproj + arm at T=0.5 slow, T≥0.8
  fast → same transient.  Why mmproj GPU leaves fast is still open (its ~8.9 s slab evict + 512/1280 MiB
  compute buffers + vision warmup is after the transient).
* **Open question:** what the ~0.6–0.8 s startup transient actually is (tracks server progress/RSS ≈
  0.5–0.84 GiB; no KFD ioctl 0.3–4.4 s, no amdgpu trace event 0.6–3.0 s, no SMU burst; coincides with
  `heat_map_load_locked` 0.687 s / host-pool fill start).
* **Kernel-side observation (README §10.1):** 7.3.8 has the new MES RS64 proc-ctx-array code;
  `kfd_dbg_set_mes_debug_mode` allocates `proc_ctx_bo` without `proc_ctx_array_index` (slot 0 aliasing),
  and `SET_SHADER_DEBUGGER` carries only the GPU address — likely the right place for a kernel fix.
* **AMD upstream reports that unlocked this (README §10.5 and issue comment):**
  `[PATCH 16/29] drm/amdkfd: add runtime enable operation` (Jonathan Kim; the CP overhead of
  `SPI_GDBG_PER_VMID_CNTL.Trap_en`), `drm/amdkfd: fix and enable debugging for gfx11`,
  the 2026-07 RS64 local-memory context-array series, and the 2026-11 GFX9/GFX11 trap patches.
* **No detector needed / available:** no cheap state probe was found (lockdown blocks `resource5` mmap;
  interrupt histogram/clocks identical); the arm is idempotent and ~1 ms, so an unconditional 0.5 s poll is
  simpler than a timing detector.  Keep a 2 s startup delay optional (delay 0 is validated; either is fine).

---

## 3. Remaining work (priority order)

1. **Implement the approved amendment (see §0/§1):**
   (a) guarded background re-arm thread in the ggml-cuda/HIP backend — start it only when the MoE host
   pool is active (`#if defined(__linux__) && defined(GGML_USE_HIP)`), default-on with an opt-out env
   kill-switch (name it in `DIAGNOSTIC.md` with default/class), no-op if `AMDKFD_IOC_CREATE_PROCESS` is
   absent/ENOTTY.  Keep the thread detached/daemon-equivalent, one per process, no allocations in the
   loop beyond the ioctls, and the 4 KiB proc_ctx BO freed each cycle by `close(fd)` (verified: GTT flat).
   (b) round the host-pool `mmap` allocation/alignment up to 2 MiB in `pool_mmap_thp_alloc` (and the
   placement logic that depends on `alloc_bytes`/`POOL_PLACE_ALIGN`, `pool_mmap_thp_pin`'s
   `base_alloc`/`alloc_bytes` registration, and any existing tests/probes), so every pool VMA is 2 MiB
   aligned and has no non-huge boundary pages.
2. **Verify the combination** under default khugepaged (600-token ×N, greedy text hashes with
   `MOE_EXPERT_HEATMAP=load`, GTT flat across cycles, `--spec-type draft-mtp`, `evicted_ms`/`evq` proof that
   khugepaged no longer invalidates the pools, `thp_pool_probe.cpp` alignment check).
3. **Run the gates owed** (listed in §1) and the whole-set build at the tip; record gate evidence via
   `scripts/gate-evidence.sh`; re-cut `patches/` + `release.json` per the normal flow only after the
   maintainer's block decision (the block amendment itself is approved; still confirm which block owns each
   hunk and do not create/renumber a block).
4. **Records:** `WORKLOG.md` new dated entry at the top (after the implementation), `patches/README.md`
   block note, `DIAGNOSTIC.md`/`ENVIRONMENT.md` for the new env var, `CONTRIBUTORS.md` if anyone's work is
   being shipped (none new here), and issue #556 conclusion when shipped.
5. **Optional (only if the maintainer wants):** the two open questions in §2 (startup transient;
   `--mmproj` GPU fast path) — neither blocks the fix; the 0.5 s poll handles both the transient and the
   decay.  Also optional: re-check whether the 2 MiB alignment alone removes the need for the poll (it
   should remove the decay; the startup transient still resets a single early arm, so the poll or a ≥2 s
   delayed single arm would still be needed — the approved change includes both).
6. **Housekeeping at session end:** restore `khugepaged/scan_sleep_millisecs=10000`, no leftover
   `llama-server`/helper processes, `~/llama.cpp` clean r554 and rebuilt; docs-only changes owe no gates
   (AGENTS.md *Verify*).

---

## 4. Quick commands / harness

```sh
cd ~/llama-cpp-rdna-boosts/archive/work/issue-556-mmproj-speed

# build the preload (adds kfdsec / watchdog / I556_EARLY / I556_IOLOG / I556_ACT2)
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -o /tmp/preload_act.so preload_act.cpp \
  -I/opt/rocm-10.2.0-gfx120X/include -L/opt/rocm-10.2.0-gfx120X/lib \
  -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -lamdhip64 -lhsa-runtime64 -lpthread -ldl

# in-process 0.5 s re-arm poll (watchdog) — the validated reference implementation; default khugepaged
SERVER_LD_PRELOAD=/tmp/preload_act.so I556_PRELOAD=1 I556_EARLY=watchdog \
  I556_DELAY_MS=0 I556_PERIOD_MS=500 I556_ACT=none \
  python3 timeline.py x warm req:600
# greedy text hash: prepend HASH_TEXT=1 to the timeline invocation

# one-shot arm / variants on a running server (SIGUSR1 -> I556_ACT, SIGUSR2 -> I556_ACT2):
SERVER_LD_PRELOAD=/tmp/preload_act.so I556_PRELOAD=1 I556_ACT=kfdsec \
  python3 timeline.py x warm sig sleep:0.5 req:30
# pre-health scheduled signal: SIG_AT_S=0.5 ... ; extra server flags: EXTRA_ARGS="--mmproj mmproj-F16.gguf"
# tracing: timeline steps trace:clr / trace:on / trace:off / trace:dump ; iv:on/off/clr/count
# kprobes to restore if you add any (disable events/kprobes/enable first, then
#   echo '-:kprobes/<name>' >> kprobe_events); original set is evsched/evq/rsq/msd.
# raw helper probes: /tmp/rawk (rawk_kfd.c), /tmp/keeper (keeper.cpp), /tmp/no_rt.so (no_rt.c)
# pool alignment probe: g++ -O2 -o /tmp/thp_probe2 thp_pool_probe.cpp -I/opt/rocm-10.2.0-gfx120X/include \
#   -L/opt/rocm-10.2.0-gfx120X/lib -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -lamdhip64 -lpthread
```

Remember: keep `MOE_EXPERT_HEATMAP=load`, no concurrent servers (32 GiB model fills the card), kill
leftovers (also `pgrep -af llama-server` because a killed wrapper can orphan one), restore
`khugepaged/scan_sleep_millisecs=10000` and tracefs after tests, and leave `~/llama.cpp` clean r554 rebuilt.
