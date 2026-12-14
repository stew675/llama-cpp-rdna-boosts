# PR #502 — resolved: PROMOTED into block `0008` at r520

The submission (`wip/win32-host-pool-log-wording-r512/` in PR #502, `@zhq445078388`) was assessed and
**accepted as submitted (no code corrections needed)**, and folded into block `0008` at release
`v19-8e821c729-r520` (`tree b6c30a5c0a7d336d2c6a229aa6b4c567ff2433c9`, `tip b267e7d39`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.013 amendment + block `0008` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #502, `register`) |
| the engineering facts | `INVARIANTS.md` r520 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A single-file change against the r512 tree (`ggml/src/ggml-cuda/moe-expert-cache.cu`, +50 / -14): when the
Windows `MOE_HOST_POOL_WIN32_SHM_PCT` ceiling (or the 30 %-of-`MemAvailable` WDDM query-unavailable fallback)
is tighter than `MOE_HOST_POOL_RAM_PCT`, the three host-pool scaling log strings still attributed the
proportional scale to `MOE_HOST_POOL_RAM_PCT %d %% of MemAvailable`.  The patch records which ceiling bound
`g_pool_ram_cap` (`g_pool_ram_cap_src`: `0` = RAM_PCT, `1` = WIN32_SHM_PCT, `2` = WDDM fallback, plus
`g_pool_ram_cap_win32_pct`), adds `pool_ram_cap_desc()`, uses it in `pool_clamp_slots_to_ram()` and both
`pool_report_layout_once_locked()` budget strings, and widens `scaled[96]` -> `[144]` and `budget[256]` ->
`[320]` so the longer Windows strings cannot truncate.

## Assessment

The submission is the exact follow-up the r484 review requested (comment #7653063201: the three strings were
deliberately left alone in r495 because the wording could only be judged on the platform that prints it).  Every
checkable claim reads true:

- The submitted artifact is the stated single file, `+50/-14`, LF-only, sha256
  `273438cd0a9c0e1495620190d0a366f178a2d1a4801ec138b64c7f80e30ee333`, and applies with exact context at the
  r519 block-`0008` rung.
- The attribution fence is complete: `g_pool_ram_cap_src` is set exactly where `pool_ram_cap_locked()`
  overwrites `g_pool_ram_cap` (shm cap -> 1, fallback cap -> 2), the percentage recorded for the shm arm is the
  clamped value actually used, and every other path leaves source 0 (which is the pre-change string).  The
  separate `host pool RAM ceiling:` INFO line names the RAM ceiling when it is computed and is followed by the
  Windows cap's own INFO line when that one binds -- not a scaling line, so it is correctly untouched.
- Buffer bounds are sufficient: the longest Windows description is 76 chars (`cap_desc[112]`), the longest
  `scaled` line 84 (`scaled[144]`) and the longest `budget` line 154 (`budget[320]`).
- Nothing functional moves: the cap selection and the slot arithmetic are untouched.

## What the fold did

- **Retargeted to r519.**  The submission named r512 (`bc285e2d`); its patch applies with exact context at the
  r519 block-`0008` rung (`moe-expert-cache.cu` had gained the r515 `ggml_cuda_slab_mapped_bytes_other()` term
  in that rung).  It was folded into block `0008` only -- the rung that owns `pool_ram_cap_locked()`,
  `pool_clamp_slots_to_ram()` and `pool_report_layout_once_locked()` -- leaving closure at 11 and block syntax at
  76.  No code correction was needed.
- **Linux neutrality is a RUNTIME claim here, not a preprocessor one.**  Unlike r519's `_WIN32`-only change,
  this adds code visible to Linux compilers (the two globals, the helper and the `src == 1|2` branches), so the
  preprocessed token stream is not byte-identical; the guarantee is that `g_pool_ram_cap_src` is always 0 on
  non-Windows/non-HIP.  Measured on this box: the r519 and r520 builds run the Flash-Next IQ4_NL `-ncmoe 48`
  pool arm at `MOE_HOST_POOL_RAM_PCT=15 -lv 4` and read the same three scaling lines (clamp, and the
  `-lme auto` derived-budget layout line) with the timestamps and the MemAvailable/planned figures normalised
  -- an empty diff.  `MOE_HOST_POOL_WIN32_SHM_PCT` is inert on Linux as before.
- **The 3-arch compile claim reproduces:** the whole-set `all` build on gfx1201 (clean) plus single-TU
  cross-compiles of `moe-expert-cache.cu` for `gfx1100` and `gfx1151`: `rc=0`, 0 warnings each.
- **Optional `0100` re-cut** on the new default tree: its own diff is unchanged and only the exported commit id,
  the `index` lines and the sha256 move: sha256 `e2398385c1106af30861dd23b60d4e4405e960c7f584510b893ce33064064af6`,
  applied tree alone (also cumulative, one artifact) `5782bcf3e45c14acfecc3b3ec6e78d1de6c4e316`, strict `git am`;
  gate 47 PASSes on that tree.
- **Docs/credit:** the contributor register row and the archived campaign are added.

## Verified here (gfx1201, ROCm 10.2, tree `b6c30a5c0a7d`)

* `scripts/validate-set.sh` **OK**: strict apply at base and tree equality, optional strict apply/tree, rung
  reconciliation **0 unexplained** vs r519, closure **11** = baseline, block syntax **76** = baseline, credit
  0 debt, Windows portability (1375 files + inserted lines) clean, system-header closure and tree hygiene OK.
* Whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok;
  `check-windows-paths.sh` safe (6267 paths); `build-containers.sh --check-module` covers all 11 image arches;
  `check-gpu-faults.sh --since "20 minutes ago"` clean.
* Coherence `111 chars sha=7e6229b260f6` == r519; canonical `gate-prefill-logits.sh` mean KLD **0.000000 /
  same-top-p 100.000 %**; `gate-host-pool.sh` **61/61** (every pool arm `156 chars sha=83d058e8af9c`; the 2-device `tsplit`/`tsplitnosink` pair `147 chars sha=e8e834bc572a`; GPU faults clean).
* `gate-optional-build.sh` (gate 47) **PASS** on optional tree `5782bcf3e45c14acfecc3b3ec6e78d1de6c4e316`
  (`all` target, 16/16 shlibs).

## What remains the contributor's

The Windows live log arms are theirs (Windows 11, Qwen4-35B-A3B Q4_K_M, `-ncmoe 48`, R9700 gfx1201): at
`MOE_HOST_POOL_WIN32_SHM_PCT=30` the clamp/layout lines cite `MOE_HOST_POOL_WIN32_SHM_PCT` / WDDM non-local
reservation (checked on both the `-lme auto` derived budget and `MOE_HOST_POOL_FRAC=100`), and with
`MOE_HOST_POOL_RAM_PCT=15` tighter they still cite `RAM_PCT 15 % of MemAvailable`.  No Windows host exists in
this repo's validation set; the Linux record here is runtime neutrality and the 3-arch compile.

Record: `WORKLOG.md` 261214.013; `patches/README.md` (261214.013 amendment + block `0008`); `CONTRIBUTORS.md`
(PR #502); `INVARIANTS.md` r520; `optional/two-lane-prefill/README.md`.
