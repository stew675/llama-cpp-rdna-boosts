# HANDOVER → PROMOTION (block `0014`, release **r421**) — **SHIPPED; read this addendum first**

> **PROMOTION ADDENDUM (2026-12-04, r421).**  Everything below was written before the cut.  What actually shipped:
>
> * **Release `v18-81a22ceb7-r421`**, default apply **18 official + `0300` + `0301` = 20 patches**, rung tree
>   `5f69677874748ab1…`, fork tip `f06ae95414ed9d79…`.  The promotion was re-cut onto **r420** (which shipped
>   `0301`, the Qwen4 model family, while this was in flight): the two amended blocks were re-applied on that set,
>   and the §0 numbers below (patch sha256, tree, "18 files, +1952/−37") are the **r419-era** ones — the shipped
>   artifact is the stripped tree described here, re-cut, at tip `f06ae95414ed9d79…`.
> * **D2 = do NOT ship the tensor-split fan-out** (exact, and a measured loss wherever an all-reduce is active; the
>   AR rule makes it dead code), **D3 = do NOT ship S3-b** (−0.05 %/−0.1 %, a wash), **D4 = the window's cost
>   message is fixed** (it now divides by the attended subset, `min(tail, indexer_top_k)`).  D1 shipped as
>   specified: the loader's `LLAMA_LOAD_ANON_MLOCK` path in **block `0012`**, implied by a windowed run only.
> * Stripped before the cut: `LLAMA_KV_STAGE_META_TRY`, the `begin` range-scan probe, the fan-out with its
>   `ggml_backend_meta_buffer_n_bufs` export, and S3-b with `LLAMA_KV_STAGE_PREFILL`.
> * The block split: the loader half is **`0012`** (`src/llama-model-loader.cpp`), the stage is **`0014`** (16 files,
>   including `common/common.cpp`'s windowed-run implication and the shared `V_h2`/`fattn_kv_stage_t` lines the FA
>   kernels need before the code that reads them).
> * Gates and their results are in `WORKLOG.md` **261204.001** (the r421 entry): validate-set GREEN, `all` build on
>   both VMM configurations, coherence against an r420 build on three arms, prefill-logits 0.000000 at one and three
>   devices (default and windowed A/B), `gate-kv-residency`, `gate-kv-admit`, shlib-symbols 16/16 + 24/24,
>   gen-docs, gate 47, and the mixed-KV gate — where the **fallback that could wedge a release** was found and
>   retired (`TODO` #421).
> * `CONTRIBUTORS.md`: no row — the design is the delivery's own; the study this campaign compared against is not
>   code.  `wip/host-memory-unification/` stays open and unactivated.
> * The Flash-Next 3-device prefill instability (§3) was **documented, not fixed**: no release note quotes an FM
>   multi-GPU prefill rate, and no `TODO` was opened (the maintainer's ruling).

# HANDOVER → PROMOTION (block `0014`, release r420)

**One line:** promote the overlapped KV stage into the delivery, amending block `0014` (+ possibly `0012`, see
**D1**), cut r420, and take the full release ladder.  Nothing is promoted yet: `patches/`, `release.json`,
`TODO.md` and the tags are untouched by this campaign.

Read in this order: this file → [`gpu-multi/README.md`](gpu-multi/README.md) (the multi-GPU record + the rule) →
`PROGRESS.md` §S2-S4 → `DESIGN-overlapped-kv.md` §6/§7 (the correctness contract and the ladder) →
`HANDOVER-3GPU.md` (the earlier brief; its STATUS block is superseded by this file).

## 0. The state you inherit (verified 2026-12-04)

| | |
|---|---|
| delivery repo | `~/llama-cpp-rdna-boosts`, branch **`wip/adaptive-kv-stage`**, clean, **29 ahead / 5 behind** `origin/main` (the earlier note in this file had the counts reversed) |
| delivery main | `v18-81a22ceb7-r419`, base `81a22ceb7`, tip `e5406151c`, tree `d8332fad33` — **the campaign is cut against this same r419** |
| fork tree | `~/llama.cpp`, branch `wip/adaptive-kv-stage`, **ONE commit `efb76c06f`**, clean, on the r419 tip |
| travel patch | `overlapped-kv-stage.patch`, sha256 `4c7594d15b41f1c8…`, 145 922 bytes, **18 files +1 952 / −37**, produces tree `fa58a3e23` (verified by `git worktree` apply + `git write-tree`) |
| release you are cutting | **r420** (take the number from `git tag --list 'v*-r*' | sort -V | tail -1`, never from a flat max over `rNN`) |

## 1. Decisions the maintainer must take BEFORE any cut (these are not gate outcomes)

**D1 — block boundary, the loader half.**  The stage's transport win collapses under a non-mapped load mode
(`-lm dio`/`mlock`/`none`) *without* `LLAMA_LOAD_ANON_MLOCK`, the loader adapter that `PROGRESS.md` §S3.9 built
and that was split into [`../host-memory-unification/`](../../../wip/host-memory-unification/README.md) (measured on this
box: mapped family 14.3 t/s, `dio` **9.4**, `dio` + adapter 14.3 — ratio 0.66, the same as the 1-GPU box's 0.67).
Options: **(a)** promote both (a block `0012` change, i.e. two campaigns land together), **(b)** promote `0014`
only and ship a WARN/DIAGNOSTIC row saying a staged window needs the mapped load family, **(c)** hold until the
loader campaign lands.  Note the scope is narrow — the delivery's own Flash-Next `runme` uses `-lm dio`, but
Flash-Next is exactly the shape where the stage is **inert** (`ggml_flash_attn_qsa` has no native loader), so the
trap only bites a *windowed dense* run that also chooses a non-mapped mode.

> **D1 = DECIDED (maintainer, 2026-12-04) and IMPLEMENTED in the campaign tree.**  `LLAMA_LOAD_ANON_MLOCK` is
> **on by default for a WINDOWED run** and for nothing else: `common_init_from_params()` sets it (portably, via
> `common_set_env`) when `--kv-window != 0` or the deprecated `LLAMA_KV_RESIDENT_CELLS` alias is present, and only
> if the user has not set it.  A non-windowed run sets nothing, so the loader is byte-for-byte today's and the
> wider host-allocation policy stays with `wip/host-memory-unification/` (which is **opened, assessed, not
> promoted**, and this change does not activate it).  The explicit env wins both ways.
>
> Measured (27B, 1 GPU layer, `-lm dio`, W 8192, `-n 64`): **no env → 15.1 t/s** (the mapped rate; `dio` alone is
> 10.8, and 9.4 on the earlier build), `LLAMA_LOAD_ANON_MLOCK=0` → **10.8**, `--kv-window 0` → 27.7 (resident) and
> the loader prints **no** anon-mlock line at `-lv 5`, which is the non-vacuity check for the scope.  Flash-Next
> (stage inert, loader path still changes) at `-n 2000`: 40.7 with the default and 40.7 with it forced off, so the
> default is neutral there.  Text identical in every arm (`sha=b9fb42a81e6f` / `sha=9feae8efffb9`).
>
> **Owed by the cut:** the `DIAGNOSTIC.md` §17.0 row must say the window *implies* this switch (it is no longer
> purely opt-in), and the ladder owes one `-lm dio` windowed arm so a regression in the implication is caught.

**D2 — the tensor-split fan-out: ship it or leave it in `wip/`?**  It is exact (`bad 0`, text identical) and it is
a **measured loss** under any all-reduce, so the shipped rule makes it dead code by default.  Recommendation:
**do not promote it**; the rule (`gpu-multi/README.md`, "disable staging iff an all-reduce is active") is carried
by the existing Meta predicate, which is already the default.  If it *is* promoted, it owes DIAGNOSTIC rows and a
gate, and it will never engage in a supported configuration.

**D3 — S3-b, the two-span prefill convert.**  Exact (KLD 0.000000, top-p 100 %) and worth **+0.8 %** prefill at
63 k.  It replaces the F16 convert path in the same TU and needs its own kill switch (`LLAMA_KV_STAGE_PREFILL`).

**D4 — the window's cost message.**  `PROGRESS.md` §S3.2 found the shipped `WINDOWED KV ENABLED` WARN overstates the
cost by an order of magnitude on a QSA model (it assumes a dense read of the whole spilled prefix; Flash-Next
attends ≤ `top_k` = 2 048 cells).  That is a delivery *text/knob* fix and arguably belongs with the block.

## 2. What to promote, and what to STRIP first

The 18-file diff is: the `thp` mirror (S1), the device ring + prefetch (`fattn-common.cuh`/`fattn-mma-f16.cuh`/
`ggml-cuda.cu`), the two-span prefill convert (S3-b), the loader adapter (D1), and the diagnostics.  **Strip before
cutting** (these are session instruments, not delivery code):

* `LLAMA_KV_STAGE_META_TRY` — two experiment bypasses (the declare meta gate and the `g_kv_stage_any` early return
  in `begin`).  It can force the resolver past a guard; **must not ship**.
* the range-scan probe block in `ggml_cuda_kv_stage_begin` (added 2026-12-04, probe-only, no behaviour).
* keep, if D2 says so, the fan-out itself; otherwise remove it **and** the `ggml_backend_meta_buffer_n_bufs`
  export it needed (a shlib symbol, so `check-shlib-symbols.sh` decides).

**Keep, and it is behaviour rather than a diagnostic:** the `common/common.cpp` block that implies
`LLAMA_LOAD_ANON_MLOCK` for a windowed run (D1 above) — it is what stops the promotion shipping a trap.

Keep the genuinely useful diagnostics (all default-off, all needing `DIAGNOSTIC.md` §17.0 rows): `LLAMA_KV_STAGE`,
`_SLOTS`, `_AHEAD`, `_PREFILL`, `_DEBUG`, `_VERIFY`, `_MIRROR_FAULT`, `_ALIAS`, `_HOSTALLOC` (+ `_NO_SERVE`,
`_POISON`, `_META` only if their arms ship), and `GGML_CUDA_FA_STAGE_PROBE`.

**Two fixes from this session must be in the promotion or the block regresses on multi-device:**
1. both diagnostic event sets made **per device** (they were process-global; every ≥2-device staged run aborted
   with `ROCm error: invalid resource handle`);
2. the per-cache layer registry keyed by **(cache, region)** — with one key it cost `staged 132/176, declines 44`
   and 11.0 vs 12.5 t/s at 2 devices, 8.9 vs 11.8 at 3.

## 3. Owed before the cut (do not skip; each has its owner in `MANIFESTS.md`)

* `scripts/gate-prefill-logits.sh` default arm **and** `--ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256" --ctx 512`
  at a **multi-device** point (the single-device 0.000000 is on record; multi-device rests on text + `bad 0`).
* `scripts/gate-kv-residency.sh` (window + pool; this is block `0014`'s own gate), `scripts/gate-kv-admit.sh`,
  `scripts/gate-host-pool.sh` if a placement predicate moves, `scripts/check-offline-tests.sh` (gate 49),
  `scripts/validate-set.sh`, the `all` build at the tip, and `scripts/check-shlib-symbols.sh` on **both**
  configurations (`GGML_HIP_NO_VMM=ON`) — gate 40.
* `scripts/check-gpu-faults.sh` over every log quoted in the WORKLOG entry.
* The **Flash-Next prefill instability** is unresolved: the same 3-device tensor + window command reads
  576.7 / 2 585.4 / 1 815.2 t/s with identical text (`gpu-multi/README.md`).  Either settle it with `lm/probe.sh`
  or keep FM prefill out of the release notes.
* `CONTRIBUTORS.md`: confirm no hunk derives from the study's fork (the design is independently implemented; the
  study is the *comparison*).  If any code was adapted, it is co-owned and the credit goes in the patch.

## 4. Track B — land the campaign RECORD on `main` (independent of the promotion)

**This is a separate deliverable from the block promotion and must not ride on it.**  The branch carries ~4
sessions of record that `main` does not have: 29 commits, 175 files.  What is and is not new:

| | on `origin/main`? |
|---|---|
| `archive/work/adaptive-kv-stream-comparison/` (the directory, `DESIGN-overlapped-kv.md`, `README.md`) | **yes** — session 1 landed before the divergence |
| sessions 2-5 (`PROGRESS.md` §S2-S4, `HANDOVER*`, the re-cut travel patch) | **no** — 24 of the 29 commits |
| the harnesses `s3/`, `lm/`, `probes/`, `gpu-multi/` | **no** |
| `wip/host-memory-unification/` (the whole campaign) | **no** — entirely new to `main` |

**Mechanics.**  `main`'s 5 missing commits are an archive move (`e813d3de` archived six finished campaigns),
a `TODO.md` edit, an `INVARIANTS`/`WORKLOG` record (r419) and a `wip/prefill-decode-arms` recovery.  Their file
overlap with the branch is **exactly one file: `wip/CAMPAIGNS.md`** — so:

1. `git rebase origin/main` on `wip/adaptive-kv-stage`; resolve the single `wip/CAMPAIGNS.md` conflict by keeping
   **main's archive rows verbatim** and re-applying the branch's two campaign-row edits (the adaptive-kv row's
   S2-S5 text and the new host-memory-unification row) on top.
2. Verify what a docs commit owes (`AGENTS.md` → *Verify*): every link and anchor resolves, the `wip/CAMPAIGNS.md`
   index still lists every live campaign directory (`ls wip/` vs the rows), and no archived campaign is
   re-introduced by the rebase.  The coherence gate and `scripts/validate-set.sh` are **not** owed for a
   docs-only change, but CI runs `validate-set.sh` on push, so it must stay green.
3. Fast-forward/merge onto `main` and push.  Do **not** squash the 29 commits unless asked: each one is a dated
   phase record, and the WIP rule's "a finished campaign leaves `wip/`" is evaluated against them.
4. `wip/host-memory-unification/README.md` is a live campaign being handed to `main` "as opened" — it is not
   promoted and nothing in it is applied; say so in the merge message so `main` does not inherit the impression
   that the loader adapter shipped (it did not — see D1).

**At promotion time (Track A), the record moves, it does not linger.**  When block `0014` carries the stage, the
no-stub rule applies: `archive/work/adaptive-kv-stream-comparison/` moves **whole** to
`archive/work/adaptive-kv-stream-comparison/` (records *and* the harnesses — `gpu-multi/`, `s3/`, `lm/`, `probes/`,
the travel patch), its `wip/CAMPAIGNS.md` row is deleted and an `archive/work/` entry is added, and the dated
records' `wip/...` paths are fixed to the new location (a `wip/` path in an old record is a historical location —
do not leave a redirect stub behind).  `host-memory-unification/` stays in `wip/` until its own decision.

## 5. The cut and the release (order matters)

1. Rebase the campaign branch onto current `origin/main` (expect `wip/`/record conflicts only), re-cut the patch
   with `git -C ~/llama.cpp diff <r419 tip> HEAD` and **re-verify the tree** in a fresh `git worktree`.
2. In `~/llama.cpp`: materialise r419 with `scripts/apply-all.sh` (deterministic ids), then fold the change into
   block `0014` (and `0012` if D1 = (a)) as the block's own commits, with the message extended to name the
   mechanism + the rule + `INVARIANTS.md`'s new entries.
3. `scripts/make-patches.sh`, then `scripts/make-release.sh`, then `scripts/validate-set.sh` (regenerates
   `release.json`, all sha256s).
4. `patches/README.md` block note; `INVARIANTS.md` **append** the two new facts (the AR rule; the window's per-byte
   vs per-card-parallel transport in a row split); `DIAGNOSTIC.md` §17.0 rows; `WORKLOG.md` dated entry `261204.NNN`
   (and roll today's entries to `archive/worklog/` when the day turns); `TODO.md` only for what stays open.
5. `scripts/fork-refresh.sh --build --gates --push` (personal fork only, never upstream), then tag
   `v18-…-r420`, push the delivery, and let the worker publish the containers; verify with
   `scripts/build-containers.sh --verify-only` (**a push exit status is not proof**).

## 6. Hazards from this session (all measured; do not re-learn them)

* **A build piped into `grep` reports `grep`'s status** — a compile error ran an arm on a stale binary.  Use
  `gpu-multi/build.sh` (fails loudly) or check the exit status explicitly.
* **Decode pins**: `-n 64` is steady state for the dense 27B, **`-n 2000` for Flash-Next** (expert-streaming
  dominated; the same 1 M arm read 37.6 at `-n 8` and 61.9 at `-n 2000`).  `-n 8` is never a rate.
* **This box's lanes are x8/x4/x8** (dev 1 on an M.2 riser), so every link-bound number is ~0.6x an x16 box's;
  **`LnkSta` reports x16 for all three** and is not the achievable rate (`gpu-multi/hipmulti-h2d.cpp` is).
* For a windowed run use **devices 0,2**; the x4 card is a net loss.  `-ts 2,1,2` only when windowed.
* `-n 2000` text is not an oracle (`TODO` #412); exactness comes from the KLD arm or a `-n 20`/`-n 64` arm.
* Never two arms at once; `chmod 444` the `.moe-heatmap` before the first Flash-Next arm (this box's prior is
  `56fe9519aa…`).
