# HANDOVER -- `moe-cache-translation`, resume here (2026-12-13)

Read this first, then `PLAN.md` **P0 -- DECIDED** (the section at the end of the file).  This file is state and
mechanics; the campaign's own documents carry the reasoning.

**The goal: implement P0's decided surface, gate it, cut it, close the campaign, then post the issue reply.**  Not to
re-decide.  The maintainer's direction is written down and must not be re-litigated; if implementation reveals a genuine
conflict with it, stop and ask rather than choosing a different surface.

---

## 1. Where the work stands

| step | state |
|---|---|
| P0 (the surface decisions) | **DECIDED 2026-12-13** -- `PLAN.md`, section "P0 -- DECIDED".  Seven numbered decisions plus a 7-step implementation list.  Read it before touching code. |
| P1 (why the arena-on arm did not abort) | **done** -- `DIAGNOSIS.md` §3.4 and §4.  Upstream's CPU arm is never *built* while the arena is enabled, because its `get_cpu_map()` probe (a bare `MUL_MAT_ID`, no `src[0]`) is answered `true` by block `0008`'s cache-band offload clause. |
| P1b (what actually works) | **done** -- `COEXISTENCE.md`: upstream's engine is functional here only with the arena off, is 2.3x (1 card) to 3.3x (2 cards) slower than the delivery's, refuses `-sm tensor`, and with both on the delivery's arena is allocated, filled and inert (`get_ok` 1234 -> 117..0) for a 3-14x loss. |
| P2/P3 (code) | **not started** -- one change across blocks `0017` + `0012` + `0000` |
| P4 (gate) | **not started** -- spec in `PLAN.md` P0 step 4 |
| P5 (docs) | partly drafted (the r501 rows are now **wrong** where they say "no equivalent" / "inert"; rewrite them) |
| P6 (cut) | **not started** -- and the re-cut is the maintainer's call |
| #494 reply | **drafted, NOT posted** -- `ISSUE-494-REPLY.md` (no em dashes; post only when the campaign is complete) |

Repo state as handed over: `main` clean at the commit that added this file; `~/llama.cpp` on `rdna-boosts` at
`c9ea36152` (r506, `release.json.tip`), working tree clean, `build-rocm` built from exactly that tree.  **Nothing in
`patches/` has been touched.**  No `TODO.md` handle exists and none is to be filed (the definition of done is "no
outstanding item").

---

## 2. The decided surface, in one paragraph (authority: `PLAN.md` P0)

The delivery's MoE cache is the only supported engine; upstream's `llama_moe_cache` is **dormant with no viable
run-time path** from a delivery run, staying compiled and present for the C API and `tests/test-llama-archs.cpp`.
`--moe-cache-mib N` (and `LLAMA_ARG_MOE_CACHE_MIB`) stops setting `cparams.moe_cache_size` and instead sizes **this
delivery's** cache as a **total**, divided across the devices that hold host-expert bytes **in proportion to the split**,
with a WARN; `0` means the cache disabled; below 2048 MiB/device it is **refused with the arithmetic and the minimum
total printed**; an explicit `MOE_EXPERT_CACHE_MIB` (per device) wins, with a WARN saying the environment overrode the
command line.  `--moe-cache-cpu-share F` is **accepted and ignored**, WARNed for any value above `0`, naming
`GGML_OP_OFFLOAD_MIN_BATCH` and printing its current value.  That variable gets a documented row because we now point
users at it.

---

## 3. Implementation, in the order to do it

### Step 1 -- block `0017` (`common/arg.cpp` + generated docs)

* `--moe-cache-mib` handler: `common/arg.cpp:3045-3053` (today it sets `params.moe_cache_size`).  `--moe-cache-cpu-share`:
  `:3054-3063`.  Env spellings are `.set_env("LLAMA_ARG_MOE_CACHE_MIB")` / `("LLAMA_ARG_MOE_CACHE_CPU_SHARE")` and go
  through the same handlers, so both spellings are handled by construction.
* Stop setting `params.moe_cache_size` entirely: that is what makes the engine unreachable (`llama_context.cpp:1175` is
  the only constructor site, gated on `cparams.moe_cache_size > 0`; `common/common.cpp:2318` copies it from `params`).
* Carry the **total** in a new `common_params` field (MiB), and force `params.moe_cache_cpu_share = 0` so nothing
  downstream sees it.
* **WARN at parse time, not later.**  `llama-cli` runs at `LOG_LEVEL_ERROR` (`tools/cli/cli.cpp:36`) and applies that
  threshold only at the end of arg parsing (`common/arg.cpp:792`), so a WARN emitted from a parse handler **is** visible
  in a default `llama-cli` run and a WARN emitted later is not.  `--moe-cache-cpu-share`'s WARN needs no device count:
  parse time only, above `0` only, naming `GGML_OP_OFFLOAD_MIN_BATCH` and `atoi(getenv()) or 32` (read per device at
  `ggml-cuda.cu:264`).
* Help text for both options changes; regenerate `tools/{cli,completion,server}/README.md` with `llama-gen-docs` and run
  `scripts/check-gen-docs.sh`.  Block `0017` is the last official block touching `arg.cpp`, so the regeneration goes
  there, never into `0300`.

### Step 2 -- block `0012` (the arena's sizing path; the actual translation)

* The device list does not exist at parse time.  The arena preflight is `llama_model_moe_cache_preflight(model,
  aux_bytes)` from `common/common.cpp:1630`, and `common/fit.cpp:90-98` mirrors it: **both must see the same number**, or
  the `--fit` margin and the real arena disagree.
* The backend reads the budget itself in `parse_env()` (`ggml/src/ggml-cuda/moe-expert-cache.cu:1759-1785`): explicit
  `MOE_EXPERT_CACHE_MIB` wins verbatim, `0` disables, `< 2048` aborts (`:1770-1776`), unset = AUTO (free VRAM).  Keep all
  of that; add a third input: a **total** to distribute.
* Weighting: each device's share of `model.moe_host_expert_bytes` (the split's own outcome: layer counts under
  `-sm layer`, row fractions under `-sm tensor`), restricted to devices with a nonzero share.  **Verify** that the map is
  populated per device under `-sm tensor`; if it is not, fall back to "devices that own routed ops" and record why.
* Refuse (not clamp) when any device's share < 2048 MiB: print total asked, device count, each share, and the minimum
  total for this split.  Print the translation itself at `-lv 4`: `N MiB total -> a / b / c MiB on 3 device(s)`.
* Precedence: explicit `MOE_EXPERT_CACHE_MIB` wins over the total, with the WARN (parse-time is fine for the WARN if the
  env is visible there -- `getenv` is; the *value* comparison is fine at parse time too, since only the division needs
  devices).

### Step 3 -- block `0000` (the readback defence, still needed for the C-API path)

* Site: `ggml/src/ggml-backend.cpp:3904`, `GGML_ASSERT(id >= 0 && id < n_expert)` in the used-expert loop.  Skip `id < 0`
  (an expert this arm does not own cannot be staged), **keep** the upper bound as an assert, and count the skips per
  table at `-lv 4`.  A pass whose ids are all negative must stage nothing.
* A value-gated bisect arm restores the assert (name it `GGML_SCHED_IDS_NEGATIVE=0` unless the code argues for another
  name); it is a diagnostic, so it goes in `DIAGNOSTIC.md` with the census, not `ENVIRONMENT.md`.

### Step 4 -- `scripts/gate-moe-cache-cli.sh`

Arms (spec in `PLAN.md` P0 step 4): `default`; `mib` (translated: WARN present, `tables>0`, arena holds the per-device
shares); `mib0` (cache off, no abort); `mib-env` (env spelling); `mib-both` (env wins + its WARN); `share0` (no WARN);
`share1` (WARN naming `GGML_OP_OFFLOAD_MIN_BATCH` + the value, text identical to `default`); `tensor` (`-sm tensor` with
`--moe-cache-mib`, which must now work); `control-neg` (**the PRE-FIX build** on the reporter's shape, which must FAIL).
**Copy `build-rocm/bin` aside before the first rebuild** -- the pre-fix binary is the negative control and it cannot be
reconstructed after the tree moves.  Record the PASS with `scripts/gate-evidence.sh record --tree ... --gate ...`.

### Step 5 -- docs

`ENVIRONMENT.md` §1.2 (both rows rewritten to the decided meaning, and **§2 gains a `GGML_OP_OFFLOAD_MIN_BATCH` row**:
per device, default 32 rows, what it trades), `DIAGNOSTIC.md` §2 (the `GGML_MOE_HOST_OFFLOAD` cross-reference plus the
new bisect arm), `patches/README.md` notes for `0000`/`0012`/`0017`, `README.md` and `COMMUNITY-CONFIG.md` pointed at the
arena as *the* cache, the `wip/CAMPAIGNS.md` row, `WORKLOG.md` (a new `261213.NNN` or the day's successor).

### Step 6 -- the cut (ask first)

`apply-all.sh` + `make-patches.sh` from a canonical chain at `release.json.base`, `make-release.sh` (derives `.tip` and
`.tree`; never hand-type them), `check-rung-file-sets.py` per rung then the whole set, `validate-set.sh`, then the
`MANIFESTS.md` release ladder (`gate-host-pool.sh`, `gate-prefill-logits.sh` on the host-expert shape,
`gate-moe-residency-repro.sh`, the coherence arms, `check-shlib-symbols.sh`), `check-offline-tests.sh` (a runtime policy
replacing an upstream one, plus `test-arg-parser` must stay green).  **Ask the maintainer before the re-cut lands.**
Then `scripts/fork-refresh.sh` at the release, and only then post `ISSUE-494-REPLY.md`.

---

## 4. Environment and traps (all of these have bitten already)

* **Model**: `/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22.6 GB, 18 662 MiB of host experts
  under `--cpu-moe`; a read-only `.moe-heatmap` sits beside it).  Load takes ~30-40 s cold, ~20 s warm.
* **Always pin `HIP_VISIBLE_DEVICES`**: `0` one card, `0,1` two, `0,1,2` three.  Device 3 is the iGPU and is not built
  for.
* **`-lv`**: a text arm takes **no** `-lv` (llama-cli defaults to ERROR and the generated text is in the same stream); a
  census arm takes `-lv 4`.  `-lv 3` is the trap.
* **Pins for fresh-process comparisons**: `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`.
* **`--sm`, `-lv` etc. have no prefix matching** -- use the exact spelling (`-sm tensor`, not `--sm tensor`).
* **Build**: `~/bin/build-llama-rocm` (build dir `build-rocm`); fast loop
  `cmake --build build-rocm --target llama-cli -j 16` (~10 s warm).  Rebuild after editing, and rebuild back to pristine
  before quoting a baseline.
* **One arm at a time**, never parallel benchmarks; the box must be idle for any timing claim.
* **Crash-prone arms**: run them from a scratch directory with `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` -- a real GPU fault
  writes a 60-72 GiB `gpucore.<pid>.gpu` and KFD leaks the card's VRAM (`scripts/check-gpu-faults.sh` documents both).
  Use `scripts/check-gpu-faults.sh --since "N minutes ago"` rather than grepping.  Measured here: the `-1` abort is a
  host-side assert and leaves the journal **clean**.
* This session's raw logs are in `/tmp/mct/` (`arm-*.log`, `run-arms.sh`, `run-arms2.sh`) -- `/tmp` is **tmpfs** and not
  durable.  Re-measure rather than rely on them; the durable numbers are in `COEXISTENCE.md` and `DIAGNOSIS.md`.
* Measured facts worth not re-deriving: prefill/gen on one card 1133/117.5 (delivery), 370/51.7 (upstream, arena off),
  313/22.7 (CPU path), 69-79/40 (both on).  `--moe-cache-mib` + `-sm tensor` currently dies with
  `MoE cache requires a GPU backend` (`llama-moe-cache.cpp:818-819`).  `MOE_EXPERT_CACHE_MIB=auto` is `atoll`-parsed as
  `0` (cache off) and reaches the abort.

---

## 5. Rules for the next session (repo policy, not this campaign's)

* **Ask before the re-cut.**  Block amendments and releases are the maintainer's decision; a green gate is not approval.
* **No new `TODO.md` item**, no new block, no renumbering.  If something looks like it needs an item, it is either fixed
  in this change or reported to the maintainer (the campaign's definition of done is *no outstanding item*).
* **Report findings before committing delivery-affecting work**, then implement on approval.
* `scripts/validate-set.sh` is owed when a patch artifact changes (it will, at the cut); docs-only commits owe no gate;
  `patches/README.md` and `CONTRIBUTORS.md` owe `scripts/check-credit.sh`; `patches/FILE-SET-RETIREMENTS.tsv` owes the
  rung check.
* Do not push anything except the release-time `rdna-boosts` refresh to the personal fork, and never upstream.
* **Do not post the #494 reply until the campaign is complete**, then post `ISSUE-494-REPLY.md` as written (it must stay
  free of em dashes).
