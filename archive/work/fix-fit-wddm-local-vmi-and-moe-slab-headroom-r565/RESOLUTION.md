# PR #565 — resolved: FOLDED into blocks `0007` + `0012` + `0014` at r572, widened at review where Linux-applicable

The submission (`wip/fix-fit-wddm-local-vmi-and-moe-slab-headroom-r565/` in PR #565,
`@zhq445078388`) was assessed and **accepted**, with two block-placement corrections by current line ownership and
its OS-independent `--fit` fix recorded as a Linux benefit too (the `common/fit.cpp` changes were already
OS-independent; Linux runs the slab by default).

| what | where |
|---|---|
| block note | `patches/README.md` 261219.015 amendment + blocks `0007`/`0012`/`0014` |
| contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #565, `register`) |
| engineering facts | `INVARIANTS.md` r572 |
| release record | `WORKLOG.md` 261219.015 |

## What was submitted

- `ggml/src/ggml-cuda/wddm-mem.cu`: factor the thread-safe `D3DKMT` VMI proc cache (`wddm_vmi_api`), add
  `wddm_local_vmi_avail()` (LOCAL segment-group `Budget - CurrentUsage`), clamp `wddm_free()` on discrete GPUs
  (`!integrated`) to it, leave APUs/iGPUs and `GGML_CUDA_WDDM_FREE=0` unchanged, log `(local-budget clamped)` once.
- `common/fit.cpp`: `margin()` takes `any_host_experts` so every non-refused discrete GPU gets the slab headroom
  floor whenever any host experts exist; self-overflowing MoE `--fit` raises margins to the slab headroom floor
  before sizing targets; Step 4 acceptance uses `fits_up_to(mem_cand, id)` over `jd <= id`.

## Assessment

The patch applies cleanly on r571/r572, fixes a real Windows WDDM `--fit` over-pack and a real Linux/Windows
cross-device Step 4 monotonicity hole, and has a genuine Linux benefit: on Linux the slab is on by default and
`fit.cpp` previously under-reserved headroom for a device with `host_bytes == 0` under `-ncmoe` and for a MoE fit
that self-overflows experts to host.  Measured here on the Linux box (`gfx1201`):

- `Qwen3.8-Flash-Next UD-Q4_K_XL`, 2× R9700, `-c 32768`: margins 1024 → 1664 MiB per device; the fit log shows
  `raising margin ... (slab headroom for MoE host offload)` on both devices and an overflow target shift
  (one more layer's experts overflow to host rather than under-reserving the slab headroom).
- `Qwen4-35B-A3B Q8_0 -ncmoe 18`, 2× R9700: ROCm0 margin 1024 → 1664 MiB; ROCm1 unchanged at 4307 MiB.
- The Windows local-budget clamp has no Linux analogue: `hipMemGetInfo()` on Linux already accounts another
  process's allocation (measured with a 4 GiB holder process: free 32 552 → 28 454 MiB from a second process),
  so the WDDM adapter-vs-process gap does not exist here.

**Block-placement correction:** the PR body named `0001` + `0007` + `0014`.  By current line ownership the
WDDM proc-cache/helper lines are block `0007`'s and the `wddm_free()` clamp/log lines are block `0012`'s; all
`common/fit.cpp` hunks remain block `0014`'s.  Closure stays 0, syntax 66 unchanged.

## What the fold did

- Folded the proc-cache/helper hunks into block `0007`, the `wddm_free()` clamp/log into block `0012`, and the
  `common/fit.cpp` changes into block `0014`; blocks after each were replayed strictly and the tip tree verified.
- Linux verification: full `all` build, coherence, `gate-fit-staging` PASS, `gate-kv-window-split` PASS,
  `gate-host-pool` 61/61, `gate-stage-keepup` PASS, `gate-two-lane-prefill` 15/15, `gate-host-expert-text --quick`
  PASS (2/2 identical), canonical `gate-prefill-logits` 0.000017 / 99.922 %, `validate-set` PASS; `wddm-mem.cu`
  full-TU preprocessor stream byte-identical on Linux and the Windows branch parses with 0 errors (minimal stubs);
  the contributor's Windows 11 / 2x R9700 arms remain theirs.
