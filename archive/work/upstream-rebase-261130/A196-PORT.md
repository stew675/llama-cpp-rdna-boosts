# A196 — the Inkling 2 chain fusions: a PORT into block 10's dispatcher, not a merge

**Hop.** `A196` = `0e4e925e8` (*CUDA: fuse the Inkling 2 short conv, depth mix, loop controller, L2 clip and situ
chains*, #33060, 7 files, **+1520/-1**).  The ladder position before it is **`6aad4c7ef`**, `carry` =
**`1d60b5681`** (tree `b4d88d65d`).

**Why it is a port.**  Its largest piece — **608 lines of new fusion arms** — lands in upstream's
`ggml/src/ggml-cuda/fusion.cu`, a file **this tree does not carry** (`A185`, `TRAPS.md` **T-45**): block 10 owns
the one dispatcher, `ggml-cuda-try-fuse.cu`.  `git merge` will therefore try to resurrect `fusion.cu` as a *new
file*.  **Do not take it** — a second dispatcher is the failure mode, and it compiles.

`grep '^<<<<<<<'` will not be your instrument here; `git status --short | grep fusion.cu` is.

## What lands where

| upstream file | delta | how it lands |
|---|---|---|
| `ggml/src/ggml-cuda/inkling2.cu` | new, 396 lines — the kernels (`ggml_cuda_op_short_conv`, `_depth_mix`, `_loop_ctrl`, `_l2_clip`, `_situ`) | **as upstream wrote it** (new file, no delivery counterpart).  Check the CMake glob picks it up |
| `ggml/src/ggml-cuda/inkling2.cuh` | new, 55 lines — the `ggml_cuda_op_*` declarations | as upstream |
| `ggml/src/ggml-cuda/norm.cu` | +113 — the `l2_clip_f32` kernel (l2_norm with optional per-column weight before and SCALE/per-channel factor after, reduced in `l2_norm_f32`'s order) | as upstream, **but** `norm.cu` is a delivery file (`norm-gated.cu` is the delivery's; `norm.cu` carries the delivery's RMS-norm fusions and `gate-norm-rows-alias.sh` territory) — read every hunk, then run the norm instruments below |
| `ggml/src/ggml-cuda/norm.cuh` | +4 — the launcher declaration | as upstream |
| `src/models/inkling2.cpp` | ±13 — **orders the conv ops so a backend can fuse them** | the model is not a delivery file, but `A160` rewrote its attention call; merge and read |
| `tests/test-backend-ops.cpp` | +332 — the fused-chain cases | the delivery owns many regions of this file; expect conflicts, resolve as **union** (both sides' cases kept — `A173` is the precedent) |
| `ggml/src/ggml-cuda/fusion.cu` | **+608 — the arms** | **PORT into `ggml-cuda-try-fuse.cu`** (below).  The file itself stays absent |

## The port, precisely

The 608 lines are eight `static` functions inserted **between the end of upstream's `ggml_cuda_can_fuse` and the
start of `ggml_cuda_try_fuse`**, plus one hook inside `ggml_cuda_try_fuse`:

```
ggml_cuda_tensors_overlap(a, b)                     // buffer-range overlap test
ggml_cuda_can_bcast_to(src, dst, first_dim)
ggml_cuda_try_fuse_l2_clip(ctx, cgraph, i)          // MUL(per-column w) -> L2_NORM -> SCALE [-> MUL(per-channel)]
ggml_cuda_try_fuse_situ(ctx, cgraph, i)
ggml_cuda_try_fuse_depth_mix(ctx, cgraph, i)
ggml_cuda_try_fuse_loop_ctrl(ctx, cgraph, i)
ggml_cuda_try_fuse_short_conv(ctx, cgraph, i)
ggml_cuda_try_fuse_inkling2(ctx, cgraph, i)         // the switch over CONCAT / RMS_NORM / MUL|L2_NORM / SCALE
```

**Where the hook goes in the delivery's dispatcher** (`ggml_cuda_try_fuse`, `ggml-cuda-try-fuse.cu`, ~2339):
*after* the four ordering-critical early-outs (`ggml_cuda_fusion_disabled()`, `ggml_cuda_cache_blocks_fusion()`,
`ggml_cuda_mwr_fold_mark()`, the `gdn_norm_pending` abort/`ggml_cuda_gdn_norm_gate_skip()` pair — their comments
say "ahead of every other matcher", keep that true) and **before** the general matcher chain, mirroring upstream's
own position.  Then prove no delivery arm was preempted:

* the delivery's generic arms that could in principle match the same op codes are the fused ADDMUL
  (`GGML_OP_ADD || GGML_OP_MUL`, ~`2583`), the RMS-norm-scale pair (~`3600`), the SSM pre-scan and the
  `SSM_CONV`/`SILU` arms, and the norm-gated / hc / TQ arms further down.  If a delivery model's **text** moves,
  move the Inkling 2 dispatch *below that specific arm* — never weaken the delivery predicate.

**Keep the delivery's own invariants on the new arms.**  They are upstream's matchers, so they already call
`ggml_can_fuse_subgraph[_ext]` **and** `ggml_cuda_check_fusion_memory_ranges` (measured: 4 of the 8 arms do, plus
the helper `ggml_cuda_tensors_overlap`).  Two things to check while reading them, because this tree is stricter
than upstream about both:
1. **reader counts** — the delivery requires that a fused window's intermediates have exactly the readers the
   fusion accounts for (`ggml_cuda_count_uses`, `ggml_cuda_should_fuse_mul_q8_1`'s rule, `MANIFESTS.md` gate 1b);
   an arm that writes a fused output in place of a node with another reader is the issue-#331 class;
2. **alias/copy** — a scheduler copy of a host expert table in the window is what
   `ggml_cuda_check_fusion_memory_ranges` exists for; the l2_clip arm is the one that rewrites `dst` in place, so
   read it to its closing brace (`INVARIANTS.md` r385 item 1).

## Instruments (and what is NOT one)

* the whole-set build (`~/bin/build-llama-rocm`, the `all` profile) — the only build contract (r332);
* `HI_VISIBLE_DEVICES=0 test-backend-ops -o L2_NORM` and the new fused-chain cases upstream adds to
  `tests/test-backend-ops.cpp` (find them with `git show 0e4e925e8 -- tests/test-backend-ops.cpp`; they are the op
  oracle for the new kernels, which are upstream's and are the same on our tree);
* `scripts/check-shlib-symbols.sh` — a new `.cu` that is not in the build glob is a missing-symbol trap (the
  `A159` lesson);
* the H0 text arms `1c5d32ac537d` / `627b2ebd7792` — **these are the preemption check**: no delivery model is
  Inkling 2, so if a text arm moves, a delivery fusion lost a match to the new arms;
* `test-backend-ops -o MUL_MAT_FUSION` — the delivery's cached fusion behaviour, still green;
* `preserve.py` for the hop, and `check-gpu-faults.sh` over the logs.
* **not** instruments here: the 134-shape FA matrix (nothing FA), `gate-prefill-logits.sh` (no prefill kernel and
  no default-on approximate path changes; the CUDA kernels are Inkling-2-shaped only), any benchmark (no delivery
  model reaches these arms).

## Command sequence

```bash
cd ~/llama.cpp
git status --short                       # must be empty
git merge --no-ff --no-edit 0e4e925e8    # conflict in tests/test-backend-ops.cpp expected; fusion.cu appears as a NEW file
git rm -f ggml/src/ggml-cuda/fusion.cu   # T-45: never carry upstream's dispatcher
# read the 608 lines, then re-home them into ggml-cuda-try-fuse.cu (hook placement above)
timeout 1800 ~/bin/build-llama-rocm
# instruments, then commit with the per-arm resolution body, then:
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261130/preserve.py --before 6aad4c7ef 1d60b5681 --after 0e4e925e8 <new carry>
```

If the arms turn out to need a *delivery* predicate change to coexist (rather than a placement move), that is a
**STOP AND ASK** — it is the one shape in this hop that is not mechanical.
