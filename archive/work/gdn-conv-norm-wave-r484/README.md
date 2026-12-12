# PR #480 — the GDN prefill conv + q / k l2 norm pair as one wave per 128-channel group

**Promoted into block `0005` at r489** (2026-12-11).  The submission was a `wip/` item (`wip/gdn-conv-norm-wave-r484/`,
off by default, `GGML_CUDA_GDN_CONV_NORM_WAVE=1`).  This directory is its record, kept whole per the `wip/` policy: the
contribution, the review, the measured corrections and what shipped.

| | |
|---|---|
| contributor | [@overdoingism](https://github.com/overdoingism) (PR #480) |
| landed in | block `0005` (the GDN family), `ggml/src/ggml-cuda/gdn-conv.cu` only, `+156` lines at the tip |
| credit form | `register` (`CONTRIBUTORS.md`; a layer block's lines are several people's work, so no per-block trailer) |
| switch | `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` (kill switch; unset = on) |
| census | `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS=1`, `-lv 4`, `GDN_CONV_NORM_WAVE taken C=<C> T=<T> x=<...>` |
| gate | `scripts/gate-gdn-conv-norm-wave.sh` (gate 66) + `gate-prefill-logits.sh --ab` |
| docs | `DIAGNOSTIC.md` §55, `ENVIRONMENT.md` §55, `INVARIANTS.md` r489, `patches/README.md` block `0005` |

## What the submission does

In a **prefill** ubatch the direct GDN conv folds the q / k l2 norm pair (`gdn_conv_norm_match`) and
`gdn_conv_direct_kernel` writes the conv output plus the two normalized `SCALE` outputs one thread per channel, with two
block barriers per token for the norm.  `gdn_conv_norm_wave_kernel` writes the same three outputs with one 32-lane wave
per 128-channel group, 64 tokens a block, and **no block barrier**.  It is taken in `ggml_cuda_gdn_conv_direct` (so for
every graph shape the fold matches) when `T > 16`, `C % 128 == 0`, `xs >= C` and the device is RDNA.

## The claims, and what the review measured

**Bit-identity — confirmed, and stronger than claimed.**  Re-derived by hand against `gdn-conv-body.inc`: the same taps
in the same order, the same silu, the same contraction; a head's four 32-channel chunks hit the same lanes, and the fused
form's second stage `(v0+v2)+(v1+v3)` is the wave form's `((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7))` with `s[4..7] = 0`,
i.e. the same tree.  Measured: prefill-logit mean **KLD 0.000000 / 100.000 % top-p** at the canonical point (27B Q8_0,
ctx 512, base recorded from the r488 build), and one greedy hash across `default == kill switch == r488` on

| arm | model | hash |
|---|---|---|
| gfx1201, 1 GPU | Qwen3.8-27B UD-Q4_K_XL | `6a4f4535a2d7` |
| gfx1201, 1 GPU | Qwen3.6-35B-A3B UD-Q4_K_M | `e2dde701fc04` |
| gfx1201, 1 GPU | Qwen4-35B-A3B UD-Q4_K_XL (**row-view `x`**) | `f58836e8bb87` |
| gfx1201, 3 GPU `-sm tensor -mg 0` | Qwen3.6-35B-A3B UD-Q4_K_M | `6d3d7b1cc2e0` |
| gfx1100 (fingon) | Qwen3.8-27B UD-Q4_K_M, 35B-A3B UD-Q4_K_M | `d765fa744575`, `e2dde701fc04` |

**Performance — confirmed, and understated.**  The submission's kernel census (`rocprofv3`, one 8 K prefill on 27B) says
74.7 → 55.9 ms (−25 %) at its 2048-token ubatch.  Here, with **identical launch counts**:

| ubatch | stock `gdn_conv_direct_kernel` | wave form | delta |
|---:|---:|---:|---:|
| 512 | 128.69 ms (960 launches) | 70.71 ms | **−45 %** |
| 2048 | 129.09 ms (480 launches) | 99.08 ms | −23 % (the submission's number) |

End to end (`llama-bench pp8192`, three interlaced rounds, every wave round above every stock round): **1329.5 → 1335.7
t/s (+0.47 %)** on one card (27B Q4_K_XL) and **5364.9 → 5404.7 (+0.74 %)** on three (`-sm tensor`, 35B-A3B UD-Q4_K_M).
The submission reported +0.2..+0.9 %, so its end-to-end claim reproduces.

## What the review changed

1. **The q / k raw-channel skip is gone.**  The submission also skipped the conv output's q / k channels when a
   hand-written `use_count`/view walk (`gdn_conv_qk_consumer`, `gdn_conv_v_only_gdn`, ~65 lines) proved nothing but the
   folded norm pair read them.  Rebuilt with the skip disabled and profiled both: **74.9 ms with it, ~79.8 ms without**
   (five runs) — **~6 % of the kernel's own gain**, ~0.06 % of a prefill end to end.  Dropped: an unwritten-memory rule
   (a reader the walk misses is silent garbage, not a wrong number, and the decision flips with the allocator's layout) is
   not worth 0.06 %.
2. **The deferred conv-state gather invariant is now asserted.**  `gdn_conv_direct` asserts `m.snap && m.T <= 16` when the
   state's `GET_ROWS` is deferred; the wave path returns earlier and relied on the same bound implicitly.  It now asserts
   it from the other side, so a future change to `ggml_cuda_gdn_conv_gather_deferrable` fails loudly instead of silently
   reading a dead gather output.
3. **The census keys on `T`.**  The submission's key was `(what, C, row-view)`, so it printed whichever shape was seen
   first (T=42 here) and its own README's `T=2048` lines never reproduced.  It is now `(C, T, x shape)` and prints all
   three.
4. **Default flipped on** (`GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` is the kill switch) per the default-on policy, and the
   name made consistent with its sibling `GGML_CUDA_FUSE_GDN_CONV_NORM`.

## Not validated as a win: gfx1151

On our gfx1151 box (halo) the wave form is **never reached**: the *prefill* conv + norm fold itself declines there (the
SCALE outputs overlap `x`; `ggml_cuda_gdn_conv_norm_hold_until` covers `T < 256` only), so `gdn_conv_direct_kernel` runs
without the norm at ub 128/512/2048 and there is no wave form to take.  The submission's "the gate admits RDNA3.5" is
true and vacuous.  Gate 66 reports this as **SKIP (exit 2)** and quotes the `GDN_CONV_DIRECT C=10240 T=512 ...` line it
found, rather than passing an arm that never ran the kernel.  gfx1100 and gfx1201 both fire it and pass.

## Arms the submission could not run, all covered here

RDNA3_0 (gfx1100) text + census; `-sm tensor` and `-sm layer` on three gfx1201 cards; Qwen4's merged-qkv row-view `x`
(the census reads `x=row view`); the prefill-logit KLD point; and the whole delivery ladder (`validate-set.sh`,
`gate-optional-build.sh`, `check-shlib-symbols.sh`, the same-seed text against r488).
