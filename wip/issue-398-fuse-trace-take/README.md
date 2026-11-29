# issue-398-fuse-trace-take -- the TAKE half of `GGML_CUDA_FUSE_TRACE`

**Status: diagnostic only, default-inert, nothing in `patches/`, no block, no gate change.**
It is the instrument `@DanoPTT` asked for on GitHub issue #398 ("add a debug print of which fusions are taken,
and why one is rejected") and it is offered to him as a patch to apply on top of the release tree.

## What it is

`GGML_CUDA_FUSE_TRACE=1` already printed every **decline**: `ALIAS <dst><-<src>@<nelements>` from the
address-overlap guard, `MUL_Q8_1 DECLINE ne= readers= want=` from the reader count, and
`ne2=<n> BLOCK|allow (<why>)` from the MoE band gate. A run that reports only its declines cannot be compared
with another run: two fresh starts that disagree differ in what each one **took**.

The patch (`fuse-trace-take.patch`, 14 added lines in `ggml/src/ggml-cuda/ggml-cuda.cu`, sha256
`4285070c260cb89a8c2bcdd71bddbffb6c1db984a0a4dc742473700c792e06ac`) adds the other half: one WARN line per
fused class per process, at the one place the dispatcher's result is known.

```
FUSE_TRACE TAKE ne2=8192 nodes=6 RMS_NORM->MUL@n=6@ne2=8192
```

`ne2` is the anchor node's token count (the band input for a routed MoE), `nodes` the window's size, and the key
is `<anchor op>-><last op>@n=<nodes>@ne2=<n>`, deduped per process like the existing lines. WARN, so `llama-cli`
needs `-lv 2` (and that arm's text must be thrown away) and a server shows it at its default threshold.

## Apply, build, run

```bash
cd ~/llama.cpp                                  # the rdna-boosts tree at r381/r382
git apply /path/to/fuse-trace-take.patch
~/bin/build-llama-rocm                          # or the fast loop: cmake --build build-rocm --target llama-server
GGML_CUDA_FUSE_TRACE=1 llama-server ... -lv 4 > run.log 2>&1
grep FUSE_TRACE run.log
```

`git apply --check` is clean on the r382 tree (`919794500` base, applied tip `a3ca9de0a`).

## Measured here (r382, 1 x R9700, the reporter's Flash-Next cli shape)

| arm | pp t/s | tg t/s | L1 text (24 tok) |
|---|---:|---:|---|
| default x2 | 2574.7 / 2565.1 | 38.9 / 39.5 | `8e32ee6b43d4` |
| `GGML_CUDA_DISABLE_FUSION=1` x2 | 1964.6 / 1964.4 | 32.3 | `c9da1e69a0b5` |
| `-n 1` (prefill logits), default vs fusion off | 2563.8 / 1963.5 | n/a | `830bea70f4d4` **both** |
| `-lme 20` (pool 51 % vs 100 % coverage) | 1813.1 | 35.3 | `8e32ee6b43d4` (unchanged) |

* The fusion set is worth **23 % of prefill speed** but is **not** in the prefill's rounding path (first token
  identical). The 24-token texts diverge at a near-tie around token 8-10 (`huge repeated` vs `huge duplicated`),
  i.e. in the **decode** phase.
* Residency alone costs 29 % prefill with an **identical** hash, so the reporter's -38 % pp is this family
  (working set), not a kernel-arithmetic difference.
* With the patch: **65 TAKE classes**, byte-identical across 2 fresh starts, and the patch changes no default
  behaviour (the clean arm still reads `8e32ee6b43d4`). The prefill classes at his width are named, e.g.
  `MUL_MAT_ID->MUL_MAT_ID@n=2` (the gate+up pair) and `MUL->ADD@n=20`, while `ggml-cuda-try-fuse.cu` reports the
  matching decision on the other side (`FUSE_TRACE ALIAS MUL<-GLU/node@52428800`, the MoE weighted-reduction
  fold, declined at every full ubatch).

## Not decided here

If this is ever shipped it is a diagnostic, so it owes a `DIAGNOSTIC.md` row (same section number in
`ENVIRONMENT.md`) and a `patches/README.md` note in the block that owns the dispatcher (block 10), and the
maintainer's decision on the block fold. Until then it lives here, and in the issue thread.
