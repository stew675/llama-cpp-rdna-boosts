# 2026-12-11 — the fused `RMS_NORM + MUL + ROPE` launch width: upstream's ladder measured and REFUTED at this kernel's shapes (`TODO` #417, retired)

**Question.**  Upstream `922cff91e` ("cuda : fuse RMS_NORM + MUL + MROPE/IMROPE and tune block size", #32500) picks the
fused kernel's block from a ladder — `ncols <= 2*WARP` → `WARP_SIZE` threads, `<= 4*WARP` → `2*WARP`, `<= 8*WARP` →
256, `< 1024` → 256, else 1024 — plus a `supports_mrope` compile-out for the single-token NEOX case.  The delivery
rewrote that kernel (`ggml/src/ggml-cuda/rope.cu`, block `0007`: one device function serving the norm + MUL + the three
rope forms + the KV-cache writes + the folded V norm), and it launches **256 threads for every `ncols < 1024`**.  A
branch block is ~`ncols` wide and one block serves one head, so 256 lanes on a 64- or 128-wide head leaves most of the
block idle in the norm loops.  `TODO` #417 owed an **op-level** read before touching a measured fast path — an
end-to-end bench cannot see a kernel that is a small fraction of the step, and the kernel is bit-identical to itself
at any width (the rms sum is regrouped, so it is a *numeric* arm, not a purity question).

**Instrument.**  `test-backend-ops perf -o RMS_NORM_MUL_ROPE` — the delivery's own op matrix carries the fused form as a
whole-graph case (`run_whole_graph()`), so the read is at the kernel, not at a model.  One device per box, the box
otherwise idle, `ncols` 128 and 4096 plus the set_rows form.

**Result: no rung moves the number outside noise, on either arch.**  `us/run`, before → after the ladder (3-arm runs;
the `[128,*,*,1]` rows are the ones the ladder changes, 256 lanes → 64):

| case | gfx1201 (R9700) before | after | gfx1151 (Strix Halo) before | after |
|---|---|---|---|---|
| `ne=[128,32,1,1]` rope | 3.05 | 3.01 | 2.43 | 2.43 |
| `ne=[128,8,1,1]` rope + set_rows | 2.32 | 2.31 | 2.05 | 2.06 |
| `ne=[128,32,512,1]` rope (16 386 kB/run) | 57.50 | 57.55 | 102.07 | 102.03 |
| `ne=[128,8,512,1]` rope + set_rows (6 148 kB/run) | 9.65 | 9.64 | 15.54 | 15.54 |
| `ne=[4096,512,1,1]` norm+MUL (unchanged rung) | 23.81 | 23.76 | 34.25 | 34.31 |
| `ne=[4096,1,1,1]` norm+MUL (launch-bound) | 2.65 | 2.65 | 2.27 | 2.28 |

The wide-band rows are the control: they take the same rung in both builds and read the same numbers, so the instrument
is stable to ~1 %.  **The verdict is that the width is not the limiter** — the narrow rows are latency-bound
at the top (2.3-3.1 µs is the launch floor) and bandwidth-bound at the bottom (271 GB/s on gfx1201, 153 GB/s on
gfx1151, against 658/457 GB/s for the same bytes in one wide row), and neither bound is a function of how many lanes
sit in the block.

**Consequence.**  The ladder was **not landed** (`AGENTS.md` rule 13: re-expressing delivery code needs the measurement
that says the change helps; "upstream's version is newer" is not one).  The launch config stays as it is, and the
remaining rung upstream has that the delivery does not — `ncols <= 64` → 32 lanes — is unreachable by the shapes the
delivery's models present (head 128 and 256), so landing it would be unmeasured code by construction.

**Records.**  `TODO` #417 retired; `INVARIANTS.md` r485; `WORKLOG.md` 261211.011.  The measurement is reproducible with
the two commands below on a built tree (`test-backend-ops` is not part of the image, so this is a source-build arm):

```bash
HIP_VISIBLE_DEVICES=0 ./build/bin/test-backend-ops perf -o RMS_NORM_MUL_ROPE
# the ladder itself was measured by patching rope.cu's final dispatch to
#   ncols <= 2*WARP -> WARP_SIZE, <= 4*WARP -> 2*WARP, < 1024 -> 256, else 1024
# (the delivery's kernel already uses block_reduce<_, block_size>, so the narrow rungs compile and run as-is)
```
