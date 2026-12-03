# gemma4 decode fusions (block `0011`, contributor PR #396) — measured record, r411

Two default-on matchers in the fusion extension, both **bit-identical** to the launches they replace, so nothing
below is a correctness finding: this file is the *shape* evidence (what fires, where) and the *throughput* record.
The gate is `scripts/gate-gemma4-decode-fusions.sh` (MANIFESTS gate 52); the rules are `INVARIANTS.md` r411 and
`GREEDY-PURITY.md` §116; the knobs and censuses are `DIAGNOSTIC.md` §39.

## What the two matchers claim

| matcher | graph shape (gemma4) | launches before → after |
|---|---|---|
| Q/K pair past a plain `RMS_NORM` (`ggml_cuda_qk_pair_k_at` + the QK rotation) | `MUL_MAT Vcur → RESHAPE → RMS_NORM (Vcur_normed, **no weight MUL**) → MUL_MAT Kcur → RESHAPE → RMS_NORM MUL ROPE VIEW SET_ROWS` — the V norm sits between the Q chain and the K chain on **every** gemma4 layer | the K norm/MUL/rope + the V set_rows joins the Q launch, and the V projection row-concats with Q |
| three chained RMS norms in one launch (`ggml_cuda_rms_norm3_try_fuse`, `rms_norm3_f32<1024>`) | the FFN tail: `RMS_NORM MUL` (mlp) → `RMS_NORM MUL ADD` (moe) → `RMS_NORM MUL ADD` (residual) → `MUL` (layer scale) | 4 → 1 per layer |

The tail's node chain as dumped from the r409 tree (gemma4-26B-A4B Q8_0, layer 3, ops only):
`RMS_NORM norm-3 · MUL ffn_mlp-3 · RMS_NORM norm-3 · MUL ffn_moe-3 · ADD ffn_moe_combined-3 · RMS_NORM norm ·
MUL ffn_post_norm-3 · ADD node_339 · MUL l_out-3` — exactly the matcher's `ops8` plus the layer-scale MUL.

## Non-vacuity (the census, r411 gfx1201)

`GGML_CUDA_QK_PAIR_CENSUS=1 GGML_CUDA_FUSE_NORM3_CENSUS=1 … -lv 4`, gemma4-26B-A4B Q8_0, `-sm layer`:

| arm | `QK_PAIR ARM` | `NORM3 FUSE` (layers) | graph classes |
|---|---|---|---|
| default | **30**/30 | **30**/30 | 30 single-row + 29 multi-row |
| `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0` | 0 | 30 | — the plain-V-norm shape is what the extension adds |
| `GGML_CUDA_QK_ROTATE=0` (extension on) | 4–5, all `skip_plain=1` | 30 | the MATCHER's half, reached without the rotation |
| `GGML_CUDA_FUSE_NORM3=0` | 30 | 0 | — |
| Qwen3.5-4B Q8_0 (control) | 8, all `skip_plain=0` | 0 | inert: no plain V norm, no gemma4 tail |

With the rotation on (the default), the plain V norm has already been moved in front of the Q chain by
`graph_optimize`, so the matcher sees the K chain directly (`skip_plain=0`) — the `skip_plain=1` path is the
matcher's own half, and it is what arms the 5 global layers when the rotation is off. Both halves are therefore
covered, and each is proved by a line the matcher prints.

## Kernel census (rocprofv3 `--kernel-trace`, 6-token prompt + 64 decode tokens, gfx1201, Q8_0 26B-A4B)

| build | dispatches | delta |
|---|---:|---:|
| r409 (both off) | 33,376 | — |
| + Q/K pair past a plain RMS_NORM | 31,411 | **−1,965** (≈ −30.7/token, one per layer) |
| + three norms in one launch | 27,997 | **−3,414** = 1,138 chains × 3 launches |

The 0003 delta is exactly 3 per fused chain in the per-kernel histogram: `rms_norm_f32<1024,do_multiply>` 1378 → 240
and `rms_norm_f32<1024,do_multiply,do_add>` 3378 → 1102, against `rms_norm3_f32<1024>` 1138.

## Throughput

### gfx1201 — 3× R9700, `-sm layer`, gemma4-26B-A4B Q8_0

`llama-bench -m … -ngl 99 -sm layer -fa 1 -ub 512 -p 512 -n 128 -r 5 -t 8`, arm order rotated:

| arm | tg128 | pp512 |
|---|---|---|
| both kill switches off (= r409) | 63.31 / 63.62 | 3971 / 4018 |
| norm3 only (`SKIP_PLAIN=0`) | 68.58 | 4078 |
| Q/K pair only (`FUSE_NORM3=0`) | 67.95 | 4025 |
| **default (both)** | **71.54 / 70.92** | **4159 / 4096** |

**tg128 +12.1 %, pp512 +3.7 %** (each patch wins on its own: +7.3 % and +8.3 %).

### gfx1100 — 1× RX 7900 XTX, gemma4-26B-A4B-QAT UD-Q4_K_XL

| arm | tg128 | pp512 |
|---|---|---|
| both off | 159.40 / 159.31 | 4352 / 4322 |
| **default** | **167.86 / 167.58** | **4428 / 4401** |

**tg128 +5.3 %, pp512 +1.6 %.** The contributor's report that the pair is *flat* on gfx1100 without their companion
grid-stall-pad PR (#397) does not reproduce here: the delivery's own pad is already in the tree, and the combined
change is a straight win. (#397 is not needed for this, and is not part of this delivery.)

### gfx1151 — Strix Halo, gemma4-12B Q8_0

| arm | tg128 | pp512 |
|---|---|---|
| both off | 15.74 / 15.74 | 1288 / 1300 |
| default | 15.77 / 15.77 | 1294 / 1303 |

Neutral on that box (decode is bound elsewhere at 15.7 t/s); the text identity is what this arm establishes.

### MTP (`--spec-type draft-mtp`, gemma4-26B-A4B Q8_0 + `-md mtp-gemma-4-26B-A4B-it.gguf`, 3 GPUs, `-n 256`)

| arm | Generation t/s |
|---|---|
| both off | 84.7 / 84.8 |
| default | **89.3 / 90.1** |

+5-6 %: the multi-row verify graphs win too, i.e. the norm3 launch does not displace the verify band's
`ADD+RMS_NORM→q8_1` arm for less than it saves (the matcher is placed ahead of it deliberately, and this arm is the
check).

## Exactness

Same-seed greedy text (`--seed 42 --temp 0`, no `-lv`), default == both-off == each single switch off:

| arm | text |
|---|---|
| gemma4-26B-A4B Q8_0, `-sm layer` | `529 chars sha=f73f25b8ee90` |
| gemma4-26B-A4B Q8_0, `-sm tensor` (3 GPUs) | `539 chars sha=694bfe1e326d` |
| gemma4-12B Q8_0 Q8_0, `-sm layer` / `-sm tensor` | `505 ab26b0f0e5e1` / `518 bdfca5bf9746` |
| gemma4-26B-A4B Q8_0, `-fa 0` (2 GPUs) | identical to the off arm |
| gemma4-26B-A4B Q8_0, `-ub 1` | identical to the off arm |
| gemma4-26B-A4B Q8_0 + `draft-mtp` | `529 chars sha=f73f25b8ee90` |
| Qwen3.5-4B Q8_0, Qwen3.6-35B-A3B Q8_0, gpt-oss-20B MXFP4 (neutrality) | identical in both arms |
| gemma4-26B-A4B-QAT Q4_K_XL on gfx1100; gemma4-12B Q8_0 on gfx1151 | identical in both arms |

`llama-perplexity` (wikitext, `-c 512 --chunks 12`, 3 GPUs): every per-chunk value and the final estimate identical to
all printed digits (`PPL = 28611.8928` both arms).

Prefill-logit KLD, exact-fallback A/B (`gate-prefill-logits.sh --record --ab "<both switches off>"`), gemma4-26B-A4B
Q8_0, 40 chunks:

| split | mean KLD | same-top-p |
|---|---|---|
| `-sm layer`, `--device 0,1,2` | **0.000000** | **100.000 %** |
| `-sm tensor`, `--device 0,1,2` | **0.000000** | **100.000 %** |

Upstream base for the whole record: `81a22ceb7` (r409 tree), ROCm 10.2.0. Raw logs are the PR's and this session's;
the numbers above are the re-measurements on this delivery's tree.
