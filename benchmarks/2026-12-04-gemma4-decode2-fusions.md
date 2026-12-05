# The three #402 gemma4 decode fusions (r428) — three-arch record

Contributor PR **#402** (block `0011`, r428) adds three more default-on, **bit-identical**, one-token-graph
fusions on top of #396 (r411):

1. **the attention-tail hub** (`rms_norm_hub_f32`) — the post-attention norm + residual, the router input
   (`rms(h)*scale*s`) and the two FFN input norms with their Q8_1 rows as ONE launch, with the
   `graph_optimize` reorder (`NORM_HUB ORDER`) that moves those two FFN-input norms behind the router MUL
   so the matcher can see them.  Switch `GGML_CUDA_FUSE_NORM_HUB` (one switch for reorder + hub).
2. **the V path** — the plain V norm deferred behind the Q chain so V, K and Q project as one row-concat
   launch (`GGML_CUDA_QK_DEFER_PLAIN`), and the pair launch normalizing the raw V row for heads of at most
   256 columns and writing both the norm's output and the cache row (`GGML_CUDA_QK_PAIR_VNORM`; the
   512-wide global heads keep their standalone launch, their scale moved in the last bit).
3. **the next layer's input norm** in the #396 `rms_norm3` launch, with its Q8_1 rows
   (`GGML_CUDA_FUSE_NORM4`).

All three are **on by default on RDNA3_0 (gfx1100), RDNA3_5 (gfx1151) and RDNA4 (gfx1201/120X)** — the
arches whose fused launches were compared bit for bit against the launches they replace — `=1` forces every
arch, `=0` is off.  Every number below is the delivery's own re-measurement at r428 on the stock r427 build
and on the PR build (a `=0` arm proves the switches restore stock).

## Exactness: the per-call byte compare (the contributor's test-only patch)

`bitchk` runs the separate launches a fusion replaces, on snapshotted inputs, after every fused launch and
compares **every output byte and every Q8_1 row**.  `GGML_CUDA_BITCHK=1 GGML_CUDA_DISABLE_GRAPHS=1`,
gemma-4-26B-A4B, `-fa on`:

| device | prompt | hub | norm4 | vfold | mismatches |
|---|---|---|---|---|---|
| gfx1201 (R9700, ROCm 10.2) | 3.5 k tok, 32 gen | 203 | 203 | 175 | **0** |
| gfx1201 | 30 k tok, 24 gen | 667 | 667 | 575 | **0** |
| gfx1201, `-ctk q8_0 -ctv q8_0` | 3.5 k tok, 32 gen | 203 | 203 | — (no fold on a quantized cache) | **0** |
| gfx1100 (RX 7900 XTX, ROCm 10.2) | 3.5 k tok, 8 gen | 203 | 203 | 175 | **0** |
| gfx1151 (Strix Halo, ROCm 10.2) | 3.5 k tok, 8 gen | 203 | 203 | 175 | **0** |
| gfx1151, `-ctk q8_0 -ctv q8_0` | 3.5 k tok, 8 gen | 203 | 203 | — | **0** |

The `bitchk` patch is test-only and is **not** shipped in `patches/` (it is the contributor's, in the PR's
`wip/` folder, and it faults if used on a multi-device arm: its scratch buffers are per-process statics).

## Non-vacuity: the censuses (shipped)

`GGML_CUDA_FUSE_NORM_HUB_CENSUS=1`, `GGML_CUDA_FUSE_NORM4_CENSUS=1`, `GGML_CUDA_QK_PAIR_CENSUS=1`, `-lv 4`,
gemma-4-26B-A4B Q8_0, `The capital of France is` + 4 decode tokens:

| arm | NORM_HUB ORDER | NORM_HUB FUSE | NORM4 FUSE | VNORM FOLD | QK_PAIR `direct` | QK_PAIR `skip_plain=1` |
|---|---|---|---|---|---|---|
| `-sm layer` | 29 | 29 | 27 | 25 | 30 | 30 |
| `-sm tensor` | 29 | 29 | 29 | 25 | 30 | 30 |
| dense gemma4 12B | 0 | 0 | 0 | 40 | 48 | 48 |
| Qwen3.5-4B control | 0 | 0 | 0 | 0 | 8 | 0 |

29 of 30 layers take the hub (the last layer's FFN shape does not match), 25 take the V fold (the 5
global-attention layers have 512-wide heads), and `norm4` is 27 on a layer split / 29 on a tensor split (the
"an ADD follows it" refusal sees a different node order).  The Q/K pair now arms **twice** per layer: direct
in the multi-row (prefill/verify) graph and past the plain V norm in the decode graph — the latter is new at
r428, because the deferral puts the norm behind the Q chain where before the rotation moved it in front.  The
gated fusions, the deferral and the hub reorder print **0** on their own kill switches.

## Throughput (llama-bench `-fa 1 -ub 512 -r 3`, three rounds, rotated arm order)

| device | model | stock tg128 | switches `=0` | PR tg128 | delta | pp512 |
|---|---|---|---|---|---|---|
| gfx1201 (1 card) | gemma-4-26B-A4B QAT Q4_K_XL | 131.08 | 131.14 | **148.15** | **+13.0 %** | flat (−0.6 %, noise) |
| gfx1100 (1 card) | gemma-4-26B-A4B QAT Q4_K_XL | 168.99 | 168.96 | **195.59** | **+15.7 %** | flat (−0.7 %, noise) |
| gfx1151 (1 device) | gemma-4-26B-A4B Q4_K_M | 52.61 | 52.77 | **54.31** | **+3.2 %** | flat |

(Earlier r415-era contributor numbers were +9.0 % gfx1100 / +7.4 % gfx1201 on an MXFP4 model; the QAT
Q4_K_XL reads higher.  The `=0` arm equals stock, which is the switch-restores-stock proof.)

**Scope: single-stream decode only.**  The fusions are one-token graphs, so a `-np N` batched decode is a
multi-row graph and they do not fire (`llama-batched-bench`, gemma-4-26B-A4B Q8_0, 1 card, `-npp 512
-ntg 128 -npl 1,4,8`): TG **90.78 → 100.76** at B=1 (+11.0 %), 235.53 → 243.25 at B=4 (+3.3 %), 327.68 →
328.79 at B=8 (+0.3 %, noise), PP flat at every batch.

**Kernel launches per token** (rocprofv3 kernel trace, `llama-bench -p 0 -n 8`): **698 → 499** on gfx1201
with the QAT Q4_K_XL.  The launches that disappear: `rms_norm_q8_1_f32<1024>` 91 → 0, `rms_norm_f32<1024,…>`
30 + 29 → 5, `k_bin_bcast` 32 → 0, and 30 `mul_mat_vec_q_ksplit` (the row concat); `rms_norm_hub_f32` is 29.

## Text, splits, speculator, neutrality

- same-seed greedy text (no `-lv`): default == all six switches off == each switch alone, on the MoE gemma4
  for `-sm layer` AND `-sm tensor` (8 arms per split), on a dense gemma4, and on a non-gemma4 control.
- MTP: `-md mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp`, `-sm layer`, 64 tokens: default == switches
  off == stock, byte for byte (`280 chars 265e6e55e566`).  A q8_0 K/V cache reads the same text as f16 too.
- prefill-logit exact-fallback (`gate-prefill-logits.sh --record --ab "<all six off>"`): **0.000000 /
  100.000 %** on `-sm layer` and `-sm tensor` — the fusions never reach a multi-row graph.
- neutral: Qwen3.6-35B-A3B Q4_K_M takes no hub, no norm4 and no V fold (bitchk `vfold compared=0`), and the
  Qwen3.5-4B control arms 8 Q/K pairs, all `skip_plain=0`.

## Cross-arch defaults: why RDNA3_5 is included

The contributor gated the defaults to the two arches they had bit-compared (RDNA3_0, RDNA4) because
"whether the compiler contracts a square into the accumulation or into the first shuffle add is decided per
kernel and per device pass".  This box bit-compared gfx1151 with the same test patch (table above, 0
mismatches) and measured +3.2 %, so RDNA3_5 joins the default set.  RDNA2, CDNA and the non-AMD backends
stay **off** (bit-compared nowhere here); `=1` is the escape hatch and the kill switch is `=0`.

## Gate

`scripts/gate-gemma4-decode-fusions.sh` (gate 11) now carries the #402 arms: the three censuses fire and
cover the same layers, each of the four new switches prints nothing, the eight text arms per split read one
hash, the dense/control arms stay inert, and the prefill-logit exact-fallback point is 0.000000.  Every arm
pins `MOE_EXPERT_HEATMAP=load` — the sidecar is written at exit, so an unpinned two-process arm re-seeds a
different expert arena and selects a different MoE kernel set (`GREEDY-PURITY.md` §89); that read
`0.001035` once on `-sm tensor` before the pin was added.
