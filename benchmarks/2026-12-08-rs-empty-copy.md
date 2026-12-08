# 2026-12-08 — the recurrent-state graph, issue #418: three no-op copies per state tensor, and what they cost

**Change** (block `0012`, r457): `build_rs` emits the `rs_z` fill, the in-place move and the extra-state copy only
when the set has rows.  `LLAMA_RS_KEEP_EMPTY_COPY=1` restores upstream's constant-shape emit (upstream `7b74cb92d`,
#28841/#30139), which is also the `GGML_SCHED_NO_REALLOC` fallback.  Gate: `scripts/gate-rs-empty-copy.sh`.

**Box**: gfx1201 (3x R9700 32 GiB, one pinned for every arm), Ryzen 9 9950X3D, ROCm 10.2, `~/bin/build-llama-rocm`
(`build-rocm`), Qwen3.8-27B-UD-Q5_K_XL.  A/B by `LLAMA_RS_KEEP_EMPTY_COPY`, one binary, alternating arms.

## 1. The graph

Qwen3.8-27B is 64 layers with `full_attention_interval = 4`: 48 recurrent (GDN) layers, each with an `R` and an
`S` state tensor, so `build_rs` runs 96 times per graph and every group below is 3 nodes per state tensor.

`sched_reserve` prints the **cold** graph (the first ubatch of a fresh context: `rs_z >= 0`, so the move has rows
and only the extra-state copy is empty); the later `sched_graph_realloc` line prints the **in-place** decode graph,
which is the steady state and where all three no-ops fire.

| arm | reserve graph | in-place decode graph |
|---|---|---|
| `LLAMA_RS_KEEP_EMPTY_COPY=1` (upstream shape) | 4282 | 4350 |
| default (r457) | **3994** (−288) | **3483** (−867) |

On the reporter's own r383-vs-r408 measurement (their box, Windows, ROCm 10.0, the flags above) the reserve graph
went 3993 -> 4282 with the hop.  Here, same flags on r457, it reads **3994** -- i.e. the hop's 288 nodes are gone and
the in-place decode graph is a further 867 below the shape upstream keeps (`3483` against `4350`), because the three
empties were never doing anything there.  The per-group attribution (measured by keeping one group at a time): the
extra-state copy is 3 nodes per state tensor (a `CPY` and its two views), the move and the fill are another 3 each --
288 for the copy, 864 for all three, plus 3 that are neither.

## 2. What the nodes cost — their absence, on the arms that rebuild graphs

A zero-row `CPY` is nothing on the device; it costs the graph **build**.  Plain decode reuses its graph, so it is
the wrong instrument (`LLAMA_GRAPH_REUSE_DISABLE=1` is the reporter's, and it is the honest one); a speculator's
verify graph changes shape with the draft width, so it pays the build per step and needs no switch at all.

| arm | keep-empty-copy | default | Δ |
|---|---|---|---|
| `llama-bench tg128`, `LLAMA_GRAPH_REUSE_DISABLE=1`, `-fa 1 -ctk q8_0 -ctv q8_0 -ub 512`, order A B B A | 26.28, 26.78 t/s | 26.83, 26.89 t/s | **+1.2 %** (mean; ~0.45 ms per token) |
| `llama-server` + `draft-mtp -n 3 -np 2`, same KV, two concurrent 128-token requests, 2 reps per arm | 105.09, 104.51 t/s | 105.72, 105.53 t/s | **+0.8 %** |

Both are the reporter's own instrument and direction (`ggml-org/llama.cpp#33399`: −1.0 % on `llama-bench` tg128 at
graph reuse off and −1.1 % on `llama-server draft-mtp` when the hop arrived on r408).  Their numbers are on
Windows/ROCm 10.0 in a different production config, so the *magnitudes* are not the same measurement; the
mechanism and the sign are.

The decode text of every server arm is identical across the switch (`df7fd4411991`), and acceptance is unchanged.

## 3. No number moves

Same-seed greedy text, one hash per row for both sides of the switch (`--seed 42 --temp 0 --single-turn`, no `-lv`):

| arm | hash |
|---|---|
| Qwen3.8-27B Q5_K_XL, 1 device, `-fa on` | `5c335e4b06e6` (302 chars) |
| Qwen3.8-27B Q5_K_XL, `-ctk/-ctv q8_0 -ub 512` | `5c335e4b06e6` |
| Qwen3.5-4B, `GGML_FORCE_N_RS_SEQ=4 -ub 512` (the snapshot engine, `from_cache == false`) | `be904e86f248` |
| Qwen3.5-4B, `draft-mtp -n 3` | `be904e86f248` |
| Qwen3.6-35B-A3B Q8_0, 3 devices `-sm tensor` | `e9db5cb8db0b` |

Plus, outside the gate: Inkling-2-Mini Q8_0 (the `mem_hybrid_iswa_rel` wrapper) `e97d5894b714`; Qwen3.8-Flash-Next
UD-Q4_K_XL on 3 devices `-sm tensor` `16d7957b2c0f`; Qwen3.8-27B with the short prompt
`--no-display-prompt` arm `da2e2d192e21` (f16 and q8_0 KV alike).

`test-recurrent-state-depth` (the moved-cell / rollback oracle, MANIFESTS gate 12) is **byte-identical in its FAIL
set** across the switch on CPU, 1 GPU and 3-GPU `-sm tensor`: 65 rows each, which is the documented gfx1201 Phase-A
band (`n_rs_seq >= 8`).  `test-llama-context`: 19 cases, 18 passed, 1 skipped (DeepSeek-only), 0 failed — both sides.
CPU `test-recurrent-state-depth` reads `PASS: total failures = 0` on both sides.

## 4. The crash this change owed a guard for

An input tensor no node consumes is never allocated, so with the copy gone `rs_s_copy` has no buffer and
`ggml_backend_buffer_is_host(s_copy->buffer)` aborts on the first in-place ubatch.  The delivery's four hybrid
wrappers each carried their own copy of that host fill; they now share `llm_graph_input_rs::set_input_s_copy()`,
which guards a null buffer exactly as `s_copy_extra` already did.  The pre-fix shape is this gate's negative
control: `--self-test` swaps the two sides and the node-count checks must fail.
