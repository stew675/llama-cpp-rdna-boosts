# r443's owed gate ladder — the run record (2026-12-06, session 3)

Tree under test: **`947a214520b899e70bb085fd06f68257e1643c6f`** (r443 default tip `90075cb0a`, base
`81a22ceb7`), build `~/llama.cpp/build-rocm` (`all` profile, ROCm 10.2.0-gfx120X, ccache warm).
Box: `soar`, 3x R9700 (gfx1201). Logs are in this directory.

r443 was released by construction only (no gate run), so this ladder is step 1 of the session and
**precedes HOP-1** — a failure after the carry would otherwise be ambiguous between r443 and the hop.

| # | arm | verdict | evidence |
|---|---|---|---|
| – | **coherence hash** (establishes the reference; nothing existed at r443) | **PASS / new reference** | `coherence-3gpu-tensor.log` → 100 chars `sha=1c5d32ac537d` |
| 1 | FA op matrix, `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** | `fa-opmatrix.log` → `7721/7721 tests passed`, no `FAIL`/`NaN` |
| 2 | prefill logits, canonical point | **PASS** | `prefill-logits-canonical.log` → mean KLD `0.000000`, same-top-p `100.000 %` |
| 3 | padded GQA-6 fold | **PASS** | `gqa6-fold-rerun.log` → RDNA4 refusal (census 0/0), text identical, op matrix `4/4`, both KLD arms `0.000000` / `100.000 %` |
| 4 | mixed K/V (optional `0101`) | **FAIL on the r443 cut → re-cut → PASS `12/12`** | `mixed-kv.log` (the failure), `gate47-recut.log`, `mixed-kv-properfix.log` (the pass) |
| 5 | `q4_1` / `q5_0` F16-staging text | **PASS** | `ctk-q4_1*.log`, `ctk-q5_0*.log` |
| 6 | cross-arch text (`fingon` gfx1100, `halo` gfx1151) | **PASS** — 9B Q8_0, 1 GPU, `sha=aa6691ba9089` on all three archs | `/tmp/coh-9b-{fingon,halo}.log` (copied to the box that ran them) |
| 7 | GPU-fault journal over each arm's window | **PASS** | `check-gpu-faults` clean in arms 1-3 (printed by the gates) |

## The coherence reference (new — nothing was compared at r443)

```
HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```
3 GPU, `-sm tensor`, no `-lv`: **100 chars `sha=1c5d32ac537d`**. Every later hop compares against this.

## Arm 1 — the FA op matrix, and what the retired types actually prove

`7721/7721 tests passed`, zero `FAIL`/`NaN`. The matrix still **contains** the retired types: `q4_1`/`q5_0`
appear in **771** cases (`type_K`/`type_V` = `q4_1`/`q5_0`), and every one passes — they take the F16
staging path, which is exactly what the ledger arm asked to prove. `f8_e4m3` appears in **7** cases and all
pass (served by vec/mma; the tile family has no f8 instance since r443).

| type | cases (`type_K=`) |
|---|---|
| f16 | 3 729 |
| bf16 | 3 293 |
| q8_0 | 684 |
| q4_0 | 402 |
| q5_1 | 385 |
| iq4_nl | 385 |
| q4_1 + q5_0 (staging) | 771 (either side) |
| f8_e4m3 | 7 |

## Arm 5 — `q4_1` / `q5_0` staging text (the non-vacuity check is the warning)

| arm | text | warning |
|---|---|---|
| `-ctk q4_1 -ctv q4_1` | 100 chars `sha=1c5d32ac537d` | `no FlashAttention MMA kernel compiled for K/V types q4_1-q4_1, converting K and V to f16 instead (slow)` |
| `-ctk q5_0 -ctv q5_0` | 100 chars `sha=1c5d32ac537d` | the same line for `q5_0-q5_0` |

The text is **identical to the f16-KV coherence arm**, which is the expected result and a second, independent
proof that the retired types are staged to f16 rather than served by a kernel: the numerics are the f16 arm's.
The warning needs `-lv 2` (llama-cli's default threshold is errors-only), so the text arm and the census arm
are two runs — the hashes above are from the no-`-lv` arms, the warnings from the `-lv 2` repeats.

## Arm 3 — a trap worth recording: a base that predates the `-ch<N>` tag

The first run **failed arm C for the wrong reason**: `gate-gqa6-fold.sh` passes `--chunks 2` explicitly, so
`gate-prefill-logits.sh` looks for a base stem tagged `-ch2`, while the 27B IQ3_S `kv=q8_0 ub=1` base on this
box was recorded 2026-11-29, **before** the chunk tag existed (its `.meta` says `chunks=2`). Arms A, B and D
had already passed. The fix is a records fix, not a gate fix: the base file was renamed to the tagged stem
(`…-ud-IQ3_S-kvq8_0-ub1-ch2-rocm-10.2.0-gfx120X.kld`), no `--record` was run, and the rerun passed.
**A base is never `--record`ed to clear a red arm**; this base was recorded from a previous release's build
and its point did not change.

## Delivery-side finding: `gate-mixed-kv.sh` still named `q5_0`

r443 retired `q4_1`/`q5_0` as K/V types and dropped `0101`'s `FATTN_TILE_MIXED_CASE(Q5_0)`. Three places in
`scripts/gate-mixed-kv.sh` still named the third mixed V type, so on the r443 artifact the gate would have
**refused its own supported build** (exit 2 on a missing `q8_0-q5_0`) and then failed its `q5_0` arms for the
wrong reason:

* arm 0's pair precondition (`q8_0-q4_0 q8_0-q5_0 q8_0-q5_1`) → `q8_0-q4_0 q8_0-q5_1`;
* the `EXTRA_CMAKE_FLAGS` example it prints (it also still named the retired diagonals `q4_1-q4_1;q5_0-q5_0`,
  which the r443 configure refuses) → the seven r443 diagonals plus the two mixed pairs;
* the width-purity / text-pair list (`q8_0 q5_1 q5_0 q4_0`) → `q8_0 q5_1 q4_0`.

`scripts/README.md` and `MANIFESTS.md` (gate 21's note) carried the same stale pair list and now agree. This is
a **tooling/docs fix only** — no patch, no block, no tree change.

## Arm 4 — the artifact was UNRUNNABLE, and the fix that shipped

The r443 cut linked a `libggml-hip` with **ten undefined**
`ggml_cuda_flash_attn_ext_tile_case<hs,dv,q8_0,{q4_0,q5_1}>` symbols; the gate died in arm 1 with
`symbol lookup error`.  Full diagnosis: [`FINDING-0101-tile-tus.md`](FINDING-0101-tile-tus.md).

**The fix adopted (the maintainer's choice: fix it now, the *proper* form).**  The mixed pair is now **one TU per
pair**, `fattn-tile-instance-q8_0-<type_v>.cu` — the name `ggml_cuda_fattn_instances()`'s glob matches — carrying
**every head size the dispatcher's switch names** (12, the same set and DKQ->DV overrides the diagonal TUs carry),
emitted by the artifact's own `generate_cu_files.py`.  `fattn-tile.cu` is **unchanged**: it keeps
`tile_switch_head_size`, which the full-coverage pair now satisfies (so widening the pair later needs no edit at
the call site, and no instance is unreachable-by-construction the way a 256-only TU would be).

An earlier two-line candidate (call `tile_case<256,256,…>` directly, one 256-only TU) also linked clean and passed
the gate 12/12; it was **rejected in favour of the per-pair form** because it hard-codes at the call site a shape
the template already switches on.

| check | shipped r443 cut | re-cut |
|---|---|---|
| `nm -u … \| grep -c flash_attn_ext_tile_case` | 10 undefined | **0** |
| `scripts/gate-mixed-kv.sh` | FAIL at arm 1 (`symbol lookup error`) | **PASS 12/12** (`7709/7709`, `7693/7693`, `7693/7693`; 3 width-purity pairs; 3 text arms; both refusals; fault scan) |
| `scripts/gate-optional-build.sh` | PASS (blind — a `.so` may carry undefined symbols) | **PASS** (`2 artifacts, tree f036207f…, all target`) |
| `check-shlib-symbols.sh` on the optional build | would FAIL | **PASS**, 16/16 |
| `scripts/validate-set.sh` | green | **green** (check 8 re-derives `88f28be5…` alone, `f036207f…` cumulative) |

Re-cut identity: `0101-mixed-kv.patch` sha256 `0551cc12ae57…`; tree alone `88f28be5…`; cumulative with `0100`
`f036207f…`.
