# FINDING — r443's optional `0101` (mixed K/V) build is UNRUNNABLE: its two tile TUs are never compiled, and its dispatch instantiates nine head shapes it does not have

Found 2026-12-06 while closing **r443's owed gate ladder** (`LEDGER.md` → *r443 gate debt*, arm 4). Not caused by
HOP-1: nothing has been carried yet, and the tree under test is the released r443 tree
(`947a2145`, tip `90075cb0a`).

## Symptom

`scripts/gate-mixed-kv.sh` on the artifact's own supported configuration
(`GGML_CUDA_FA_QUANTS = <the seven r443 diagonals> + q8_0-q4_0 + q8_0-q5_1`, the optional-applied tree
`1f831c3b`) fails arm 1 before any arm can run:

```
test-backend-ops: symbol lookup error: libggml-hip.so.1: undefined symbol:
  _Z34ggml_cuda_flash_attn_ext_tile_caseILi112ELi112EL9ggml_type8ELS0_2EEvR25ggml_backend_cuda_contextP11ggml_tensor
```

`nm -u` on the shipped library: **10 undefined** `ggml_cuda_flash_attn_ext_tile_case<hs,dv,q8_0,{q4_0,q5_1}>`
symbols — head sizes 112/112, 128/128, 192/128, 256/256, 320/256, for both mixed V types.

## Two independent causes (both must be fixed)

### 1. The artifact's two tile TUs are never compiled — a file-name/glob mismatch

`ggml_cmake/common.cmake`'s `ggml_cuda_fattn_instances()` appends the tile TUs with

```cmake
file(GLOB TILE_SRCS "${DIR}/template-instances/fattn-tile-instance-${COMBINATION}*.cu")
```

so the combination must be the **first** token after `fattn-tile-instance-`. The diagonal TUs satisfy it
(`fattn-tile-instance-q8_0-q8_0.cu`); the artifact shipped

```
fattn-tile-instance-dkq256-dv256-q8_0-q4_0.cu
fattn-tile-instance-dkq256-dv256-q8_0-q5_1.cu
```

which the pattern `fattn-tile-instance-q8_0-q4_0*` does not match. The two files are therefore dead weight in
the tree: never compiled, never linked. `common.cmake`'s comment ("optional 0101's dedicated dkq256 mixed TUs
are still appended when the build lists their pair") is **false as shipped**.

A shared library is *allowed* to carry undefined symbols, so the build links, `all` builds, and
`scripts/gate-optional-build.sh` (gate 47) reports PASS — the r443 WORKLOG's "0101 is re-cut and FIXED" is about
the `NameError`, and this defect is strictly downstream of it.

### 2. The dispatch asks for head shapes the artifact never defines

`fattn-tile.cu`'s mixed arm called

```cpp
ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q8_0, GGML_TYPE_##TV>(ctx, dst);
```

whose `switch (K->ne[0])` instantiates **every** head size for that pair. The artifact only defines 256/256 —
and its own predicate `ggml_cuda_fattn_tile_kv_mixed_ok()` **requires** `K->ne[0] == 256 && V->ne[0] == 256` — so
the other four instantiations can never be reached and have no definition. That is 8 of the 10 dangling
symbols (cause 1 hides only the 256/256 pair).

## The fix that shipped (the maintainer chose the *proper* form, not the 2-line one)

1. `template-instances/`: **one TU per mixed pair** named to satisfy the delivery's glob —
   `fattn-tile-instance-q8_0-q4_0.cu`, `fattn-tile-instance-q8_0-q5_1.cu` — each carrying **every head size the
   dispatcher names** (12, with the same `576→512`, `320→256`, `192→128` DKQ→DV overrides the diagonal TUs use).
2. `template-instances/generate_cu_files.py`: `SOURCE_FATTN_TILE_MIXED` becomes a per-pair file header and the
   writer loops `HEAD_SIZES_KQ` emitting `SOURCE_FATTN_TILE_CASE` per shape (its stale "three mixed pairs"
   comment and the old `dkq256-dv256` name both go).
3. `fattn-tile.cu`: **unchanged** — it keeps `tile_switch_head_size`, which the full-coverage pair now satisfies.

A 2-line alternative (call `ggml_cuda_flash_attn_ext_tile_case<256,256,…>` directly and ship one 256-only TU) also
linked clean and passed the gate; it was **rejected** as the shipped form because it hard-codes at the call site a
shape the template already switches on, and leaves the pair unable to serve a wider head size if the predicate is
ever relaxed.

**No delivery block and no default-tree file changes**: all three are in the artifact's own diff
(`optional/mixed-kv/0101-mixed-kv.patch`, which already touches `fattn-tile.cu`, `generate_cu_files.py` and the
two TUs).

## Proof measured on the fix candidate (`~/llama-scratch`, optional tree `1f831c3b` + the three edits)

| check | before | after |
|---|---|---|
| `nm -u libggml-hip.so.1 \| grep -c flash_attn_ext_tile_case` | 10 | **0** |
| `check-shlib-symbols.sh` on the optional build | — (fails at run) | **OK, all 16 libraries resolve** |
| `gate-mixed-kv.sh` (its own arms) | FAIL at arm 1 (`symbol lookup error`) | see `mixed-kv-fixcandidate.log` |

A **reconfigure** is required after renaming (the CMake `file(GLOB)` is evaluated at configure time) — a plain
`cmake --build` after the rename still links the old object set and still reports 2 undefined symbols, which is
how the first attempt was caught.

## Consequence and what is owed

* r443's `0101` artifact is **unrunnable**: a consumer who applies it gets a library that dies on the first
  mixed-pair attention node. The artifact's own gate is the only thing that reaches it, and it has never run.
* The fix is an artifact re-cut (new sha256 + tree, `validate-set.sh` check 8, gate 47, and `gate-mixed-kv.sh`).
  **Cut on 2026-12-06 with the maintainer's go-ahead** (`WORKLOG.md` 261206.010): sha `0551cc12ae57…`, tree alone
  `88f28be5…`, cumulative `f036207f…`; gate 47 PASS, `gate-mixed-kv.sh` 12/12.  The default tree did not move.
* The class of defect — a shipped `.so` with an undefined symbol that builds and passes gate 47 — is what
  `scripts/check-shlib-symbols.sh` exists for (`MANIFESTS.md` gate 40), and it is run on the **default** build
  only.  Recorded as `TODO` **#442**: run it on the optional-applied build inside `gate-optional-build.sh`,
  negative-tested on the r443 cut `f9455b24…`.
