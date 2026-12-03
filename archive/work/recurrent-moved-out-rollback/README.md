# `recurrent-moved-out-rollback` — a cell `find_slot()` moves out of the ubatch keeps its rollback bound

**Status: PROMOTED (r412, block `0012`).**  Contributor: overdoingism (PR #414).  The change is folded into the block
that owns `src/llama-memory-recurrent.cpp`; this record is the campaign's history plus the delivery-side validation,
and it is the r195 mechanism's other half (see
[`../recurrent-moved-cell-snapshots/`](../recurrent-moved-cell-snapshots/README.md), which is the relocation this bound
depends on).  The `wip/` copy was never merged here — the PR shipped it as `wip/recurrent-moved-out-rollback/` and a
promoted campaign does not become a stub (`AGENTS.md`), so this directory is the record.

> **Delivery-side resolution (r412, 2026-12-02).**  **It is a real defect, not a preference**, and it is a re-base
> regression: r400's `A079` port of upstream #31669 was a *union* port (the replay engine ships compiled and off,
> `LLAMA_RS_REPLAY`, and the delivery's snapshot engine stays the live path), and the port took upstream's
> complementary half — `src_cell.rs_max = 0` for a cell moved out of the ubatch's range — which is correct only for the
> engine that is off.  `build_rs`'s `s_copy_extra` (a delivery addition in block `0012`) relocates the moved cell's
> snapshot planes 1..`n_rs_seq` with its final state, keyed `plane*size + src0`, i.e. exactly the rows a later rollback
> looks up, so upstream's rule only refused legal rollbacks.  Verified independently on **r411/r412** (the submission
> measured r403), on this box (gfx1201, ROCm 10.2, `Qwen3.5-4B-Q8_0`), one binary with `LLAMA_RS_MOVED_OUT_ROLLBACK=0`
> as the control: `test-recurrent-state-depth` Phase C **15/15 arms fail -> 31/31 PASS** on CPU, **0/4 -> 4/4** on 1 GPU
> and on a 3-GPU `-sm tensor` split (the submission's "several devices: not run" gap, closed), with Phase A's known
> `n_rs_seq >= 8` numeric set **byte-identical in both arms**; the `-qwen4exp` test variant (the submission's "no model
> here" gap) **PASSES** through gate 49's generated fixture; the 4-slot `--kv-unified` 27B server protocol aborts at
> round 3 with the control and runs **4 rounds / 64 requests clean** at the default, with **50 `RSMOVE`** lines in the
> debug-census round.  Release ladder: `validate-set.sh` green, `check-offline-tests.sh` red on
> `test-quant-type-selection` only (`TODO` #414, pre-existing), coherence `1c5d32ac537d`, prefill-logit
> **0.000000 / 100.000 %**, `gate-spec-purity.sh` PASS (27B, 3 devices, q8_0 + bf16, four axes), `gate-optional-build.sh`
> PASS.  `TODO` #415 is **closed** by this — and its r402 note ("the setup does not move a cell") was the wrong
> diagnosis: the cell does move, and `seq_rm()` then refuses it.  Records: `INVARIANTS.md` r412, `DIAGNOSTIC.md` §35,
> `patches/README.md` block `0012`, `WORKLOG.md` 261202.018, `CONTRIBUTORS.md` (@overdoingism, PR #414).
>
> **As submitted:** commit `5775256` on `pr-recurrent-moved-out-rollback`, two files — the README below (sha256
> `0fa2e3d08c9b326c41d98ac967946762fd746f4dfa8e79cbeb7325b1277c2b8e`) and
> `0001-recurrent-moved-out-rollback.patch` (sha256 `0360ee97bd0ff935ace72af6865630ff24d2f6da2c542ef39181a4461150ce30`,
> +24 −4 in `src/llama-memory-recurrent.cpp`).  The code landed **as written**; the only edit is the comment's
> `r400..r403` -> `r400..r411` (the range the rule was live in).  Its one inaccuracy is the phrase "the delivery's
> `build_rs` relocates ... (`s_copy_extra`)", which understates the provenance: `s_copy_extra` is a delivery
> addition, not an upstream feature, which is exactly why upstream's rule is wrong here.

The contributor's original record follows, unchanged.

---

# wip/recurrent-moved-out-rollback — a cell find_slot moves out of the ubatch keeps its rollback bound (TODO #415, and a llama-server abort with several slots)

Written by Claude (AI).  One `git am` file, `0001-recurrent-moved-out-rollback.patch` (+24 −4, `src/llama-memory-recurrent.cpp`,
the code of block 0012), made and measured on `v18-81a22ceb7-r403`; it applies unchanged (`git am`) to `v18-81a22ceb7-r407` (tree `82828b42c`).
r404..r407 change 9 files (the drafter's target-layer preset in `common.cpp`, the MoE expert cache, `fattn-mma-f16.cuh`,
`mmvq.cu`, `vecdotq.cuh`, the build files) and none of the code this reads or touches (`llama-memory-recurrent.cpp`,
`build_rs`, `split_equal`, the server's speculative rollback), so the r403 measurements below are not repeated on r407.

## The finding

`find_slot()` re-orders the cells of a ubatch's sequences into `[min, min + n_seqs)`.  A sequence that is **not** in the
ubatch but whose cell is in that range is moved out (the `src_cell` of the swap); it becomes one of the ubatch's extra
states.  Since r400 (upstream #31669) the snapshot form then drops that cell's rollback bound:

```c++
if (!rs_replay) {
    src_cell.rs_max = 0;
}
```

Upstream needs that, because its snapshot form copies only the final state of an extra state.  The delivery does more:
`build_rs` relocates the extra states' planes 1..n_rs_seq with their final state (`s_copy_extra`, "the extra states also
keep their rollback snapshots when find_slot moved them"), before the ubatch writes its own snapshots.  So the bound is still
valid, and dropping it only refuses legal rollbacks.  Two symptoms:

1. **`test-recurrent-state-depth` Phase C (TODO #415).**  The cell *does* move; the arm fails because `seq_rm()` then refuses
   the rollback with `rs_max == 0`.  With a log line in the two places (`find_slot` moving a cell with `rs_max > 0`,
   `seq_rm` refusing), Phase C on plain r403 reads, for every arm:
   ```
   RSDBG find_slot displaces cell 1 -> 2: seq 1 rs_max 2 pending 0 (ubatch seqs 2, tokens/seq 1)
   RSDBG seq_rm refuse: seq 1 p0 8 cell 2 pos 8 rollback 1 rs_max 0 pending 0 n_seq_id 1
   FAIL C: n_rs_seq=2 rollback=1: arm did not run (ok_plain=1 ok_moved=0)
   ```
   (the two `RSDBG` lines are a local instrument, not part of the patch.)  So #415 is not a CPU-only configuration issue
   and not a cell that fails to move: it is this rule.

2. **llama-server aborts with several slots.**  4 slots, `--kv-unified`, Qwen3.8-27B with a DFlash2 draft and
   `--spec-type ngram-mod,draft-dflash` (n-gram drafts up to 15): when one batch holds a 6-token verify, a 16-token n-gram
   verify and a prompt chunk, `split_equal` puts the short verify in the first ubatch, a later ubatch moves its cell out, and
   the slot's next rejected draft (5 tokens, `<= n_rs_seq`, so no speculative checkpoint) is refused:
   ```
   slot operator(): id  3 | task 1266 | accepted  0/ 5 draft tokens
   common/common.cpp:2073: failed to remove sequence 3 with p0=53, p1=-1
   ```
   It happens at the first concurrent round, every start we tried (3 of 3, Qwen3.8-27B UD-Q4_K_XL and the A3B model).
   r383 did not have the rule and passed the same protocol.

## The change

- `find_slot()`: the moved-out cell keeps its bound (the swap above it already carries it).  The comment says why.
- `LLAMA_RS_MOVED_OUT_ROLLBACK=0`: upstream's rule again (the r400..r407 behaviour), for an A/B.
- `LLAMA_RS_ROLLBACK_DEBUG=1` (the existing instrument): one `RSMOVE` line per move that keeps a bound, as the census.
- The replay form (`LLAMA_RS_REPLAY=1`) is untouched: the `if` still requires `!rs_replay`.

## Measurements (gfx1201, R9700, ROCm 10.0, Linux; one machine)

**`test-recurrent-state-depth`** with `-m Qwen3.8-2B-Q8_0.gguf` (a real qwen35 model; the CMake fixture's `qwen35-dense.gguf`
was not generated here):

| build | `-ngl 0` (CPU) | `-ngl 99` (GPU) |
|---|---|---|
| r403 | Phase C 0/4 (A, B pass) | Phase C 0/4; Phase A fails `n_rs_seq` >= 8 |
| r403 + this | **31/31**, Phase C 4/4 | Phase C **4/4**; the same Phase A failures |
| r403 + this, `LLAMA_RS_MOVED_OUT_ROLLBACK=0` | Phase C 0/4 | Phase C 0/4 |

The GPU Phase A failures (`n_rs_seq` 8 and up, max diff 0.2..0.5) are the same lines with and without the change: those
are verify batches of 9 or more rows, where the kernels reduce in another order than the reference's single tokens (the
server's own warning about verify batches above 8 rows).

**llama-server**, item 4's protocol of our retest (4 slots, `-c 131072`, q8_0 KV, Qwen3.8-27B UD-Q4_K_XL + DFlash2 draft 5,
`--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-max 15 --spec-ngram-mod-n-min 1 --spec-ngram-mod-n-match 30
--spec-draft-sampling probabilistic`, 16 jobs: ERP tool calls, short chats, two thinking prompts at T 0.7, long-text
continuations; one one-at-a-time round, then three rounds with 8 requests in flight):

| build | result |
|---|---|
| r403 | abort at the first concurrent round (`failed to remove sequence 3 with p0=53`), 48 requests lost |
| r403 + this | 3 concurrent rounds, 0 errors, 0 aborts; with `LLAMA_RS_ROLLBACK_DEBUG=1`, 272 `RSMOVE` lines (moves that kept a bound) |

## Not tested

- Other recurrent architectures (Mamba, RWKV, KDA, qwen4exp): the change is in the shared `find_slot`, and the relocation it
  relies on is the shared `build_rs`; the `-qwen4exp` test variant was not run (no model here).
- Several devices (`-sm layer` / `-sm tensor`): not run.  If a cell's state and its extra-state copy can live on different
  devices, the relocation has to cover that too; we did not check.
- Backends other than ROCm and CPU: `s_copy_extra` is a graph-level `GET_ROWS` + `CPY`, so nothing backend-specific is
  added, but only these two were run.
- Windows: not run.
