# HANDOFF — campaign `upstream-rebase-261227`

**Opened 2026-12-27; updated 2026-12-27 after the maintainer approved the ping-pong re-cut at the HOP-3
structural stop.**  If this file and `LEDGER.md` disagree, the ledger wins.  Read `README.md` (charter and named
risks), `PROCEDURE.md` (one-hop manual), `TRAPS.md` (binding, especially §B), `DECISIONS.md` (D602 APPROVED),
then `LEDGER.md`, then the ready-to-paste prompt in **`NEXT-SESSION-PROMPT.md`**.

## 0. The one-line state

Campaign open; **HOP-0, HOP-1 and HOP-2 are DONE** (2026-12-27).  Delivery release still
**`v20-9c6a37dab-r674`** (base `9c6a37dab`, tip `6a7539b8c`, tree `3a418d240bc807831cc34eeebfbc3a6ee7e140e4`).
Pinned upstream snapshot **`96585a55b`** (39 commits ahead; 29 carried through HOP-2).  **HOP-3 is stopped at
`fa786e7e9` (`--act-type bf16`) — structural conflict; D602 is APPROVED 2026-12-27 for the ping-pong re-cut and
BF16-activation union/cleanup.**  `c75707e2f` union is carried on `rebase-261227/carry` (`a2c4435cc`, tree
`6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`, guard PASS, not yet built/validated).  `rebase-261227/up` is at
`fa786e7e9`.  Nothing in `patches/`, `release.json`, `main`, the fork branch or containers has changed.
Fresh session starts with `NEXT-SESSION-PROMPT.md`.

| | |
|---|---|
| delivery repo branch | `rebase-261227` (records committed through 261227.037; not merged) |
| `~/llama.cpp` branches | `master` = `96585a55b`; `rebase-261227/up` = `fa786e7e9`; `rebase-261227/carry` = `a2c4435cc` (c757 union carried; tree `6fae22ba2`, unvalidated); `rebase-261227/hop3-c757` = `a2c4435cc` (same); `rdna-boosts` = `6a7539b8c` (untouched) |
| current state | HOP-1+2 DONE; HOP-3 stopped at `fa786e7e9`; D602 APPROVED; next session does the ping-pong re-cut + BF16 activation union/cleanup per `NEXT-SESSION-PROMPT.md` |
| maps | `CONFLICT-MAP.tsv`, `HOP-PLAN.md`/`.tsv`, `work/wholesale-merge-conflicts.txt` |
| tools | `tools/hop.sh` (adapted to `rebase-261227/carry\|up`), `tools/preserve.py`, `tools/scope.py` |
| working tree | clean at close; verify with `git -C ~/llama.cpp status --porcelain` |
| evidence | HOP-2 tree `f43133ac90da80325f5c61878d6f574788cea75a` has `coherence`, `gate-prefill-logits`, `flash-attn-op-matrix`, `mul-mat-op-matrix`, `width-probe`, `gate-moe-cache-cli`, `cross-arch-coherence` PASS in `~/.cache/rdna-boosts/evidence`; HOP-1 tree `845307a01204c2a140b8268772b48f7187ae481e` has its three PASSes |

## 1. Exact next actions (start of the next session)

1. Verify snapshot unchanged: `git -C ~/llama.cpp rev-parse origin/master` must be `96585a55b`.  If it moved,
   stop and ask before re-pinning (T-42).
2. Verify clean state: `git -C ~/llama.cpp status --porcelain` empty,
   `git -C ~/llama.cpp rev-parse --abbrev-ref HEAD` == `rebase-261227/carry`,
   HEAD == `a2c4435cc` (tree `6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`), no `CHERRY_PICK_HEAD`/`MERGE_HEAD`.
3. **D602 is APPROVED** (2026-12-27): use the ready-to-paste prompt in `NEXT-SESSION-PROMPT.md`.  Do the ping-pong
   re-cut at `fa786e7e9` (pristine `rebase-261227/up` is already there; create `rebase-261227/set` via
   `scripts/apply-all.sh`, resolve each block's conflicts keeping delivery mechanism/priority, add upstream's
   opt-in BF16 activation capability around it, union/clean up the delivery activation switches/corner cases),
   validate, re-cut on the campaign branch, then continue the ladder.  Do not drop/narrow delivery code or move
   any block without explicit approval; no release/tag/push/main merge.
4. Conflict details and proposed union are in `LEDGER.md` HOP-3, `DECISIONS.md` D602 and
   `NEXT-SESSION-PROMPT.md`.  Key files:
   `src/llama-context.cpp` (upstream `graph_build_reserve` split vs delivery `graph_reserve(..., packed_kq_mask,
   reserve_injection, lane)` + node-budget/two-lane reset), `src/models/qwen4exp.cpp` (upstream
   `qwen4exp_compute_type`/`to_type` vs delivery fused HC mixer/residual, `build_layer_ffn(cur, il, cur_full,
   reduce_scatter)`, delivery `build_qsa_sel*`), `src/models/delta-net-base.cpp` (BF16 win cast + concat vs
   delivery conv-window path), `src/models/qwen35.cpp` + `qwen35moe.cpp` (logits-F32 MTP head block),
   `src/llama-context.h` + `src/llama-cparams.h` (append `act_type_msg` / `act_type_req`+`act_type` after
   delivery fields).
5. After the fa78 re-cut/carry, continue HOP-3 remainder: `a83f1919f` (nvcc unroll workaround, 5 shared FA/mmvf
   files — compiler guard must not change HIP codegen, T-303) and `fd36a77cf` (sampling top-k from logits, 3
   shared — keep delivery exact top-k fast path, run `gate-fast-topk-penalties.sh`, T-301).  Generated docs owed
   for `--act-type` (`scripts/check-gen-docs.sh`), folded into the last official arg.cpp-touching block (never
   `0300`).  Then HOP-4 `fd36a77cf..96585a55b` (6 SYCL/OpenCL/GDN commits) and the final re-cut.
6. Every hop owes the §5.1 ladder: build `all`, coherence 111 chars `7e6229b260f6` (4B 3-GPU `-c 4096 -n 24`),
   canonical KLD, FA op matrix, touched gates, cross-arch fingon/halo when kernels/default-on paths changed, GPU
   faults clean; record PASSes with `gate-evidence.sh record --tree <tree>`.

## 2. Named risks to keep in view (details in `README.md` §2 / `TRAPS.md` §B)

- **D602 / HOP-3**: `fa786e7e9` BF16 activations — union only, delivery qwen4exp/HC/context/MTB mechanisms
  stay priority, no default-on numeric move, generated docs owed; stop-and-ask before structural re-cut.
- **Remaining HOP-3**: `a83f1919f` compiler workaround must not affect HIP; `fd36a77cf` must keep delivery exact
  top-k fast path and penalty arm (`gate-fast-topk-penalties.sh`).
- **HOP-4**: SYCL/OpenCL/GDN additive commits; preserve delivery backend/arch-split wiring and test cases.
- **Cross-arch boxes:** `fingon` (gfx1100, discrete, 9B model `0fcee4c7c9cb`) and `halo` (gfx1151 APU, 4B model
  `7e6229b260f6`).  Bundle from `6a7539b8c..rebase-261227/carry` and `scp`; launch remote builds with
  `setsid nohup ssh … &` (T-76); never `pkill -f build-llama-rocm` over ssh.
- **Coherence shapes:** house/release shape `-c 4096 -n 24` → `111 chars sha=7e6229b260f6`; AGENTS.md `-n 20`
  form → `100 chars sha=1c5d32ac537d` (both deterministic).  State the shape used.
