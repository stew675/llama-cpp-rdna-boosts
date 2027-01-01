# PROCEDURE — the operating manual for one hop

**The binding command-level procedure is carried verbatim from the previous campaign:
[`archive/work/upstream-rebase-261227/PROCEDURE.md`](../../archive/work/upstream-rebase-261227/PROCEDURE.md)
(sections 0-8: Q1/Q2/Q3, the branches, hop setup, `tools/hop.sh`, the guard, the per-hop ladder, the re-cut,
the record, the exit criteria).**  Read it before acting.  Delta-specific deltas here:

* branch prefix is **`rebase-261231`** (`/up`, `/carry`, `/set`), not `rebase-261227`;
* campaign dir is `wip/upstream-rebase-261231/`;
* new upstream point is `2836c22f3`; old base `96585a55b`; delivery tip `42ffd8504`;
* the tool `tools/hop.sh` is adapted to those branch names; `tools/preserve.py` is unchanged;
  `tools/scope.py` is adapted (base/delivery/tip defaults + HOP_SIZES).
* the delivery-repo branch is `rebase-261231` (campaign records commit there; `main` stays stable);
* decision rows are `D7xx` in this campaign's `DECISIONS.md`.

The maintainer's ping-pong sequence (same as 261227):
1. start from a pristine delivery tree with all delivery patches applied;
2. fast-forward upstream commits one at a time until a structural conflict is reached that cannot be resolved in
   a few lines;
3. move the pristine upstream branch (`rebase-261231/up`) up to the commit where the structural conflict occurs;
4. apply the delivery patches one at a time on that pristine upstream and resolve the conflicts at each patch
   application (the re-cut);
5. validate all delivery features; 6. re-cut the delivery patch set at the new baseline and commit/push the
   updated delivery patch set to the delivery repo (a rung on the ladder);
7. if not yet at the tip, return to step 2; 8. at the final tip, only with maintainer approval, merge
   `rebase-261231` into `main` and perform the release promotion sequence.

The three questions (Q1 union / Q2 delivery mechanism + upstream capability / Q3 decision → stop and ask) and
the forbidden resolutions (`--ours`/`--theirs` on a file, whole-file `merge-file` take, "take upstream and
re-apply our diff") are binding exactly as in 261227 `PROCEDURE.md` §0.
