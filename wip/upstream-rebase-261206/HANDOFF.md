# HANDOFF — read this first in a new session

**Rewritten at the end of every session.**  If this file and `LEDGER.md` disagree, the ledger wins and this file is
stale — fix it before starting.

---

## 0. The one-line state

**The 261206 re-base is COMPLETE and the release is PREPARED but STOPPED: 169/169 upstream commits carried, the set
re-cut at `8e821c729` and accepted on tree equality, `TODO` #444 repaired on the maintainer's order, the whole-release
ladder green on the final tree, `fork-refresh.sh --build --gates` green WITHOUT `--push`.**  **Nothing is tagged,
nothing was pushed to the fork, no container image was published** — that is the pause contract (§2).  Two FIX ORDERS
remain (`TODO` #453, `#450`/D206); they are §4 and they are the next session's work.

| | |
|---|---|
| **the cut** | base **`8e821c729`** (base tree `746e9b3cf33c7fad20f3edc973d054c0e70f936f`), default tree **`78c2187e68a9353b2e004353569a87077ff6421d`**, deterministic tip **`5a982b9918b6ad459451b27e8e0a4836d6901de2`**, 18 official `0000`-`0017` + temporary `0300`, 2 optional |
| **`release.json`** | written by `make-release.sh`; `release` reads `v18-8e821c729-r445` **as a planned value only** — the revision number is the maintainer's (`r445` by sequence, `r384` by the tags, which read `v18-919794500-r383`) |
| **optional artifacts** | `0100` alone `e6e09e18795fdb781f3201d405d060c64f7a7bf3`, `0101` alone `b96849a9882fefc725a9d23c390f3b9aca7c503b`, cumulative `a44159679b4763bb750e3e7090d7c8873b256e42`; both apply **strictly**, sha256 unchanged |
| **branches in `~/llama.cpp`** | `rebase-261206/set` = the re-cut 19-block chain (tree `78c2187e`) · `rebase-261206/carry` = the carry chain **plus** the #444 repair (**same tree**, so a future hop cannot revert it) · `rebase-261206/up` = `8e821c729` · `rebase-261206/det` = the superseded r444 chain · `recut-backup` = the first rebase pass (audit trail) · `rdna-boosts` = the fork branch `fork-refresh` re-cut (tip `5a982b991`) |
| **records of this cut** | `WORKLOG.md` **261207.004** (the re-cut) and **261207.006** (`#444`); `LEDGER.md` -> *The re-cut — 2026-12-07, DONE* and *The #444 repair*; `patches/README.md` -> *The 261206 re-base re-cut*; `INVARIANTS.md` **r445**; five D207 + four `#444`-adjacent rows in `patches/FILE-SET-RETIREMENTS.tsv` |

## 1. What is DONE — do not re-buy it (rule 0: a PASS is a fact about a TREE)

`scripts/gate-evidence.sh show --tree 78c2187e68a9353b2e004353569a87077ff6421d` is the authoritative list.  On the
**final** tree: `validate-set` (strict 19/19 → `78c2187e`, rung file-sets 0 unexplained, credit 0 debt, closure 5 /
block-syntax 74 at r444 parity, system-symbol closure OK), `coherence` **`1c5d32ac537d`**, `gate-prefill-logits`
**0.000000 / 100.000 %**, `cross-arch-text` **`aa6691ba9089`** (gfx1100 + gfx1151, both boxes rebuilt from this tree),
`test-llama-archs-fixtures` (all **nine** arches), `gate-fused-probe-splits` (**PASS** — fixture ladder *and* seven
server arms), `gate-hc-base-copy`, `test-backend-ops-f8-mul-mat` 4/4, `check-shlib-symbols` 24/24,
`gate-optional-build` (optional tree `a4415967`), `gate-mixed-kv` **12/12**, `check-gpu-faults`, and
`test-backend-ops-mul-mat-id` **REPORTED** (no abort; only #453's four value failures).

Also done earlier on the identical-code tree (carried over, they are not re-bought): **MTP four-axis** at `-n 3000`
on Qwen3.8-27B Q8_0 (acceptance `0.55041/0.81569/0.90309/0.99200`, draft-mtp >= none on all four axes, prose
`plain == draft-mtp` `e0b8d95648be`), `fa-opmatrix` 7760/7760, `ADD_ID` 73/73, `gate-gather-mask` 10/10,
`gate-host-pool` 61/61, `gate-gdn-epi`, `check-gen-docs`, `check-offline-tests` **REPORTED** (the delivery's four
tests green, four arms exempt for packages this box lacks, ONE red = `TODO` #414 — assessed **NOT a release
blocker**).

## 2. THE RELEASE STOP — the commands an explicit go-ahead runs

```bash
cd ~/llama-cpp-rdna-boosts
scripts/make-release.sh --release v18-8e821c729-r<NNN>    # only if the number in section 0 is not r445
scripts/fork-refresh.sh --push                            # PERSONAL fork only (git@github.com:stew675/llama.cpp.git)
gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha   # must equal release.json.tip
git tag -a v18-8e821c729-r<NNN> -m "rdna-boosts v18 at 8e821c729" && git push origin v18-8e821c729-r<NNN>
# then, after the worker watcher on radiance reports the tag:
scripts/build-containers.sh --verify-only                 # exit 1 = a tag missing or still on the previous release
```

Never push to upstream `ggml-org/llama.cpp`; never run the full two-line image build on this box.

## 3. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l && git rev-parse rebase-261206/set^{tree}   # 0, 78c2187e…
git rev-parse rebase-261206/carry^{tree}                                                # same tree
cd ~/llama-cpp-rdna-boosts && python3 -c "import json;r=json.load(open('release.json'));print(r['base'],r['tree'],r['tip'])"
scripts/gate-evidence.sh show --tree 78c2187e68a9353b2e004353569a87077ff6421d
scripts/validate-set.sh | tail -3                                                        # ~6 min, PASS
```

## 4. THE TWO REMAINING FIX ORDERS (the maintainer's rulings are in the `TODO` rows)

1. **`TODO` #453 — fix the `MUL_MAT_ID` capture-path failure, then close the row.**  Reproducer on the final tree
   (`work/recut/opmatrix-MUL_MAT_ID-graphon-recut.log`, `wip/upstream-rebase-261206/work/recut/fix3-MUL_MAT_ID.log`):
   with graphs ON, four shapes fail per backend — `q3_K n_mats=37 n_used=2 b=0 m=65 n=3 k=256` at **skip=0 AND
   skip=1** (NaN) and `bf16 n_mats=8 n_used=1 m=512 n=4` at skip=1 (ERR ~0.49, b=0 and b=1).
   `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1` → 1506/1506; `GGML_CUDA_DISABLE_GRAPHS=1` → 1506/1506; the matrix minus the
   `skip=1` cases with graphs ON → 1104/1104.  **The fix is in the capture/replay IDENTITY** (`ggml_cuda_graph_props_match`,
   the `uid` shortcut), **never in a kernel**; instrument with `GGML_CUDA_GRAPH_TRACE=1` at the transition.
   *Gate*: the full `-o MUL_MAT_ID` matrix green **with graphs ON**, and `-o MUL_MAT_ID -p type_a=f8_e4m3` unchanged.
   *Watch*: a graph captured for one case can be replayed for another when the shapes AND the device pointers repeat
   (test-backend-ops reuses buffer addresses across cases), and the skipped-slot cases only started RUNNING on CUDA
   when upstream removed the exclusion (`d27064223`, carried at HOP-11).
2. **`TODO` #450 / `DECISIONS.md` D206 — option (b): repair the `gate-prefill-fairness.sh` `share split` criterion.**
   It is INTERMITTENT and reads a FALSE `10/13` (worst ratio 129.00) on a *correct* max-min split at the tail step.
   Repair the criterion to the invariant the gate claims to check (the split's own fair share + the tail step, not a
   10/13 ratio), make `--self-test` reject the pre-fix criterion, and close D206 with the measurement.
   *Gate*: `scripts/gate-prefill-fairness.sh` (including `--self-test`) and `gate-prefill-duty.sh` on the dense, the
   `draft-mtp` and a streamed host-expert shape; the re-entry note in the row wants 10/10 consecutive runs plus a
   `FAIR=0` control that still fails.

## 5. Verdicts and state that need no further action

* **D208 CONFIRMED** by the maintainer (the delivery's own `MUL_MAT_ID` consumers pass no dst; no zeroing blocks).
* **`TODO` #414 is NOT a release blocker** (assessed): an upstream test asserting a per-tensor ftype snapshot against
  the delivery's override *policy*; no shipped run, gate arm or model output is affected.  Its own session.
* **Block closure (5, ratchet 32) is left as-is** on the maintainer's ruling — the tree is what matters; no `TODO` row.
* **Page faults**: the 08:07 journal faults were HOP-11's pre-guard `MUL_MAT_ID` run (the `0xFFFFFFFF` expert read
  `870d4521e` fixed); proved repaired by the same matrix leaving the journal clean.  Nothing owed.

## 6. Box rules paid for in this session (they read as gate failures and are not)

* `gate-fused-probe-splits.sh` needs **`NGPU=3`** here: its Flash-Next arm is a **94 GiB** model and `NGPU` defaults
  to 1, so a one-card arm dies at load with `unable to allocate ROCm0 buffer`.  The gate's header now says so.
* **Run one gate instance at a time.**  Two instances racing for the GPUs make every server arm report "the server did
  not come up" — a verdict that is not evidence until the box is idle (`rocm-smi --showpids` first).
* `gate-47` needs `release.json.tip` **present as a commit** in the llama.cpp checkout it uses; fetch the
  deterministic tip from a fresh `apply-all.sh` clone before running it.
* `test-llama-archs`'s NMSE column is **not** run-to-run reproducible (1.09e-09 vs 1.67e-09 on one binary); the
  verdict is the OK/`within tolerance` column, not the number.
* A stray `(file*).moe-heatmap` appears in the cwd after an `MOE_EXPERT_HEATMAP` run — never `git add -A` it.
