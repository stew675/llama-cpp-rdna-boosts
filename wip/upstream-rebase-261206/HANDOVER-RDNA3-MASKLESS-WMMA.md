# HANDOVER — the mask-less many-query WMMA launch is wrong on RDNA3_0/RDNA3_5 at `hsk % 16 == 8` (`TODO` #446, `DECISIONS.md` D209)

**Read this file, then `HANDOFF.md` §0–§3 (state + the two-minute check), §6 (box rules) and `PROCEDURE.md` §0
(the three questions).**  This is the LAST blocker before the 261206 re-base campaign can be released.

**The maintainer's ruling (2026-12-07, D209): FIX IT PROPERLY, for RDNA3_0 AND RDNA3_5.**  Not a restriction, not a
head exclusion, not "tile on RDNA3": the mask-less many-query launch must be **numerically correct on all three
validated arches** (gfx1201, gfx1100, gfx1151) and keep the measured 4.4–4.6x win at op level.  Whichever mechanism
turns out to be the answer, the acceptance test is the op matrix on all three arches — see §5.

---

## 1. The defect, as measured (reproduce this first, ~10 min)

The launch upstream #32930 (carried at HOP-4) newly enables on AMD:

```c
// ggml/src/ggml-cuda/fattn.cu, ggml_cuda_get_best_fattn_kernel()
if (wmma_256 && amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
    return BEST_FATTN_KERNEL_MMA_F16;   // the wide (ncols1 = 64, ncols2 = 1) launch
}
```

Before this re-base **no AMD build had ever selected it** (every AMD rule returning `MMA_F16` required a mask), so the
tile kernel served these shapes.  It is right on RDNA4 and **wrong on both RDNA3 arches**:

| arch | hsk=40 | hsk=64 | hsk=72 | hsk=80 | hsk=96 | hsk=112 | hsk=128 |
|---|---|---|---|---|---|---|---|
| gfx1201 (RDNA4) | OK | OK | OK | OK | OK | OK | OK |
| **gfx1100 (`fingon`)** | **FAIL 0.6551** | OK | **FAIL 0.3986** | OK | OK | OK | OK |
| **gfx1151 (`halo`)** | **FAIL 0.6154** | OK | **FAIL 0.4288** | OK | OK | OK | OK |

(The gfx1201 column and the 40/72 rows were measured with the shipped cases; the full head sweep above was measured on
`fingon` with a temporary 12-case probe — see §4.  `ERR` is `test-backend-ops`' `ERR` against the CPU reference;
`max_nmse_err` is 5e-4, the reads are 0.38–0.66.)

**THE PATTERN: the two failing heads are exactly the `hsk % 16 == 8` ones** (40 = 2×16+8, 72 = 4×16+8), and every
multiple of 16 passes (64/80/96/112/128).  The other half-multiples of 8 (48/56/88/104/120) are **not supported** by
the backend at all, so `% 16 == 8` is the whole failing class on this fleet.  Qwen3-VL's head is 72 (a real vision
encoder) and Qwen2.5-VL's is 80 (passes) — 72 is the one that matters in production.

**The diagnostic loop** (fast: one TU rebuild on the box, ~1 min):

```bash
# on fingon/halo, in the scratch clone the previous session left at ~/xc-446 (tree dd37bd234)
cd ~/xc-446 && git status --short          # must be clean; the probe edits tests/test-backend-ops.cpp and reverts it
# add, next to the shipped mask-less cases (tests/test-backend-ops.cpp, block 0004's hunk):
#   test_cases.emplace_back(new test_flash_attn_ext(H, H, 4, {1, 1}, 256, 256, false, false, 0, 0,
#                               GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
cmake --build build-rocm --target test-backend-ops -j 8
GGML_CUDA_FA_STAGE_PROBE=1 HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT \
  -p 'hsk=(40|48|56|64|72|80|88|96|104|112|120|128),hsv=(...same...),nh=4,nr23=\[1,1\],kv=256,nb=256,mask=0'
git checkout -- tests/test-backend-ops.cpp
```

Two traps in that command: the `-p` regex is matched **in the params' own order**
(`hsk,hsv,nh,nr23,kv,nb,mask,sinks,max_bias,logit_softcap,prec,type_K,type_V,...`), so a pattern with `nb` before `kv`
matches nothing ("no test case matches the filters"); and each case prints **twice** (a support pass and the real one),
so pair the `fa-probe dispatch` line with the case line by ORDER, not by adjacency.

## 2. What is already known about the mechanism (do not re-derive)

* **The reference is sound.**  `GGML_CUDA_FA_WMMA_256=0` (the tile kernel) reads `2/2 backends passed` on every arm on
  both RDNA3 boxes.  So this is the MMA launch, not the CPU reference and not the harness.
* **RDNA4 is correct** with the same case, so it is not upstream's arithmetic "per se", nor a wrong CPU model.
* **The delivery already refuses heads 40 and 72 BY NAME in the row above it**:
  `... && Q->ne[0] != 40 && Q->ne[0] != 72 && ...` in the GQA rule.  Nobody recorded why; `% 16 == 8` is now the
  measured reason.  Worth 20 minutes: does a **masked** GQA case at `hsk=72` also read wrong if the name exclusion is
  lifted?  If yes, the same fix covers both and the exclusion may be liftable (a follow-up, not this task).
* **`get_ncols2()` returns 1 for a mask-less op** (`use_gqa_opt = false`), which is what makes this the "wide"
  `ncols1 = 64, ncols2 = 1` launch — the launch no AMD build had ever run.  So the failing thing is very likely the
  **head-padding/tail handling inside that particular instance shape**, not the mask.
* The padded-head machinery: `hsk_padded = GGML_PAD(hsk, ggml_blck_size(type_K))` in the test (it pads K/V to the
  32-element block), `fattn-mma-f16.cuh`'s `dkq`/`dv`/`S`/`ncols1`/`ncols2` selection and
  `ggml_cuda_fattn_mma_get_config[_rdna]()`, and the `AMD_WMMA_256B_AVAILABLE` blocks around
  `fattn-mma-f16.cuh:2017` / `:2809` whose comments describe exactly this wide launch.  Start there.

## 3. Instruments that already exist (no new tooling to run the arm)

```bash
GGML_CUDA_FA_STAGE_PROBE=1 ./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT -p '<filter>'   # names the kernel
```
prints `fa-probe dispatch #N kernel=MMA_F16|TILE Qne=... Kne=... dkq= dv= n_head= n_head_kv= gqa= ...` (capped at 160
dispatches per process, so filter hard or it goes quiet) and `launch_fattn: fa-probe launch n_q= n_kv_cols= ...
need_f16= engage=`.  A temporary `fprintf` naming the **selected instance/config** (`dkq`, `dv`, `S`, `ncols1`,
`ncols2`, the template instance TU) is the next step, and it must be removed after measuring (the campaign's T-10 rule).

## 4. The plan

1. **Reproduce** (§1) on `fingon` and `halo`, and on gfx1201 as the green control.  Record the head sweep — the
   `% 16 == 8` table above is the starting evidence, not the final one.
2. **Localise** with a temporary probe on the selected instance + a numeric read of what the kernel computes:
   * sweep `nb` (128, 129, 192, 256) and `kv` (256, 257, 5776): is it the pad or the tail-tile count?
   * sweep `nh`/`nr23` (4×{1,1} vs 16×{1,1}) so `n_q` stays >= 128 while the head count changes;
   * compare `dtype` arms (F16 K/V as shipped; then `bf16`, then `q8_0` K/V) — an instance-shape bug usually moves
     the same way, a load bug does not;
   * on gfx1100, capture the failing launch's kernel arguments and compare them with the passing `hsk=80` launch.
3. **Fix it properly** (D209's ruling).  The three shapes a fix can take, in the order to try them:
   * **the pad read** — if the extra 8 columns/rows of a `% 16 == 8` head are read uninitialised (or not zeroed) on
     RDNA3, zero/unmask them where the RDNA4 path happens to be harmless;
   * **the tail handling in the wide instance for `%16 == 8` heads on RDNA3** (the `AMD_WMMA_256B_AVAILABLE` /
     `ncols1 = 64` path) — the real fix if the kernel's wave/tile arithmetic assumes 16-alignment;
   * **the instance/config selection** — if the wide launch cannot be made correct for `%16 == 8` on RDNA3, select a
     *correct* instance for those heads **on the same kernel family** (still `MMA_F16`, still the mask-less path).
     That is within the ruling; falling back to TILE for those heads, excluding 40/72, or arch-restricting the rule is
     **not** — the maintainer ruled that out explicitly.
4. **Do not touch** block structure, the RDNA4 behaviour (it must stay green and at least as fast), or the
   `GGML_CUDA_FA_WMMA_256` escape hatch's meaning.

## 5. Gates (the oracle is the op matrix on all three arches — a text arm cannot see this class)

* **`test-backend-ops -o FLASH_ATTN_EXT`** on **gfx1201 + fingon + halo**, exit 0 / `2/2 backends`, with
  `GGML_CUDA_FA_WMMA_256=0` as the control and `GGML_CUDA_FA_STAGE_PROBE=1` as the **non-vacuity** check (the default
  arm must name `MMA_F16`, the control must not).  Build the two remotes **in parallel** (`setsid nohup`, then poll;
  never `pkill build-llama-rocm`).  This is the acceptance and it is the same arm that found the defect.
* **`scripts/gate-prefill-logits.sh`** — a change to the MMA dispatch/instance selection is a **prefill-dispatch**
  change (`AGENTS.md` → *Pick the gate*): `--record --ab "<feature-off env>" --family-switch --device 0,1,2 --sm tensor`
  plus the canonical point against the existing base.  Never `--record` to clear a red gate; a new ubatch point needs
  its own base (`--ub 1` / `--ub 4` are ALSO still owed from r447 and have no base file — record them from this tree
  once it is green).
* **`scripts/gate-spec-purity.sh`** (plain == draft-mtp, q8_0 and bf16, 3-device `-sm tensor`) and
  `test-logits-width-probe` — the FA family split is exactly what a decode/verify band invariant protects
  (`GREEDY-PURITY.md` §99/§118): a mask-less-only bug can still hide a verify-width one.
* **same-seed greedy text**: the coherence arm (4B Q8_0, 3 GPU `-sm tensor`, `1c5d32ac537d`) and the 9B Q8_0
  `-sm layer` cross-arch arm (`aa6691ba9089`) on gfx1201/fingon/halo.  If the fix changes the selected instance for a
  head a delivery model actually uses, the text MUST move only where a gate sanctions it — say so before shipping.
* `scripts/gate-gqa6-fold.sh` **if** `switch_ncols2`/`get_ncols2`/the padded GQA-6 fold is touched (it refuses on RDNA4;
  run it on a RDNA3 box or expect the documented refusal).
* The delivery-mechanism ladder: `scripts/validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`,
  `check-gen-docs.sh`, `check-shlib-symbols.sh`, `gate-optional-build.sh` (gate 47 — the deterministic tip must be
  FETCHED into the checkout first, and `~/llama-scratch` must hold no untracked file).

## 6. Flow for the change (block `0004` owns the dispatch and the FA test cases; `0005` owns the MMA kernels if the fix
lands in `fattn-mma-f16.cuh`/an instance)

```bash
cd ~/llama.cpp && git status                       # MUST be clean; set == carry (see §7)
# work in the working tree on rebase-261206/set, then fold into the OWNING block:
git checkout -B tmpfix <block-0004-or-0005-commit>
git apply --3way /tmp/fix.patch && git commit -q -a --amend --no-edit
git checkout rebase-261206/set && git rebase --onto tmpfix <old-block-commit> rebase-261206/set
# the same change as its own commit on rebase-261206/carry, so both chains stay on ONE tree:
git checkout rebase-261206/carry && git apply --3way /tmp/fix.patch && git commit -am "xc carrier: ..."
# then the standard re-cut (never hand-edit a committed patch):
scripts/make-patches.sh ~/llama.cpp 8e821c729 rebase-261206/set \
  --optional 0100=opt0100:two-lane-prefill --optional 0101=opt0101:mixed-kv
# a FRESH clone at 8e821c729 + apply-all.sh for the deterministic tip, then:
scripts/make-release.sh --tip <tip> --tree <tree> --optional-tree 0100=<tree> --optional-tree 0101=<tree> \
  --optional-all-tree <cumulative>
```

The optional artifacts are cut against the **current default tree**, so they must be re-cut whenever the tree moves:
`~/llama.cpp` already carries the helper branches `opt0100` / `opt0101` / `optcum` (each = the new default tip + the
existing artifact patch, applied with `git am`); re-create them on the new tip, then pass their `^{tree}`s.

**Record every PASS with `scripts/gate-evidence.sh record --tree <NEW TREE> --gate <gate> --verdict PASS --note ...`**
(a PASS is a fact about a TREE; `check --tree <tree> --gate <g>` answers what a tree still owes) and update
`WORKLOG.md` (today's real date, next free `NNN`; the day already holds `.011`–`.015` for 261207), `patches/README.md`
(the `0004`/`0005` note), `INVARIANTS.md` (append; the next tag is **r452**), `TODO.md` (close `#446` — a closed item is
one WORKLOG entry, never a TODO entry), `DECISIONS.md` D209 (record the ruling and what shipped), and this file plus
`HANDOFF.md`/`CLOSEOUT.md`.

## 7. State at hand-over (verify, ~2 minutes)

```bash
cd ~/llama.cpp && git status --short | wc -l                         # 0
git rev-parse rebase-261206/set^{tree} rebase-261206/carry^{tree}    # both dd37bd234
cd ~/llama-cpp-rdna-boosts && git status --short | wc -l && git log --oneline -1   # 0, 764c6376
python3 -c "import json;r=json.load(open('release.json'));print(r['base'],r['tree'],r['tip'])"
#   8e821c729 dd37bd23456139a1583a30d33f76d2699ae14613 67b9411816efe78e2f0dbf97144abe06ceea52e0
scripts/gate-evidence.sh show --tree dd37bd23456139a1583a30d33f76d2699ae14613
```

* Default set 19 blocks (`0000`-`0017` + `0300`), optional `0100` alone `e275840065382fdc9273c841ac34a1ba7a06fcad`,
  `0101` alone `91dd3fa8956116614d3a0c9629354130ce2bfef1`, cumulative `8759b38511d26dbc2c1a9b9359a64074aeda816c`.
* Recorded PASS on that tree: `validate-set` (strict 19/19, rung file-sets 0 unexplained, credit 0 debt),
  `gate-prefill-fairness` (10/10 runs after the D206 repair; re-run on this tree), `gate-prefill-duty` (three shapes),
  `fa-opmatrix` (gfx1201 only — the two RDNA3 arches are the defect), `cross-arch-text` `aa6691ba9089`,
  `mtp-four-axis`, `gate-spec-width-band`, `check-gen-docs`, `check-shlib-symbols` 24/24.
* **Still owed regardless of this fix:** `gate-prefill-logits.sh --ub 1` and `--ub 4` (neither point has a base file).
* The two remote boxes have a scratch clone at **`~/xc-446`** (checked out at `8e821c729` + the applied set); the build
  there is the tree under test.  `~/llama.cpp` on each box is their carrier checkout — leave it alone.
* Nothing is tagged, nothing pushed to the fork, no image published.  **The release stop is `HANDOFF.md` §2 and it is
  still the maintainer's explicit go-ahead.**

## 8. Stop conditions

* **Report findings before the commit** (`AGENTS.md`).  This row's finding was itself a release blocker; a second one
  mid-fix is the same drill: stop, write it up, ask.
* **Do not** arch-restrict the rule, exclude heads, or fall back to TILE for the failing heads — the ruling is to fix
  it for RDNA3_0 and RDNA3_5.  If the evidence says the wide launch genuinely cannot be correct on RDNA3 for a
  `%16 == 8` head, that is a finding to report and ask about, **with the measurement**, not a decision to take.
* Do not tag, do not `fork-refresh.sh --push`, do not start a container publish.
* Ask before creating, renumbering or merging a block.
