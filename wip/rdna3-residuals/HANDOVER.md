# rdna3-residuals — fresh-session handover prompt

Paste the following to continue the `rdna3-residuals` cleanup campaign in a fresh session:

---

Continue the `rdna3-residuals` cleanup campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo; read
`AGENTS.md` first, then `wip/rdna3-residuals/README.md`, `wip/rdna3-residuals/ITEMS.md`, and the archived parent
record `archive/work/rdna4-to-rdna3/README.md` + `ITEMS.md` + the relevant `results/` records).  This campaign is
the residual work left after the `rdna4-to-rdna3` campaign was promoted into r702 and archived; it is not a new
feature campaign and nothing here is approved delivery work.

## State to check first

* Confirm the current published release and branch state (`git fetch origin`; read `release.json` on
  `origin/main`).  The parent `rdna4-to-rdna3` record should be at `archive/work/rdna4-to-rdna3/` with its
  validated patches folded into r702 and its refuted instruments archived (no `wip/` stub).
* Both `~/llama.cpp` checkouts (`fingon` gfx1100, `halo` gfx1151) should be clean on the current release tree
  and rebuilt (`build-rocm`).  Do not run benchmarks while another session owns a build; check before starting.
* Residual register: `R1` gfx1151 shape-scoped dense-Q4_K hipBLASLt route; `R2` MoE reach/co-launch gaps; `R3`
  Q4KW gfx11 breadth + gfx1151 `MMQ_FEW` loader gap; `R4` routed `IQ1_M` reach/big-tile; `R5` GDN BF16 hi-lo
  parked; `R6` gate calibration (`gate-hc-fusions.sh`, `gate-ple-conv.sh`); `R7` verification gaps/harness;
  `R8` record close-out.  Pick one item at a time, declare its oracle before measuring, and keep measurements
  and refutations in this directory.

## Rules / pins

* `HIP_VISIBLE_DEVICES=0` on `fingon`; `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/Bs;
  `MOE_EXPERT_HEATMAP=load` on MoE arms.  Never run benchmarks in parallel; use interleaved timing rounds.
* No new env/option/block/renumber/default flip/`TODO` row without explicit maintainer approval.  Default-on
  policy: beneficial, fidelity-clean features default ON with an env kill switch that only disables; lossy arms
  stay opt-in and priced.  Report findings/open questions before any delivery-affecting commit/tag/push/fork
  refresh/container trigger.
* Use the parent campaign's oracles and pins (`prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`,
  `ROCBLAS_USE_HIPBLASLT=0`, text anchors, `test-logits-width-probe`, `test-backend-ops`, prefill-logit
  family-switch KLD with controls, MTP four-axis, `llama-batched-bench -npl 1,4,8`, `check-shlib-symbols.sh`,
  `check-gpu-faults.sh`).  Do not re-open a closed refutation without new reach/arithmetic evidence
  (`README.md` §5).
* Everything stays under `wip/rdna3-residuals/` until promoted; back up new diffs under its `patches/` with a
  `patches/README.md` sha256 row; raw `.log` files stay untracked (summary `.txt` records may be tracked).
  Update `ITEMS.md`, `README.md`, `results/README.md` (if created), and `wip/CAMPAIGNS.md` as work lands; at
  close, archive whole to `archive/work/rdna3-residuals/` with `RESOLUTION.md` and leave no stub.
* Restore both `~/llama.cpp` checkouts to clean current release and rebuild after scratch work; run
  `scripts/check-shlib-symbols.sh` and `scripts/check-gpu-faults.sh` on both.

Suggested starting order: `R8`/`R6` (quick record/gate hygiene and close stale notes; no delivery changes without
approval), then `R1`/`R3`/`R4` (measured tuning/port reach), then `R2` (reach graphs), with `R5` parked unless
BF16 activation becomes a target and `R7` as needed for any hardware-bound verification gap.
