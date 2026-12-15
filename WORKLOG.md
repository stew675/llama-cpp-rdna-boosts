# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261215.004 (r529) -- the release actions: tag `v19-8e821c729-r529`, delivery push, fork re-cut (tip `b1c7b1856`, tree `089a3b37dc5301`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r529` (tag object `5c160a1c`, pointing at
`1dfef44c`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`089a3b37dc5301bdb0f72b0defb4d48b3962ce9d`, tip `b1c7b18564e469abc281ad2c1985c6215b3b71a8`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `d10796193322d81b78de5fb61830f72b0af49cdd` (sha256
`9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.003 on the same tree
`089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6293 paths,
`gate-mmb-fp8 --skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS 14/0/4, `test-backend-ops` MUL_MAT_ID 1527/1527 /
MUL_MAT Q8_0 127/127 / Q4_K MMB_I8 159/159 / MMB_FP8 158/159 (expected NMSE), coherence 111 chars
sha=`7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, `gate-optional-build` gate 47 PASS on
optional tree `d10796193322d81b78de5fb61830f72b0af49cdd`, gfx1100/gfx1151 single-TU compiles clean, GPU-fault
scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20
patches strictly at `8e821c729`, matched tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` / tip `b1c7b1856`, and
pushed to the personal fork only.  Gate evidence recorded on that tree and optional tree in the ledger.  PR #527
was answered with the assessment (including the claim-2 overstatement note), folded, and closed.

## 261215.003 (r529) -- PR #527 folded: key and capacity fixes for the RDNA4 quantized dense activation caches (block `0006`)

**What landed.**  Contributor PR #527 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) fixes three defects
in the per-context activation cache shared by `mmb_fp8_activation` / `mmb_i8_activation` /
`mmb_q80_i8_activation` (block `0006`): `mmb_fp8_act_entry` now keys the list on `(root, data, K, T, kind)`
instead of `(root, data, n_bytes)`, so a reshaped view with the same `T*K` product (the same `total_bytes` and
`scale_off`) or another converter's entry cannot hit a stale conversion; it carries `cap_bytes` so reusing a
larger pool buffer preserves its original recorded capacity instead of shrinking it to the reused tensor size;
and `mmb_fp8_act_root()` walks a `view_src` chain to the root.  `+55 / -16` in `ggml/src/ggml-cuda/mmb.cu`, no
arithmetic change, no new knob.

**Assessment and accuracy.**  Claims 1 (cache key collision) and 3 (LRU capacity shrinkage) reproduce as
structural defects from the code and are fixed correctly: the shared list is keyed only on
`(root, data, n_bytes)` while `total_bytes`/`scale_off` depend on `T*K` alone, and a reused buffer was re-pushed
with the smaller `total_bytes`.  Claim 2 (nested `view_src` chain) is **overstated**: `ggml_new_tensor_impl()`
flattens a view of a view to the root at creation, so the premise is not a reachable bug through normal graph
views; the `while (r && r->view_src)` helper is harmless defence-in-depth and matches the GDN/dsv4 sites, so it
is kept and the record says so.  The submission's patch applies cleanly to the r528 tree; its own base/tree
claims are consistent and its Windows/gfx1201 arms remain theirs.

**Where it landed / trees.**  Folded into block `0006` only (blocks `0007`-`0300` replayed strictly, closure 11,
block syntax 76 unchanged), with a PR #527 paragraph in the block commit.  Optional `0100` re-cut on the new
default tree: sha256 `9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`, tree
`d10796193322d81b78de5fb61830f72b0af49cdd`.  `release.json` re-derived to `v19-8e821c729-r529` (deterministic tip
`b1c7b1856`, tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d`).  Submission archived at
`archive/work/fix-pr488-pr497-pr501-act-cache-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` / optional tree
`d10796193322d81b78de5fb61830f72b0af49cdd`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new**, closure **11** = baseline, block syntax
**76** = baseline, credit 0 debt 142 rows, Windows portability/system headers/hygiene OK); whole-set `all` build
clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6293 paths); `gate-optional-build.sh` (gate 47) **PASS**
on optional tree `d10796193322d81b78de5fb61830f72b0af49cdd` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o MUL_MAT_ID`
**1527/1527**, `-o MUL_MAT -p type_a=q8_0` **127/127**, `-p type_a=q4_K` `MMB_I8=1` **159/159** (census
`gemms=1 dense=1(q4k=1) act_cvt=1`) and `MMB_FP8=1` **158/159** (expected E4M3 NMSE `0.001336 > 0.0005`, census
`gemms=1`); `gate-mmb-fp8.sh --skip-kld` **PASS** (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191
glu_pairs=189 act_cvt=762 act_hit=240`, `MMB=0` restore, 2/2 and 3/3-rank census, short prompt inert);
`gate-mmb-i8.sh --skip-kld` **PASS** (14 passed / 0 failed / 4 skipped; default `sha=f89b858b7fbd`, `I8=1`
`gemms=397 glu_pairs=63 act_cvt=254 act_hit=80`, multi-GPU text identity, short prompt inert); gfx1100 and
gfx1151 single-TU compiles of `mmb.cu` clean (0 warnings); GPU-fault scan clean.  The contributor's
Windows/gfx1201 arms remain theirs; the gates' non-RDNA4 runtime arms remain skipped on this gfx1201 box (the
changed code is RDNA4-gated and compiles clean for both other arches).  Gate evidence recorded on both trees.

Record: `patches/README.md` (261215.003 amendment), `INVARIANTS.md` r529, `CONTRIBUTORS.md` (PR #527),
`optional/two-lane-prefill/README.md`, `archive/work/fix-pr488-pr497-pr501-act-cache-r527/`.

## 261215.002 (r528) -- the release actions: tag `v19-8e821c729-r528`, delivery push, fork re-cut (tip `aaf5f0e64`, tree `b86a93f3a3385`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r528` (tag object `c512e737`, pointing at
`a2755657`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`b86a93f3a3385b60e1a1de45e2f3781c08392f52`, tip `aaf5f0e64c02075f2e9ce30064351931b0d25615`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `0006c9ceef9f24698e34a8a147822120b3f898c8` (sha256
`305a2ea50b1009a9c72bd1846e98f3d930b43e7b4d2cfc81937f2829dd006cfa`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.001 on the same tree
`b86a93f3a3385b60e1a1de45e2f3781c08392f52` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6289 paths,
`gate-mmb-fp8 --skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS 14/0/4, `test-backend-ops` MUL_MAT_ID 1527/1527 /
MUL_MAT Q8_0 127/127 / Q4_K MMB_I8 159/159 / MMB_FP8 158/159 (expected NMSE), coherence 111 chars
sha=`7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, `gate-optional-build` gate 47 PASS on
optional tree `0006c9ceef9f24698e34a8a147822120b3f898c8`, gfx1100/gfx1151 single-TU compiles clean, GPU-fault
scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20
patches strictly at `8e821c729`, matched tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52` / tip `aaf5f0e64`, and
pushed to the personal fork only.  Gate evidence recorded on that tree and optional tree in the ledger.  PR #526
was answered with the assessment and the two guard-width corrections, then closed as folded.

## 261215.001 (r528) -- PR #526 folded: explicit pointer-alignment guards for the RDNA4 MoE and MMB predicates (block `0006`)

**What landed.**  Contributor PR #526 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) adds explicit
base-pointer alignment guards to the delivery's RDNA4 MMB and routed-expert admission predicates so a misaligned
view falls back to MMQ instead of issuing an unaligned vector load: `mmb_fp8_supported_mm()` /
`mmb_i8_supported_mm()` check `src0->data` against the layout's vector width (16 B Q4_K/Q5_K, 4 B
IQ4_XS/Q8_0/IQ4_NL, 2 B Q6_K for FP8; 8 B Q4_K/Q5_K/IQ4_XS, 2 B Q6_K/Q8_0/IQ4_NL for I8), `src1->data` 16 B
(the float4 activation conversion) and `dst->data` 4 B; `mmb_q80_i8_supported_mm()` makes its existing 4 B
`src0->data` check null-safe and adds the 4 B `src1`/`dst` checks.  `mkqf_glu_shape_ok()` / `mkqf_mul_mat_id()`
check `src1->data` 16 B (float4), the weight base/row/expert strides (16 B Q4_K/Q5_K `const int4 *`, 2 B
Q6_K/IQ/Q2_0 `__builtin_assume_aligned(b, 2)`) and `dst`/`glu_dst` 16 B (the float4 write-back).  Aligned GGUF
weights and pool activations are unchanged; a misaligned view is declined and MMQ serves the op.

**Assessment and corrections.**  The submission's own patch sha256 (`f1b3273152...`), its r527 patched tree
(`0cf55bed0c...`), and the auditor's premise reproduce here; the audit found no silent default-on precision
defect in the earlier folds.  Two guard widths in the submission were narrower than the kernels they guard and
were corrected in the fold (recorded in `INVARIANTS.md` r528): (1) `mmb_fp8_supported_mm()` checked `src1->data`
at 4 B while `mmb_cvt_f32_fp8_row_{1,2}pass_kernel` read it as `const float4 *` (16 B) — the fold checks 16 B;
(2) `mkqf_mul_mat_id()` / `mkqf_glu_shape_ok()` checked `dst`/`glu_dst` at 4 B while the write-back takes a
`float4` store whenever `(stride_col_dst | i0) & 3 == 0` (stride and row offset only, not the base pointer), so a
4-aligned base would still issue a misaligned store — the fold checks 16 B.  The submission's prose kernel names
(`mmb_i8_fwht_act_kernel`, `mkqf_f32_to_f16_*`) are the tree's `mmb_i8_cvt_f32_fwht256_kernel`,
`mmb_cvt_f32_fp8_row_*`, `mkqf_rows_to_f16` / `mkqf_flat_to_f16`.  The contributor's Windows/gfx1201 arms remain
theirs.

**Where it landed / trees.**  Both files' MMB and routed-expert code lives in block `0006`; the block commit
carries the guards and a PR #526 message paragraph, blocks `0007`-`0300` replayed strictly, no new block,
closure 11, block syntax 76.  Optional `0100` re-cut on the new default tree: sha256
`305a2ea50b1009a9c72bd1846e98f3d930b43e7b4d2cfc81937f2829dd006cfa`, tree
`0006c9ceef9f24698e34a8a147822120b3f898c8`.  `release.json` re-derived to `v19-8e821c729-r528`
(deterministic tip `aaf5f0e64`, tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52`).  Submission archived at
`archive/work/rdna4-align-guards-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52` / optional tree
`0006c9ceef9f24698e34a8a147822120b3f898c8`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new**, closure **11** = baseline, block syntax
**76** = baseline, credit 0 debt 142 rows, Windows portability/system headers/tree hygiene OK); whole-set `all`
build clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6289 paths); `gate-optional-build.sh` (gate 47) **PASS**
on optional tree `0006c9ceef9f24698e34a8a147822120b3f898c8` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o MUL_MAT_ID`
**1527/1527**, `-o MUL_MAT -p type_a=q8_0` **127/127**, `-p type_a=q4_K` `MMB_I8=1` **159/159** (census
`gemms=1 dense=1(q4k=1)`) and `MMB_FP8=1` **158/159** (expected E4M3 NMSE `0.001336 > 0.0005`, census `gemms=1`);
`gate-mmb-fp8.sh --skip-kld` **PASS** (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189`,
`MMB=0` restore, 2/2 and 3/3-rank census, short prompt inert); `gate-mmb-i8.sh --skip-kld` **PASS** (14 passed /
0 failed / 4 skipped; default `sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63`, multi-GPU text identity, short
prompt inert); Qwen3.6-35B-A3B-UD-Q4_K_M prefill text `73 chars sha=86b7f9b5aa80` twice with
`MOE_KQ_CENSUS int8=0 ... f16=156 f16_declined=0 f16_glu=78`; gfx1100/gfx1151 single-TU compiles of both changed
TUs clean; GPU-fault scan clean.  Gate evidence recorded on both trees.

Record: `patches/README.md` (261215.001 amendment), `INVARIANTS.md` r528, `CONTRIBUTORS.md` (PR #526),
`optional/two-lane-prefill/README.md`, `archive/work/rdna4-align-guards-r527/`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-14 | 28 | `261214.001-261214.028` | [`WORKLOG-20261214.md`](archive/worklog/WORKLOG-20261214.md) |
| 2026-12-13 | 25 | `261213.001-261213.025` | [`WORKLOG-20261213.md`](archive/worklog/WORKLOG-20261213.md) |
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |
