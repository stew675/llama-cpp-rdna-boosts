# ACCEPTANCE — the oracle for a behaviour-preserving restructure

A restructure moves code. It must not change what the code does. That gives this campaign an unusually
strong acceptance test — and it is the *reason* the restructure is a separate campaign run before the
re-base: **on an unchanged upstream base, "no behaviour change" means bit-identity**, which no re-base step
can ever assert.

If a number moves, it is a **finding** for the maintainer, not a rounding error, and not something to
"re-record". (The parked campaign's R05 is the cautionary tale: a placement change measured up to **8×**
slower while every gate stayed green.)

## 1. The reference (filled by T1 — do not copy numbers from any record)

**FILLED BY T1 (2026-11-29).**  Every number below was produced by *this* machine on the pristine reference
build; none was copied from a record.  Provenance (exact commands, log paths, versions of every binary):
[`T1-REFERENCE.md`](T1-REFERENCE.md).  Raw logs: `~/.cache/rdna-boosts/t1/`.

| item | value |
|---|---|
| upstream base | `919794500` — **verified**: `git rev-parse HEAD^{tree}` = `916941663346eb86004bed77f74e90fcf9c43126` == `release.json.base_tree` |
| applied tip / tree | `a3ca9de0a` (`a3ca9de0a73e1d4f3c2921c7d16e61895183d15e`) / `c1d8dbbb438697b961dd768d3b80a448f12c8fa5` — **both equal `release.json`**, applied by `scripts/apply-all.sh` only (19 commits, strict `git am`) |
| reference binaries | `~/llama-r382-ref/build-rocm/bin-r382-ref` (416 MB snapshot of `build-rocm/bin`, taken 2026-11-29; every arm below was run from *this* snapshot) |
| reference build stamp | `version: 1.0.0-dev (build 12616, commit a3ca9de0a)`, `built with Clang 24.0.0 for Linux x86_64`; every `llama-*`/`llama` binary that accepts `--version` reports the same commit (`~/.cache/rdna-boosts/t1/versions.txt`) |
| ROCm line | `/opt/rocm-10.2.0-gfx120X` (ROCm 10.2.0), gfx1201, VMM on (`GGML_HIP_NO_VMM=OFF`); also `GGML_HIP_GRAPHS=ON`, `GGML_HIP_RCCL=1`, `GGML_NATIVE=ON`, `GPU_TARGETS=gfx1201` |
| 4B Q8_0 f16, 1 GPU `-sm layer` | **`100 chars sha=1c5d32ac537d`** (4 runs, identical) |
| 35B-A3B Q8_0, 2 GPUs `-sm tensor`, 5246-token prose | **`82 chars sha=923e256a18a4`** (3 runs, identical) |
| prefill-logit KLD base | `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld`, sha256 `ce8bb26fceb4eacf24fb34091cf9a408f4fe578d224be7041b3a1294802b0c91`, base PPL `5.9325`, `build=a3ca9de0a`, `pins=` (none).  Recorded at T1 with `gate-prefill-logits.sh --record`; the record→compare pair (two **separate fresh processes**) read **`0.000000 / 100.000 %`**, so this point is bit-reproducible on this ROCm line without a hipBLASLt pin |
| width probe (27B UD-Q4_K_M, `P=4096`, `--ubatch 512`, `GGML_CUDA_MMB=0`) | **`width_purity=PASS` (worst maxdiff 0)** — both the `flat` (P=4096) and the `boundary` (P=4348) arms; two runs bit-identical (all 18 `arm=` lines) |
| `test-backend-ops -o MUL_MAT_ID` | **`1077/1077`** — the oracle value, **ruled by the maintainer 2026-11-29**: the pristine r382 measurement is the truth (the pre-filled `1097/1097` belongs to the r383 ladder base `db1165480`, whose upstream added 19-20 cases; see `T1-REFERENCE.md` §5 F1).  A restructured set must read **1077/1077** too |
| FA instance set in the CMake **cache** | `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3` (`GGML_CUDA_FA_ALL_QUANTS=OFF`) — read from `build-rocm/CMakeCache.txt`, i.e. the value the build actually used |

### 1b. What "bit-identity" does NOT mean: the r383 tree is not the r382 tree

"Bit-identity" here is **behavioural**, measured by the oracle arms below — it has never meant "the delivered source
is the same file set".  The restructure *is* a source change: it moves the delivery's code out of upstream files into
delivery TUs so a re-base touches seams instead of 3 000-line bodies.  Measured on the two applied trees
(2026-11-29; `git ls-tree` + a line multiset over every text file, `~/llama-r382-ref@a3ca9de0a` vs the r383 applied
tree):

| | |
|---|---|
| applied trees | r382 **`c1d8dbbb…`** (4934 files) vs r383 **`585cce84…`** (4947 files) — **different trees** |
| byte-identical files (mode+blob) | **4909** of 4934 |
| changed | **25** — they *lose* 3 568 lines in total (`llama-kv-cache.cpp` −1 896, `llama-model-loader.cpp` −1 297, `llama-context.cpp` −385, `mmvq.cu` −298, …) |
| new | **13** delivery TUs, 4 355 lines (`llama-kv-region`, `llama-expert-tier`, `llama-expert-gtt`, `llama-kv-park`, `llama-kv-mask`, `llama-context-{seams,mask}`, `llama-state-pipe`, `llama-loader-mlock`, `ggml-cuda-gdn-arms.{cu,cuh}`, `fusion-predicates.cuh`) |
| deleted / renamed | **0** |
| whole-tree line multiset, **whitespace-normalised** | 66 occurrences (63 distinct) only in r382, 866 (560) only in r383 |

Those 63 normalised lines are the *whole* textual delta, and each is a move artefact, not a logic change:

* a free `static` helper becoming a class member because the extracted TU needs the class's state
  (`llama_kv_region_buft`, `kv_pool_cells_request`, `llama_host_experts_mode_apply`, the `mmvq_gdn_epi_*` statics, …);
* an inline statement becoming T5's extracted helper (`if (!parked.empty()) park_refresh();` → `park_refresh_if_any()`,
  whose body is the moved lines) and an extracted function's signature taking `idxs` instead of the `res` struct;
* four `#include`s that moved with the code, and a handful of reworded comments;
* a few calls re-wrapped to a different line width.

Everything else is **indentation** — the same lines, re-nested in their new home.  So the two trees are not the same
and must never be quoted as "the same tree"; the claim is that the *behaviour* is identical, which the §2 arms
measure.  Two consequences: (a) `~/llama-r382-ref` is an A/B partner on numbers, not a diff base — for a source diff
the base is `919794500`; (b) a placement that *could* change codegen still owes an op-level A/B (`AGENTS.md` rule 13,
the R05 8× lesson) — that is why the hot kernel families kept their own TUs instead of being re-expressed.

---

### 1a. Reference values for the remaining §2 arms (measured at T1, same build, same run session)

§1 only names a few arms; these are the rest of §2's oracle, recorded now so every later task has a
reference for them.  All are from `bin-r382-ref`, `ROCBLAS_USE_HIPBLASLT=0`, no `-lv` (text arms), `-t 8`;
the prose prompt is `prompts/prose-rdna-boosts.txt` (sha256 `fabdec65…`, 5246 tokens).

| §2 arm | invocation (beyond `-ngl 99`, `-n 20 --seed 42 --temp 0 --no-display-prompt --single-turn`) | reference |
|---|---|---|
| 2 — all-reduce / Meta | 4B Q8_0, `HIP_VISIBLE_DEVICES=0,1,2`, `-sm tensor`, short prompt | **`100 chars sha=1c5d32ac537d`** (3 runs) |
| 4 — BF16 K/V, short | 4B Q8_0, 1 GPU `-sm layer`, `-fa on -ctk bf16 -ctv bf16`, short prompt | **`100 chars sha=1c5d32ac537d`** |
| 4 — q8_0 K/V, short | same, `-ctk q8_0 -ctv q8_0` | **`100 chars sha=1c5d32ac537d`** |
| 4 — BF16 K/V, prose | 4B Q8_0, 1 GPU, `-fa on -ctk bf16 -ctv bf16 -c 8192 -f prose` | **`82 chars sha=e4389bb7c932`** (2 runs) |
| 4 — q8_0 K/V, prose | same, `-ctk q8_0 -ctv q8_0` | **`82 chars sha=e4389bb7c932`** (2 runs) |
| 5 — hybrid/GDN, chunked prefill | Flash-Next IQ4_NL (`…-PROJFIX-00001-of-00009.gguf`), `HIP_VISIBLE_DEVICES=0,1,2`, `-sm tensor`, `-fa on -c 8192 -f prose` (a 1-GPU arm **cannot** load it: 67.6 GiB of weights) | **`106 chars sha=ac335ab63982`** (2 runs).  Census (`-lv 4`) non-vacuity: `chunked GDN prefill n=42 K=1 n_seqs=1 (chunked 26 + sequential tail 16, snapshots written …)` |
| 6 — MoE host-expert | 35B-A3B Q8_0, `HIP_VISIBLE_DEVICES=0,1`, `-sm tensor -ncmoe 48 -c 8192 -f prose`, `MOE_EXPERT_HEATMAP=load` | **`82 chars sha=923e256a18a4`** (2 runs; equal to the all-GPU arm, i.e. the host tier is bit-identical here).  Census non-vacuity: `host experts: pinned … 120/120 pool sources registered`, `MoE expert cache (auto): arena 32640.0 MiB … (100.0 % residency)` |
| 9 — `test-backend-ops -o FLASH_ATTN_EXT` | 1 device (`HIP_VISIBLE_DEVICES=0`) | **`7581/7581` tests passed**, `2/2 backends passed` |
| 10 — decode/prefill A/B | *not applicable at T1*: this build **is** the reference.  Arm 10 is a T3-T7 arm (and the op-level read a *placement* change owes is `test-backend-ops perf`) |

## 2. Arms that must be identical (per task, and at T7 in full)

Protocol notes are not optional — several of them exist because the r383 campaign lost a day to each:

* **A text/hash arm takes no `-lv` at all.** `-lv 3` corrupts the hash *and* hides the censuses.
  `scripts/extract-generated.py` reproduces the hash; a `sed` slice does not.
* **A census/mechanism arm takes `-lv 4`.**
* **Pin `HIP_VISIBLE_DEVICES`** on every multi-device arm (`0` single, `0,1` the x8 pair, `0,1,2` all three).
  The iGPU is enumerated and a gfx1201-only build aborts at load without the pin.
* **`llama-cli` needs `--single-turn`** (and `--no-display-prompt` for scripted output); anything that can
  block goes inside `timeout`.
* **Never benchmark in parallel**; the GPU IRQ cores stay free (`-t 8`).
* **A fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`** on that run only (`INVARIANTS.md` §44); the
  same rule applies to a MoE arm's expert-cache state (`MOE_EXPERT_HEATMAP=load`).
* **Greedy text is a per-device-count reference** on a tensor split — judge a build change within one device
  count, or use `-sm layer`.

**The arm list** (each must equal the reference exactly):

1. 4B `Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`, `-p "The capital of France is" -n 20 --seed 42 --temp 0`.
2. The same model, 3 GPUs, `-sm tensor` (pin `0,1,2`) — the all-reduce and Meta paths.
3. 35B-A3B `Qwen3.6-35B-A3B-Q8_0`, 2 GPUs, `-sm tensor`, the 5246-token prose prompt.
4. A **BF16 K/V** arm and a **q8_0 K/V** arm on the FA shapes (`-fa on`), because native BF16 is a primary
   feature and a "simplification" that drops the BF16 destination arm would pass every other arm.
5. The **hybrid/GDN** shape (a GDN model, chunked prefill) — the GDN chains are F3 and the most
   placement-sensitive.
6. The **MoE host-expert** shape (`--ncmoe`), because its staging is the seam that R09 found is a *gate*.
7. **prefill-logit KLD**: `scripts/gate-prefill-logits.sh` — must read `0.000000 / 100.000 %` against the T1
   base. This is bit-identity, not "within tolerance": a restructure is not allowed any drift.
8. **width probe**: `width_purity=PASS` (r382 passes; a restructure must not break it).
9. `test-backend-ops -o MUL_MAT_ID` → 1097/1097, and `-o FLASH_ATTN_EXT` → the reference count.
10. **Decode/prefill A/B** versus the reference, as a *regression* check only: outside the ±0.2 %/±47 t/s
    noise band on the same shapes is a finding. This arm exists because the 8× lesson was invisible to text
    **and** to end-to-end bench — so for any family whose *placement* changed, an **op-level** read
    (`test-backend-ops perf -o <op>` on the shapes that family serves) is required as well.

## 3. The anti-drop check: symbol-set equality

Bit-identity proves the *tested* paths are unchanged. It cannot prove that a rarely-exercised delivery path
(this box cannot even run an NVFP4 model) still exists. So the restructure adds a second, mechanical
criterion:

**Every delivery symbol present in the reference tree must be present in the restructured tree, in exactly one
place, with the same signature.**

Method (T6 ships it as `scripts/check-symbol-set.sh`):

1. From the reference tree, collect the delivery's symbols: every definition in a file the delivery creates
   (`git diff empty..<r382 tip> --name-status | grep ^A`), plus every definition the delivery *adds* to an
   upstream-owned file (the `+` lines that define a function/variable/`#define`/struct field).
2. Normalise (strip `static`/`inline`, whitespace, comments).
3. Assert each appears exactly once in the restructured tree, with the same normalised signature, and that
   the restructured tree adds no delivery symbol the reference lacked (except the seam scaffolding of T3,
   which is listed and approved by name).
4. Report the diff as `MISSING` / `DUPLICATE` / `SIGNATURE-CHANGED` / `NEW`.

This is the mechanical answer to "did the restructure quietly drop the explicit-scale family / the DPP-XOR
arms / the NVFP4 alloc-dep rules" — the three things the r383 campaign actually caught itself doing.

**`DUPLICATE` matters as much as `MISSING`:** the r383 campaign found `bf16_src1_cache` defined twice after a
merge, and `GGML_SCHED_STAGE_SLOTS` defined zero times. Both are the same disease.

## 4. Per-task acceptance

| task | acceptance |
|---|---|
| T1 | ✅ **accepted 2026-11-29** — §1 filled from the pristine build; every arm re-ran identically (F1/F2 ruled: the pristine measurement and the source code are the truth) |
| T2 | ✅ **accepted 2026-11-29** — 574 files / 1 590 symbols, 0 unassigned; the numbering was **approved** (rule 14) |
| T3 | ✅ **executed 2026-11-29** — builds in `~/llama-restructure`; bit-identical to `bin-r382-ref` (arms 1/2/3, KLD `0.000000 / 100.000 %`, width probe PASS with 18/18 identical arm lines); the layer closure read is unchanged at 80 (the scaffolding adds no dependency); symbol set unchanged except the scaffolding.  (The block-level checker still reports its 49 — those are what T4-T7 remove, not a T3 criterion) |
| T4 (per family) | bit-identical (or a maintainer-approved measured explanation); symbol set equal for that family; **op-level A/B** for the family's hot shapes |
| T5 | bit-identical; generated docs byte-identical; `check-offline-tests.sh` green |
| T6 | red on the r382 set with exactly §3 of `INVENTORY.md`; green on the restructured set; one synthetic violation of each class caught |
| T7 | strict apply in order from `919794500`; `validate-set.sh`, `check-rung-file-sets.py`, closure check all green; **all of §2 and §3 identical** |
| T8 | docs updated; `TODO` #397 closed; follow-up campaign started with the layer map |

## 5. When something differs

1. **Stop.** Do not re-record the oracle, do not "accept the new number".
2. Localise: is it this task's move, or the reference? Re-run the reference binary on the same arm to rule out
   the box (a fresh-process difference is a known trap: `ROCBLAS_USE_HIPBLASLT`, the expert-cache state).
3. If it is real, it is a **finding for the maintainer before any commit** (`AGENTS.md`, "Report findings
   before shipping"): fixed now, deferred, or dropped — their decision, recorded.
4. If the difference is a *delivery arm that stopped firing*, that is the highest-severity class (a silent
   loss of a 3× win). Chase it with a census arm (`-lv 4`) and an op-level read, not with text.

## 6. Determinism and housekeeping

* Gates and bases live in `~/.cache/rdna-boosts/gates` — **never `/tmp`** (tmpfs on this box).
* `ccache` with room (`30G`, `60G` if the disk allows); keep one long-lived source path, since ccache keys on
  the absolute path.
* Never pass `EXTRA_CMAKE_FLAGS="-DCMAKE_HIP_FLAGS=…"` to `~/bin/build-llama-rocm*` (the include-order guard).
* `git status --short` before every `git add` — a GPU fault writes `gpucore.*.gpu` (~240 MB) into the cwd.
* The reference tree (`~/llama-r382-ref`) is **read-only** for the campaign's life; nothing is applied to it
  after T1.
