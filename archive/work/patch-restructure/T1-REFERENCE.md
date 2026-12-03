# T1 — the pristine r382 reference, as measured on this machine (2026-11-29)

The oracle for the whole campaign.  Everything here was produced on this box, in this session, from the
committed delivery patches; **no number was copied from any record**.  `ACCEPTANCE.md` §1/§1a carries the
values, this file carries the provenance, the raw-output excerpts and the findings.

Reference tree: `~/llama-r382-ref` (read-only for the campaign's life).
Reference binaries: `~/llama-r382-ref/build-rocm/bin-r382-ref`.
Raw logs: `~/.cache/rdna-boosts/t1/logs/`.  Binary versions: `~/.cache/rdna-boosts/t1/versions.txt`.

---

## 1. The checkout (a path that is neither `~/llama.cpp` nor `~/llama-scratch`)

```bash
git clone ~/llama-pristine-r383 ~/llama-r382-ref      # a local clone: no network, no upstream fetch
cd ~/llama-r382-ref && git checkout 919794500
git rev-parse HEAD^{tree}                              # 916941663346eb86004bed77f74e90fcf9c43126
```

That equals `release.json.base_tree`.  Then the sanctioned apply only (`scripts/apply-all.sh`; never
`git apply` of the concatenated series):

```bash
cd ~/llama-r382-ref && bash ~/llama-cpp-rdna-boosts/scripts/apply-all.sh .
```

| check | measured | `release.json` | verdict |
|---|---|---|---|
| base commit | `919794500` | `base` | ✅ |
| base tree | `916941663346eb86004bed77f74e90fcf9c43126` | `base_tree` | ✅ |
| applied tip | `a3ca9de0a` (`a3ca9de0a73e1d4f3c2921c7d16e61895183d15e`) | `tip` | ✅ |
| applied tree | `c1d8dbbb438697b961dd768d3b80a448f12c8fa5` | `tree` | ✅ |
| commits applied | 19 (`n_default` = 18 official + 1 temporary), strict `git am`, no `-3` fallback | `n_default` | ✅ |
| worktree after apply | clean | — | ✅ |

**Cross-check that this is the canonical chain, not a look-alike:** the applied block commits are the exact
SHA-1s the parked re-base campaign cherry-picked from — block 00 `a46ca023c`, block 05 `015b1fb31`, block 06
`e36c79674`, block 07 `255178d60`, block 08 `388c0b282`, block 09 **`e66f6c5fd`** (the SHA
`wip/upstream-rebase-261129/HANDOVER-R08.md` names as R09's source), block 0300 = the tip `a3ca9de0a`
(`wip/upstream-rebase-261129/RUNGS.md`).  The deterministic re-cut reproduced them.

Size of the delivery, measured (`git diff --shortstat 919794500..HEAD`): **574 files, +104 228 / −7 013**;
352 files created (308 `.cu`, 26 `.cuh`, 10 `.cpp`, 7 `.h`, 1 `.inc`), 189 modified, 24 deleted, 9 renamed.
338 of the 352 created files live under `ggml/src/ggml-cuda/`: **59 kernel/helper TUs at its root** (already
one file per family: `mmb.cu`, `mmf32.cu`, `mmvq-moe.cu`, `moe-expert-cache.cu`, `gtt-expert-store.cu`,
`gated_delta_net_chunked*.cu`, `fattn-qsa*.cu`, `norm-gated.cu`, `ple-conv.cu`, `tq.cu`, `hyperconn.cu`,
`hc-mix.cu`, `indexer-*.cu`, `kv-pool.cu`, `ggml-cuda-{arena,slab,try-fuse,moe-cache-hooks,vmm-region}.cu`,
`allreduce-hip.cu`, `cpy-batch.cu`, `mmvq-wmma.cu`, `wddm-mem.cu`, …) and **279 `template-instances/*.cu`**
(the FA/MMQ/MMF instance set — mechanical to assign, bulk to count).

## 2. `scripts/validate-set.sh` — green

`bash scripts/validate-set.sh ~/.cache/rdna-boosts/validate/work-r382-ref` (workdir on `/home`, never `/tmp`):

```
==> release.json: base=919794500 official=18 temporary=1 default=19 optional=2
==> verifying artifact checksums and counts              19 default + 2 optional + all_patch OK
==> base tree OK (916941663346eb86004bed77f74e90fcf9c43126)
==> applying the DEFAULT set (strict git am)             applied tip 1b9f522b2 (fresh-tarball commit date)
==> scanning every block tree for conflict markers / subject drift
==> optional/0100 OK (alone -> 6cc971a24)  optional/0101 OK (alone -> e3d568acf)
==> cumulative optional tree OK (48c99ffec33c350f97a37c6ffe959ca080b427a1)
==> Windows portability scan: 530 files, OK       ==> check-credit: 46 handles, 43 rows, 0 debt, OK
==> check-rung-file-sets: 21 blocks / 586 files / 193 defines / 615 envs / 14 options — 0 unexplained
==> check-system-headers.py: 545 files, 103 318 lines — OK
==> OK: 18 official + 1 temporary = 19 default blocks, 2 optional; applied tree c1d8dbbb…
```

(The `1b9f522b2` is the fresh-tarball apply's own commit id by construction, not `.tip` — that check lives in
`scripts/fork-refresh.sh`, exactly as `validate-set.sh` says in its own output.)

## 3. Build (`~/bin/build-llama-rocm`, cold: new absolute path ⇒ ccache miss)

`cd ~/llama-r382-ref && ~/bin/build-llama-rocm` — exit 0, no errors (`~/.cache/rdna-boosts/t1/build.log`).

CMake **cache** (what the build actually used, not what `ggml/CMakeLists.txt` says today):

```
GGML_CUDA_FA_QUANTS:STRING=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3
GGML_CUDA_FA_ALL_QUANTS:BOOL=OFF     GGML_HIP_NO_VMM:BOOL=OFF      GGML_HIP_GRAPHS:BOOL=ON
GGML_HIP_RCCL:BOOL=1                 GGML_NATIVE:BOOL=ON           GPU_TARGETS:UNINITIALIZED=gfx1201
CMAKE_HIP_COMPILER:FILEPATH=/opt/rocm-10.2.0-gfx120X/lib/llvm/bin/clang
```

This is the set T1 asked to confirm: the tail `…;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`
is present and is the configured instance set.  **Snapshot:** `cp -a build-rocm/bin build-rocm/bin-r382-ref`
(416 MB, 131 files: 118 executables + the shared objects they need) — every arm below was run from that
snapshot.  The snapshot's own manifest is `~/.cache/rdna-boosts/t1/bin-r382-ref.sha256` (sha256 of that
manifest: `b17d8c2c82be3c8a465896460f916097939860cb4c222d3d746705c238b0a7d7`), so a later task can prove the
reference has not drifted before quoting a comparison against it (`sha256sum -c`).

`bin-r382-ref/llama-cli --version` → `version: 1.0.0-dev (build 12616, commit a3ca9de0a)` /
`built with Clang 24.0.0 for Linux x86_64`.  Every binary that accepts `--version` reports the same commit
(`~/.cache/rdna-boosts/t1/versions.txt`; the tools that do not take the flag — `llama-gguf-hash`,
`llama-q8dot`, `llama-vdot`, `llama-simple*`, `llama-gen-docs`, … — are listed there with their own output).

## 4. The arms, and how they were run

Protocol: text/hash arms take **no `-lv`**; census arms take `-lv 4`; `--single-turn --no-display-prompt`
always; `-t 8`; nothing in parallel; `HIP_VISIBLE_DEVICES` pinned on every arm (`0` single, `0,1` the x8
pair, `0,1,2` all three); `ROCBLAS_USE_HIPBLASLT=0` on every arm so that a fresh-process comparison is not
exposed to the library's per-start choice; the MoE host-expert arm additionally pins
`MOE_EXPERT_HEATMAP=load`.  The prompt file is `prompts/prose-rdna-boosts.txt` (5246 tokens,
sha256 `fabdec65f5859e5508cc863a6e5f976706d5a770bb53eb1b406dc5aee3667727`).

Values and exact invocations: `ACCEPTANCE.md` §1 and §1a.  Logs:
`~/.cache/rdna-boosts/t1/logs/arm*.log` (hashes are reproduced with `scripts/extract-generated.py`).

**Determinism.**  Each text arm was re-run in a fresh process with the identical invocation and read the same
hash; the 4B `-sm layer` arm ran four times total (`1c5d32ac537d` every time), and the width probe was run
twice with all 18 `arm=` lines bit-identical (`diff` → empty).  The prefill-logit base is its own
cross-process proof: `--record` produced the base in one process, the compare arm re-ran the model in a
second process and read **`0.000000 / 100.000 %`**.  So on this ROCm line (10.2.0) the KLD point needs no
hipBLASLt pin — the pin is kept anyway, because §44's rule is about the *comparison*, not about this box.

**Arm-5 note (1 GPU cannot hold it):** the first attempt (`HIP_VISIBLE_DEVICES=0`) died at
`allocating 67591.54 MiB on device 0: cudaMalloc failed: out of memory` — Flash-Next IQ4_NL is a ~67.6 GiB
model, so the GDN arm is `0,1,2 -sm tensor` by necessity.  This is a property of the model, not of the build.
Non-vacuity of the GDN arm is a `-lv 4` census line:
`chunked GDN prefill n=42 K=1 n_seqs=1 (chunked 26 + sequential tail 16, snapshots written; …)`.

**Arm-6 non-vacuity** (`-lv 4`): `host experts: pinned 0.0 MiB of 32640.0 MiB …, 120/120 pool sources
registered`, `MoE expert cache (auto): arena 32640.0 MiB of 32640.0 MiB host experts (100.0% residency)`,
120 `table_pool_locked: host pool (MOE_HOST_POOL_MIB): 120 host tensors …` lines.

## 5. Findings — reported, not reconciled

### F1 — `test-backend-ops -o MUL_MAT_ID` reads **1077/1077** on the pristine r382 build, not the `1097/1097` pre-filled in `ACCEPTANCE.md` §1  ·  **RESOLVED 2026-11-29: the pristine measurement stands**

```
$ HIP_VISIBLE_DEVICES=0 bin-r382-ref/test-backend-ops -o MUL_MAT_ID
ggml_cuda_init: found 1 ROCm devices (Total VRAM: 32624 MiB):
  Device 0: AMD Radeon AI PRO R9700, gfx1201 (0x1201), VMM: yes, Wave Size: 32, VRAM: 32624 MiB
Testing 2 devices
Backend 1/2: ROCm0
   …
  1077/1077 tests passed
  Backend ROCm0: OK
Backend 2/2: CPU
  Skipping CPU backend
2/2 backends passed
OK
```

(193 `not supported` lines in the same log; the denominator is the supported set, so it moves with the type
set.)  `1097/1097` is the count `wip/upstream-rebase-261129/RUNGS.md` records **on the r383 ladder base**
(`db1165480`) — its §R03 table says "upstream added 19 cases" — and every `1097` mention in that campaign is a
*rung* on that base, not on `919794500`.  §1's cell therefore looks carried over from the re-base campaign.

**Ruling 2026-11-29 — the pristine r382 measurement is the truth**: the oracle value is **`1077/1077`**, the
cell is corrected, and a restructured set must read 1077/1077 too.

### F2 — the width probe's docstring claim "MMB on == off" does not hold at `P=4096`  ·  **RESOLVED 2026-11-29: the source code is the truth**

The probe (`tests/test-logits-width-probe.cpp`, header) claims: *"MMB is gated T >= 512 and the band is
W <= 8, so MMB must never be reachable here"*.  Measured on the reference build, with everything else pinned:

| arm | `flat P=4096 W=1` hash | `width_purity` |
|---|---|---|
| `GGML_CUDA_MMB=0` (the §1 arm) | `08e67acb60a5675f` | PASS (worst maxdiff 0) |
| `GGML_CUDA_MMB=1` (the r382 **default**: `mmb.cu:1943` → `getenv("GGML_CUDA_MMB") ? atoi : 1`) | `7bc6354c90c9d6ea` | PASS (worst maxdiff 0) |

Every one of the 18 `arm=` lines differs between the two arms.  The mechanism is the probe's own construction:
it feeds `P=4096` tokens as **one batch** micro-batched at `ubatch=512` (`cp.n_batch = P_arm`, `cp.n_ubatch =
ubatch`), so the prefill GEMMs are far above MMB's `T >= 512` gate; MMB is a *prefill* weight GEMM, so the
prefill state (and therefore the decode rows' logits) differ, and per-W hash equality across the two arms is
impossible by construction.  Both arms are width-pure, which is the invariant that matters.

**Ruling 2026-11-29 — when in doubt, trust the source code.**  `mmb.cu:1943` defaults `GGML_CUDA_MMB` to **1**,
the `T >= 512` gate is on the *prefill* GEMM, and the probe feeds `P=4096` as one batch — so the two arms
cannot hash the same and **the docstring sentence is the defect, not the behaviour**.  The §1 arm (`MMB=0`, the
kill-switch arm) stands as written, and the default arm's `width_purity=PASS` is recorded beside it in §1a.
The one-line docstring correction is **owed at the next re-cut that touches blocks `0005`/`0006`** (a claim in a
comment is not worth an out-of-band patch edit while `patches/` is frozen).

Consequence for this campaign: the §1 row is the `MMB=0` (kill-switch) arm, i.e. the width-purity oracle runs
on a **non-default** configuration, as the table always said.  A restructured build must reproduce **both**
arms' `width_purity=PASS` and the per-arm hashes in the two rows above (not a cross-arm equality).

```
==> recording base with arm '<default>' (may take a few minutes)
    WARN: overwriting existing base …/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld
    base PPL=5.9325 build=a3ca9de0a sha256=ce8bb26fceb4eacf24fb34091cf9a408f4fe578d224be7041b3a1294802b0c91
```

T1 asked for the base to be recorded from *this* build, so the overwrite is the intended action — but the
previous base at that name is gone (`.meta` proves the new one is `build=a3ca9de0a`, `pins=`, `PPL=5.9325`).
If a pre-T1 base is needed later, it has to be re-recorded from that build.  Noting it because the WARN is
the only trace.

### Observation (not a finding) — `llama-cli` in this build runs through the server machinery

An arm that fails to load (arm 5 on one GPU) logs `srv load_model: failed to load model …` and
`llama_server exited with code 1` rather than a bare CLI error.  That is the delivery's CLI-over-server path
(the `common_params_fit_impl` advisories are printed in the same way), so a *failed* arm's log looks like a
server failure.  Worth knowing when triaging a later task's arm.

## 6. Freeze

From this point, until T2 is accepted: **`patches/`, `release.json`, `optional/` and `beta/` are frozen.**
Nothing in this session touched them (`git status --short` in the delivery repo at T1 = clean, apart from this
campaign's own `wip/` docs).  The reference checkout `~/llama-r382-ref` is read-only for the campaign's life,
and `~/llama.cpp` (the parked ladder) was not touched.

## 7. Input to T2 sizing (measured, from §1's tree)

* 574 files to assign, of which **352 are created by the delivery** and 222 are upstream-owned files that
  receive edits (the seam surface).  440 files are touched by exactly one block; **134 by more than one**.
* The assignment work is *not* spread evenly: the four biggest blocks (09 19 800 added lines, 10 19 398, 11
  13 870, 12 12 484) are **65 552 of the 104 228 added lines** and are exactly the four the re-base found
  entangled (`INVENTORY.md` §3).  Everything else is small.
* Structure helps: 338 of the 352 created files are already `ggml/src/ggml-cuda/` TUs, 279 of them
  `template-instances/*.cu` (mechanical), and the 59 root TUs are already one-per-family.  So the *kernel*
  part of the map is largely a naming exercise; the cost sits in the ~20 contended files
  (`ggml-cuda.cu` 15 blocks, `common/arg.cpp` 11, `src/llama-context.cpp` 11, `src/llama-model.cpp` 10,
  `ggml-backend-meta.cpp` 9, …) and in the 09/10/12/15 cluster.
