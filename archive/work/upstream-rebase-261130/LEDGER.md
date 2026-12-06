# LEDGER — the hop ladder, newest at the bottom

One row per step.  Written **before** the next command, never after the session.  A cold session resumes at
the first row that is not `DONE`.  Column meanings are in [`PROCEDURE.md`](PROCEDURE.md) §6.

`step` = `A<ordinal>` (an upstream commit carry, ordinal from [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv)) ·
`B<n>` (a re-cut) · `C<n>` (an artifact/validation step).
`preserved` = [`preserve.py`](preserve.py)'s verdict.
`gates` = the tier actually run, in the gate's own vocabulary — `PASS` / `FAIL <n>` / `VACUOUS` / `OWED`.

---

## Pre-flight — 2026-11-30 (done in the scoping session, no ladder progress)

| # | step | what | result |
|---|---|---|---|
| P1 | — | pinned the snapshot: `~/llama.cpp master` ff'd `db1165480` → **`81a22ceb7`** (`origin/master`) | done; `master` carries no delivery code |
| P2 | — | pristine delivery tree: `rebase-261130/carry` = `f584ff670`, tree `585cce84e` == `release.json.tree` | verified |
| P3 | — | scope measured (`scope.sh`): 269 upstream commits, 148 collide, 146 shared files, 287 s | `SCOPE.md`, `CONFLICT-MAP.tsv`, `BLOCK-SURFACE.tsv` |
| P4 | — | direction guard written and **negative-controlled** (`preserve.py`): a deleted `mmvq-rdna.cuh` is reported as 3 losses / exit 1; the r383 tree vs itself is PASS | done — the guard can fail |
| P5 | A001 | **probe** `b2e659ec2` (ggml-openvino CI triggers) merged into `carry` | **CLEAN**.  Probe only — reverted, `carry` is back at `f584ff670`.  Re-run it as the first real step |
| P6 | A002 | **probe** `e3c3f666a` (hip: RDNA1 MMVQ parameter table) merged into `carry` | **PORT**, 1 file `mmvq.cu`: upstream adds `MMVQ_PARAMETERS_RDNA1` + `get_vdr_mmvq()`; the delivery replaced both with `mmvq-rdna.cuh`.  Resolution = **add the RDNA1 row to the delivery's table** (T-1), not "take upstream's".  Probe only — aborted; re-run as the first real port |

**Nothing is landed.**  `rebase-261130/carry` is pristine at `f584ff670`; the ladder starts at `A001`.

---

## Hop 1 — from `919794500` toward `81a22ceb7`

Expected stops (from `SCOPE.md` §2): **ord 073** is the first genuine one.  Nothing between 001 and 072 is
classified structural, so the expectation is ~44 colliding commits of small ports before the first re-cut.

| hop | step | upstream | what | files | preserved | gates | notes |
|---|---|---|---|---|---|---|---|
| 1 | A001 | `b2e659ec2` | ggml-openvino: update openvino CI runs triggers | 2 | `PASS` | — | clean |
| 1 | A002 | `e3c3f666a` | hip: add RDNA1 MMVQ parameter table (1 warp per block for ncols=1) | 2 | `PASS` | — | PORT: `mmvq.cuh`/`mmvq.cu`: RDNA1 row added to the delivery's table (T-1) |
| 1 | A003 | `29b52d398` | model : Inkling 2 Mini | 13 | `PASS` | — | clean |
| 1 | A004 | `7476e4726` | docs: openvino backend details, fix SYCL docs | 2 | `PASS` | — | clean |
| 1 | A005 | `418fe97b5` | sycl: Improve Grouped XMX GEMM by avoiding SLM staging | 8 | `PASS` | — | clean |
| 1 | A006 | `6792507b7` | llama : score only the k-pools of the ubatch sequences in QSA | 1 | `PASS` | — | clean |
| 1 | A007 | `46eb1742d` | llama-grammar: Fix integer overflow | 1 | `PASS` | — | clean |
| 1 | A008 | `40b7a546d` | ci: temporary disable no realloc case for mtmd | 4 | `PASS` | — | clean |
| 1 | A009 | `e412c6f46` | llama : remove fused lightning indexer gating | 10 | `PASS` | — | PORT: lid gating KEPT; `force_f16` APPENDED to `build_attn_inp_kq_mask` |
| 1 | A010 | `1fdda89a4` | ci: switch ppc64le runners to ubuntu 26.04 | 1 | `PASS` | — | clean |
| 1 | A011 | `93cb37ea7` | ggml-cpu: fix nc aligment in tinyBLAS_PPC_Q0 | 1 | `PASS` | — | clean |
| 1 | A012 | `3da11de1f` | ggml-zdnn: fix ztensor load race condition | 5 | `PASS` | — | clean |
| 1 | A013 | `838d94243` | model : additional shortcut checks for OOB in hrm_text | 1 | `PASS` | — | clean |
| 1 | A014 | `690b87d88` | model : inkling2_loop share the loop slots after the scale pass | 4 | `PASS` | — | clean |
| 1 | A015 | `fb7090df5` | vulkan: improve RDNA4 MMVQ performance for Q3_K, Q5_K and IQ4_XS | 1 | `PASS` | — | clean |
| 1 | A016 | `362ac9297` | vulkan: unroll FA coopmat1 array due to a driver bug on AMD Windows | 2 | `PASS` | — | clean |
| 1 | A017 | `b019be0c8` | CUDA: abort on UB in fastdiv | 1 | `PASS` | — | clean |
| 1 | A018 | `a818a46f3` | sycl: add fused ADD, RMS_NORM, MUL and vectorize rms norm | 5 | `PASS` | — | clean |
| 1 | A019 | `80325823d` | ui: open the context gauge panel on click as a popover | 10 | `PASS` | — | clean |
| 1 | A020 | `44c20b1c0` | sycl: column-blocked gated_delta_net kernel | 2 | `PASS` | — | PORT: GDN test `g_min`: delivery's -0.5f becomes the default of upstream's knob |
| 1 | A021 | `c66103334` | sycl: add IQ4_NL and IQ4_XS weight reorder | 9 | `PASS` | — | PORT: both sides' test cases appended (UNION) |
| 1 | A022 | `c622f623f` | mtmd: support kyutai/hibiki realtime full-duplex | 31 | `PASS` | — | clean |
| 1 | A023 | `660be5506` | ggml : improvements to the memory access pattern in `ggml_compute_forward_mul_mat_one_chunk` | 1 | `PASS` | — | clean |
| 1 | A024 | `e50c254a2` | sycl: bound CONV_TRANSPOSE_1D input iteration | 2 | `PASS` | — | clean |
| 1 | A025 | `19bc41dbb` | model: apply .scale tensors automatically + fix correctness | 39 | `PASS` | — | PORT: `absorb_muls()` lambda takes the delivery's PER_DEVICE arm; `w_scales` + `moe_host_expert_bytes` union |
| 1 | A026 | `e6d624b9a` | mtmd : merge Parakeet rel-pos views to avoid OOB | 1 | `PASS` | — | clean |
| 1 | A027 | `afe77e18f` | chat : pass reasoning_effort = none if supported | 3 | `PASS` | — | clean |
| 1 | A028 | `cbb1c1c50` | model: fix no_realloc for clef and vllm-decision2 | 3 | `PASS` | — | clean |
| 1 | A029 | `b05204927` | vulkan : fix memset for unaligned ranges for non-UMA devices | 2 | `PASS` | — | clean |
| 1 | A030 | `225a5345b` | server : fit non-causal batches in one ubatch | 2 | `PASS` | — | PORT: prompt cap = `min(n_batch_fill, n_batch_max)` |
| 1 | A031 | `8a97fa98a` | vulkan : support non-contiguous src in SCALE | 3 | `PASS` | — | clean |
| 1 | A032 | `1fb8a2696` | opencl: add coopmat GEMM for Adreno 850 (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K) | 9 | `PASS` | — | clean |
| 1 | A033 | `5d28d64bf` | ggml-webgpu : Update to a recent version of Dawn | 1 | `PASS` | — | clean |
| 1 | A034 | `e300919cc` | webgpu : update GDN supports_op check | 1 | `PASS` | — | clean |
| 1 | A035 | `8cb0d98cc` | HIP: fix double halving of NVFP4 scales on CDNA3 | 1 | `PASS` | — | clean |
| 1 | A036 | `9c10c94e1` | ggml : fix nonzero clear on WebGPU and non-UMA devices | 3 | `PASS` | — | clean |
| 1 | A037 | `42f6a58fd` | chat : trigger lazy grammar on bare JSON tool calls | 2 | `PASS` | — | clean |
| 1 | A038 | `ad50351f5` | ggml : add SIGMOID backward pass | 10 | `PASS` | — | PORT: `SIGMOID_BACK` appended, `GGML_OP_COUNT` 110, RPC patch version 11 |
| 1 | A039 | `8d60873df` | ggml/gguf : avoid creating invalid enum values from untrusted file data | 1 | `PASS` | — | clean |
| 1 | A040 | `0b51bb2fe` | server: support /models/sse on single-model mode | 12 | `PASS` | — | clean |
| 1 | A041 | `1014775c8` | chat : implement token aware parsing | 30 | `PASS` | — | clean |
| 1 | A042 | `e14a2d3a6` | skill: Pay attention to tokenizer flags | 1 | `PASS` | — | clean |
| 1 | A043 | `56eea9e4b` | server : add offset pagination to grep_search tool | 2 | `PASS` | — | clean |
| 1 | A044 | `d2bceda3d` | vocab: enable ignore_merges for inkling2 | 1 | `PASS` | — | clean |
| 1 | A045 | `5bacb7c86` | llama : copy all experts of a host weight shared by several nodes | 1 | `PASS` | — | PORT: `sched_copy_experts` keeps the delivery's moe_cache-only body |
| 1 | A046 | `f505c30b9` | mtmd: fix qwen3a audio tail | 6 | `PASS` | — | clean |
| 1 | A047 | `94f3af3d0` | mtmd: speed up shared audio FFT | 3 | `PASS` | — | clean |
| 1 | A048 | `253671d88` | chat: fix LFM2.5-VL template detection | 3 | `PASS` | — | clean |
| 1 | A049 | `f4f6f2e7d` | ggml-backend : generic fallback in ggml_backend_tensor_memset | 8 | `PASS` | — | clean |
| 1 | A050 | `7778de0c3` | tests : compare only the guaranteed GDN snapshot slots | 1 | `PASS` | — | PORT: delivery's `n_rs_batch` arg + upstream's guaranteed-slot view (UNION) |
| 1 | A051 | `44d50873b` | opencl: add q4_k coop-k c8 GEMM for spec verify | 3 | `PASS` | — | clean |
| 1 | A052 | `1f8baae28` | opencl: add xielu | 4 | `PASS` | — | clean |
| 1 | A053 | `dd53f70d0` | chat : improve inkling parser/grammar | 2 | `PASS` | — | clean |
| 1 | A054 | `f5e6915c2` | webgpu : add ROLL support | 5 | `PASS` | — | clean |
| 1 | A055 | `212c547fe` | ui: add cancel button to cancel model loading | 3 | `PASS` | — | clean |
| 1 | A056 | `7d9b931df` | ggml : update cmake MATH_LIBRARY check | 1 | `PASS` | — | clean |
| 1 | A057 | `a8f8294c4` | tests : update Qwen3.6-27B snapshot | 1 | `PASS` | — | clean |
| 1 | A058 | `969d73331` | cmake: treat kleidiai files as vendored | 1 | `PASS` | — | clean |
| 1 | A059 | `4663f9ca8` | ui: smooth height transition for every collapsible | 19 | `PASS` | — | clean |
| 1 | A060 | `46f4da217` | ggml-cuda : handle zero blocks in few-row MMQ quantization | 1 | `PASS` | — | clean |
| 1 | A061 | `03813c56e` | rpc : typed request helpers and a single validation step on the server | 1 | `PASS` | — | clean |
| 1 | A062 | `51fc2f90e` | ggml-openvino: CI fixes, new model support, fixes and improvements. | 26 | `PASS` | — | clean |
| 1 | A063 | `2359d27a3` | ui: name the PWA from the build env and default it to Llama Chat | 4 | `PASS` | — | clean |
| 1 | A064 | `a0677c341` | ui: use a red edge on the send button's error state | 1 | `PASS` | — | clean |
| 1 | A065 | `1f3ea67fb` | metal: resolve gpu timeout on iPhone for Bonsai | 1 | `PASS` | — | clean |
| 1 | A066 | `b6d5ce4bc` | ui: drop tool calls cut off by Stop from the next request | 4 | `PASS` | — | clean |
| 1 | A067 | `27d0a1fc7` | ui: unmount a closed collapsible's body after one transition | 1 | `PASS` | — | clean |
| 1 | A068 | `1094646c1` | ui: set code in messages at the size of the text around it | 2 | `PASS` | — | clean |
| 1 | A069 | `325914def` | ui: show an agentic reply as a grouped Agent Trace | 80 | `PASS` | — | clean |
| 1 | A070 | `1d3aad2fd` | server: ask exec_shell_command for a short description of the command | 2 | `PASS` | — | clean |
| 1 | A071 | `87f816e87` | metal : support BF16/F32 src1 for MUL_MAT and MUL_MAT_ID | 33 | `PASS` | — | clean |
| 1 | A072 | `30ec35ae2` | quantize: add option to automatically choose optimal quant types | 9 | `PASS` | — | PORT: `layer_info` takes upstream's `tname` reflow; test registration UNION |
| 1 | A073 | `239242322` | FA compact bias | 20 | `PASS` | H1 | **PORT (STOP resolved, D101 = option A).**  Fork's FA_EXT slots move to `src[8..10]` (`GGML_MAX_SRC` 10 -> **12**, in pairs: 11 breaks the `sizeof(ggml_tensor) % 16` assert), upstream's bias keeps `src[6..7]` byte-identical to upstream; RPC patch 11 -> 12 because `rpc_tensor.src[]` widened.  Bias arm is **VACUOUS** here (no backend implements it yet -- upstream split the CUDA side out); derived arm 34/34 on ROCm0 AND on CPU, FA matrix 7581/7581 (9762/9762 CPU-only), KLD 0.000000 / top-p 100 %. |
| 1 | B1 | — | re-cut at ord 073 (`P` = `239242322`, `T` = `bdb21c448^{tree}` = `ebe249334`) | 19 | `PASS` | H0 | **DONE — TREE ORACLE OK** (`ebe249334…` byte-for-byte), closure **0**, 19 blocks in order, every block's diffstat within 4 lines of the old chain's.  `git am -3` stopped in 0000 (4 files), 0001 (1), 0003 (2), 0004 (1), 0007 (1), 0012 (6), 0016 (1), 0300 (1) — 17 files total; method, residue and the orphan-split rule below |
| 1 | C1 | — | `make-patches` / `make-release` / `validate-set` + `preserve.py` + `check-rung-file-sets` | — | `PASS` | H0 | `validate-set.sh` **green** (19 default + 2 optional, fresh-tarball strict apply, applied tree `ebe249334…`), `preserve.py` **PASS** (261/365/13/158/**484**, 0 lost, +4 defines), file-set reconciliation `0 unexplained` (1 decision row, `FILE-SET-RETIREMENTS.tsv`), `.tip` = **`8cf9a98df`** (`apply-all.sh`'s product on a clean checkout at `.base`, reproduced twice — *not* the working chain's `ef88d187c`, same tree: D110 findings #5); hop commit on `rebase-261130`; `carry` re-pointed at `recut` |

### Hop 2 — the carry continues from `A074`

| hop | step | upstream | what | files | preserved | gates | notes |
|---|---|---|---|---|---|---|---|
| 2 | A074 | `ab789a246` | metal : batch concat rows and copy them in vector chunks (#32824) | 2 | `PASS` | — | clean (touches `tests/test-backend-ops.cpp`, no overlap with the delivery's cases region) |
| 2 | A075 | `51831d47d` | metal : add NVFP4 support (#32825) | 11 | `PASS` | — | clean |
| 2 | A076 | `8355b8862` | ui: remove the Matte theme and the Light surfaces setting (#32906) | 16 | `PASS` | — | clean |
| 2 | A077 | `fd24ee26a` | opencl: fetch the Adreno binary kernel library at configure time for Windows on Snapdragon (#31759) | 4 | `PASS` | — | clean |
| 2 | A078 | `c212d25ad` | server : preserve a prompt-cache entry until restores succeed (#32828) | 1 | `PASS` | H0 (build) | **PORT (union).**  Upstream stops releasing the cache entry's data inside `load()` (a failed restore must leave the entry usable); the delivery's spare-buffer pool released it mid-`load()` too.  Resolution keeps upstream's `const auto &` + no mid-`load()` release **and** the delivery's `recycle()` pair, moved to the point where the entry itself leaves the cache (beside `states.erase(it_best)`), which is the shape every other erase site in that TU already has.  Dropping `recycle()` would delete a delivery mechanism; keeping it where it was would keep the half-consumed-entry bug.  `llama-cli`/`llama-bench`/`test-backend-ops` build at A078 |
| 2 | A079 | `d35dc4d9e` | GDN: use replay instead of rollback (#31669) | 52 | `PASS` | H1 | **PORT (STOP resolved, D102 = option 1 — union, both engines, delivery behaviour preserved).**  20 conflicted files, every one a union; `.rs_replay` defaults OFF (the delivery's snapshot engine stays the live path), upstream's replay is behind the new `LLAMA_RS_REPLAY=1` A/B arm, and the port is out of scope (`TODO` #401).  `n_rs_batch` moves to op param **[3]** (upstream took [1] = n_pend, [2] = keep).  Evidence: **same-seed text pre-merge == post-merge** on GDN + `draft-mtp` 2-GPU (`50f9531775ec` both), `test-backend-ops -o GATED_DELTA_NET` **111/111** + `GATED_DELTA_NET_CACHE_FUSION` OK, `gate-spec-gdn-split.sh` **PASS** (one tail 16 for all four speculator sets, identical text, ngram non-vacuity 53.33 > 16.00), `gate-ckpt-reuse.sh` **PASS**, `gate-prefill-logits.sh` **mean KLD 0.000000 / top-p 100.000 %**, replay non-vacuity at `-lv 4` (`rs_replay = true` + `rs_seq replay`), H0 arms `b065f37593b3` / `4ac3a523160f`, `check-gpu-faults.sh` clean.  The union's per-file resolutions are below |
| 2 | A080 | `38b9cad71` | quantize : make local const static for MSVC (#32902) | 1 | `PASS` | — | clean |
| 2 | A081 | `c74c71a6f` | fix editor config in master (#32914) | 1 | `PASS` | — | clean |
| 2 | A082 | `af5c58347` | opencl: add c8 q6_k coopk GEMM for up to n=8 spec verify (#32909) | 1 | `PASS` | — | clean |
| 2 | A083 | `12d47ba2f` | opencl: fix GDN QK offsets (#32747) | 1 | `PASS` | — | clean |
| 2 | A084 | `d141011c2` | vulkan: support state size 96 in ssm_scan (#32162) | 2 | `PASS` | — | clean |
| 2 | A085 | `b12f22d2f` | ggml : use a range-reduced log1p for softplus (#32655) | 1 | `PASS` | — | clean |
| 2 | A086 | `4af4bb6d8` | rpc : reuse one context for request tensors on the server (#32896) | 1 | `PASS` | — | clean (RPC request-tensor context reuse; the delivery's `RPC_PROTO_PATCH_VERSION` is unaffected) |
| 2 | A089 | `82dd97047` | server : fix skipped prompt cache lookups (#28992) | 3 | `PASS` | — | **PORT (union).**  Upstream splits `find()` into a `find_better(…, int & lcp) const` that also returns the common prefix, makes `has_better()` const, and moves the cache lookup into `server_slot_sched::select(…, const server_prompt_cache *)`.  The delivery (block 16) had split `find()` out of `load()` as a **non-const** lookup returning a *mutable* iterator, because the residency/parking policy holds the chosen entry out of the eviction its own save may cause.  Union: upstream's `find_better`/`has_better` land whole (and carry the delivery's consumed-entry skip guard), the delivery's `find()` survives as a thin wrapper over them (`states.erase(it, it)` on an EMPTY range -- upstream's own idiom in `load()` -- turns the const_iterator into a mutable one and erases nothing), `load()` takes upstream's shape with `lcp_best` (no recompute) and keeps the delivery's `recycle()` pair at the erase point, and `select()` keeps BOTH upstream's prompt-cache ask and the delivery's KV-admission verdict + refusal enum.  **One auto-merge defect fixed by hand** (T-3 class, invisible to the build): upstream's early `return { ret->id, false }` left the delivery's `why` at `no_slot` although a slot WAS chosen |
| 2 | A092 | `6970118ef` | HIP: CDNA1 MMQ config without stream-k (#32837) | 1 | `PASS` | — | clean |
| 2 | A093 | `a8ed77891` | hip: use MMQ over MMVQ for Q4_K,N8 and NVFP4,N7-8 on VEGA20 (#32805) | 1 | `PASS` | — | clean |
| 2 | A094 | `94165b288` | webgpu : add POOL_1D support (#32254) | 1 | `PASS` | — | clean |
| 2 | A095 | `6ac648d7a` | webgpu : Fix indexing bug in softmax kernel (#32691) | 2 | `PASS` | — | clean |
| 2 | A096 | `6fb428332` | CUDA: NVFP4 dequant, pack 8 blocks per CTA (#32875) | 1 | `PASS` | — | clean |
| 2 | A097 | `2a487782f` | vocab : speed up BPE tokenization (#32859) | 1 | `PASS` | H0 (whole set) | clean (BPE tokenizer; the delivery's vocab paths are untouched) |
| 2 | A102 | `40fe9164f` | server : retry prompt cache restore after clearing idle slots (#30997) | 2 | `PASS` | — | **PORT (union).**  Upstream extracts `cache_idle_slots(id_slot_keep)` (its #30997 retry: a failed prompt restore clears the idle slots and retries once) and calls it after every launch.  The delivery (block 16) already had a LAZY-idle-slot retry (`prompt_load_with_room`, which holds the entry being restored out of the eviction its own clear may cause) and an inline save/clear loop guarded by `!lazy_idle_slots`.  Union: the KV-admission members and upstream's `cache_idle_slots` sit side by side; `update_prompt_cache` keeps the held-entry restore + `prompt_load_with_room` AND gains upstream's `cache_idle_slots(slot.id)` retry for the cache_idle_slots/unified arm; the launch path keeps `park_idle_slots_for_launch()` for the lazy arm and now calls `cache_idle_slots()` (upstream's extraction of the very loop it replaces) instead of duplicating it |
| 2 | A104 | `396ed2cce` | model : Inkling 2 Mini mix() weighted sum with the scores as src0 (#32855) | 1 | `PASS` | — | clean |
| 2 | A106 | `922cff91e` | cuda : fuse RMS_NORM + MUL + MROPE/IMROPE and tune block size (#32500) | 3 | `PASS` | — | **PORT (union).**  Upstream adds MROPE/IMROPE to the fused `RMS_NORM + MUL + ROPE` kernel and tunes its block size.  The kernel half is ALREADY in the delivery (`rms_norm_mul_rope_f32_dev` takes a runtime `mrope` 0/1/2 plus the section list), so what has a home here is upstream's hoisted `rope_mrope_pos_idx` mapping -- taken as **one** copy, used by `rope_multi` with the delivery's single-`powf` property kept -- and upstream's degenerate-sections guard, which the delivery's predicate (`ggml-cuda-try-fuse.cu`) lacked: a sections list summing to `<= 0` divides by zero in the kernel.  **NOT taken: upstream's block-size ladder** (`WARP_SIZE`/`2*WARP`/256/1024 plus the `supports_mrope` compile-out) -- it is a launch-config change to the delivery's measured fast path (the delivery's own note records 12.8 → 15.1 us for a runtime select in that kernel) and the fused path has no op-level instrument, so it is **OWED** (register below).  The kernel structure stays the delivery's (`_dev` + `qk_pair` + the FWHT/KV launch matrix) and the dispatcher stays in `ggml-cuda-try-fuse.cu` (that file's 1854-line conflict is the moved-out dispatcher again: keep the delivery's 7-line stub).  **The committed resolution was wrong and the build found it** -- see the fixups row |
| 2 | A107 | `72cda4a22` | vulkan: add chunked GDN replay support (#32721) | 2 | `PASS` | — | **PORT + one consistency fix.**  Clean textually: upstream's Vulkan chunked-GDN replay lands as-is (it reads op params `[1] = n_pend` / `[2] = keep`; the delivery's `n_rs_batch` is at `[3]` and this backend does not read it).  Reviewing it surfaced a **pre-existing** cross-backend gap (shipped since r383, not introduced here): Vulkan's `supports_op` claimed **any** `K`, while its kernel writes **one** final state, so a `K > 1` op -- the delivery's live snapshot form -- returned slots that were never written and a rollback would restore garbage.  A gate is added (`op param 0 != 1 → false`), so the scheduler places the op on the CPU instead.  **Raised with the maintainer** (finding F-1) |
| 2 | A109 | `3090e45a8` | metal : reserve the top-k scratch only for short rows (#32942) | 1 | `PASS` | — | clean |
| 2 | A110 | `d3c257a49` | context : prevent excessive CPU polling without OpenMP (#32378) | 2 | `PASS` | — | clean |
| 2 | A114 | `f20c5907c` | ggml-cpu: repack kernels for targets without dotprod (ARMv8.0 64-bit) for Q4_0/Q8_0 (#32142) | 1 | `PASS` | — | **clean, but its merge commit carries the wrong subject** -- an amend on the wrong HEAD rewrote it to the A106 text.  The tree is right; only the `git log` line is wrong, and the ladder's record of truth is this table, so it is left as-is rather than rewriting 16 merge commits (finding F-3) |
| 2 | A119 | `bb692efaa` | cmake : include the llguidance header from the source tree (#32928) | 1 | `PASS` | — | clean |
| 2 | A122 | `22b99122e` | cuda : fix int overflow of the MMVF matrix offsets (#32965) | 1 | `PASS` | — | clean |
| 2 | A123 | `33aeb17f8` | feat: Inkling 2 DSpark support (#32218) | 7 | `PASS` | — | clean (`Inkling 2 DSpark`, 7 files; the delivery has no Inkling-specific code) |
| 2 | A125 | `e6443bd7e` | opencl: add clc coopmat moe kernel for q4_0/q4_1/q4_k/q5_0/q5_1/q5_k/q6_k/mxfp4 (#32971) | 1 | `PASS` | — | clean |
| 2 | A126 | `abca69200` | model : inkling2 graph with fewer ops in mix() and control() (#32948) | 1 | `PASS` | — | clean |
| 2 | A127 | `e8906e6b0` | ui: add --ui-agent for agent mode without server tools or the MCP proxy (#33004) | 4 | `PASS` | — | clean |
| 2 | A128 | `cddaa915a` | SYCL : ROLL op handles permuted source (#31799) | 1 | `PASS` | — | clean |
| 2 | A131 | `ea7229481` | ggml: allow reserving scratch memory in graph_optimize (#31898) | 3 | `PASS` | — | **PORT (union), and it broke the whole set one commit later.**  Upstream's scratch reservation lands whole (`add_scratch`, `optimize_state::scratch`, the extra `GGML_OP_NONE` dep nodes); the params initializer keeps upstream's `&opt_state` user_data -- after the merge the delivery's `alloc_deps` map **is** `opt_state.alloc_deps`, so HEAD's `&alloc_deps` named a local that no longer exists -- beside the delivery's four fields (`has_eval_callback`/`full_graph`/`marks_only`/`allocs_only`).  `tests/test-alloc.cpp` keeps both test functions.  **T-6 caught by the build:** `add_scratch` was inserted MID-struct, which shifted the Meta backend's positional `mark_params` initializer by one (`void* ← bool`, `bool ← nullptr`, …).  Fixed by the fixups row |
| 2 | A134 | `5bd90fa0e` | common : implement named tool choice (#31564) | 1 | `PASS` | H0 (whole set) | clean (`common : implement named tool choice`) |
| 2 | fixups | `5ca4e8640` | fixups for the climb (A106 `rope.cu`, A131 `ggml-backend-meta.cpp`, A131 `tests/test-alloc.cpp`) | 3 | `PASS` | **H0** | Found by the whole-set build at `A134` (`llama-cli`/`llama-bench`/`test-backend-ops` + the `all` target), which is exactly what the set build is for: (1) **`rope.cu`** -- the A106 resolution had left upstream's monolithic kernel body after the conflict markers, so `sections` was declared twice and `rms_norm_mul_rope_cuda` referenced a `launch_block`/`supports_mrope` this tree does not have (16 errors); rebuilt from the re-cut tree's file (`aa463c85b`) plus ONLY the intended `rope_mrope_pos_idx` union.  (2) **`ggml-backend-meta.cpp`** -- the T-6 shift above; the marks-only pass now names `add_scratch = nullptr` with the reason inline.  (3) **`tests/test-alloc.cpp`** -- the union's `test_glu_inplace` was left unclosed (its last brace was in the shared tail after the conflict), so upstream's test functions landed inside it.  **Whole-set build green after the fixups**, and the climb's H0 text arm is byte-identical to the re-cut tree's |
| 2 | retire | `8b9a7f94c` | retire `GGML_SCHED_EVENTS`: the per-backend events are created only at `n_copies > 1` | 1 | `PASS` | H0 (build + text) | **The maintainer's ruling on D103 sub-question 1** ("if there is no measured performance benefit of keeping it, then retire it").  The arm was live only at `n_copies == 1` (at `n_copies > 1` the events were created regardless), and there it is neutral: 35B-A3B Q8_0 `-ncmoe 48`, 1 device, pp2048, `MOE_EXPERT_HEATMAP=load`, `-t 8` read **1707.06 ± 2.83** t/s with the events vs **1703.81 ± 3.02** without (−0.2 %, CIs overlap); 35B-A3B Q8_0 `-ncmoe 24 -sm tensor` 2 devices, pp512, `r=5` read 4740.92 ± 131.05 / **4754.13 ± 175.14** / 4706.10 ± 250.66 (on / off / on), every arm inside the others' CI; on the `-sm layer` + host-expert shape the original 861 → 1072 figure came from, the switch was **inert**.  The condition is now upstream's own (one less fork delta), and the fallback `ggml_backend_synchronize()` is **stronger** ordering than the event wait, so the direction cannot break the pre-r12 `-sm layer` + host-expert ordering the switch existed for.  Post-change: build green, same-seed text unchanged (`1c5d32ac537d`, 1-GPU `-sm layer` and 3-GPU `-sm tensor`), retired default re-measured **1704.62 ± 2.81** t/s on the 1-device pp2048 shape.  Attribution: block `0000`'s region; **the next re-cut owes a `patches/FILE-SET-RETIREMENTS.tsv` row for the retired env var** |
| 2 | A135 | `62d6c8cb3` | ggml: allow input async copies (#30685) | 20 | `PASS` | **H0 + H1** | **PORT (union), D103** -- merge `d8a5933b9`, tree `1f6ff5e80`.  One conflicted file (`ggml/src/ggml-backend.cpp`, 5 regions, all in `ggml_backend_sched_copy_input`); 20 of 21 auto-merged, including the whole mechanical half (`fast_async_host_input` in `ggml-backend.h`, the CUDA device setting it `true`, the sched's per-backend array + props query, `tests/test-backend-sched.cpp` (+107), `tests/test-alloc.cpp`'s dummy `get_props`) and `src/llama-context.cpp`'s deletion of the `pipeline_parallel` synchronize.  **The resolution, per region:** (1) signature is both sides' change -- `bool ... copy_input(..., ggml_backend_sched_copy_state & st)`, the delivery's copy_state struct kept; (2) upstream's fast path verbatim as an early `return true` BEFORE the delivery's input branch (its `events[..] == NULL` guard means no in-flight graph holds that copy slot), the delivery's input branch keeps its own condition and returns `false`; (3) the delivery's whole `else { ... }` block kept WHOLE (pipeline in-place consume, Meta `stage_input` ring, `wait_before_overwrite()`, the five `moe_cache_*` hooks, the pruned `copy_experts`, the set_tensor_async tail) with all 10 `return;` -> `return false;` and the `bool` contract in a comment (its host sources are the READ-ONLY expert master / model weights); (4) `host_read_pending |= ...(sched, split, input, st)`; (5) upstream's props query + `fast_async_host_input[b]` beside the kept retirement comment (`if (n_copies > 1)` was already upstream's).  `src/llama-context.cpp`: the `pipeline_parallel` synchronize is **re-added** with a comment naming D103 sub-question 2.  **One reviewed auto-merge hunk** (`ggml/src/ggml-cuda/ggml-cuda.cu`): upstream's dst-stream read-order wait in `cpy_tensor_async_impl` (record dst->`copy_event`, the src stream waits) is the same hazard as the delivery's r220 per-copy-event path and runs ahead of the `ev_nowait` branch, which still touches neither the shared event nor the destination stream -- kept.  **Evidence:** `all` build green; the four pre-merge text shas REPRODUCED exactly (4B 1-GPU `-sm layer` and 4B 3-GPU `-sm tensor` `1c5d32ac537d`/100 chars; 27B 2-device `-sm layer` `9d322259ff60`/91 chars; 35B-A3B `-ncmoe 24` `627b2ebd7792`/89 chars); the 27B `-lv 4` census still reads `pipeline parallelism enabled` + `sched copies = 4`; the `set_tensor_async` snapshot guarantee holds (4B `prompts/reasoning.txt`, `-ub 1` and `-ub 8`, 3 repeats x {default, `GGML_CUDA_ASYNC_INPUT=0`} = 12/12 runs read ONE sha `d6159be46d2e`, i.e. the ring snapshots and the control agrees); decode t/s with `GGML_CUDA_ASYNC_INPUT_BATCH=0` as the control on three shapes (tg128, `-t 8`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load` on the MoE arm) -- 4B 1-GPU 103.62 +- 0.36 vs 102.90 +- 0.09, 27B 2-device 25.84 +- 0.39 vs 26.29 +- 0.30 (CIs overlap), 35B-A3B `-ncmoe 24` 2-device 75.83 +- 0.49 vs 73.31 +- 0.35, i.e. the batched path the ring exists for is neutral-to-positive and stays; `gate-prefill-logits.sh` against a base recorded on the PRE-merge build (`8b9a7f94c`) reads **mean KLD -0.000000 / same-top-p 100.000 %** (PASS, 3-device `-sm tensor`); `preserve.py` **PASS** (0 lost, 485 env names, 365 files, 158 `#define`s, 13 options, 261 FA instances); `check-gpu-faults.sh` clean over every arm.  No `patches/` or `release.json` change, so no revision (D110); the next re-cut still owes the `FILE-SET-RETIREMENTS.tsv` row for the retired `GGML_SCHED_EVENTS` (block `0000`) |
| 2 | A136-A137 | `de3069728`, `52f6e0247` | ui: import by drag-and-drop; metal: commit the graph in chunks | 2 | `PASS` | — | clean (both off the collision surface; the metal change is device-only) |
| 2 | A138 | `6d5f64872` | ggml-cpu : accept the flash_attn_ext indexed bias (#33016) | 2 | `PASS` | H0 (whole set) | **clean, reviewed**: upstream deletes its own CPU-backend `supports_op` rejection of the indexed bias (the delivery's D101 slot policy is what makes `ggml_flash_attn_ext_has_indexed_bias()` true here) and keeps the rejection only on the spacemit FA path.  Nothing of the delivery's is touched -- a CPU backend accepting more is upstream's capability |
| 2 | A139 | `0fc7e1716` | docs : fix stale CPU support in ops.md | 1 | `PASS` | — | clean (docs) |
| 2 | A140 | `5220a2d40` | quant : avoid macro collision on windows (#33014) | 1 | `PASS` | — | clean (renames upstream's own local `INFINITE` to `LQ_INFINITE`; also removes a `<windows.h>` collision class, `check-windows-portability.sh` unaffected) |
| 2 | A141-A148 | `48ac73696` … `41c7a1b49` | server CTRL_BREAK, ui ×4, webgpu log1p, ci musa | 8 | `PASS` | — | clean |
| 2 | A149 | `2e2f5a037` | model : load YaRN hparams in `llama_model_base::load_hparams` (#33032) | 5 | `PASS` | — | clean (hparams-only; grok/inkling/k2/laguna/mistral3 lose their local reads) |
| 2 | A150 | `98f870c22` | llama : honor metaspace_prepend_scheme for SPM (#31986) | 2 | `PASS` | — | clean (vocab SPM/BPE metaspace; the delivery's vocab delta is elsewhere -- reviewed, no shared hunk) |
| 2 | A151-A153 | `312504361`, `a28feb458`, `5e4fda8ed` | ggml version 1.1.0, `sync : ggml`, ui | 3 | `PASS` | — | clean (`ggml/CMakeLists.txt`'s version and `scripts/sync-ggml.last` only; the delivery pins no ggml version of its own) |
| 2 | A154 | `532d67426` | vocab : implement Metaspace prepend_scheme always for BPE (#33038) | 2 | `PASS` | — | clean (as A150) |
| 2 | A155 | `beb9d4933` | llama.cpp : bump version to 1.1.0 (#33043) | 1 | `PASS` | — | clean |
| 2 | A156 | `679d8677b` | llama : fix seq state restore with ON_DEVICE (#30318) | 2 | `PASS` | H0 (whole set) | **PORT (union)** -- merge `d9f0538a2`.  `src/llama-context.cpp` 1 region: upstream rewrites `state_seq_set_data` (one host io up front, the ON_DEVICE switch inside the `try`, a `throw` with `it->second` instead of the delivery-base `GGML_ASSERT` + second lookup) -- that is the fix, so upstream's shape lands whole; the delivery's `llama_context *` argument (its state-staging hook) is kept on **both** io ctors.  `tests/llama-context/cases-kv.cpp` auto-merged (+24) |
| 2 | A157 | `244640b7f` | ggml-openvino: fix CI op tests and improve KV cache decode (#33002) | 1 | `PASS` | — | clean (OpenVINO only) |
| 2 | A158 | `c94333133` | model : add hy_v4_flash on the DSA iSWA cache (#32960) | 12 | `PASS` | H0 (whole set, + text) | **PORT (union)** -- merge `2ab780e9b`, tree `a45c998f1`.  `src/llama-context.cpp` 1 region: upstream's new "the Hy4 flash pools gather their members from a single KV stream" block (forces `kv_unified` for `LLM_ARCH_HY_V4_FLASH`) lands beside the delivery's `cparams.moe_cache_size` line and its comment.  The new model's `llama_layer`/`llama_model` fields are all default-initialised (**r385 item 3 checked: no positional initialiser shifts**), `llama-quant.cpp`'s three "leave this ggml_add operand unquantized" predicates are additive, and the `lightning_indexer` `nh = 16` row lands in **both** test-backend-ops loops |
| 2 | A159 | `94a1e4b72` | CUDA: refactor & deduplicate FA data loading (#32901) | 34 | `PASS` | H0 + the FA matrix + KLD + 134-shape A/B | **PORT (D104 option 1 — upstream's typed-instance mechanism with the delivery's behaviour inside it).**  Landed as **`f233a3137`** (merge of `94a1e4b72` into `rebase-261130/d104-port`, tree **`a460fb0eb`** = the port's verified tree byte for byte, two parents); `carry` moved to it.  The port is 5 staged commits (`aea908785` S1 plumbing, `c1c1fc5d9` S2 instances, `f9a18090a`/`d4f65d6d0` S3-S4, `f1f02490b` S5 tile, `3fffa8fc5` S6+S8 mma+generator, `3e234b35a` the three defects the matrix found) — see `D104-PORT.md`.  **Every measured mechanism survives**: T-30 (the mma row-list loader is still a separate `__noinline__` instantiation, the dense arm still inlines select-free), T-32 (native BF16 K/V *and* BF16 arithmetic are matrix specialisations), T-34/D101 (the derived kq mask keeps `src[8..10]`), T-35 (the GQA-6 fold keeps its own instantiation, force_split pinned), the RDNA2 tile clamp, the V4 native quantized arm and the band.  `all` build green; `check-shlib-symbols.sh` 24/24; **`FLASH_ATTN_EXT` 7583 OK / 0 FAIL** vs the `2ab780e9b` baseline's same count (it found three real defects on the way — per-operand native capability, the node scratch vs the launcher, byte K/V strides — all fixed in `3e234b35a`); `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**; H0 text arms **`1c5d32ac537d`** (4B 1-GPU `-sm layer`) and **`627b2ebd7792`** (35B-A3B `-ncmoe 24` 2-GPU, both splits); `check-gpu-faults.sh` clean; `preserve.py` **PASS** (env 485/485, CLI 13/13, 0 lost, 265 renames each proved reachable, instances 261 -> 1782).  **OWED, recorded:** the 134-shape A/B is not neutral — median of 3 runs: 58 shapes faster, 6 slower, the two coherent losses being q8_0 prefill hsk 256 GQA 8 (nb 2048 26.71->29.45 ms = 1.10x, nb 1024 13.90->15.02 = 1.08x), with no same-day control build; the maintainer accepted it as **option C** — recorded, `TODO` **#403**.  Also owed at the next re-cut: the `FILE-SET-RETIREMENTS.tsv` rows for the retired per-(head,type) instance names (generated mechanically from old/new generator output) and for upstream's 21 typed f16-f16 mma instance files, which this tree does not carry. |
| — | P1 | `aea908785` | D104 port S1: build plumbing (upstream's `ggml_cuda_fattn_instances()` + the delivery's `iq4_nl`; the 512-head build-order hoist retired by mechanism) | 3 | `PASS` | — | Port branch only; `carry` untouched.  Retirement recorded: upstream folds every head size into the per-pair TU, so there is no per-head-size file left to hoist (build order only) |
| — | P2 | `c1c1fc5d9` | D104 port S2: the instance set regenerated (81 typed tile TUs, 81 vec, mma unchanged in form, the GQA-6 fold its own TU) | 191 | `PASS` | — | Generated from `template-instances/` (T-8).  Measured: typed tile is **−33 %** compile time (9 pair-TUs x 68.5 s vs 108 x 8.5 s) |
| — | P3 | `f9a18090a` | D104 port S3a: `fattn-vec.cuh` + `fattn.cu` resolved (upstream's typed parameters; `type_K,type_V` threaded through `switch_ncols1`/`switch_ncols2` and the delivery's band cases) | 2 | `PASS` | — | Probed by compiling the header on its own; `band_wide` keeps its own case as `<DKQ,DV,8,8,type_K,type_V,true>` |
| — | P4 | `d4f65d6d0` | D104 port S3b: `fattn-common.cuh` resolved (the typed kernel contract + `launch_fattn`) | 1 | `PASS` | — | `#include` probe compiles clean; caught a duplicate `launch_params` left by the 3-way (**r385 item 1**) — the compiler, not a read, is what found it |
| 2 | A160 | `2d5b3ddde` | model: use the indexed bias in the Inkling 2 graph (#33053) | 4 | `PASS` | H0 (whole set + text) | **PORT (one guard, otherwise clean) — lands as `7d7198dd2`, tree `691c98f52`; `carry` moved to it.**  All four files auto-merged; the merge is *narrower* than it looks, as scoped: only the `llm_graph_input_mem_hybrid_iswa_rel` `build_attn()` overload and `src/models/inkling2.cpp` change, and every other `build_attn`/`build_attn_mha` overload is untouched (`t5.cpp`'s `kq_b` and the 11-arg pregate form of clef/clover-moe/plamo2/qwen3*/zonos3 keep their own signatures; the two new `build_attn_mha` parameters carry header defaults).  `git grep -c kq_b` is unchanged at base and at carry (26/10/5/4) — the delivery never reworked that argument.  **The one resolution (T-3/r385 item 1 class):** `build_attn_mha()` now consults the delivery's `kq_derived` registration keyed on the mask tensor it was *handed*, and for Inkling 2 that mask is a `build_attn_inp_kq_mask(allow_derived=true)` product (`llama-graph.cpp:4636/4643`), so the compact derived form **can** be keyed to it; with a `bias_table` the bias is summed into the mask, the derived form cannot express it, and `ggml_flash_attn_ext_add_indexed_bias` asserts the mask exists — so the lookup declines when `bias_table != nullptr` (the pre-port behaviour: the old `build_attn()` folded the bias into a *fresh* mask node the derivation map never named).  The node registers as a plain `FLASH_ATTN` in that case, which is the census tell.  D101 holds: `add_indexed_bias` writes `src[6..7]`, the derived mask keeps `src[8..10]` read through `GGML_FA_EXT_SRC_KQ_DERIVED_*` (`GGML_MAX_SRC` 12).  The CUDA chooser refuses indexed bias (`ggml_cuda_get_best_fattn_kernel` → `NONE` at `fattn.cu:821`), so the graph takes its own dense fallback (`cur->src[3] = dense_bias_mask()`), which re-expresses the old inkling2 `kq_b` chain term for term (same permute/cont/get_rows/reshape/permute, same F32 cast, same add order) — no delivery FA kernel and no loader is touched, so the 134-shape matrix is **not** owed here.  Evidence: `all` build green; H0 text arms reproduce exactly — `1c5d32ac537d` (4B Q8_0 1-GPU `-sm layer`, 100 chars) and `627b2ebd7792` (35B-A3B Q8_0 `-ncmoe 24` 2-GPU `-sm layer`, 89 chars, `MOE_EXPERT_HEATMAP=load`); `preserve.py --before 94a1e4b72 f233a3137 --after 2d5b3ddde 7d7198dd2` **PASS** (0 lost, 0 renamed, instances 13697/13697, files 1949, `#define`s 162, options 13, env 485, the 876 pre-existing unreachable instances unchanged); `check-gpu-faults.sh` clean over both arm logs. |
| 2 | A161 | `5a09582d8` | model : add RAON-1-mini-preview support (#32176) | 26 | `PASS` | H0 (whole set) | **CLEAN (9 shared files, every hunk additive).**  `llama-arch.cpp` rows for `LLM_ARCH_RAON1_MINI` (names, `llm_arch_is_hybrid`, `llm_arch_supports_rs_rollback`, `llm_arch_supports_sm_tensor`), `LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS`, `LLM_TENSOR_SSM_RDA` (names + infos), `llama-model.h`'s `LLM_TYPE_29B_A4B` and `llama_layer::ssm_rda` (**r385 item 3 checked: `llama_layer` has no positional initialiser anywhere in the tree**), `llama-quant.cpp`'s three raon1 predicates plus upstream's hoisted `bits_per_weight()` helper, `delta-net-base.cpp`'s new `build_kda_conv1d` (its `rs_replay` arm is the delivery's `LLAMA_RS_REPLAY` A/B switch, so the default takes the snapshot engine), `models.h`'s new arch structs and the **kimi-k3 `build_kda_conv1d` declaration MOVING to the base class** (its body moved with it; `kimi-k3.cpp` is not a delivery file).  `llama-cli`/`llama-bench` build |
| 2 | A162 | `eb5657509` | ui: stop the streaming reply with Escape (#33051) | 9 | `PASS` | — | clean (chat UI) |
| 2 | A163 | `d9dae0344` | opencl: Adreno E17 compiler quirks off by default (#33013) | 2 | `PASS` | — | clean; `GGML_OPENCL_ADRENO_E17_QUIRKS` becomes an opt-in (upstream's own reversal of its default, not a delivery knob) |
| 2 | A164 | `acb269e51` | nix : fix build on darwin (#32955) | 1 | `PASS` | — | clean (`.devops/nix/package.nix`) |
| 2 | A165 | `8d35ba4f7` | metal : revert "increase default command buffers on iPhone" (#33050) | 1 | `PASS` | — | clean (Metal: `set_n_cb(..., 1)` again, `TargetConditionals.h` include dropped) |
| 2 | A166 | `5917b39ff` | convert : map the Inkling-2 LoRA tensor names (#33055) | 1 | `PASS` | — | clean (`conversion/inkling2.py`) |
| 2 | A167 | `7135e2fd6` | metal : spread the short mat-vec lanes over src1 rows (#33034) | 3 | `PASS` | — | clean (Metal + `tests/test-backend-ops.cpp`; no delivery case region touched) |
| 2 | A168 | `9c003a97a` | ui: open settings, the + menu and the model picker as sheets on phones | 103 | `PASS` | — | clean (UI only) |
| 2 | A169 | `aee03fbe8` | sycl: fuse recurrent convolution windows (#31355) | 5 | `PASS` | H0 (whole set) | **PORT (union)** -- `ggml/src/ggml-sycl/ggml-sycl.cpp` 1 region: the backend interface's initialiser.  Upstream adds `.graph_optimize = ggml_backend_sycl_graph_optimize` (the new conv-window pass); the delivery's interface carries eight `.stage_*` slots upstream has none of.  Kept both (the eight NULLs then upstream's graph_optimize).  `common.hpp`, `ssm_conv.{cpp,hpp}`, `SYCL.md` auto-merged |
| 2 | A170 | `a8ad690ca` | sycl: add gated delta net ESIMD kernel (#31762) | 2 | `PASS` | — | clean (SYCL GDN kernel; `tests/test-backend-ops.cpp` no delivery region) |
| 2 | A171 | `55b2238be` | ggml : add TANH backward pass (#32136) | 2 | `PASS` | — | clean (the `GGML_UNARY_OP_TANH` backward arm beside the delivery's `SIGMOID_BACK` one: no new op, no `GGML_OP_COUNT` move, no RPC bump; test case + the sigmoid-style grad tolerances) |
| 2 | A172 | `f8b7ed525` | cuda : fix int overflow of the MMF matrix offsets (#33044) | 2 | `PASS` | — | clean (delivery FA-fusion test rows appended upstream's cases) |
| 2 | A173 | `e0f884d40` | ggml-hexagon 2.0 : int-hmx, f32 -> f16 lowering, generic dma pipelines (#32582) | 111 | `PASS` | H1 (`test-backend-ops -o GATED_DELTA_NET[_CACHE_FUSION]`) | **PORT (union, 6 hunks in ONE file).**  The whole Hexagon backend half auto-merged; `tests/test-backend-ops.cpp` is where upstream's new **backend-aware** `max_nmse_err(ggml_backend_t)` meets the delivery's two GDN test classes.  Resolution: (a) both `max_nmse_err` overloads kept per class -- upstream's HTP tolerances fall through to the class's no-arg override, so the delivery's bf16-chunked relaxation still governs every other backend; (b) `test_gated_delta_net_cache_fusion` gains `kda` + `n_slots` **after** the delivery's `K`; the ctor is `(..., n_seqs, K = 2, kda = false, n_slots = 0)` because every delivery call site passes K in slot 6, and upstream's two new call sites were re-expressed as `(..., 1, 1, /*K=*/1, false, /*n_slots=*/4)` rather than left to bind `false` to K; (c) `vars()` = VARS_TO_STR6(K) + kda/n_slots appended; (d) `build_graph` auto-merged into the union (delivery's K-form call + `n_written` snapshot views with upstream's `kda` g_ne0, `n_slots` GET_ROWS state and the `attn_out` node); (e) the eval list keeps the delivery's K>1 and K==1 rows **and** adds upstream's two n_slots rows; (f) the issue-#89 indexer block cases kept.  **Instrument:** `test-backend-ops -o GATED_DELTA_NET` and `-o GATED_DELTA_NET_CACHE_FUSION` pass on ROCm0 **with** the new n_slots/GET_ROWS cases and the delivery's K>1 cases, i.e. the delivery's snapshot form serves the GET_ROWS state too.  The `-Wreorder-ctor` warning at `mask_hole`/`mask_heads` is the delivery's own, pre-existing |
| 2 | A174 | `267dda818` | sycl: remove the host-wait graph check for fattn-mkl (#31208) | 3 | `PASS` | — | clean (SYCL graph-compatibility check; the delivery's conv-window / band predicates untouched) |
| 2 | A175 | `07ba74bab` | sycl: update linux refer doc (#32583) | 1 | `PASS` | — | clean (docs) |
| 2 | A176 | `2a59da5bf` | ggml : bump version to 1.1.1 (ggml/1703) | 1 | `PASS` | — | clean (`ggml/CMakeLists.txt` `GGML_VERSION_PATCH`; the delivery pins no ggml version of its own) |
| 2 | A177 | `171527522` | sync : ggml | 1 | `PASS` | — | clean (`scripts/sync-ggml.last`) |
| 2 | A178 | `074f1f3f7` | ui: npx llama-chat talks to llama-server on :9931 by default (#33095) | 6 | `PASS` | — | clean (UI) |
| 2 | A179 | `e38ea719b` | CUDA: do not pick the tile FA kernel for DKQ 576 with a GQA ratio not divisible by 4 (#33045) | 2 | `PASS` | H1 (`FLASH_ATTN_EXT -p hsk=576`, incl. the new ratio-2/3 cases) | **PORT (upstream's fix lands inside the delivery's chooser).**  `ggml/src/ggml-cuda/fattn.cu` 1 conflict, at the delivery's rewritten final return: its comment block is kept and now returns upstream's `tile_kernel` (whose declaration and Volta use auto-merged).  This is **not** a decline of a delivery arm: the delivery's DKQ = 576 tile dispatch takes `ncols2` 16 (ratio % 16) or 4 (ratio % 4) and then falls out of the `if constexpr (DKQ <= 512 && ...)` block to `GGML_ABORT("fatal error")` -- the 576/512 config rows are ncols 4/8/16/32 and the generic path's `cols_per_block = 2` has no 576 row -- so the old selection ABORTED where upstream's now declines.  Every 576 ratio the delivery reaches (16/32/20/12/8/4) is a multiple of 4, so no measured shape moves.  **Measured:** `FLASH_ATTN_EXT -p hsk=576` **169/169 OK**, and `support` mode shows the new ratio-2 rows as `NOT SUPPORTED` instead of aborting; `tests/test-backend-ops.cpp`'s ratio sweep gained nr2 2/3 for hsk 576 (auto-merged) |
| 2 | A180 | `caea914e9` | CUDA: loop over ne2/ne3 in non-contiguous concat (#33006) | 2 | `PASS` | — | clean (grid cap + row loop in `concat.cu`; no delivery region) |
| 2 | A181 | `51ab45e3c` | CUDA: fuse the top-k MoE weight norm with an additive sum bias (#32943) | 3 | `PASS` | H0 (whole set + text) + `TOPK_MOE` | **PORT (re-home)** -- upstream's norm-bias arm: the weight-sum divisor is `SCALE(sum, 1, bias)` instead of `CLAMP` (DeepSeek-V4.1 / Inkling 2).  `ggml-cuda.cu`: kept the delivery's re-homed region (upstream's 1875-line **inline** dispatcher stays deleted, block 10 moved it to `ggml-cuda-try-fuse.cu`); the one site that lives in `ggml-cuda.cu`, `ggml_backend_cuda_graph_optimize`'s ops list, auto-merged to `args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP`.  `ggml-cuda-try-fuse.cu`: the matcher's norm pattern becomes `RESHAPE->SUM_ROWS->{CLAMP|SCALE(scale==1)}` with upstream's own divisor read (CLAMP: op param 0; SCALE: op param 1) and `args.norm_bias`; `topk_moe_match_at`'s divisor field and ops list follow; the match struct's `clamp` is renamed `denom` (it now carries either node).  `topk-moe.{cu,cuh}`: UNION -- `topk_moe_config` gains `norm_bias` beside the delivery's `sorted`; **the kernel keeps the delivery's bit-exact norm reduction** (lane-j sum for `n_expert_used <= WARP_SIZE` to match `sum_rows -> reduce_rows_f32`, and `w / wt_sum` rather than a reciprocal multiply) and only the denominator becomes `max(wt_sum, clamp_val) + config.norm_bias` -- exactly `+ 0.0f` on the CLAMP arm; `topk_moe_make_config(args, denom, clamp_val)` reads both ops, and both entry points take `denom`.  **Measured:** `TOPK_MOE` op matrix OK; H0 text arms `1c5d32ac537d` / `627b2ebd7792` (the MoE arm is the one that runs this fusion) reproduce exactly, i.e. the CLAMP arm is bit-identical |
| 2 | A182 | `28148b5f0` | llama : refuse SPLIT_MODE_TENSOR for Hadamard-folded models (#33080) | 1 | `PASS` | H0 (whole set + text) | **PORT (one predicate) -- the first split-validation rule upstream adds in this delta, i.e. D108 territory; landed on the maintainer's word (2026-11-30: land it now, revisit the gate when the new split-mode's own block decision is taken).**  `src/llama-model.cpp` `load_hparams_hadamard`: upstream refuses a `prism.hadamard` model under `-sm tensor` (the `ffn_down`/`attn_output`/`ssm_out` rotation blocks would straddle the device slices, and `ssm_out`'s tiled -> grouped GDN head permutation lands the split on `n_rep`).  The refusal lands with the **delivery's** predicate `llm_split_mode_is_tensor_like(split_mode())` and a message naming "tensor parallel split modes", not with upstream's strict `== LLAMA_SPLIT_MODE_TENSOR`: block `0300`'s `-sm relaxed-tensor` places the weights exactly as `-sm tensor` does, so the strict form would let the relaxed mode through to the very meta-backend `GGML_ASSERT(split_state.ne[j] % div == 0)` abort the commit exists to prevent (`src/llama-impl.h` states this rule for every tensor-path check).  No delivery model takes the `prism.hadamard` path, so the blacklist is inert on every validated shape; H0 text arms `1c5d32ac537d` / `627b2ebd7792` reproduce and `check-gpu-faults.sh` is clean, i.e. the hop is green.  Lands as **`71c3ab1ec`**, tree `a89f28d81`; `carry` moved |
| 2 | A183 | `09c141064` | ggml : support a BF16 src1 in MUL_MAT and MUL_MAT_ID (CPU, CUDA) (#32533) | 18 | `PASS` | **H1** (`MUL_MAT`/`MUL_MAT_ID`/`MUL_MAT_FUSION` `-p type_b=bf16` + `gate-prefill-logits.sh`) + `check-shlib-symbols.sh` | **PORT (D105 option 1 -- upstream's typed-src1 mechanism whole, the delivery's F32-only kernels still F32-only and refusing a BF16 src1 loudly).**  Six conflicted files.  *Upstream, as-is:* the quantizers templated on `src_t` with `quantize_load4`/`load8`/`ggml_cuda_cast<float>` and `quantize_launch_typed()` (which asserts F32 or BF16) driving 6 entry points that now take `(const void *, ggml_type type_src1)`; `mul_mat_vec_f` gaining `typename T_y` (a BF16 src1 only for BF16/FP8 weights, static-asserted) and reading src1 through `T_y2` pairs; `ggml_cuda_should_use_mmvf(type_src1, ..., mul_mat_id)`; the cublas/MMF gates.  *Delivery kept (union, nothing replaced):* `quantize.cu`'s chunked grid (`n_chunks`, gfx1151 halo-box), its fused GLU quantizers and swiglu entry -- kernel template `<src_t, ds_layout, scatter, glu>`, chunked loop and per-slice write base untouched, only the loads typed; the GLU arms instantiate `src_t = float` explicitly and `_glu_cuda`/`_swiglu_cuda` keep `const float *` so BF16 cannot reach them; `quantize.cuh`'s chunk helper + static_assert kept; `mmq.cu`'s `GGML_ASSERT((!swiglu && !swiglu_dense) || src1->type == GGML_TYPE_F32)` above upstream's assert; `mmvf.cu`'s `T_y` **appended after** `gate_beta`/`sig_mul_add` (its instantiations keep their positions) and static-asserted away from those arms, `gb_beta`'s operand selection and the shared-expert row count kept in both src1 arms, and **`mul_mat_vec_f_vb` stays F32-src1 only** (a BF16 src1 declines that optimisation and takes the regular kernel -- a lost launch, not a wrong number); `mmvq.cu`'s per-graph Q8_1 cache with typed fills; block 10's **re-homed** dispatcher kept in `ggml-cuda.cu` (upstream's 1875-line inline copy stays deleted) with upstream's capability ported into the re-homed copies -- the MMVF and MMVQ **fusion** predicates take the type-aware `should_use_mmvf` and **both refuse a BF16 src1** (their fused arms read src1 as scalars, D105/T-33), and the new `mmvf_src1_ok()` is the one rule shared by the `mul_mat_id` dispatch and `mul_mat_id_needs_sync`, so the CUDA-graph no-sync predicate still agrees with the dispatch exactly.  **Measured:** `all` build green; `MUL_MAT -p type_b=bf16` **35/35**, `MUL_MAT_ID -p type_b=bf16` **10/10**, `MUL_MAT_FUSION -p type_b=bf16` OK on ROCm0 (upstream's new cases, including the BF16-src1 fusion shapes this hop declines); `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**; H0 text arms `1c5d32ac537d` / `627b2ebd7792` unchanged; `check-shlib-symbols.sh` **29/29**; `preserve.py` **PASS** (0 lost, 0 renamed); `check-gpu-faults.sh` clean.  Lands as **`d1cfc0a46`**, tree `30d48203d`; `carry` moved.  **Also paid:** the `LLAMA_MOE_AMAX_SKIP` catalogue row (`DIAGNOSTIC.md` 36 + the `ENVIRONMENT.md` pointer). |
| 2 | A184 | `8c6418001` | ui: read the Enable MCP setting through one getter (#33067) | 4 | `PASS` | — | clean (UI) |
| 2 | A185 | `b671865c7` | CUDA: move the fusion code out of ggml-cuda.cu (#33087) | 5 (+2374/-2503) | `PASS` | H0 (whole set + text) + `MUL_MAT_FUSION` + `check-shlib-symbols.sh` | **PORT (re-home collapse -- upstream now does what block 10 did).**  Upstream moves the matchers, `ggml_cuda_can_fuse`, `ggml_cuda_try_fuse` and the fusion alloc deps out of `ggml-cuda.cu` into a new `fusion.cu`/`fusion.cuh`.  The delivery's dispatcher already lives in `ggml-cuda-try-fuse.cu`, so: **upstream's `fusion.cu`/`fusion.cuh` are NOT carried** (a second copy of a module this delivery owns; two dispatchers cannot coexist -- one graph entry, one definition), and the commit is verified to be a pure move (the moved region equals the pre-move text except the two declared differences: `static` dropped and `GGML_CUDA_DISABLE_FUSION` moved to the callers, which the delivery's own `try_fuse` still performs).  The one upstream fusion name with no delivery counterpart, `ggml_cuda_match_moe_weighted_reduction`, is **not** a loss: the delivery implements that arm as `ggml_cuda_moe_weighted_reduction_try_fuse` + `ggml_cuda_op_moe_weighted_reduction` (`moe-weighted-reduction.cu`, the measured MWR fold).  1 of 53 moved names missing, by name-set comparison against the whole ggml-cuda tree.  `ggml-cuda.cu`: all six conflicts kept OURS, and three delivery includes that rode in the deleted block were restored by name (`snake.cuh`, `softcap.cuh`, `topk-moe.cuh` -- the compiler found them).  `common.cuh`: `ggml_cuda_is_view_or_noop` kept as the delivery's `static inline`.  `graph.cuh`: upstream's comment/doc update auto-merged.  **Measured:** build green, `check-shlib-symbols.sh` 29/29 (every fusion symbol still defined exactly once), `MUL_MAT_FUSION` OK, H0 text arms unchanged.  Lands as **`4917ce1f4`**, tree `2226e0e82`.  **Structural consequence (T-45):** every later upstream commit that edits `fusion.cu` owes a port into `ggml-cuda-try-fuse.cu` -- the first is `A196` |
| 2 | A186 | `b16f15350` | ci: move vulkan-nvidia runners to dgx spark (#33113) | 1 | `PASS` | — | clean (CI yaml) |
| 2 | A187 | `7365e4793` | tests: take the test-fusion moe flag from the fixture (#33110) | 2 | `PASS` | — | clean (`tests/fusion/`, no delivery case region) |
| 2 | A188 | `55d482814` | DFlash2: support Inkling-2-Mini DFlash2 (#33073) | 8 | `PASS` | — | clean (new drafter rows in `llama-arch.cpp`, `dflash*.cpp`; the delivery's DFlash arms are elsewhere -- reviewed, no shared hunk) |
| 2 | A189 | `fd4b137e3` | CI: add HIP occupancy check and small static analysis report (#32365) | 4 | `PASS` | — | **PORT (a deletion that carries content).**  Upstream deletes `scripts/hip/gcn-cdna-vgpr-check.py` (consolidated into `gcn-cdna-metrics.py`); the delivery's delta on that file is the D104 FA-instance mangled names, so upstream's deletion is kept and the delivery's **22 renamed kernel names are ported into the new script's IGNORE set** -- a missed name would flag every FA kernel this tree compiles as a VGPR-spill regression.  Verified: `gcn-cdna-metrics.py` parses and every `_ZL18flash_attn_ext*` name in it is the delivery's (0 unmatched) |
| 2 | A190 | `689194808` | quantize: include clocale for std::setlocale (#33107) | 1 | `PASS` | — | clean |
| 2 | A191 | `4ba835c63` | tests: add RPC support to test-llama-archs (#33112) | 1 | `PASS` | — | clean (additive rows in the arch test) |
| 2 | A192 | `a866b4ade` | ui: pass theme to toasts (#33082) | 1 | `PASS` | — | clean (UI) |
| 2 | A193 | `436d7e81c` | DPI setting for PDF-as-Images (Inkling-2-Mini-BF16) | 10 | `PASS` | `scripts/check-gen-docs.sh` | clean, **including the GENERATED `tools/server/README.md`**: the merge kept the delivery's option sections and upstream's new one, and `check-gen-docs.sh` reads **ok** against `llama-gen-docs` -- the regeneration obligation is satisfied by the merge, not deferred (`INVARIANTS.md` r329) |
| 2 | A194 | `46ba8b700` | vulkan: fix Windows driver RDNA1 architecture misclassification (#33091) | 1 | `PASS` | — | clean (Vulkan device detection) |
| 2 | A195 | `6aad4c7ef` | nix: remove x86_64-darwin support (#33114) | 1 | `PASS` | — | clean (`.devops/nix/package.nix`) |

### A079 — what the union cost, and the four places it needed reasoning (2026-11-30, hop 2)

The bulk is **signature threading**: `n_rs_batch` and `rs_replay` are the same argument slot in a chain the
delivery added one member to, so both are appended side by side through `cparams` → the five memory-context
ctors (`llama-memory-recurrent`, `-hybrid`, `-hybrid-idx`, `-hybrid-iswa`) and their four `llama-model.cpp` call
sites → `llama-graph`'s inp builders → the ggml op.  Four places needed a decision:

1. **The op (`ggml.h`/`ggml.c`, block 0000's region).**  One `ggml_gated_delta_net_impl(…, pend_*, K,
   n_rs_batch, keep)` with **both** public wrappers: upstream's `_ext(…, n_rs_batch, keep)` and the delivery's
   `ggml_gated_delta_net(…, K, n_rs_batch)` (not deprecated in this tree — it is the live path).  Op params:
   `[0] = K`, `[1] = n_pend`, `[2] = keep`, **`[3] = n_rs_batch`** — the delivery's value had to move out of
   `[1]`, and the only reader in the tree is `gated_delta_net.cu`'s `keep_rs` line.
2. **`cparams.rs_replay` is false by default** — upstream's arch list is kept verbatim but gated on the new
   `LLAMA_RS_REPLAY` arm (read once as a value), so the delivery's text and its `n_rs_batch` semantics are
   untouched by the re-base and the A/B (and #401) have their switch.
3. **The two auto-merge defects that would have shipped silently** (T-3): `tests/test-backend-ops.cpp` lost the
   delivery's `K` member, `op_desc`, `run_whole_graph` and the `max_nmse_err` override from *both* GDN test
   classes, and 12 of upstream's case-list calls then bound a `bool` to `K` (→ `GGML_ASSERT(K >= 1)` at graph
   build).  Both classes are restored from `HEAD` verbatim and upstream's 6 K==1 fused-cache shapes are added
   beside the delivery's K>1 ones.  The `-lv 4`/`GATED_DELTA_NET` arm is what caught it — **an op matrix run is
   not optional on a merge like this**.
4. **`ggml-cuda.cu`'s 1854-line conflict** is the delivery's moved-out fusion dispatcher, not an upstream edit:
   upstream's only change to that file is a 41-line replay input-cpy capture inside
   `ggml_cuda_try_gdn_cache_fusion`, which block 10 moved to `gated_delta_net.cu` — ported there, otherwise the
   `fused_cache.in_dst` fields that upstream's replay writes into would be dead.

### B1 — the work map (measured, 2026-11-30)

Per block, the files it shares with the upstream move `919794500..239242322` (404 files), and the block's hunk
count in each (`docs`/`patches` generated from `patches/*.patch` + `git diff --name-only`).  **The hunk column is an
UPPER BOUND**: it counts every hunk the block has in a file upstream also touched, and only *overlapping regions*
conflict — block 0000 measured 6 real conflict hunks out of its 210.

| block | files | hunks | the files that matter |
|---|---|---|---|
| **0000** | 24 | 210 | `ggml-backend-meta.cpp`×70, `ggml-backend.cpp`×45, `ggml.c`×18, `ggml-alloc.c`×14, `ggml.h`×8, `CMakeLists.txt`×5, `ggml-rpc.h`×1 |
| **0007** | 18 | 160 | `test-backend-ops.cpp`×49, `common.cuh`×27, `mmvq.cu`×19, `qwen4exp.cpp`×16 |
| **0012** | 35 | **674** | `ggml-backend-meta.cpp`×137, `llama-context.cpp`×92, `qwen4exp.cpp`×58, `ggml-backend.cpp`×54, `common.cuh`×46, `llama-graph.cpp`×39 |
| **0016** | 20 | 152 | `server-context.cpp`×43, `ggml-backend-meta.cpp`×16, `mmvq.cu`×15 |
| 0003 | 11 | 81 | `mmvq.cu`×33, `ops.cpp`×21 |
| 0001 | 14 | 53 | `common.cuh`×18, `ops.cpp`×9 |
| 0008 | 6 | 36 | `ggml-backend.cpp`×9, `ggml-backend-impl.h`×8 |
| 0004 | 5 | 21 | `fattn.cu`×17 (the compact-bias seam, D101) |
| 0010 | 4 | 19 | `qwen4exp.cpp`×16 |
| 0300 | 6 | 18 | `ggml-backend-meta.cpp`×9 |
| 0011 | 4 | 14 | `mmvq.cu`×7, `test-backend-ops.cpp`×5 |
| 0017 | 2 | 13 | `arg.cpp`×12 |
| 0014 | 3 | 9 | `llama-kv-cache.cpp`, `llama-memory-hybrid-idx.cpp`, `qwen4exp.cpp` |
| 0006 | 3 | 6 | `mmvq.cu`×3 |
| 0013 | 2 | 3 | `llama-model.cpp`×2 |
| 0005 | 1 | 2 | `mmvq.cu`×2 |

**Read it as:** 0005/0013/0014/0017/0300 will be near-trivial; 0000/0007/0012/0016 are where the hop lives, and
0012 is a third of the surface on its own.  Work them in order (the chain requires it) but expect the clock to go
on 0000, 0007, 0012 and 0016.

### B1 — the re-cut, how far the probe got and what it established (2026-11-30, probe)

`git checkout -B rebase-261130/recut 239242322` then `git am -3 patches/0000-*.patch` **conflicts in 4 files**
(`ggml-rpc.h` 1 hunk, `ggml.h` 1, `ggml.c` 3, `tests/CMakeLists.txt` 1).  The series was aborted
(`git am --abort`, branch deleted) so nothing is half-applied; `carry` is at `bdb21c448`, tree `ebe249334` = `T`.

**What the probe established — the method for the re-cut:**

1. **A file that only ONE block touches can be taken from `T` whole.**  The ownership map over `patches/`:
   * `ggml/include/ggml-rpc.h` → **block 0000 only** → `git checkout $T -- ggml/include/ggml-rpc.h`.
   * `tests/CMakeLists.txt` → 0000 and 0007.
   * `ggml/include/ggml.h`, `ggml/src/ggml.c` → 0000, 0003, 0007, 0012.
   So the two shared files are the only ones needing per-hunk trimming: at block 0000, `T`'s content **minus**
   the 0003/0007/0012 deltas for those two files.  (The delta is available from the old chain:
   `git diff <block N-1> <block N> -- <file>`.)
2. **The numbers come from `T`, not from the patch.**  `RPC_PROTO_PATCH_VERSION` is **12** and
   `GGML_OP_COUNT` is **110** in `T` (A038 moved SIGMOID_BACK into *upstream*; A073 widened
   `rpc_tensor.src[]`), and `GGML_MAX_SRC` is **12**.  Block 0000's old patch says 10/109 — resolving it from
   the patch would be wrong now.
3. **`GGML_FA_EXT_SRC_KQ_DERIVED_*` is new** (it exists in no patch: it was introduced on `carry` at A073), so
   the re-cut has to introduce it — block **0000** owns it, with `GGML_MAX_SRC` (the range policy is
   foundational), while block **0004** owns the readers and the `add_kq_derived` assignment.
4. **A later block that applies as an EMPTY commit is the mis-attribution signal** (its lines were swallowed by
   an earlier block's resolution).  Fix with `git rebase -i` on the short chain, never by editing `patches/`.
5. `git am -3` needs `GIT_EDITOR=true`; the strict apply cannot match a moved base (expected, COLD-START).

| step | what | result |
|---|---|---|
| A002 | `cmake --build build-rocm --target ggml-hip` (the port's TU) | `PASS` 4m12s |
| A025 | `llama-cli` + `llama-bench` link after the A009 fixup | `PASS` (see the fixup row: A009's `force_f16` was in the definition only) |
| A038 | `llama-cli` (op table + RPC patch version) | `PASS` 5m26s |
| A072 | `llama-cli` + `llama-bench` (quantize/llama-quant rewrite) | `PASS` 2m04s |
| A072 | `preserve.py --before 919794500 f584ff670 --after 30ec35ae2 rebase-261130/carry` | **`PASS`** — 261/365/13/154/484 names, 0 lost |
| A072 | a per-merge line-level check (a carry merge may only drop lines upstream itself dropped) | **`PASS`**, 72/72 merges, 0 lines lost |

Two findings raised for the maintainer (both deferred, neither blocks the ladder):

1. **`87f816e87` (A071) lands `LLAMA_MOE_AMAX_SKIP` and the `prec_src1 = BF16` policy** for
   `ffn_down_exps` on the `llm_arch_mmid_down_bf16()` families.  It is opt-in (the env var must be set), so the
   default path is untouched, but the merged delivery now carries an end-user-visible variable that neither
   `ENVIRONMENT.md` nor `DIAGNOSTIC.md` catalogue.  Owed at the re-cut (AGENTS rule 9); it is the *precursor* of
   D105's `09c141064` (ord 183), so the classifier belongs with that decision.
2. **`e412c6f46` (A009) leaves `cparams.fused_lid` inert-but-read**: upstream made the fused Lightning Indexer
   call unconditional in 9 model files while the delivery keeps the field and reads it at three sites
   (`llama-graph.cpp` x2, the inert probe).  Nothing can set it false in this tree (no env var, no CLI flag), so
   the `fused_lid == false` arm is unreachable — no defect, but the field is now a comment-only instrument.

---

### B1 — the re-cut, carried out (2026-11-30, hop 1, session 3)

`git checkout -B rebase-261130/recut 239242322`, then `git am -3` each block `0000…0017`, `0300`.
**TREE ORACLE OK on the first complete pass** — `HEAD^{tree}` = `ebe249334797e4e70370daaf1d7489196939b5b6` = `T`,
byte for byte, before any tuning of the attribution.  `check-block-closure.py` **0**.

**The stops, and what they were** (17 conflicted files; every one a union or a D101 renumber, none a choice):

| block | files that conflicted | what the resolution was |
|---|---|---|
| `0000` | `ggml-rpc.h`, `ggml.h`, `ggml.c`, `tests/CMakeLists.txt` | `ggml-rpc.h` is 0000's alone → taken from `T` (`RPC_PROTO_PATCH_VERSION` **12**, `GGML_OP_COUNT == 110`, both static_asserts).  `ggml.h`/`ggml.c`: `T` with the *later* blocks' deltas reversed out (0003/0007/0012 own lines there), which also lands this session's new content — `GGML_MAX_SRC` **12**, the three `GGML_FA_EXT_SRC_KQ_DERIVED_*` defines and the policy comment (D101).  `tests/CMakeLists.txt`: union (upstream's `test-quantize-target` beside the delivery's two spec tests) |
| `0001` | `ggml-cpu/ops.cpp` | union at the A073 seam: upstream's bias block kept, the delivery's mask-or-derived expression kept (they meet in one statement).  The *rest* of the file is `T` minus 0003/0007/0012's deltas |
| `0003` | `ops.cpp`, `mmvq.cu` | `mmvq.cu`: the delivery's `mmvq-rdna.cuh` table with upstream's RDNA1 device branch inside it; `ops.cpp`: the same union seam (0003's old hunk re-expressed the statement *without* upstream's bias — a no-op here) |
| `0004` | `src/llama-cparams.h` | plain union (4 delivery fields after upstream's `auto_fa`) |
| `0007` | `tests/test-backend-ops.cpp` | union: upstream's `g_min` per-case knob became the *default* of the delivery's parameter, `ggml_gated_delta_net(…, K, /*n_rs_batch=*/1)` beside upstream's view |
| `0012` | `llama-context.cpp`, `llama-graph.cpp`, `llama-graph.h`, `llama-model.cpp`, `llama-quant.cpp`, `qwen4exp.cpp` | `T` minus the later blocks' deltas for each file; the A009/A072 carry resolutions come with it (`fused_lid` inert-but-read, `layer_info`'s upstream `tname` reflow, which *retires* the delivery's `name_l` rename — the one `FILE-SET-RETIREMENTS.tsv` row this hop needed) |
| `0016` | `tools/server/server-context.cpp` | `T` whole (only 0016 touches it) = the A-merge's `std::min(n_batch_fill, n_batch_max)` prompt cap |
| `0300` | `ggml-backend-meta.cpp` | `T` whole (only 0300 and 0000 touch it, and 0000's hunks are elsewhere) |

**The method that made it mechanical** (`TRAPS.md` T-1's sibling, recorded so the next hop does not re-derive it):
for a file the current block shares with LATER blocks, the block's content is
`git show T:<file>` with `git diff <the block's old-chain commit> f584ff670 -- <file>` **reverse-applied**.  The
old-chain commit ids are recoverable from `git log f584ff670`, so no attribution has to be re-decided: the
reversal *is* the attribution, and a file only the current block touches reduces to "take it from `T`" (the
reverse patch is empty).  Every reversal was then audited by diffing the result against the block's own patch and
classifying each different line (two classes appeared: D101's slot renumbering, and the orphan-split below).

**The three things that are NOT in any patch, and had to be added** (they arrived on `carry` as merge
resolutions, so the r383 patch set has no home for them):

1. **block `0000`**: `GGML_MAX_SRC` 12, `GGML_FA_EXT_SRC_KQ_DERIVED_{CELL_POS,TOK_LO,TOK_HI}` = 8/9/10, the
   policy comment, the `static_assert`, `RPC_PROTO_PATCH_VERSION` 12, `GGML_OP_COUNT == 110` (D101).
2. **block `0003`**: `MMVQ_PARAMETERS_RDNA1` in `mmvq.cuh`'s enum **and** in the host-side selector, with
   upstream's device-side branch already in `mmvq.cu` (upstream `e3c3f666a`, `TRAPS.md` T-1).  The r383 chain
   never carried it — the carry merge added it — so without this the re-cut loses an upstream feature.
3. **block `0004`**: the derived kq-mask readers in `fattn-common.cuh`/`fattn.cu` must name their slots
   `GGML_FA_EXT_SRC_KQ_DERIVED_*`; the r383 patch has literals `src[6..8]` there, which after D101 would be
   **upstream's bias slots**.  Fixed by amending block `0004` (`git rebase -i`), never by editing the patch.

**The orphan-split rule (a real fact about the r383 chain, `INVARIANTS.md` `r384-wip`).**  The old chain splits
some multi-line constructs across blocks: block `0001` writes the *tail* of a declaration or statement and block
`0003` writes its *first* line (e.g. `static inline float kq_derived_mask_value(` and
`const float mv = mp ? slope*… :`).  Those early commits do not compile — which r332's "no per-block build
contract" tolerates — but a re-cut cannot preserve the split where upstream's new text sits *inside* the
construct (upstream's bias block lives between those two lines).  The rule: **the complete construct goes to the
earliest block that touches it**, and the later block's re-expression is a no-op resolved to `T`.  Verified by
the tree oracle and by every block's diffstat staying within 4 lines of the old chain's.

**H0 evidence.**  `~/bin/build-llama-rocm` (the `all` profile) builds the applied set green; `llama-cli`
same-seed greedy text runs clean on the dense 4B (`HIP_VISIBLE_DEVICES=0`, sha `b065f37593b3`) and the MoE
35B-A3B (`0,1` `-sm tensor`, sha `4ac3a523160f`); `check-gpu-faults.sh` clean on both logs; `validate-set.sh`
green; `preserve.py` PASS; closure 0.  **No gate is re-run at this hop and none is owed**: the re-cut tree is
`T` byte-for-byte, whose gate ladder was established at `A073` (FA op matrix 7581/7581, derived arm 34/34, KLD
0.000000, text arms) — this hop's claim is "the patch set reproduces `T` exactly", and that is what was measured.

## Hop 2 — B2/C2 (2026-11-30, hop 2, session 2): the re-cut at `d35dc4d9e`, and the artifacts

`T` = `2026bee3dfade8699d172edbbdf059d4e7772eeb` (= `rebase-261130/carry`'s tree, the `A079` union).
`P` = `d35dc4d9e` (tree `9b25f1aaa`).  **No tag, no push, no image: a hop is not a release.**

### B2 — the re-cut, carried out

`git checkout -B rebase-261130/recut d35dc4d9e`, then `git am -3` each block `0000…0017`, `0300`.
**TREE ORACLE OK on the first complete pass** — `HEAD^{tree}` = `2026bee3d…` = `T`, byte for byte;
`check-block-closure.py` **0**; **19 commits, none empty, and every block's file set is byte-identical to the r383
chain's** (74/90/3/51/312/18/18/137/18/4/16/17/162/9/25/3/97/7/11 — no file moved across a block boundary, which is
the direct check that the attribution did not shift).

The probe's prediction held: the stops are the `A079` seam, once per layer that touches it.

| block | files that conflicted | what the resolution was |
|---|---|---|
| `0000` | `ggml.h`, `ggml.c`, `ggml-vulkan-debug.cpp` | `T` with blocks `0003/0007/0012`'s deltas reversed out → one `ggml_gated_delta_net_impl(…, pend_*, K, n_rs_batch, keep)` behind **both** wrappers (`_ext(…, n_rs_batch, keep)`, `ggml_gated_delta_net(…, K, n_rs_batch)` not deprecated in this tree), op params `[0]=K [1]=n_pend [2]=keep [3]=n_rs_batch`; the Vulkan debug cloner clones whichever engine the op carries (`src[6] != nullptr`) — 0000 is the only block that touches that file, so it is taken from `T` |
| `0001` | `ggml-cuda.cu` | one 1854-line conflict, and it is the delivery's **moved-out fusion dispatcher**, not an upstream edit: `T` minus `0007/0010/0012`'s deltas, which is what gives the file `ggml_cuda_graph_evaluate_and_capture(…, ggml_cuda_graph * graph)` (the delivery's keyed cache) with the matchers left to `ggml-cuda-try-fuse.cu` |
| `0005` | `gated_delta_net.cu` | `T` minus `0007/0010/0012/0016`'s deltas.  **The two 3-way conflicts were both `A079`'s own resolution and both kept `T`'s text**: the `n_rs_batch` → op param `[3]` line, and `if (chunked_on && src_pend == nullptr)`.  Upstream's replay machinery lands here as its own content — `gdn_replay_args` + the build above the chunked dispatch, the `KDA × keep_rs × replay` launch matrix, and upstream's 41-line replay input-cpy capture (upstream's only edit to `ggml-cuda.cu`, ported into the TU `0010` moved `ggml_cuda_try_gdn_cache_fusion` to) |
| `0007` | `tests/test-backend-ops.cpp` | `T` minus `0010/0011/0012`'s deltas — the restored GDN classes (`K`, `op_desc`, `run_whole_graph`, `max_nmse_err`) stay here, and upstream's six `K == 1` fused-cache shapes sit beside the delivery's `K > 1` ones |
| `0012` | `gated_delta_net.cu`, `llama-context.cpp`, `llama-cparams.h`, `llama-graph.{cpp,h}`, `llama-memory-{hybrid-idx,hybrid-iswa,hybrid,recurrent}.{cpp,h}`, `llama-model.cpp`, `models/delta-net-base.cpp`, `models/qwen4exp.cpp` (15) | `T` minus `0013…0300`'s deltas where they exist (`llama-cparams.h`, `llama-graph.cpp/h`, `llama-memory-recurrent.*`, `delta-net-base.cpp` are 0012's alone → taken from `T` whole).  This is the signature-threading layer: `n_rs_batch` **and** `rs_replay` through `cparams` → the five memory ctors → the four `llama-model.cpp` call sites → `llama-graph`, `s_copy_extra` beside `rep_n`/`rep_cols`, the `rs_max` swap under `if (!rs_replay)`, and the `LLAMA_RS_REPLAY` arm (`DIAGNOSTIC.md` §35) read **once** as a value |
| `0016` | `tools/server/server-slot-sched.cpp` | 0016 is the only block that touches it → taken from `T` whole (`std::min(n_batch_fill, n_batch_max)`) |
| `0300` | — | applied cleanly (`ggml-backend-meta.cpp`'s hunks are elsewhere) |
| `0002/0003/0004/0006/0008…0011/0013/0014/0015/0017` | — | applied cleanly (this hop's upstream delta does not reach their regions the way hop 1's `239242322` did) |

**Method note (measured, `INVARIANTS.md` `r384-wip`).**  The reversal must be `git apply -R --3way`, **not**
`patch -R`: on `gated_delta_net.cu` a fuzzy `patch -R` applied hunks up to **155 lines** from their context and
silently deleted delivery lines (half a function signature, a `const bool` its `return 0` read).  The 3-way form
leaves a conflict block exactly where `T` really diverged, and "keep ours" is the carry resolution.  The two
conflicts it reported on that file are the only two, and both are `A079`'s.

**Per-block diffstat vs the r383 chain** (the check that a hunk was not swallowed): every block's *insertions* moved
only where the union's content landed — `0000` +68, `0005` +57, `0007` +79, `0012` +118, `0016` +3 — and no block's
*file count* moved at all.  Deletions differ per block because the base moved (`P` ≠ `919794500`), which is
expected and is why the file set is the readable comparison, not the deletion count.

### C2 — the artifacts, the release metadata and the guard

* `optional/0100` and `optional/0101` re-cut onto the **new** default tree (each on its own branch off the recut tip,
  `make-patches.sh --optional` requires `parent == tip`): `0100` alone → `5f75ff0c4`, `0101` alone → `07735b9c7`,
  cumulative (numeric order) → `513dde306`.  All three applied **cleanly**, no conflict.
* `make-patches.sh ~/llama.cpp d35dc4d9e <recut> --optional 0100=<rev>:two-lane-prefill --optional
  0101=<rev>:mixed-kv` → 18 official + 1 temporary = 19 default patches, both optional artifacts.
* `.tip` = **`7f4b20cca`** — `apply-all.sh`'s product on a throw-away clone at `d35dc4d9e`, **reproduced twice**
  (identical tip and tree both runs), which is the `AGENTS.md` trap-(a) rule: the recut chain's own tip
  (`aa463c85b`) carries the same tree but is *not* the recorded value.
* `release.json` = **`v18-d35dc4d9e-r385`**, base `d35dc4d9e`, base tree `9b25f1aaa`, tip `7f4b20cca`, tree
  `2026bee3d`, optional trees `5f75ff0c4`/`07735b9c7`, `optional_tree` `513dde306` (D110: the revision advances
  per hop).
* `scripts/validate-set.sh` **green**: fresh tarball, strict `git am`, both optional artifacts alone **and** in
  numeric order, Windows lint, credit register (43 rows, 0 debt), closure **0**, system-header closure.
* `preserve.py --before 919794500 f584ff670 --after d35dc4d9e rebase-261130/recut` **PASS**, 0 lost: 261 FA
  instances, 365 files, 13 CLI options, `#define`s **154 → 158** (+4: the D101 slot defines), env names **484 →
  485** (+1: `LLAMA_RS_REPLAY`).
* `check-rung-file-sets.py` (against the newest tag, `v18-919794500-r383`): **0 unexplained, 0 lost, 0 gone, 0
  shrunk**, 1 decision row (hop 1's `src/llama-quant.cpp` retirement), **5 new** — hop 2's own additions, which is
  the expected reading inside a hop.

### The climb's three findings (for the maintainer, not for the commit messages)

**F-1 · Vulkan claimed a `K > 1` GDN it cannot serve (pre-existing, shipped since r383).**  `supports_op` for
`GGML_OP_GATED_DELTA_NET` never looked at op param [0] (the delivery's snapshot count), while the Vulkan kernel
writes ONE final state — so a `K > 1` op, the delivery's LIVE rollback form, would have returned slots that were
never written and a rollback would have restored garbage.  Fixed inside A107 (a `K != 1 → false` predicate, so the
scheduler places the op on the CPU); the *validation* on a Vulkan box is owed (register above).  This is the
`GREEDY-PURITY.md` §20 class — a backend claiming an op shape it does not implement — found by reviewing an
unrelated Vulkan merge, which is the argument for reading the hunks a *clean* merge wrote.

**RESOLVED at r418 (2026-12-03): the diagnosis was wrong and the gate is retired.**  This backend's GDN shaders are
byte-identical to `origin/master`'s and `gated_delta_net.comp` writes every snapshot slot; the ONE-state kernels are
the `_cm`/`_cm2` chunked ones, which the launcher reaches only at `K == 1` — the mis-read was of that path.
Measured on gfx1201/radv: `test-backend-ops -o GATED_DELTA_NET` is 110 PASS + 6 `not supported` with the gate and
**116/116 PASS, 0 refused** without it, and since r417 the delivery emits no `K > 1` GDN op at all.  The gate, its
comment and the `n_rs_batch` argument the r417 deletion left in the Vulkan debug cloner were removed
(`INVARIANTS.md` r418, `WORKLOG.md` 261203.010); no ROCm code moved.

**F-2 · Two of the three resolutions that broke the build were MINE, and only the whole-set build found them.**  A106's
`rope.cu` resolution kept the delivery's conflicted region but left upstream's text *after* the conflict markers (the
markers only cover the differing lines; the shared-looking tail was upstream's), and A131's `test-alloc.cpp` union
left the delivery's `test_glu_inplace` unclosed because its final brace sat in that same tail.  Both compiled-clean
in isolation and broke the set.  The lesson for the *method* (not just this hop): **build the set after every union
that touches a function the delivery restructured**, and never trust "no markers left" as "the resolution is
complete" — a region kept from `ours` must be checked to its closing brace.  Recorded in `INVARIANTS.md` (`r385`).

**F-3 · A cosmetic history defect, left in place.**  The A114 merge commit carries the A106 subject: an
`git commit --amend -F` was run when `HEAD` was the *newest* merge (A114), not the A106 merge it was meant for.  The
tree is correct; only `git log`'s line is wrong.  Rewriting 16 merge commits to fix a subject is a worse trade than
recording it here, and this table is the ladder's record of truth — so it is recorded, not fixed.

### What is owed from here

Nothing new.  The re-cut changed **no tree content**, so no gate is re-run: the ladder established on `T` at
`A079` (same-seed text identical pre/post merge `50f9531775ec`; `GATED_DELTA_NET` 111/111 +
`GATED_DELTA_NET_CACHE_FUSION` OK; `gate-spec-gdn-split.sh`, `gate-ckpt-reuse.sh`,
`gate-prefill-logits.sh` KLD 0.000000 and `check-gpu-faults.sh` all PASS) still describes it.  This hop's claim is
"the patch set reproduces `T` exactly at the new base", and that is what was measured.  The `all` build is the only
H0 owed (T-11: build after the commit) and it is green.

---

## Carried-forward obligations register (a row here is a `TODO.md` debtor)

| what | why owed | owner |
|---|---|---|
| the `FLASH_ATTN_EXT` 134-shape op-level A/B of any loader change (T-30) | cannot be inferred from a gate | each hop that touches `fattn-*` |
| GQA-6 fold validation on **gfx1100** (`gate-gqa6-fold.sh` firing arm) | RDNA3_0 only; gfx1201 proves only the refusal | campaign end, or the remote box |
| RDNA2 / gfx1036 arms | no hardware attached | campaign end |
| `0300`'s disposition | a block decision (D108) | the maintainer, at the last hop |
| `LLAMA_MOE_AMAX_SKIP` in `ENVIRONMENT.md`/`DIAGNOSTIC.md` (AGENTS rule 9) | carried in by A071 (`87f816e87`) and still uncatalogued; the classifier belongs with D105 (ord 183) | the D105 hop |
| **the `pipeline_parallel` graph-reuse synchronize** (`process_ubatch`'s reuse path) | kept at D103's resolution — the delivery's async-input ring orders uploads against the *next* graph, not against the previous compute's reads of the destination, so removing the bracket is an unmeasured correctness change.  Retiring it owes: `GGML_CUDA_ASYNC_INPUT=0` as the control, N repeats of a `-sm layer` 3-device shape at `-ub 1`/`-ub 8` reading one text start-to-start | the hop that measures it |
| **upstream 922cff91e's block-size ladder** in the fused `RMS_NORM + MUL + ROPE` kernel (`WARP_SIZE`/`2*WARP`/256/1024 plus the `supports_mrope` compile-out) | not taken at A106: it is a launch-config change to a measured fast path and the fused path has no op-level instrument.  The A/B is owed before it can land: a `test-backend-ops`-shaped op-level read is not available, so it needs a kernel census/VGPR read on the delivery's shapes | the hop that next touches `rope.cu` |
| **Vulkan's GDN `K > 1` claim** (finding F-1) | **CLOSED at r418** — refuted, not gated: the backend writes every snapshot slot (upstream's shader), `test-backend-ops -o GATED_DELTA_NET` reads 116/116 on gfx1201/radv with the A107 gate deleted (6 `not supported` with it), and the live rollback path (`n_rs_seq` 0 vs 4 on qwen35) reads one text per backend with `rs_replay = true`.  The gate was removed with the r417 dead `n_rs_batch` cloner call (`INVARIANTS.md` r418) | done (r418) |


---

## Hop 3 — from `0e4e925e8` (A196) toward `D106` (ord 221)

Ladder position before the hop: `6aad4c7ef`; `carry` = `1d60b5681` (tree `b4d88d65d`).

| hop | step | upstream | what | files | preserved | gates | notes |
|---|---|---|---|---|---|---|---|
| 3 | A196 | `0e4e925e8` | CUDA: fuse the Inkling 2 short conv, depth mix, loop controller, L2 clip and situ chains (#33060) | 7 (+1520/-1) | `PASS` | **H0** (whole set + text) + the new op cases + `MUL_MAT_FUSION` + `check-shlib-symbols.sh` | **PORT (TRAPS T-45: the arms belong in block 10's dispatcher, the file upstream put them in is not carried).**  Six conflicted/auto-merged seams, one resolution each: **`fusion.cu` (+608) is NOT carried** (`git rm -f`; a second dispatcher compiles and is the failure mode T-45 names) -- `ggml_cuda_tensors_overlap`, `ggml_cuda_can_bcast_to` and the six matchers (`l2_clip`, `situ`, `depth_mix`, `loop_ctrl`, `short_conv`, `inkling2`) are re-homed into `ggml-cuda-try-fuse.cu` **byte-identical to upstream's text** (602 lines + the include + the 5 hook lines = 607, verified by diffing the extracted block against upstream's added lines), and the hook goes at the top of `ggml_cuda_try_fuse` -- behind the delivery's ordering-critical early-outs (`ggml_cuda_fusion_disabled`, `ggml_cuda_cache_blocks_fusion`, `ggml_cuda_mwr_fold_mark`, the GDN norm skip/gate/pending window) and ahead of the general matcher chain, which is the position upstream gives it relative to its own (the delivery's `cont_gate_q8_1` arm is the first one after it).  **`inkling2.cu` (396)/`inkling2.cuh` (55) as upstream**, and the CMake `file(GLOB "*.cu")` picks the new TU up (verified in the build log: `Building HIP object .../inkling2.cu.o`).  **`norm.cu` (+113)/`norm.cuh` (+4) as upstream, resolved as UNION**: the delivery's `l2_norm_pair` kernel+launcher and upstream's `l2_clip` block land in the same region, so the delivery's function is **closed explicitly** (its last two braces were inside the shared tail, r385 item 2) and upstream's `l2_clip_f32_cuda`/`ggml_cuda_op_l2_clip` follow it; the diff against the delivery's file is **+113/-0**, i.e. no delivery norm line moved, and both l2 arms stay.  **`src/models/inkling2.cpp` (+12/-1)** merged additively (the conv-op ordering; A160's attention call untouched).  **`tests/test-backend-ops.cpp` (+332/-0)** auto-merged as a clean UNION -- a pure addition, nothing the delivery owns removed (A173's precedent), and the 5 new whole-graph classes land beside the delivery's cases.  **Delivery invariants on the new arms, read to the closing brace:** every arm calls `ggml_can_fuse`/`ggml_can_fuse_subgraph[_ext]` (the exactly-one-reader / no-view / no-output-flag rule -- `ggml-impl.h`'s `ggml_node_has_n_uses`, so the issue-#331 reader-count class is upstream's own rule here) **and** `ggml_cuda_check_fusion_memory_ranges`; the short-conv arm additionally checks `ggml_node_get_use_count` for its slot-order chain (the CAST's own `src[1]` case included); the two arms that write in place (`l2_clip`'s `dst` over `x`, `short_conv`'s `cur`/state) are guarded by an **allocation-size** overlap test (`ggml_cuda_tensors_overlap`, the same `ggml_backend_buft_get_alloc_size` basis as the delivery's fusion-range check -- r385 item 1 read to `return 0`).  **Measured:** whole-set build green (`~/bin/build-llama-rocm`, `all`); `test-backend-ops` on ROCm0 -- `L2_NORM` OK, `L2_CLIP` **16/16**, `SITU` **4/4**, `SHORT_CONV` **70/70**, `DEPTH_MIX` **22/22**, `LOOP_CTRL` **4/4**, `MUL_MAT_FUSION` OK; **non-vacuity proved by a temporary probe** (one `fprintf` before each of the five `ggml_cuda_op_*` calls: 16/4/70/22/4 fires, exactly one per registered case, i.e. every arm really ran -- then the probe was removed and the TU rebuilt, T-10); `check-shlib-symbols.sh` **29/29**; **H0 text arms unchanged -- `1c5d32ac537d` (4B Q8_0, 1 GPU, `-sm layer`) and `627b2ebd7792` (35B-A3B Q8_0, `-ncmoe 24`, 2 GPUs, `-sm layer`), which is the preemption check** (no delivery fusion lost a match to the new arms); `preserve.py` **PASS** (0 lost, 0 renamed; instances 13697/13697, files 1949, `#define`s 162, options 13, env **483/483** -- the T-44 phantom does not appear here, both sides read 483); `check-gpu-faults.sh` clean on both text logs.  Lands as **`75e935431`**, tree `3b132c7d8`; `carry` moved |
| 3 | A197 | `fa9f928f2` | ui: move the demo harness to ui/lib/demo and render videos on the Llama brand (#33125) | 29 | `PASS` | — | clean (UI) |
| 3 | A198 | `0ac39e470` | ui: NVFP4 as 4-bit in Discover, model details inside Search (#33120) | 10 | `PASS` | — | clean (UI) |
| 3 | A199 | `5d7bb89f4` | ui: fix the phone model sheet's search field and reasoning row (#33144) | 9 | `PASS` | — | clean (UI) |
| 3 | A200 | `e630f7872` | ui: install the demo harness before the app's type check in CI (#33145) | 1 | `PASS` | — | clean (CI yaml) |
| 3 | A201 | `98cc730cc` | tests : relax the DEPTH_MIX tolerance to the mul_mat one (#33141) | 1 | `PASS` | — | clean -- the 4 added lines are `max_nmse_err()` on `test_depth_mix`, which A196 had just landed verbatim, so the hunk applied with no overlap |
| 3 | A202 | `6d54465e9` | ci: relax spec dec acceptance length floor (#33127) | 1 | `PASS` | — | clean (server unit test) |
| 3 | A203 | `47d6192fc` | opencl: add MoE int8 bin kernel host side changes for Adreno A850 (#33069) | 1 (+366/-0) | `PASS` | — | clean (ggml-opencl, additive) |
| 3 | A204 | `2a335259c` | ggml/CUDA+HIP: Flash Attention with indexed bias (#33063) | 11 (+248/-128) | `PASS` | **H1** (the full `FLASH_ATTN_EXT` matrix + `gate-prefill-logits.sh`) + H0 + `MUL_MAT_FUSION` + `check-shlib-symbols.sh` | **PORT (upstream's indexed bias re-homed onto the delivery's FA stack; nothing of the delivery's removed).**  Five conflicted files, `ggml-cpu`/`ggml-impl.h`/`ggml.c` plus `tests/test-backend-ops.cpp` auto-merged additively (the CPU validator and its two call sites are upstream's whole).  *Signatures:* every FA kernel keeps **all** of the delivery's operands (Q_h2, `kq_blocks`, kv_rows, the derived mask, the native-K/V selectors, the KV-chunk partial contract + `kv_start`) and appends `const fattn_indexed_bias bias` -- T-6's append rule, so no existing operand moved; `fattn_kernel_t` gains it, so the padded GQA-6 fold (block 05's deliberate copy) carries the parameter and ignores it, and its reference instantiation pins `bias=false, rows=false` (the unfolded geometry it reproduces).  *Tile kernel:* `iter`/`iter_KQ` take upstream's `indexed_bias` (the KQ bias term) **and** `use_kv_rows` (the loader's row-list flag -- the loader slot must stay identity for the delivery's paths); the mask+bias term lands **at the delivery's own mask site**, so it is applied exactly once (r385 item 1: the merged tail would otherwise have applied it twice); the epilogue takes `fattn_normalize` inside the delivery's `kv_partial_meta` structure (a partial stays unnormalized by design), and the two stream-K fixups likewise in their non-partial arm.  *Native arm:* kept for a biased op -- the arm is the instance's compile-time type, which is also what derives `need_f16`, so a biased q8_0/bf16-cache op keeps the measured native read and the bias is applied at the KQ level (my first cut forced F16 staging and fought that contract; it wrote past a scratch the alloc size had not reserved -- the same class as the 7581-case sentinel clobber the delivery's own comment records).  *Launcher:* keeps the delivery's `launch_fattn` call form (native capabilities, `q_h2`, the RDNA2 pin) and takes upstream's width gate (`max_cols`), which also restores `94a1e4b72`'s **CDNA-only** `!(amd_mfma_available(cc) && ncols2 == 1)` guard on the 64-column tile that this tree had lost (inert on RDNA -- `amd_mfma_available` is false there -- and behaviour-neutral for the non-biased path, where `max_cols == 64`).  *Loaders:* the two **bf16** tile-load arms gain the row-list indirection the half2 arm already had (`if constexpr (KV_indirection)` row index; compile-time false for every pre-existing use, so their generated code is unchanged) because upstream's biased dispatch instantiates the rows form for every compiled pair.  *Metrics:* the 22 delivery FA kernel names in `gcn-cdna-metrics.py` are **unioned** with upstream's re-mangled ones (an exact-match ignore set, so a stale entry is inert).  **Two defects found and one of them fixed inside the hop:** (1) the KV-chunked launch site in `launch_fattn` (wip/fa-stage-chunking, MMA-prefill only) needed the 48th argument -- `fattn_indexed_bias{}`; (2) **the native q8_0/q4_0 tile arm reads NaN for a *biased* op** (hs=128, nh=2, gqa=3, kv=768, nb=7, n_stream=2, sinks=1, exact-size K/V) -- the bias term was excluded first (ignoring it kept the NaN) and `GGML_CUDA_FA_KV_NATIVE=0`, which selects the f16 pair, read the CPU result.  Fix (the `fixups` row below): a biased op takes the **F16-staged tile pair** (`ggml_cuda_fattn_tile_type_op`), which is upstream's own configuration for a biased op and leaves every non-biased native read untouched; the native win for a biased op is owed to the native arm (`TODO` #404).  **Measured after the fixup:** `FLASH_ATTN_EXT` **7666 OK / 0 FAIL** on ROCm0 (the 2392 "not supported" are the kv_rows+bias cases the chooser refuses -- see the refusal below -- and the shapes no type pair compiles); `gate-prefill-logits.sh` **mean KLD -0.000000 / same-top-p 100.000 %** (35B-A3B Q8_0, 3 devices, `-sm tensor`); H0 text arms **`1c5d32ac537d`** / **`627b2ebd7792`** unchanged; `check-shlib-symbols.sh` **29/29**; `MUL_MAT_FUSION` OK; `preserve.py` **PASS** (0 lost, 0 renamed, 4 added files).  Lands as **`4ce6c71bf`**, fixup **`7b0d8a47a`**, tree `e42dd912c`; `carry` moved |
| 3 | fixups | `7b0d8a47a` | A204: the biased op takes the F16-staged tile pair, and the KV-chunked launch site's 48th argument | 4 | `PASS` | **H1** (the FA matrix + the prefill KLD) + H0 | The two defects the FA matrix found (the A204 row characterises both).  `ggml_cuda_fattn_tile_type_op(K, V, cc, has_indexed_bias)` is the one selection function, used by the **dispatcher** (`fattn-tile.cu`) and by the node's **scratch sizing** (`fattn.cu`), so the pair, `need_f16_K/V` and the reserved scratch cannot disagree (TODO 71's rule, and the reason the first cut faulted).  A biased op now stages both operands to F16, applies the bias at the KQ level, and the native q8_0/q4_0/bf16 tile read keeps its win on every non-biased shape.  `fattn-common.cuh`: the KV-chunked launch (MMA-prefill only) passes `fattn_indexed_bias{}` -- a chunked launch is never a biased op (the chooser sends a biased op to the tile/vec family) and the MMA kernel ignores it.  **Journal note:** the three kernel page faults in this session's window (16:27:43-16:28:15) are the pre-fixup aborted FA runs used to characterise the defect; nothing after them faults, and `check-gpu-faults.sh` reads the gate's own window clean |
| 3 | A205 | `e8d7128fe` | ui: type /cwd and other slash commands anywhere in the chat input (#33070) | 31 | `PASS` | — | clean (UI) |
| 3 | A206 | `492d23cc9` | bailingmoe3 : fuse ssm_conv + silu and remove redundant copies (#33081) | 1 | `PASS` | — | clean (a model file the delivery does not carry a variant of) |
| 3 | A207 | `e087c6c4e` | hip : fix bf16 MFMA operand vector type for CDNA (#33086) | 1 | `PASS` | — | clean (`mma.cuh`, CDNA-only operand type; RDNA never instantiates it) |
| 3 | A208 | `9fa7a33cb` | opencl: add multi token f32 GEMV for spec verify (#33098) | 2 | `PASS` | — | clean (ggml-opencl) |
| 3 | A209 | `a07831a00` | sycl: route BMG D=256 single-query decode to the FA vector kernel (#30606) | 5 | `PASS` | — | clean (SYCL) |
| 3 | A210 | `e0b9fd7d7` | ggml-openvino: CI op-test fixes and NPU improvements (#33088) | 7 | `PASS` | — | clean (openvino) |
| 3 | A211 | `ed2153e70` | sycl: dequantize reordered q6_K in f32 like the canonical kernel (#32726) | 1 | `PASS` | — | clean (SYCL) |
| 3 | A212 | `f89a243d5` | vulkan: add FA compact bias support for Inkling 2 Mini (#32898) | 12 (+337/-45) | `PASS` | read-only (no Vulkan build on this box; Vulkan is out of the delivery's validation scope) | **CLEAN merge, read hunk by hunk.**  `git` merged all 12 files without a conflict, and the union is the one the direction rule wants: upstream's compact-bias support in the shaders/`vk_fa_pipeline_state` **plus** the delivery's own Vulkan edits untouched (the `stage_*` NULL initialisers in `ggml_backend_vk_interface` and the GDN `op param 0 != 1` refusal, both verified present after the merge).  Upstream's new `supports_op` arm keeps the delivery's `op->src[5] != nullptr` refusal for a rows op and only refuses an indexed bias whose tensors exceed `UINT32_MAX` -- i.e. Vulkan now *accepts* the biased op rather than declining it, which is upstream's intent and does not touch an AMD path.  A shader-level semantic error cannot be caught here (no Vulkan target in `build-rocm`); the merge is a text union of disjoint regions and is recorded as such |
| 3 | A213 | `ca123ba76` | hex-hmx: fix accuracy issues in act and weight scaling, drop w8a8+f16 hybrid mode (#33166) | 6 | `PASS` | — | clean (hexagon) |
| 3 | A214 | `00d5c142c` | ui: share conversations to Hugging Face datasets as agent traces (#32608) | 20 | `PASS` | — | clean (UI) |
| 3 | A215 | `f351f415d` | metal : check all fused nodes for concurrency (#33175) | 2 | `PASS` | — | clean (metal + `tests/fusion/MTL.csv`) |
| 3 | A216 | `69812f63c` | llama : remove unused llm_tensor enums (#33179) | 1 | `PASS` | — | clean (`src/llama-arch.h`, two enum rows) |
| 3 | A217 | `e7ec6361d` | moe-cache : support experts selected on another backend (#33133) | 1 | `PASS` | H0 | **CLEAN merge, delivery file** (`src/llama-moe-cache.cpp`).  Upstream relaxes the delivery-era `GGML_ASSERT(sel->op == GGML_OP_RESHAPE)` to "the ids may be a scheduler copy" and takes `n_used` from `build_lookup` (`layers[il].n_used`) with `n_tokens = ggml_nelements(sel)/n_used` derived from it: a capability addition (a lookup whose ids were copied by the scheduler, e.g. inkling2_loop), and the delivery's `lru.plan` call keeps its shape.  No delivery invariant is documented on the RESHAPE form (`INVARIANTS.md`/`MANIFESTS.md` carry none), and both H0 arms reproduce |
| 3 | A218 | `2a8bf0f59` | cuda : fix NVFP4 MMQ y_scale over-read in the stream-k fixup (#33136) | 2 | `PASS` | — | clean (`mmq.cu` two lines + a test row; an over-read fix) |
| 3 | A219 | `7b74cb92d` | graph : read recurrent states in place instead of copying (#28841) (#30139) | 9 (+141/-12) | n/a | **STOP** | **STOP — D111 (OPEN).**  The merge resolves in one place and builds: `llm_graph_context::build_rs`'s call gains upstream's `in_place, from_cache` and the delivery's `s_copy_extra` rollback-planes block stays verbatim.  But the 35B-A3B (GDN hybrid + MoE) H0 arm **regresses from `627b2ebd7792` (89 chars, coherent) to `4299d0132d2d` (67 chars, degenerate -- "Here" repeated)**, bisected at this hop (the A218 carry rebuilds to `627b2ebd7792`), while the 4B dense arm is unchanged.  The delivery's GDN `-> cpy` cache fusion is **excluded** (`GGML_CUDA_DISABLE_GDN_CPY=1` reads the same text), and `get_rs_in_place()` already refuses the in-place read on every snapshot/`rs_z`/extra-state/moved-cell shape, so the corrupt case is the plain path.  **The ladder is stopped here:** `carry` is reset to `0ff50c854` (the A218 merge, rebuilt and green: `1c5d32ac537d` / `627b2ebd7792`), and this attempt is preserved on **`rebase-261130/a219-try`** = `8ec4700e2`.  Nothing is half-merged.  The three candidate resolutions are in `DECISIONS.md` D111 |

**`A219` follow-up (same session, after the maintainer chose option (b) — "fix it properly"): the mechanism is NOT the chunked-GDN kernel.**  Four candidate mechanisms were measured and **excluded**, so `D111` now records evidence rather than suspects: `GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_GDN_CHUNKED_BF16=0` and `LLAMA_RS_REPLAY=1` all still read `4299d0132d2d` (and `GGML_CUDA_DISABLE_GDN_CPY=1` was excluded first), so an RWKV-style read-then-write guard in the chunked kernel would fix nothing; forcing `in_place = false` in `build_rs` ABORTS (it exercises a path that never existed before the hop -- `from_cache` + `!in_place` inserts a move cpy and hands the readers a cache view); restoring the pre-hop reader under `!in_place` still moves the text, so the reader choice is not it; and default-initialising `rs_in_place`/`s_copy_rows` with a null-safe `state_copy` fallback also still moves it, so it is not an uninitialised-field (r385 item 3) defect either.  What is left is `A219`'s **graph-reuse integration** (the five `can_reuse` conditions that now compare `inp->rs_in_place` against a live `get_rs_in_place()`) plus its `build_rs_inp_impl`/`build_rs` restructure against the delivery's hybrid builder and snapshot engine -- i.e. option (b) is a focused *port* of the hop's integration, not a kernel guard, and it is the work `D111` now scopes.  The branch is left exactly as the stop row records it (`carry` = `0ff50c854`, rebuilt green; the attempt on `rebase-261130/a219-try`), and `carry` additionally takes one delivery-file hardening (`A217`'s follow-up, row below).
| 3 | fixups | `668a8aee6` | `A217` integration hardening: cross-check the recorded `n_used` against the lookup's RESHAPE | 1 | `PASS` | H0 | Upstream #33133 took `n_used` from `build_lookup` and dropped the `GGML_ASSERT(sel->op == GGML_OP_RESHAPE)`.  Two guarantees went with it -- the ids' **[n_used, n_tokens] layout pin** (the new form accepts any total and derives `n_tokens` by division) and the **pairing of a build-time per-layer record with the tensor the callback reads at execution time**.  The hardening cross-checks both whenever the tensor still IS the RESHAPE `build_lookup` made (`sel->src[0]->ne[0] == n_used && sel->src[0]->ne[1] == n_tokens`), which is upstream's non-copy case; a scheduler copy is unaffected and every shape the old assertion accepted passes.  An assert is the only new code.  Measured: build green, both H0 arms reproduce (`627b2ebd7792` with `MOE_EXPERT_HEATMAP=load` pinned) |
**`A219` follow-up (session 8, D111 option (b) landed — the mechanism is the GDN conv fold's *eligibility*, not a kernel).**  The hop is carried as **`c62cbb381`** on top of the preserved attempt (`8ec4700e2` = A219 + the A217 hardening re-applied).  The regression was isolated instrument-first, with a temporary `LLAMA_RS_IN_PLACE` mode selector on `build_rs` (0 = the pre-hop gathered reader, 1 = `from_cache` + move cpy, 2 = the A219 default; the same selector is the arm the row below keeps):

| probe | reading | conclusion |
|---|---|---|
| mode 0 / mode 2 on the 35B-A3B H0 arm | `627b2ebd7792` / `4299d0132d2d` | the delta **is** the in-place reader.  D111's "restoring the pre-hop reader still moves the text" was a **false negative**: that restore left `state_copy = inp->s_copy_rows`, which is zero-length while `rs_in_place` is true, so it read a 0-row gather |
| mode 1 (`from_cache` + move cpy) | ABORT | `s_copy_rows` empty + a move cpy of `n_seqs` rows from a 0-row gather — the abort the D111 session saw, not a code path |
| in place for the **conv** state only (`cache_r_l*`) | `4299d0132d2d` | **the conv-state read** (`build_conv_state`), not `build_recurrent_attn` |
| in place for the **ssm** state only (`cache_s_l*`) | `627b2ebd7792` | the GDN op's own state read is clean (its store is expanded after the read, so it already honours upstream's rule) |
| `GGML_CUDA_DISABLE_CONV_FUSION=1` / `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` | `627b2ebd7792` | the delivery's **GDN conv fold** (`gdn-conv.cu`) at `T < 256`, not the chunked kernel, the replay engine, the GDN cpy fusion or the cpy-batch fusion (`GGML_CUDA_DISABLE_SSM_PRESCAN/SSM_CONV_IN/FUSE_CPY_BATCH` all still read the wrong text) |
| `GGML_CUDA_CONV_DEBUG=1` | `snap=0` in the in-place arm, `snap=1` before the hop, 178 fusions in both | the fold **declined only the snapshot leg**: `gdn_conv_snap_safe` refuses a destination that overlaps the state, and in place the destination *is* the state row |

**The defect.**  A half-folded conv: the CONCAT is folded into the conv kernel (`return 1`, so the concat never materializes the state columns) while the snapshot CPY stays in the graph.  That CPY writes the conv-state row — which in place is also what the conv reads — and it sits **between** the read and the conv, so the conv reads the state the store has already replaced.  Forwarding `in_place=false` never left the topology: the store and the read are one row either way.  Upstream's `build_rs` contract already names the rule ("expand every reader of the returned tensor before the store into `s`"); the fold is the one reader that cannot satisfy it by node order, so it has to take the store itself — which its kernel already does (each thread reads its channel's three taps into `sr[3]` *before* it writes the write-back).

**The fix (in the fold's own predicates, `gdn-conv.cu`):** `gdn_conv_snap_safe` now *accepts* the destination that IS the state row (same `data`, same extent, both contiguous) and still refuses every other overlap; and `gdn_conv_check` declines the **whole** match when the fold is not taken and a destination is the state row, so the `GGML_CUDA_DISABLE_GDN_CONV_SNAP=1` diagnostic arm and any refused shape fall back to the chain, which materializes the CONCAT before the store.  The chain, the fold, the norm fold and the fusion-off arm now all read `627b2ebd7792` on the H0 arm.
| 3 | fixups | `c62cbb381` | `A219` integration: the GDN conv fold takes the in-place state write-back | 1 | `PASS` | **H0** (35B-A3B `-sm layer` 2 GPU and 3-GPU `-sm tensor`; 4B 1 GPU and 3 GPU) + the four fold arms + `GATED_DELTA_NET` 112/112 + `GATED_DELTA_NET_CACHE_FUSION` 17/17 + `gate-prefill-logits.sh` mean KLD **-0.000000** / same-top-p **100.000 %** (35B-A3B, 3 devices, `-sm tensor`, the recorded base) + `check-shlib-symbols.sh` **29/29** + `check-gpu-faults.sh` clean + `preserve.py` **PASS** (0 lost, 0 renamed; the 876 unreachable tile instances are the pre-existing dead weight `TODO` #403 owns) | The two predicates the row above describes, plus the file header's note.  Measured: H0 35B-A3B **`627b2ebd7792`** and 4B **`1c5d32ac537d`** on both splits; the diagnostic arms (`GGML_CUDA_DISABLE_GDN_CONV_SNAP=1`, `GGML_CUDA_FUSE_GDN_CONV_NORM=0`, `GGML_CUDA_DISABLE_CONV_FUSION=1`) each read `627b2ebd7792` where three of the four read the degenerate text before the fix; the census proves the fold really fires in place (`snap=1`, `dst == state`, `ne` 24576 both).  No kernel is touched, so the held A/B is a predicate one: the fold is what the delivery already measured as bit-identical to the chain |\n
| 3 | A220 | `15fcfc735` | convert : preserve pooler for BertForSequenceClassification (#33122) | 1 (+25/-1) | `PASS` | **H0** (build + both text arms) | clean (`conversion/bert.py`; a converter script the delivery does not carry a variant of -- additive, nothing to reconcile).  `carry` moved to **`41807503c`**, tree `e81739dc8`; `preserve.py` **PASS** (0 lost, 0 renamed); both H0 arms reproduce (`1c5d32ac537d` / `627b2ebd7792`) |
| 3 | A221 | `a38695013` | ggml : support quant scales for fp8 and nvfp4 (#28898) | 42 (+1091/-636) | `PASS` | **H0** (both arms) + `MUL_MAT` 2876/2876 + `MUL_MAT_ID` 1097/1097 + `MUL_MAT_FUSION` **1614/1614** (incl. the new `with_lane_scale=1` rows) + `GATED_DELTA_NET` 112/112 + `_CACHE_FUSION` 17/17 + `gate-prefill-logits.sh` KLD -0.000000 / top-p 100.000 % + `check-shlib-symbols.sh` 29/29 + `preserve.py` **PASS** + `check-gpu-faults.sh` clean | **PORT (D106, the correctness-first ruling; landed as `e1e307c98`, tree `9234af422`).**  Upstream moves the weight scale from a `MUL` node after a matmul to an **operand** (`ggml_mul_mat_ext`; `ggml_get_src_scale()` = `src[2+i]` dense / `src[3+i]` id), adds activation scales, `TENSOR_NO_SCALE`/`needs_scale`, the meta split and an fp8 GEMM, and applies the scale as a **post-pass on the output** (`mul_mat_scale_dense/_id`, skipped when the NVFP4 epilogue folded it) -- so no matmul kernel learns new arithmetic and every validated (unscaled) path is untouched by construction.  12 paths / 18 regions: `fusion.cu`/`.cuh` `git rm` (T-45); the loader flags unioned (`TENSOR_SKIP_MANAGED` 1<<6 kept, `TENSOR_NO_SCALE` 1<<7 -- both sides had taken 1<<6); the delivery's host-expert tier block **verbatim** around upstream's `scale_meta` argument; the `W.scale` name scan replaced by upstream's `create_tensor` hook (same map + input scales + view resolution + a buft); the ~50 `layer.*_s` members replaced by `ggml_mul_mat_ext` operands with `build_hadamard_input`/`prec_policy`/the NVFP4 accumulator precision/the LoRA arm/the MoE-cache slots dispatch kept; `ggml_cuda_mul_mat` -> `bool` with the `MMB_T` wrappers and dense-band order intact; the two `MUL_MAT + MUL(scale)` matchers deleted in the dispatcher *and* `graph_optimize` (the producer is gone; the fold moved to where upstream put it).  **Two seams the decision did not predict:** (1) `src[2]` changed MEANING on a dense `MUL_MAT` -- every `src[2]`-as-ids site is now op-guarded (9 sites); (2) none of the delivery's fused arms applies the scale, so `ggml_cuda_mm_scaled()` closes `should_fuse_mul_mat`/`_vec_q`/`_vec_f`/`_mat_q` for a scaled matmul -- the plain chain + upstream's scale pass is exact, and the fused fast path is `TODO` #405.  Both were measured by upstream's own new `MUL_MAT_FUSION with_lane_scale=1` rows (abort on `ids->type == I32`, then ERR ~1.1-1.6), not guessed |
| 3 | A222 | `002019745` | CUDA: cache the device type at init (#33142) | 2 (+3/-6) | `PASS` | **H0** (build + both arms) + `MUL_MAT_FUSION` 1614/1614 + `check-shlib-symbols.sh` 29/29 | **PORT (one line, one place).**  Upstream caches `devices[id].type` (GPU vs IGPU) at init and reads it from `ggml_backend_cuda_device_get_type()`; the delivery's side ends its `#if defined(GGML_USE_HIP)/#else` block there and forces `integrated = false` on the non-HIP branch, so the cached type is driven by the delivery's own forced value (`GGML_FORCE_NO_INTEGRATED`, whose reason is documented inline: a `GGML_FORCE_NO_INTEGRATED` run must not still be classified as an IGPU).  Behaviour-neutral on this box (the R9700s are discrete).  `carry` moved to **`2070f5b84`**, tree `62af27888`, whole-set build green (build `12970`), `preserve.py` PASS |

### Hop 3 — state at session close (2026-11-30)

| item | value |
|---|---|
| `rebase-261130/carry` | **`2070f5b84`**, tree `62af27888`, clean, rebuilt green (build `12970`) |
| last upstream commit carried | **`002019745`** (`A222`) |
| next hop | **`A223` = `4346838ad`** ... `A229` (small clean/colliding hops), then **`A230` = `786da8594`** (*CUDA: consistent ncols2 selection for mma FA* #32626) — that one is a **dispatch PORT** on the delivery's `switch_ncols2`/band rule, so expect the `gate-prefill-logits.sh --family-switch` regime; after it the stops are `D107` = `ec3dac264` (ord 242), `D108` = the `0300` block decision, `D109` = `bb5aacd61` (ord 255) |
| the stop | **`D106` = `a38695013`** (ord 221, fp8/nvfp4 quant scales, 42 shared files) — **OPEN, so the ladder stops BEFORE it and the maintainer is asked** |
| preserved attempt | **`rebase-261130/a219-try` = `8ec4700e2`** (and `.../a219-work`, same commit, experiments reverted) — the port's base, superseded by `carry` |
| `release.json` / `patches/` | untouched (`v18-d35dc4d9e-r385`, base `d35dc4d9e`, tree `2026bee3d`) — the next `B` is D110 |
| H0 arms | `1c5d32ac537d` (4B Q8_0, 1 GPU, `-sm layer`; also 3-GPU `-sm tensor`) / `627b2ebd7792` (35B-A3B Q8_0, `-ncmoe 24`, 2 GPUs `-sm layer` and 3 GPUs `-sm tensor`) |
| instruments already spent | `FLASH_ATTN_EXT` 7666 OK / 0 FAIL, the A196 op cases, `GATED_DELTA_NET` 112/112 (+cache fusion 17/17), `MUL_MAT_FUSION`, `gate-prefill-logits.sh` KLD -0.000000 / top-p 100 %, `check-shlib-symbols.sh` 29/29, `preserve.py` PASS |

| 3 | A223 | `4346838ad` | ggml-zdnn: make zTensor memory usage visible for fitting (#31849) | 4 (+68/-19) | `PASS` | — | clean (IBM Z backend, additive; `ggml-zdnn.cpp` auto-merged, upstream's accounting fields land whole and nothing the delivery owns moves).  `carry` -> **`012c6e854`** |
| 3 | A224 | `3b103f75e` | vulkan: further optimize coopmat2 GDN (#32860) | 2 (+71/-37) | `PASS` | — | clean, **hunk read**: the shader is Vulkan-only, and `tests/test-backend-ops.cpp`'s auto-merge is upstream's 5-line change to `test_gated_delta_net_replay`'s `pend_gb` init (a `g_min` clamp by prefill size) landing inside the delivery's copy of the case -- additive, no delivery line removed.  `carry` -> **`28462f09b`** |
| 3 | A225 | `d67b7a99d` | vulkan: handle empty conv3d kernel (#33106) | 1 (+7/-0) | `PASS` | — | clean (a 7-line empty-input early-out in `ggml_vk_conv_3d`; Vulkan is out of the delivery's validation scope and no AMD path moves).  `carry` -> **`a31ba5210`** |
| 3 | A226 | `3ab385146` | CUDA: fix ADD_ID launch for more than 65535 tokens (#33162) | 2 (+17/-12) | `PASS` | H0 (build) | clean -- `add-id.cu` is a file the delivery does not carry a variant of, so it is upstream's whole (grid `y` clamped to 65535, the kernel strides over `ne2`), and its 70000-token `test_add_id` row is additive in `test-backend-ops.cpp`.  `carry` -> **`27913216d`** |
| 3 | A227 | `4c7344447` | [Inkling 2] Support nvfp4 pass-through (#33062) | 2 (+159/-20) | `PASS` | — | clean (`conversion/inkling2.py` + `tests/test_conversion_fp8.py`; a Python converter and its test -- it touches no CUDA dispatch, so D106's fp8/nvfp4 operand form is unaffected).  `carry` -> **`605bd889a`** |
| 3 | A228 | `6d8a8886f` | ui: draw markdown tables with row rules instead of a cell grid (#33195) | 3 (+175/-56) | `PASS` | — | clean (UI only).  `carry` -> **`2066b7d5e`** |
| 3 | A229 | `8e23278c7` | ui: show only the mention label in generated conversation titles (#33205) | 5 (+92/-5) | `PASS` | — | clean (UI only; a new `mention-badge.ts` + unit test).  `carry` -> **`1a6e06bc0`**, tree `51ac7215b` |

**`A223`-`A229` batch verdict (2026-11-30, session 10): all seven CLEAN, one ledger block, each sha listed above.**  Whole-set build green at the batch tip (`~/bin/build-llama-rocm`, the `all` profile, `build 12984`, `commit 1a6e06bc0`, tree `51ac7215b`); **H0 both arms reproduce byte-identically -- 4B Q8_0 1 GPU `-sm layer` `1c5d32ac537d` (100 chars) and 35B-A3B Q8_0 `-ncmoe 24` 2 GPUs `-sm layer` `627b2ebd7792` (89 chars, `MOE_EXPERT_HEATMAP=load` pinned)**; `preserve.py` **PASS** on every hop (0 lost, 0 renamed; the 876 UNREACHABLE tile instances stay the pre-existing `TODO` #403 dead weight); `check-shlib-symbols.sh` **29/29**; `check-gpu-faults.sh --since "45 min ago"` clean on the kernel log and both text logs.  No `fusion.cu`/`fusion.cuh` in the tree after the batch (T-45).  `carry` -> **`1a6e06bc0`**, tree `51ac7215b`.
| 3 | A230 | `786da8594` | CUDA: consistent ncols2 selection for mma FA (#32626) | 2 (+49/-69 upstream) | `PASS` | **H1**: `gate-prefill-logits.sh` (the plain arm against a base recorded at the pre-port build, and the `--family-switch` arm below) + **H0** (build + both text arms) + `FLASH_ATTN_EXT` 7681/7681 + `check-shlib-symbols.sh` 29/29 + `check-gpu-faults.sh` clean | **PORT (DISPATCH), lands as `588d5f215`, tree `3a7d9a88d`.**  Upstream extracts `ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst)` so the dispatch and the kernel chooser read one decision; the delivery owns the dispatch, the band arms and the split-aware rule, so the extraction is **re-expressed on the delivery's chain, not merged**: the new function holds the union -- upstream's group split (divide-capped on Volta/RDNA, generic elsewhere, `ncols2_max` by head size) with the delivery's `tensor_parallel` arm inside it (2026-09-14 split-aware rule, RDNA3_0 excluded, RDNA4 GQA-stock issue #381) -- and the dispatch keeps the band-WMMA cases (they pick a per-(head, geometry) instantiation, not a ncols2 value) ahead of a `switch` on the returned value, upstream's shape.  **Proved behaviour-neutral for every (cc, gqa_ratio, split)**: the divide loop reproduces `%8/%4/%2` and the generic loop the former `>4/>2/>1` chain; `ncols2_max` is 8 for every head size that reaches this dispatch.  **NOT TAKEN: upstream's second half** -- substituting this value for `gqa_ratio_eff` in the four mma-vs-tile thresholds.  They differ for GQA 5/6/7/12/20 and the substitution measured NEUTRAL (median 1.000, 122/134 within ±2 %, T-31), so the delivery's measured threshold stays and the deviation is now commented at the variable (a future session must not "finish" it).  Upstream's GQA-3 test row (`hsk 128, kv 512, nb 32`) lands as an addition.  **Measured:** whole-set build green (`build 12986`); `FLASH_ATTN_EXT` **7681/7681** (0 FAIL, 2396 not-supported, the new row passes); H0 **`1c5d32ac537d`** / **`627b2ebd7792`** unchanged; **KLD -0.000000 / same-top-p 100.000 %** against `a230-pre-default.kld` (recorded at `1a6e06bc0`, the pre-port build) -- the port moves no logit; **the divide branch is non-vacuous**: `GGML_CUDA_FA_RDNA4_GQA_STOCK=0` (the generic branch) reads KLD **0.000529 / 98.922 %** vs the default with the same-kernel `-ub 256` control at **0.000580 / 98.863 %**, family-switch PASS -- i.e. the 0.000542 / 98.81 % the arm recorded before the port is reproduced; `preserve.py` **PASS**; `check-shlib-symbols.sh` **29/29**; GPU faults clean.  `carry` -> **`588d5f215`**, tree `3a7d9a88d` |
| 3 | A239 | `8d19519d4` | HIP: few-row MMQ with WMMA for RDNA3.5 (#32224) | 3 (+514/-17) | `PASS` | **PORT (D112 option 1)** -- RDNA3_5 only, plus the RDNA4 finding below | **H1 on the tuned arch** (gfx1151 worker `halo`: `MUL_MAT` correctness + a temporary launch probe + an op-level pre/post perf A/B + a Q6_K greedy arm) + H0 on the primary box | **CLEAN merge, but it MOVES A GUARD into reach: the few-row MMQ path was compiled out on HIP (`#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` -> `should_use_mmq_few` false); A239 narrows that guard to MUSA, so the path becomes live on RDNA (gfx1201 through the new WMMA kernel, gfx1151 via its own tuned window: Q4_K/Q5_K/Q6_K/IQ4_NL, 3..16 src1 columns, no ids).**  The delivery's delta on `mmq-few.cu` is EMPTY at this point (verified against `8d19519d4`), so the file is upstream's whole; `quantize.cu`'s `bool wmma` template parameter's `false` instantiation is the previous code, and the delivery's quantize-dispatch delta (the `scatter`/`glu` parameters, its ds_layout switch) is byte-for-byte unchanged across the merge (281/38 lines either side).  Lands as **`c8d13d576`** (merge: `d1d25ba48` + `8d19519d4`).  **Validation on `halo` (Ryzen AI MAX+ 395, gfx1151, ROCm 10.2.0-gfx1151, 16 cores, halo's own `-DGGML_HIP_NO_VMM`), both trees built at one path (`~/rdna-rebase-a239/tree`) from `git archive` of `d1d25ba48` and `c8d13d576`:** whole-set build green (13m40s cold, then 1m29s / 1.3s incremental); **`MUL_MAT` 2876/2876** (the same count the delivery recorded at `A221`); **non-vacuity proved with a temporary probe** (one `fprintf` in `ggml_cuda_mul_mat_q_few_wmma`, removed after -- T-10): `MUL_MAT -p type_a=q4_K` **24** launches 144/144 pass, `q5_K` **12** 92/92, `q6_K` **10** 71/71, `iq4_nl` **11** 78/78, at `ne11` 3..16 exactly as the window says.  **Op-level pre/post A/B** (`test-backend-ops perf -o MUL_MAT -p type_a=q4_K`, 54 common shapes, post/pre ratio): n=1,2 unchanged (0.982-1.064, noise), **n=3 0.877-1.020, n=4 0.719-0.830, n=5 0.600-0.665, n=6 0.515-0.571, n=7 0.466-0.519, n=8 0.419-0.460** -- best **2.4x** at n=8/k=14336/m=4096 (231.73 -> 97.09 us), n=9 and n=16 ~1.00, n>=17 0.992-1.004, prefill n=128/512 0.983-1.073 (the prefill path is untouched; that is noise).  `q6_K` is **neutral** (band 0.943-1.003, outside 0.925-1.005).  Greedy text on `Qwen3.5-9B-Q6_K` (`ROCBLAS_USE_HIPBLASLT=0` on both arms) reads **`aa6691ba9089`** (101 chars) pre **and** post -- a plain decode is n=1, below the window, so this is the neighbouring-band regression check, not the new kernel's oracle.  So: the new kernel is a large win exactly where it claims on the arch it was tuned for, and it does not touch what it does not claim -- including the delivery's `MMVQ_DENSE_BAND` promotion, which runs *after* the few-row gate and therefore only decides what few-row declines (its own comment already says so).  **gfx1201 (RDNA4), the delivery's primary arch: RED.**  The 27B UD-Q4_K_XL text moves from **`9d322259ff60`** (91 chars, the `A135` reference, reproduced on the pre-hop build) to **`cadd3ed4f61d`** (21 chars, DEGENERATE), and a ~27-token prompt (n > 16, outside the window) is degenerate too (`f6176ba8a8e2`) -- a wrong few-row launch corrupts the run, not just the token it serves.  A 1-bit isolation arm (`mmq_few_use_wmma` -> `false`, rebuilt) restores `9d322259ff60` exactly, so the new kernel is the mechanism; `MUL_MAT -p type_a=q4_K` **144/144** and the full **`MUL_MAT` 2876/2876, 0 FAIL** -- the op oracle is blind to it; H0 4B Q8_0 (not in the typed set) unchanged.  **Resolved the same day -- the maintainer chose option 1: the WMMA arm is restricted to RDNA3_5 and the RDNA4 layout is `TODO` #406.  `carry` = `b64d45120` = the merge (`c8d13d576`) + two fixups: `1910c84b8` (`mmq_few_use_wmma()` RDNA3_5 only, `GGML_CUDA_MMQ_FEW_WMMA` as the #406 diagnostic; on gfx1201 the short prompt reads `9d322259ff60` and the long prompt `7868344f4cec`, BOTH measured identical to the pre-hop build, and gfx1151 keeps 103-107 us at n=4..8) and `b64d45120` (a second defect the hop hid: git dropped upstream's public `quantize_mmq_few_id_q8_1_cuda` wrapper, so 18 of 29 shared libraries carried an undefined symbol while the build, every arm and the whole op matrix were green -- `check-shlib-symbols.sh` found it; 29/29 now, and 16/16 on `halo`).  Final gate: H0 both arms, `MUL_MAT` 2876/2876, `MUL_MAT_ID` 1097/1097, shlib 29/29, GPU faults clean.** |

| 3 | A240 | `3cadf644b` | agents: rework, add instruction for writing human-facing messages (#33157) | 3 (+122/-153) | `PASS` | H0 (build + both text arms) + `check-shlib-symbols.sh` 29/29 + `check-gpu-faults.sh` clean | clean (documentation only: upstream's `AGENTS.md`/`CONTRIBUTING.md`/`skills/add-new-model/SKILL.md` rework, none of which is a delivery file -- the delivery's own `AGENTS.md` in `~/llama-cpp-rdna-boosts` is a different repo and is untouched).  Absent from `CONFLICT-MAP.tsv`, i.e. zero overlap files, as predicted.  `carry` -> **`0dce40092`**, tree `1df6725e1` |
| 3 | A241 | `16f090f92` | server tests : add small-test, a 95M multimodal fixture covering toolcalls, vision and MTP (#28815) | 5 (+156/-60) | `PASS` | (same batch verdict below) | clean (`tools/server/tests/unit/*.py` + `utils.py` only -- Python test fixtures and one `utils.py` helper; no C/C++/CUDA source moves, so no kernel, dispatch or option is reachable from it).  Also absent from `CONFLICT-MAP.tsv`.  `carry` -> **`eaa83643a`**, tree `05cce329b` |

**`A240`/`A241` batch verdict (2026-11-30, session 11): both CLEAN, one ledger block, each sha listed above.**  Whole-set build green at the batch tip (`~/bin/build-llama-rocm`, the `all` profile, **`build 13010`, `commit eaa83643a`** -- rebuilt *after* the commits per T-11); **H0 both arms reproduce byte-identically** -- 4B Q8_0 1 GPU `-sm layer` **`1c5d32ac537d`** (100 chars) and 35B-A3B Q8_0 `-ncmoe 24` 2 GPUs `-sm layer` **`627b2ebd7792`** (89 chars, `MOE_EXPERT_HEATMAP=load` pinned); `preserve.py` **PASS on each hop separately** (0 lost, 0 renamed, 0 added both times; the 876 UNREACHABLE tile instances stay the pre-existing `TODO` #403 dead weight); `check-shlib-symbols.sh` **29/29**; `check-gpu-faults.sh --since "20 min ago"` clean on the kernel journal and both text logs; no `fusion.cu`/`fusion.cuh` in the tree after the batch (T-45 -- neither hop touches the fusion code, so the obligation did not arise).  The batch is the cheapest kind of hop: 126 kB of docs and Python between them, and not one delivery-owned surface in either.  `carry` -> **`eaa83643a`**, tree `05cce329b`.

| 3 | A242 | `ec3dac264` | HIP: implement a ddp path for sum reduction operator (#32215) | 13 (+102/-39) | `PASS` | `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (default) and **0.000643 / 98.980 %** (upstream's arm, the non-vacuity proof) + the **op-level perf A/B** that D107 makes the promotion criterion + `MUL_MAT` 2876/2876, `MUL_MAT_ID` 1097/1097, `FLASH_ATTN_EXT` 7681/7681, the seven touched ops OK on 4 backends + H0 both arms + `check-shlib-symbols.sh` 29/29 + `check-gpu-faults.sh` clean | **PORT (T-1 archetype, `D107` DECIDED option 1) -- upstream's reduction is a selectable ARM, the delivery's DPP butterfly stays the default, and the arm is NOT promoted (no measured win).**  Three conflicts, all in the file set the commit touches: `common.cuh` (its whole `warp_reduce_sum` family vs upstream's `warp_reduce_sum_impl`), `mmvf.cu` (the delivery's batched cross-warp exchange vs upstream's per-column reduction), `mmvq.cu` (misaligned -- see the subsection).  Lands as **`2fc11715e`**, tree **`cc967b1b2`**.  **The union:** one templated body `warp_reduce_sum_impl<T, width, only_lane0_is_used>` with exactly ONE implementation compiled per build, so no kernel can mix two reduction orders -- the delivery's DPP XOR butterfly (offsets 16,8,4,2,1, i.e. `__shfl_xor`'s own order, still bit-identical to it), upstream's ddp/ds_swizzle arm behind `-DGGML_HIP_WARP_REDUCE_UPSTREAM` (offsets 1,2,4,8,16 -- a different fp32 association), and the plain `__shfl_xor` loop (non-HIP, and `-DGGML_HIP_NO_DPP_XOR`, which still wins over the arm).  Upstream's **capabilities** are added to the delivery's: the `only_lane0_is_used` parameter (honoured at width 64 by upstream's arm, a documented no-op in the other two, which already leave every lane correct), width-64 support, the `float2` form through the same body, upstream's twelve lane-0 call sites (each re-verified to be consumed by lane 0 only), and `vendors/hip.h`'s DPP/swizzle primitives.  **One deviation from upstream's literal hunks, recorded:** upstream's two `mmvq` hunks make the row reduction lane-0-only but leave the shared-memory write unguarded, which is a write-race on a wave64 device; the delivery applies upstream's OWN one-write-per-warp rule (the rule upstream added to `mmvf.cu` in this same commit) at both `mmvq` sites.  **One deliberate non-take:** upstream's extra reduce inside `mul_mat_vec_q` is redundant here -- the delivery butterflies each warp *before* the cross-warp combine, so that line would reduce an already-reduced value.  **Measured (2 GPUs `0,1` and 3 GPUs `0,1,2`, op level `test-backend-ops perf`, post/pre = arm/default):** the seven reduction-heavy ops read median **0.9985 / 0.9987** (2 GPUs, per device) and **1.0021 / 1.0000** (3 GPUs, per device); `MUL_MAT` q4_K **0.9982**, `MUL_MAT_ID` q4_K **0.9881**, `FLASH_ATTN_EXT` `nb=1` (the vec path) **1.0001** -- everything inside +-2 %, i.e. NO WIN.  **End to end** (27B UD-Q4_K_XL `-sm tensor`, `ROCBLAS_USE_HIPBLASLT=0` both arms, `-t 8`, never in parallel): pp512 1892.48 -> 1891.92 (2 GPU) and 2085.45 -> 2090.46 (3 GPU); tg128 **48.67 -> 48.25 t/s (2 GPU, -0.86 %)**, 59.56 -> 59.61 (3 GPU).  So the arm is neutral at best and slightly worse on 2-GPU decode: **the default does not move** (`D107`'s condition is unmet; nothing was traded away).  **Text is blind to it and the KLD point is not:** the arm reproduces `1c5d32ac537d` / `627b2ebd7792` / `9d322259ff60` byte-identically at both device counts while moving the prefill KLD off `-0.000000` -- `INVARIANTS.md` `r387-wip`.  **The new arm is build-time, not an env var** (a device-side runtime gate for these reductions was tried before and wedged the FA prefill, `ENVIRONMENT.md` §14): row added there, `DIAGNOSTIC.md` §14 pointer updated.  The measurement arm itself was a temporary 1-bit source selector (the `A239` instrument), reverted; the reverted build was re-gated (**KLD `-0.000000` / 100.000 %**, `1c5d32ac537d`) so the CLI in `build-rocm` is the delivery default.  `carry` -> **`2fc11715e`**, tree `cc967b1b2` |

| 4 | A243 | `115deee8e` | metal : keep ADD chain fusion independent of batch size (#33217) | 1 (+13/-8) | `PASS` | (batch verdict below) | clean (Metal only; the ADD-chain fusion *condition* stops reading the batch size, which is a Metal-side scheduling change and touches no delivery seam).  `carry` -> **`9901c01d6`**, tree `c62015389` |
| 4 | A244 | `cbb7652cd` | vendor : update cpp-httplib-0.68.0 (#33259) | 3 (+1608/-456) | `PASS` | (batch verdict below) | clean (the vendored HTTP library only -- a version bump under `vendor/cpp-httplib/`, no delivery code path).  `carry` -> **`0a47f7568`**, tree `18f6dc6a5` |
| 4 | A245 | `a43d06ef9` | unicode : speed up tokenization (#33164) | 3 (+59/-50) | `PASS` | (batch verdict below) | clean (the tokenizer's UTF-8 handling and its `unicode` test; no CUDA, no model path).  `carry` -> **`4976b0867`**, tree `a475d7719` |
| 4 | A246 | `918fe468d` | Honor `--chunks` when using llama-perplexity with `--kl-divergence` (#32257) | 1 (+4) | `PASS` | (batch verdict below) | clean, and **read because the KLD gate uses this tool**: the change clamps `n_chunk` to `params.n_chunks` in the `--kl-divergence` path.  The gate always passes `--chunks 40`, so it is a no-op for it -- confirmed by the gate still reading `-0.000000` / 100.000 % at this hop's tip.  `carry` -> **`ab37450ce`**, tree `ebe319666` |
| 4 | A247 | `db1165480` | gemma4 : fix 12B model size label (#33275) | 1 (+1/-1) | `PASS` | (batch verdict below) | clean (a string label).  `carry` -> **`033abeddf`**, tree `60799c51c` |
| 4 | A248 | `b80ec40d0` | webgpu: apply the weight scale of MUL_MAT and MUL_MAT_ID (#33266) | 4 (+190/-14) | `PASS` | (batch verdict below) | clean (WebGPU shaders + `ggml-webgpu.cpp`; out of the delivery's validation scope and no shared dispatch moves -- §44's hipBLASLt/CE and D106's fp8 scale operand form are unaffected).  `carry` -> **`6324861f0`**, tree `6987bd432` |
| 4 | A249 | `63e22e63b` | webgpu: speed up prefill for flash_attn (#33192) | 4 (+59/-13) | `PASS` | (batch verdict below) | clean (WebGPU WGSL shaders + the shader-lib table).  `carry` -> **`f37bb4933`**, tree `8f0a9f682` |
| 4 | A250 | `e18d1b215` | models : add MiniCPM5 MoE support (#32644) | 10 (+328/-3) | `PASS` | (batch verdict below) | clean, **hunk read** on the one delivery-owned file: `src/llama-model.cpp` gains an additive arch row for the new `minicpm5-moe` graph (a new `src/models/minicpm5-moe.cpp`, the arch enum and the converter); nothing the delivery overrides in the loader/graph moves.  `carry` -> **`f5329afae`**, tree `7e619ef86` |
| 4 | A251 | `5a18afaf7` | vendor : update cpp-httplib-0.69.0 (#33310) | 3 (+140/-98) | `PASS` | (batch verdict below) | clean (vendored library).  `carry` -> **`917afe857`**, tree `a2cb019cb` |
| 4 | A252 | `84250b88e` | hip: fix CU_CHECK macro shadowing causing infinite loop with VMM (#33227) | 1 (+1/-1) | `PASS` | (batch verdict below) | clean, **hunk read** -- it edits a file the delivery owns (`vendors/hip.h`) and it is the one hop here that changes HIP behaviour: `CU_CHECK(fn)` becomes a `do { ... } while (0)` block with `err_`, so the macro no longer shadows a caller's `err` (the VMM path's infinite loop).  The delivery's own additions to that header (the DPP/swizzle primitives from `A242`) are untouched, and VMM is ON in the primary build (`-DGGML_HIP_NO_VMM=OFF`), so this fix is live here.  `carry` -> **`3e534a955`**, tree `73618d4f1` |
| 4 | A253 | `6c83d2ea3` | convert : warn when per-channel FP8 weights are dequantized (#33312) | 2 (+8/-1) | `PASS` | (batch verdict below) | clean (Python converter warning + its test).  `carry` -> **`7d1112ca7`**, tree `729ff3ad4` |
| 4 | A254 | `f6d944f6d` | mtmd: fix qwen3omni deepstack allow audio and video (#33041) | 5 (+101/-16) | `PASS` | (batch verdict below) | clean (`tools/mtmd/` + the qwen3omni graph's modality flags).  `carry` -> **`887f54f82`**, tree `8bcb04179` |
| 4 | A255 | `bb5aacd61` | ggml-cuda: Add GCN HIP sparse fattn (#30370) | 3 (+146/-14) | `PASS` | **PORT (D109, decided 2026-12-01: carry it, arm INERT on RDNA)** -- `FLASH_ATTN_EXT` **7703/7703** (7681 + upstream's 22 new rows, 0 FAIL on 3 devices) + H0 both arms and the 3-GPU `-sm tensor` arms + 27B UD-Q4_K_XL + `gate-prefill-logits.sh` `-0.000000` / 100.000 % + `check-shlib-symbols.sh` 29/29 + `check-gpu-faults.sh` clean | **The delivery already owned the sparse machinery on the shared side** (`fattn-common.cuh`'s `use_sparse`/`KV_indirection` tile loader, and the mma-f16 sparse path behind `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse`), so the hop threads upstream's `use_sparse` through the **delivery's** tile stack: `flash_attn_tile`/`_iter`/`_iter_KQ` gain the parameter (the kernel as a defaulted `= false`), the kernel's `rows`/`list`/`k_VKQ_max` take upstream's sparse-list form beside the delivery's `kv_rows` form, `|| use_sparse` selects the oob-check branch, and the K tile load **diverts a sparse load to the indirection-capable staged loader** while keeping the delivery's native (V4) arm for every non-sparse load -- the native loader has no indirect form, and `use_sparse` is compile-time so no instantiation mixes them; the sparse launch therefore forces `need_f16_K/V` and `kv_native_cap = FATTN_KV_NATIVE_NONE`.  **Two recorded deviations from upstream's hunks:** the K tile's `KV_indirection` is `use_kv_rows || use_sparse` (the delivery drives that slot from the row list, not from `indexed_bias`), and the sparse dispatch sits before the delivery's `Q->ne[1] <= 8` decode/verify band split so it can serve both.  **Inert on RDNA by three independent gates** (see the subsection).  `carry` -> **`215ad121c`**, tree **`14c6072b2`** |

**`A243`-`A254` batch verdict (2026-12-01, session 11): all twelve CLEAN, one ledger block, each sha listed above.**  Twelve
`preserve.py` **PASS** verdicts (one per hop, 0 lost / 0 renamed / 0 added), whole-set build green at the batch tip
(`~/bin/build-llama-rocm`, the `all` profile, **`build 13036`, `commit 887f54f82`**), `check-shlib-symbols.sh`
**29/29**.  Four of the twelve touch a file the delivery also owns and were read hunk by hunk (T-3): `918fe468d` (the
KLD tool -- a no-op for the gate, proven by the gate reading `-0.000000` at the tip), `e18d1b215` (`llama-model.cpp`,
an additive arch row), `84250b88e` (`vendors/hip.h`, the `CU_CHECK` shadowing fix -- live here because VMM is ON in the
primary build) and `f6d944f6d` (`tools/mtmd/`).  The rest are Metal, WebGPU, vendored `cpp-httplib`, the tokenizer, a
label and a Python converter.  `carry` -> **`887f54f82`**, tree `8bcb04179`.

| 4 | A256 | `57577675a` | server : pass in `--json-schema` to chat parsing (#31862) | 8 (+41/-1) | `PASS` | `PASS` | **UNION** on `server_chat_params`: `json_schema` is APPENDED after the delivery's `tool_text_protected`/`tool_text_control` fields and the positional initialiser in `server-context.cpp` gets the matching trailing entry (T-6).  `common/arg.cpp`, `common/chat.cpp`, `common/common.h` and `server-common.cpp` auto-merged additively.  `carry` -> **`dec638fc1`**, tree `a27ae4e14` |
| 4 | A257 | `9fcc40d3d` | common : share the kv arg parser with llama-bench (#32831) | 2 (+12/-36) | `PASS` | `PASS` | clean (the `--kv`/`-ctk`/`-ctv` parser moves into `common/`, llama-bench gains it; no CUDA path, no delivery seam).  `carry` -> **`d1d6fc04d`**, tree `305c1a797` |
| 4 | A258 | `9a278b02b` | server : include timings in Anthropic /v1/messages responses (#30244) | 4 | `PASS` | `PASS` | clean (server response JSON only).  `carry` -> **`23a571707`**, tree `9862aa564` |
| 4 | A259 | `57d0c6217` | metal : avoid a second pipeline cache lookup (#32977) | 1 | `PASS` | `PASS` | clean (Metal cache lookup).  `carry` -> **`d96fe4097`**, tree `f7502b352` |
| 4 | A260 | `2f94007cc` | vulkan: fold verify tokens and GQA heads into one flash-attention row tile (#30190) | 4 (+147/-46) | `PASS` | `PASS` | **UNION** in `test-backend-ops.cpp` only: the delivery's `derived`/`derived_hole`/`mask_hole` fixture parameters and its GQA-3 consistency case stay, upstream's `mask_padded` is appended, and **upstream's nine new rows are rewritten to the delivery's constructor order** -- they passed `(n_kv_max, q_head_padding, mask_heads, mask_padded)` positionally, which the delivery's order reads as `mask_hole`/`q_head_padding`.  Without that the rows would have tested a mask HOLE, not a padded mask (**T-6**, the first real instance in this campaign).  Vulkan shaders auto-merged.  `carry` -> **`9ca72ae1e`**, tree `207c1d8da`; `FLASH_ATTN_EXT` **7721/7721**, 0 FAIL |
| 4 | A261 | `bf062c601` | sycl: convert f32 to f8_e4m3 without `frexpf` in device code (#33035) | 1 | `PASS` | `PASS` | clean (SYCL device code; no shared dispatch).  `carry` -> **`40bfa176e`**, tree `94928edaa` |
| 4 | A262 | `aa631e031` | ggml : clean up FA bias API (#33178) | 36 (+323/-262) | `PASS` | `PASS` | **PORT (rename + generalisation of the indexed-bias API the delivery carried at `A183`/D105)**.  Upstream renames `fattn_indexed_bias` -> `fattn_bias_indexed` (fields `table`/`indices` -> `bias`/`bias_idxs`), `add_indexed_bias` -> `set_bias`, `has_indexed_bias` -> `bias_is_indexed`, `add_sinks` -> `set_sinks`, and lets `set_bias` express a DENSE bias -- which its own `set_bias_validate` refuses (`GGML_ASSERT(false)`), so the indexed form is the only reachable one.  **Resolution:** the delivery's CUDA files are taken whole and upstream's **rename applied mechanically** (`fattn-common/-tile/-vec/-mma-f16`, `fattn.cu`, and the delivery-only `fattn-tile-gqa6-fold.cuh`); `ggml.c` takes upstream's `set_bias`/`set_bias_validate`, which **subsumes the delivery's `ggml_validate_flash_attn_ext_indexed_bias`** (same checks, generalised) so that helper is gone and its three call sites read upstream's `has_bias`/`bias_is_indexed` pair; `ggml-cpu/ops.cpp` keeps the delivery's derived-mask reference with upstream's variable names; `llama-graph.cpp` takes `build_attn_mha`'s new signature (`kq_b` dropped, `bias`/`bias_idxs` moved in before `sinks`); `scripts/hip/gcn-cdna-metrics.py` is the union of the two `IGNORED_VGPR` lists with the suffix renamed to `18fattn_bias_indexed`; `qwen4exp.cpp` keeps the delivery's QSA block with its fallback call adapted to the new arity; `test-backend-ops.cpp` is a union (`set_sinks` + the delivery's derived block, the delivery's `test_flash_attn_qsa` and upstream's renamed `test_flash_attn_ext_bias_indexed`).  `carry` -> **`1acb17eb1`**, tree **`a9d4c44da`**; `FLASH_ATTN_EXT` **7721/7721**, H0 both arms, 27B unchanged, KLD `-0.000000` / 100.000 %, shlib 29/29 |

**`A256`-`A262` verdict (2026-12-01, session 11 cont.): two unions, one port, four clean -- all `PASS`.**  Whole-set build
green at the batch tip (**`build 13052`, `commit 1acb17eb1`**), `preserve.py` PASS on every hop, `check-shlib-symbols.sh`
29/29, `check-gpu-faults.sh` clean, H0 `1c5d32ac537d` / `627b2ebd7792`, 27B UD-Q4_K_XL `9d322259ff60`, prefill KLD
`-0.000000` / 100.000 %.  `FLASH_ATTN_EXT` **7721/7721** on one device with `-j 8` (0 FAIL), which is the harness change
this session found: the matrix is per-device, so pinning `0,1,2` re-runs the whole case set three times for nothing --
one device plus `-j 8` turns ~20 min into ~2 min.  `carry` -> **`1acb17eb1`**, tree `a9d4c44da`.

### `A242` -- the union, the three conflicts, and why the promotion criterion came back empty

`ec3dac264` is **not** the inter-GPU collective the decision's first drafting assumed (`D107`'s premise block, `TRAPS.md`
T-39b): it is the **warp-level** sum reduction, `warp_reduce_sum`, reimplemented for HIP with DPP and `ds_swizzle` in
`common.cuh` plus twelve call sites.  The delivery already owned that function (an HIP-DPP butterfly built on
`ggml_cuda_xor_lane<N>`, behind `GGML_CUDA_DPP_XOR`, with a documented `-DGGML_HIP_NO_DPP_XOR` escape), so the hop is
the T-1 archetype: upstream adds a *second implementation of the same butterfly*, differing only in the **order** the
XOR offsets are applied.

| region | sides | resolution |
|---|---|---|
| `common.cuh` | the delivery's `ggml_cuda_xor_lane` + three hand-written butterflies vs upstream's `warp_reduce_sum_impl` | **UNION**: one `warp_reduce_sum_impl<T, width, only_lane0_is_used>` with a single `#if`-selected body; upstream's arm gated on the new build-time macro; `warp_reduce_sum_max`/`half2` untouched (upstream's commit has no counterpart, and inventing one is not a re-base) |
| `mmvf.cu` | the delivery's `batched_reduce` arm (one barrier for all columns) vs upstream's per-column flags + write guard | **DELIVERY + CAPABILITY**: the batched arm is kept and takes upstream's lane-0 flag and one-write-per-warp guard; the per-column path takes upstream's hunks verbatim |
| `mmvq.cu` | `git` misaligned the delivery's Llama-Frankenstein `lf` helpers against upstream's `mul_mat_vec_q_moe` body, and the delivery had **moved** `mul_mat_vec_q_moe` out to `mmvq-moe.cu` | **PORT**: both upstream hunks applied where the delivery's split put the code, verified line by line against upstream's own two-hunk diff |

The reduction-order change is real (`D107` predicted it): the delivery's arm is `x += x^16; x += x^8; ... x += x^1`, upstream's
is `x += x^1; ... x += x^16`, which is the same butterfly with a different association tree, so the sums differ in the
last bits.  **Measured KLD 0.000643 / same-top-p 98.980 %** against a base recorded on the delivery's order -- inside the
gate's limits, i.e. a legitimate rounding-level difference, not a defect.  What the measurement refused is the trade:
D107 promotes upstream's arm only on a measured win, measured per device count, and there is none at 2 GPUs (op level) or
3 GPUs (op level or end to end), with a 0.86 % decode regression at 2 GPUs.  **The arm is kept, unreachable by default,
and the delivery's butterfly is unchanged -- so this hop is behaviour-neutral for every shipped configuration.**

### `A255` -- `D109`'s sparse tile arm, ported and made INERT on RDNA

The maintainer's ruling (2026-12-01): **carry it as a port, with the arm made inert on RDNA.**  Upstream's arm is a
GCN capability (its own host predicate requires `GGML_CUDA_CC_IS_GCN(cc)` and its kernel body is
`#ifndef GCN -> NO_DEVICE_CODE`), and this repo validates RDNA only -- so the risk is not that the arm is wrong, it is
that an unselected-but-instantiated arm can later be reached by a predicate edit nobody measures.  Hence **three
independent gates**, the compile-time one first:

| gate | what it does |
|---|---|
| `#if defined(GGML_USE_HIP) && defined(GCN)` around the **dispatch** and around `ggml_cuda_flash_attn_ext_tile_may_use_sparse` / `_shall_use_sparse` | an RDNA build never instantiates `flash_attn_tile<..., use_sparse = true>` **at all**, so the arm cannot run whatever a future predicate says |
| upstream's `#ifndef GCN` `NO_DEVICE_CODE` guard in the kernel body | if the first gate is ever removed, the arm is a loud abort rather than a silent wrong answer |
| the runtime `GGML_CUDA_CC_IS_GCN(cc)` test inside `shall_use_sparse` | a multi-arch binary (where the compile-time gate is open) still refuses RDNA at runtime |

**Inertness is proved at the symbol level**, not asserted: `nm -D` on the gfx1201 `libggml-hip.so.1.1.1` finds
`ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` (the pre-existing delivery mma sparse path) and **no**
`ggml_cuda_flash_attn_ext_tile_shall_use_sparse` -- i.e. the tile arm's only entry point was compiled out.  That is the
check to repeat if anyone widens either guard (`TRAPS.md` T-50).

**Owed, not assumed** (`TODO` #409): the pristine arm is unvalidated here (no GCN box) *and* its selection is
**width-dependent** in one case -- `DQK == 256, gqa_ratio == 2` returns true for `Q->ne[1] == 1` or `n_kv_max <= 2*DKQ`,
i.e. a decode and a verify batch could take different kernel families.  That is `GREEDY-PURITY.md` invariant 1's shape,
and it is a purity question **only on a GCN box**, so it is recorded as owed rather than fixed blind (the gate that would
settle it, `test-logits-width-probe`, cannot run against this arm on RDNA because the arm does not exist there).

**Gate:** whole-set build green (`build 13038`), `FLASH_ATTN_EXT` **7703/7703** (the 7681 case count plus upstream's 22
new rows; 0 FAIL on 3 GPUs), H0 `1c5d32ac537d` / `627b2ebd7792` on `-sm layer` **and** the 3-GPU `-sm tensor` arms,
27B UD-Q4_K_XL `9d322259ff60`, prefill KLD `-0.000000` / 100.000 %, `preserve.py` PASS, `check-shlib-symbols.sh` 29/29,
`check-gpu-faults.sh` clean.

### `A239` — the gfx1151/gfx1201 split (2026-11-30, session 10), and why the hop is un-carried

The two-arch check was paid for on the box the kernel was tuned for (`halo`) and on the delivery's primary box:

| arm | gfx1151 (`halo`, RDNA3_5) | gfx1201 (RDNA4) |
|---|---|---|
| `MUL_MAT` (typed subsets / full) | 144/92/71/78 of the same, full **2876/2876** | **144/144** and full **2876/2876**, 0 FAIL |
| the kernel really runs | temporary probe: 24 / 12 / 10 / 11 launches at `ne11` 3..16 | (unprobed; the isolation arm proves it runs) |
| op-level perf (q4_K, post/pre) | **n=4..8: 0.42-0.83 (up to 2.4x)**, n=1,2 and n>=17 neutral, q6_K neutral | not judged (the text arm is red) |
| greedy text | `Qwen3.5-9B-Q6_K` **`aa6691ba9089`** pre == post (n=1, below the window) | 27B UD-Q4_K_XL **`9d322259ff60` -> `cadd3ed4f61d` (DEGENERATE)**; long prompt also degenerate; `mmq_few_use_wmma=false` restores the reference exactly |
| H0 | — | 4B Q8_0 `1c5d32ac537d` unchanged |

**The lesson for the campaign, which is T-30's and T-10's in a new place:** a 2876-case op matrix reading green is
not evidence about a kernel the *model* exercises on shapes the matrix does not build (`MUL_MAT`'s case shapes are
fixed by the test file, not by the model's `n_embd`/`n_tokens`), and an op that is correct at every tested shape can
still corrupt a run.  The instrument that worked was the same-seed greedy text on a K-quant model, on the box that
ships -- and, once it moved, a 1-bit selector on the new dispatch (T-46's rule).

## Hop 4 — the last seven hops, `A263`-`A269` (2026-12-01, session 12): the ladder reaches the snapshot tip

| hop | step | upstream | what | files | preserved | gates | notes |
|---|---|---|---|---|---|---|---|
| 4 | A263 | `9fde456d3` | metal : one thread per row for soft_max and sum_rows on short rows (#33189) | 6 (+125/-6) | `PASS` | `PASS` (H0 + op matrix) | clean (Metal device/ops/impl + two `.metal` kernels; none is a delivery seam).  The one overlap file is `tests/test-backend-ops.cpp` and it is upstream's single new row `test_mean(GGML_TYPE_F32, {4, 37, 2, 3})` -- **read against the delivery's `test_mean` declaration, not upstream's** (T-51): the constructor is `(type, ne, permute = false, slice = false)`, unchanged by the delivery, so the row is right as written (a *padded* `test_flash_attn_ext`-style parameter drift is what T-51 warns about).  `MEAN`/`SOFT_MAX`/`SUM_ROWS` re-run green.  `carry` -> **`97ba5a582`**, tree `39f4bb379` |
| 4 | A264 | `f6621d0ad` | vendor : update stb-image-2.34 (#33337) | 2 (+23/-9) | `PASS` | (batch verdict below) | clean (vendored `stb_image.h` + the sync script; no delivery surface).  `carry` -> **`0595761ef`**, tree `d1d107ac1` |
| 4 | A265 | `89bfabaf8` | jinja : fix replace filter with count=0 (#33319) | 2 (+25/-1) | `PASS` | (batch verdict below) | clean, **hunk read** (the delivery carries no delta in `common/jinja/`): the guard becomes `count != 0 && old != new`, i.e. jinja/Python `str.replace(..., 0)` semantics (replace nothing).  `carry` -> **`caaf451be`**, tree `cffe022ff` |
| 4 | A266 | `808d1fed5` | bert : support Sentence Transformers dense output projections (#33280) | 3 (+21/-0) | `PASS` | (batch verdict below) | clean, **hunk read**: `src/models/bert.cpp` gains `dense_2_out_layers` (`TENSOR_NOT_REQUIRED` when `n_embd_out() == n_embd`); the delivery has no delta in that file.  `carry` -> **`0cb234156`**, tree `4f0c5b6da` |
| 4 | A267 | `2924a0e26` | common : fix Qwen3-ASR transcription context placement (#33075) | 3 (+77/-2) | `PASS` | (batch verdict below) | clean, **hunk read**: `common/chat.cpp`/`chat.h` are upstream's whole here (`git diff 2924a0e26 HEAD --` on both is EMPTY, so no delivery line moved), and the `common_chat_prompt_preset` comment change is commentary on two fields whose defaults do not move.  `carry` -> **`af3e1c80b`**, tree `0149078a5` |
| 4 | A268 | `a346a49f8` | model: add get_yarn_attn_factor (#33314) | 6 (+66/-32) | `PASS` | `PASS` (H0 build + shlib) | **UNION, one conflict region in `src/llama-model.cpp`** -- pure adjacency misalignment, not a semantic one: the delivery's `mtp_draft_vocab_ids_follow_merge_order` + `llama_model::mtp_draft_vocab_get` block is inserted exactly where upstream puts its new `llama_model::get_yarn_attn_factor`, so git paired them.  Both kept: the delivery block closes with its own brace and upstream's virtual lands after it, before `get_rope_freq_base`.  `src/llama-context.cpp` has **no delivery delta** in the yarn block, so upstream's `cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams)` + shortened cancellation comment land verbatim, and the arithmetic is unchanged for every arch: the base body is the moved inline code, and the `DEEPSEEK2` special case becomes `llama_model_deepseek2::get_yarn_attn_factor` (returns `1.0f` exactly where the old branch set `mscale = mscale_all_dims`).  `deepseek32.cpp` still reads `hparams.rope_yarn_log_mul` in its own graph code and is untouched by both shapes.  `llama-model.h`/`models.h`/`deepseek2.cpp`/`olmo2.cpp` auto-merged additively (declaration + the two overrides, both defined).  `carry` -> **`7ac6d3525`**, tree `ae4536dac` |
| 4 | A269 | `81a22ceb7` | webgpu: mat-vec workgroup size by row length (#33308) | 1 (+42/-2) | `PASS` | `PASS` (batch verdict below) | clean (the WebGPU shader library header only -- out of the delivery's validation scope, no shared dispatch).  **This is the pinned snapshot tip: 0 upstream commits remain** (`git rev-list --count --no-merges master ^rebase-261130/carry` = 0).  `carry` -> **`e6411480e`**, tree **`02f6bc237`** |

**`A263`-`A269` verdict (2026-12-01, session 12): six CLEAN, one UNION, all `PASS` -- and the ladder is at the tip.**
Whole-set build green at the tip (`~/bin/build-llama-rocm`, the `all` profile, **`build 13066`, `commit e6411480e`**,
rebuilt *after* the commits per T-11); `preserve.py` **PASS on every hop separately** (0 lost / 0 renamed / 0 added; the
876 UNREACHABLE tile instances remain the pre-existing `TODO` #403 dead weight); `check-shlib-symbols.sh` **29/29** at
every hop; `check-gpu-faults.sh` clean on the kernel journal and every arm's log.  **All four text arms reproduce
byte-identically:** `1c5d32ac537d` (4B Q8_0, 1 GPU `-sm layer`, 100 chars), `1c5d32ac537d` (4B, 3 GPU `-sm tensor`,
100 chars), `9d322259ff60` (27B UD-Q4_K_XL, 2 GPU `-sm layer`, 91 chars) and `627b2ebd7792` (35B-A3B Q8_0,
`-ncmoe 24`, 2 GPU `-sm layer`, 89 chars, `MOE_EXPERT_HEATMAP=load`) **and** `627b2ebd7792` on the 3-GPU `-sm tensor`
arm.  **Prefill logits:** `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %** (base
`a230-pre-default.kld`, README's `-0.000000` is the same read).  **Op matrix on ONE device with `-j 8`** (the harness
change): `FLASH_ATTN_EXT` **7721/7721**, `MUL_MAT` **2876/2876**, `MUL_MAT_ID` **1097/1097**, `MEAN`/`SOFT_MAX`/`SUM_ROWS`
green.  **T-50 re-checked at the tip:** `nm -D libggml-hip.so.1.1.1` still finds
`ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` and **no** `..._tile_shall_use_sparse`.  No `fusion.cu`/`fusion.cuh`
in the tree.  `carry` -> **`e6411480e`**, tree **`02f6bc237`**.

### Phase 2 -- `D108`'s refresh of `0300` at the tip (2026-12-01, session 12): two code refreshes, one measured boundary, one finding left to the maintainer

| step | what | files | preserved | gates | notes |
|---|---|---|---|---|---|
| C-0300 | **block `0300` refresh (D108)** -- it stays TEMPORARY, is not retired and is not renumbered | 5 (+39/-13) | `PASS` | H0 (build 13067 @ `83e57a260`, shlib 29/29, all six text arms, KLD `0.000000` / 100.000 %, `FLASH_ATTN_EXT` 7721/7721, `MUL_MAT` 2876/2876, GPU faults clean) + the mode's own arms | see below.  `carry` -> **`83e57a260`**, tree **`0407e1800`** |

**What the refresh is, and why each part was needed.**  `0300`'s relaxation was cut against upstream's split rule as it stood at
`d35dc4d9e`; three things had moved by the snapshot tip.

1. **The arch gate was a blank cheque.**  `llama_model_create`'s refusal tested `== LLAMA_SPLIT_MODE_TENSOR`, so
   `-sm relaxed-tensor` skipped `llm_arch_supports_sm_tensor()` **entirely** -- every refused arch (ALiBi models, a
   state tensor with no split state, an unsupported fused op, and the rows upstream added inside this delta:
   `5a09582d8`'s RAON1, `dc8e7ebf5`'s single-device assignment does not touch it but the list did grow) was admitted
   under the relaxed mode for reasons the mode does not relax.  Now `llm_split_mode_is_tensor_like()` gates both modes
   and relaxed-tensor relaxes **exactly one row**, the MoE amax rescale's: the exception set is
   `llm_arch_mmid_down_bf16()` (flint/mellum/mistral4/laguna -- the rows the list tags `[TAG_MOE_AMAX_SCALE]`), every
   other refusal is kept, and the error names the mode that refused.  TENSOR's own behaviour is unchanged.
   **Controls (2 devices):** flint + `relaxed-tensor` loads; flint + `tensor` still refuses **with** the amax hint;
   **inkling2** (a refused, non-amax arch) + `relaxed-tensor` now reads
   `LLAMA_SPLIT_MODE_RELAXED_TENSOR not implemented for architecture 'inkling2'` -- the arm that used to pass the
   gate.  A `deepseek4` model (V4-Flash) is *not* on the list, so the relaxed mode legitimately proceeds there.
2. **`llama-bench` has its own `-sm` parser and a `split_mode_str()` that `GGML_ABORT`s on an unknown mode.**  The
   relaxation could therefore be neither parsed nor printed by the delivery's own bench instrument (`-sm
   relaxed-tensor` was an invalid value, and a printed relaxed-mode row would have aborted).  Both now name the mode;
   verified by running `-sm relaxed-tensor -p 8 -n 1` (the table's `sm` column reads `relaxed-tensor`).  The two
   `src/llama.cpp` "needs >= 1 devices" errors likewise name the actual mode instead of always `TENSOR`.
3. **The PER_DEVICE boundary is now written down and measured, not assumed.**  A temporary instrument (one
   `fprintf` at each `PER_DEVICE` production plus one at the meta backend's single-device compatibility check;
   removed, rebuilt, re-gated) read on **flint, 2 devices, `-sm relaxed-tensor`: 374 `PER_DEVICE` tensors produced at
   their `POOL_1D` sites, and 0 nodes mixing a single-device (`NONE`) source with a `PER_DEVICE` one.**  So the mode's
   mechanism is **non-vacuous** (T-10) and its consumers stay inside the layouts the meta backend already reconciles.
   A speculative widening of the `all_axes_none_or_mirrored` check (admitting `PER_DEVICE` beside `NONE`) was written,
   **measured as never firing, and reverted** -- the assert stays as the loud failure mode on the boundary, and the
   enum comment in `ggml/include/ggml-backend.h` records the measurement.

**No numeric movement:** flint `-sm layer` / `-sm relaxed-tensor` / `-sm relaxed-tensor LLAMA_MOE_AMAX_SKIP=1` all read
**85 chars `8ec5510e801e`** (D108's byte-identical evidence holds at the refreshed tree), and H0 reads
`1c5d32ac537d` (4B 1 GPU `-sm layer`), `1c5d32ac537d` (4B 3 GPU `-sm tensor`), `9d322259ff60` (27B 2 GPU) and
`627b2ebd7792` (35B-A3B 2 GPU `-sm layer` **and** 3 GPU `-sm tensor`).  Prefill KLD `0.000000` / 100.000 % at
`83e57a260`.

**Reported to the maintainer, NOT changed (a `TODO` row):** `src/models/qwen4exp.cpp:201` gates the delivery's
`LLAMA_SEQPAR` path on `model.split_mode() != LLAMA_SPLIT_MODE_TENSOR`.  The helper's own rule ("every *is this the
tensor path?* check must use `llm_split_mode_is_tensor_like()`") says convert it, and the placement is identical under
both modes -- but converting it would **engage a delivery feature on a mode it was never measured on**, so it keeps its
declines-with-a-census default until the maintainer decides.  The relaxation is therefore unaffected either way.

### Phase 3 — in progress (2026-12-01, session 12): the re-cut probe, two findings, and issue #406

**The re-cut was STARTED and is NOT finished.**  `rebase-261130/recut` is back at `81a22ceb7` (clean, nothing half-applied:
the `git am` was aborted per T-5).  Tooling for the next session is in `recut-tools/` (`resolve_single.py`,
`resolve_delta.py`, `blockidx.json` — the file→blocks index).  **The tree oracle is now `3f8f8aa25`** (`carry` =
`34a97ca2f`, after the #406 commit below), not the `0407e1800` the earlier rows quote.

| step | what | files | preserved | gates | notes |
|---|---|---|---|---|---|
| C-406 | **issue #406** -- a missing `#include <stdexcept>` in two delivery-ADDED files | 2 (+2) | (see below) | build `13067`→ re-built green, shlib 29/29, 4B text `1c5d32ac537d` | see below.  `carry` -> **`34a97ca2f`**, tree **`3f8f8aa25`** |

**Issue #406 ([@Nyshone](https://github.com/Nyshone)): a one-line include nobody on this box can miss.**  Block 0014's
`src/llama-kv-region.cpp` threw `std::runtime_error` without `<stdexcept>`; libstdc++ and libc++ reach that header
transitively through what the file already includes, the MSVC STL does not, so a Windows HIP build stops with
`no member named 'runtime_error' in namespace 'std'`.  The audit the report prompted is decidable — *a file the delivery
ADDS that names a `std::*_error` without the include* — and it found exactly one more, block 0015's
`src/llama-expert-gtt.cpp`.  Both fixed; **`scripts/check-windows-portability.sh` now fails on the class** (added files
only: an edited upstream file's exception use is upstream's include question), self-tested both ways — removing the
include from `llama-kv-region.cpp` fails the gate, restoring it passes.  The gate's header said it could not see a
missing `#include`; that is now narrowly false and the header says so.  Credit: `CONTRIBUTORS.md` row, `patches/README.md`
notes on 0014 and 0015.

**The re-cut probe's two findings (both must be handled at the cut).**

1. **A split DEFINITION across two blocks, which no gate can see.**  `ggml/src/ggml.c`: **block `0000` adds the BODY of
   `ggml_flash_attn_ext_add_kq_derived`** (comment, parameter list, body) **and block `0007` adds its one-line
   signature.**  So the r385 set's block-`0000` tree is not a compilable translation unit, and nothing noticed — there is
   no per-block build contract (r332) and `check-block-closure.py` asks about symbols, not about a definition's head.
   It is the `T-2` class (`git merge-file` splitting a definition) surviving into a shipped patch.  The re-cut must put
   the whole function in one block (`0007`, which also declares/uses it), which changes no byte of the final tree.
2. **Block `0000` alone meets 8 conflicted files at the new base** (`ggml/cmake/common.cmake`, `ggml/include/ggml.h`,
   `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-sycl/ggml-sycl.cpp`, `ggml/src/ggml.c`,
   `tests/test-alloc.cpp`, `tools/server/server-slot-sched.cpp`) — and 105 of the 563 files the set touches moved
   upstream in the 190-commit delta.  Three of the eight are single-block files (take the oracle whole, mechanically);
   the rest need the per-region treatment.  **Nothing is decided by this probe that a later session must honour** — it is
   a size measurement plus the two findings above.

**What the probe established for the next session.**  (a) `git am -3` with `merge.conflictStyle=diff3` gives the
patch's own pre-image inside each conflict, which makes the delivery's delta replayable — `recut-tools/resolve_delta.py`
does that for the mechanical majority (and refuses, loudly, the rest).  (b) A file touched by exactly ONE block can be
taken from the oracle whole (`recut-tools/resolve_single.py` uses `blockidx.json` to decide) — that is PROCEDURE §3's
"trim it back" rule made mechanical.  (c) An "upstream added the equivalent thing" conflict is decided by the oracle,
not by preference: e.g. `server-slot-sched.cpp`'s `server_prompt_cache::load` already exists at the new base, so block
0000 must NOT add its own copy — keep the current side.

---

## Obligation discharge — `A159`'s owed 134-shape A/B (`TODO` #403), CLOSED (2026-12-06, records-only)

`A159`'s row above records the port as landed with one **OWED** item: the 134-shape FA perf A/B was not neutral and
had no same-day control build, so the two coherent `q8_0` prefill losses were recorded rather than explained.  That
obligation is discharged, and **no ladder hop is owed for it**:

* the same-day control was recorded (pre-port `2ab780e9b` vs the r441 tree, one source path, matrix runs alternated
  A/B x3) and reads the 2026-11-30 baseline back at **124/133 shapes within ±2 %**, so the baseline itself was sound;
* the loss is **real and unchanged** (`q8_0` hsk 256 GQA 8 kv 32768, `nb=1024` **1.082x**, `nb=2048` **1.101x**);
* it is **localised to the generated code at the 256-VGPR cap** (same kernel instance / grid / workgroup / VGPR / LDS /
  config row / `parallel_blocks`, and the port spills less; `GGML_CUDA_FA_KV_NATIVE=0` keeps it), so the ladder did not
  carry a structural defect into the tree;
* the dead tile-instance removal `A219`/`A223`-`A229`/the later rows kept citing as `TODO` #403's dead weight is
  re-scoped and **decided not to be done**: only the tile family is unreachable, the cost is build-time only (1 TU at
  the shipped default, 72 at `FA_QUANTS=all`), and the change needs a tile-specific define split whose failure mode is
  a silent F16 tile fallback.  Re-entry: the next touch of the FA instance generator / `ggml_cuda_fattn_instances()`.

Record: [`Q8-PREFILL-FOLLOWUP.md`](Q8-PREFILL-FOLLOWUP.md) (+ `fa134-ab-261206.tsv`), `WORKLOG.md` 261206.006,
`INVARIANTS.md` r442-wip, `TODO` #403 retired.
