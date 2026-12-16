# WIP PR #525: Server L2 NVMe/Disk Prompt-Cache Persistence (`r540` Rework)

## Summary

Adds an optional L2 disk/NVMe tier beneath `llama-server`'s in-RAM prompt cache (`server_prompt_cache`), enabled strictly when the user supplies `--cache-disk-path <dir>` (with quota `-cdisk, --cache-disk <MiB>`, default `32768` MiB when `--cache-disk-path` is set; `0` disables L2, `-1` = unlimited):

- **Default-OFF, zero behavior change when unset**: when `--cache-disk-path` is not set (or `--cache-disk 0`), L2 is inert, no files are touched, and all RAM prompt-cache accounting and `-lv 4` census lines match stock `r540` verbatim.
- **Persistent spill, restart recovery, and `--sleep-idle-seconds` wake restore**: states evicted from L1 RAM (or flushed on `--sleep-idle-seconds` / server destroy) spill atomically (`<hash>_<seq>.kvcache.tmp.<pid>` -> `<hash>_<seq>.kvcache`) with independent metadata and payload XXH64 checksums, re-index at startup, and re-hydrate back into L1 RAM on hit.
- **Layout-derived compatibility fingerprint (schema v3)**: derives the compatibility hash directly from the live `llama_memory_i::state_layout_hash()` across all 10 concrete `llama_memory_*` implementations (covering per-layer K/V/recurrent/indexer tensor presence, `LLAMA_QSA_KEYS_ONLY`, tensor types, row bytes, `v_trans`, `n_swa`, `has_cell_ext()`, `n_rot_k/v`, `n_stream`, DSV4 state versions/ratios/sizes/rollback planes, rollback toggles) plus backend split and batch geometry, skipping mismatched files cleanly at startup.

## Baseline & Patch Provenance

| Item | Value |
|---|---|
| Target delivery baseline | `v20-8e821c729-r540` (`stew675/llama-cpp-rdna-boosts` `9c311237`, canonical delivery tree `6935cc46f6d60f42d039581075101a354f4891d9`) |
| Patch file | [`0001-server-prompt-cache-l2-disk-spill-persistence.patch`](0001-server-prompt-cache-l2-disk-spill-persistence.patch) |
| Patch size | `168,292` bytes |
| Patch SHA-256 | `70fb68e7a5471115fc966e0f4b03ebe72fece3f9b2fc9e8e09bfe38f4ab5c226` |
| Diffstat | `30 files changed, 2747 insertions(+), 134 deletions(-)` |
| Patched delivery tree SHA (`git am --whitespace=error` on `r540`) | `ebef3092936dc7127611245765d1de683945d399` |
| Companion gate script | [`gate-cache-disk.sh`](gate-cache-disk.sh) (`17,921` bytes, `bash -n` clean, live end-to-end `ALL_GATE_CACHE_DISK_PASS`) |

## Resolution of PR #525 Review Blockers (`#issuecomment-7756470592`)

1. **Clean `r540` rebase (issue `#538` conflict resolved)**:
   - Rebased cleanly onto `v20-8e821c729-r540`, preserving issue `#538`'s unified-KV solo compaction (`compact_solo_slot()`) and `save_clear_idle_slots_before_restore()`.
   - Applies with zero fuzz and zero warnings under `git am --whitespace=error`.
2. **`scripts/gate-cache-ram.sh` census format compatibility restored**:
   - Restored exact stock `-lv 4` trace formats:
     - `cache footprint: %.3f MiB reserved = %.3f MiB in %zu state(s) + %.3f MiB spare in %zu buffer(s), limit %s`
     - `- prompt %p: %d tokens, checkpoints: %zu, %.3f MiB of state, %.3f MiB reserved`
   - When `--cache-disk-path` is unset, no disk census line is emitted. When L2 is active, disk totals are emitted on a separate `cache disk footprint: %.3f MiB in %zu disk state(s) (total prompts=%zu), limit %s` line (printing `none` when `--cache-disk -1`, matching `cache footprint:`) so `gate-cache-ram.sh`'s regex parser remains unbroken whether L2 is off or on.
3. **Layout-derived compatibility fingerprint (schema v3)**:
   - Added `virtual uint64_t llama_memory_i::state_layout_hash() const` (`src/llama-memory.h`), `LLAMA_API uint64_t llama_memory_state_layout_hash(const llama_memory_t)` (`src/llama-ext.h`, `src/llama-memory.cpp`), and overrides across all 10 concrete memory classes (`llama_kv_cache`, `llama_memory_recurrent`, `llama_kv_cache_dsv4`, `llama_kv_cache_iswa`, `llama_kv_cache_msa`, `llama_kv_cache_dsa`, `llama_kv_cache_dsa_iswa`, `llama_memory_hybrid`, `llama_memory_hybrid_iswa`, `llama_memory_hybrid_idx`).
   - `compute_prompt_cache_fingerprint()` (`tools/server/server-context.cpp`) upgraded to schema `v3`, mixing target and draft `state_layout_hash()`, `LLAMA_QSA_KEYS_ONLY`, `LLAMA_RS_MOVED_OUT_ROLLBACK`, `LLAMA_KV_ROWS_DISABLE`, backend split (`-sm`, `main_gpu`, `-ts`, `n_cpu_moe`, devices, threads), and target/draft `n_batch`/`n_ubatch`.
   - Verified live on `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`qwen4exp`) switching `LLAMA_QSA_KEYS_ONLY=1 -> 0`: fingerprint changed (`9e483e7b142f1739 -> fb44d084dcf30e38`), `scanned=1 loaded=0 skipped=1`, zero restore errors.
4. **Generated CLI docs updated (`check-gen-docs.sh` contract)**:
   - Regenerated `tools/server/README.md` via `llama-gen-docs` (`+2` lines documenting `--cache-disk-path` and `-cdisk, --cache-disk`).
   - Verified `0` diff on `tools/cli/README.md` and `tools/completion/README.md`, and `0` content drift on re-running `llama-gen-docs`.
5. **`ReuseAnchor` (`LLAMA_SERVER_CKPT_BRANCH_ANCHOR*`) removed**:
   - Live testing on `Qwen4-35B-A3B` (GDN hybrid) with `LLAMA_SERVER_CKPT_BRANCH_ANCHOR=1` vs `=0` confirmed that splitting prefill mid-ubatch at an arbitrary shared-prefix boundary `n_prefix` changes ubatch chunking across GDN/MMQ/MMB boundaries and alters greedy output text relative to baseline even with `GGML_CUDA_MMB=0`.
   - Because shipping an opt-in default-off feature violates repo policy while making it default-on cannot guarantee greedy parity on GDN hybrids, `ReuseAnchor` (`LLAMA_SERVER_CKPT_BRANCH_ANCHOR*` and `branch_anchor_pos`) has been removed completely from PR #525. Every L2 arm in this PR maintains byte-for-byte greedy identity.

## Verification

### Host Environment

- **Host**: Windows 11, 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each), 64 GiB RAM, ROCm `10.0.3688.0`, Clang/LLVM `rocm_sdk_core`.
- **Build note**: Compiling `r540` locally on Windows required the uncommitted 1-line upstream Windows fix in `ggml/src/ggml-backend.cpp:4803` (submitted separately as PR #541; **not** included in this patch). The 2-GPU `-sm layer` `qwen4exp` test ran with `AMD_SERIALIZE_COPY=1` (separate WDDM non-P2P peer-copy fix submitted as PR #543).

### Static & Unit Checks

| Check | Result |
|---|---|
| `git am --whitespace=error` on clean `r540` worktree (`6935cc46...`) | **PASS** (tree `ebef3092936dc7127611245765d1de683945d399`, 0 warnings) |
| `git diff --check 5d601fbe1..HEAD` | **PASS** (0 findings) |
| `scripts/check-system-headers.py --diff-from 5d601fbe1` | **PASS** (`30` delivered files, `2745` inserted lines judged, `0` findings) |
| `scripts/check-windows-portability.sh --diff-from 5d601fbe1` | **PASS** (`29` C/C++ files scanned, `0` findings) |
| `scripts/check-windows-paths.sh` | **PASS** (`6354` tracked paths, longest `172` chars) |
| `llama-gen-docs` regeneration check | **PASS** (`+2` lines in `tools/server/README.md`, `0` drift on re-run) |
| `bash -n wip/prompt-cache-l2-r526/gate-cache-disk.sh` | **PASS** |
| `tests/test-server-component.cpp` (standalone Win32 build & run) | **PASS** (`65` tests, `404` assertions incl. `127` in `test_server_prompt_cache_l2`, `0` failures, `0` skipped) |
| `tests/test-batch-alloc.cpp` syntax check | **PASS** (`RC=0`) |

### Live Hardware Acceptance Matrix (`gate-cache-disk.sh` on 2x R9700 `gfx1201`)

Executed directly via `bash wip/prompt-cache-l2-r526/gate-cache-disk.sh` (`exit_code=0`, `ALL_GATE_CACHE_DISK_PASS`):
- Primary `MODEL`: `Qwen4-35B-A3B-Q4_K_M` (`-ngl 99 -c 8192 -fa on -ctk q8_0 -ctv q8_0 -b 1024 -ub 512`, `HIP_VISIBLE_DEVICES=0`)
- Secondary `MODEL_QWEN4EXP`: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`qwen4exp`, `-sm layer -ncmoe 12 -ngl 99 -c 8192 -fa on -ctk q8_0 -ctv q8_0`, 2x R9700 with `AMD_SERIALIZE_COPY=1`)

| Arm | Scenario | Measured Result (`dac168e96`) | Verdict |
|---|---|---|---|
| **ARM 1** (`arm1_default_off`) | Default-OFF `gate-cache-ram.sh` regex compatibility (`-np 2`, `LAZY_IDLE_SLOTS=0`) | `foots=6`, `entries=8`, `max_state=206.7 MiB`, `disk_line=False`, greedy text identical | **PASS** |
| **ARM 2** (`arm2_l2_restart`) | L2 spill -> full process restart -> warm L2 restore | `files=1`, `loaded=1`, `fp=9fd9179685fc9af1`, `prompt_cache_l2 restore hit`, cold `prompt_n=1467` -> warm `prompt_n=4`, byte-for-byte greedy identical; stock `cache footprint:` + `- prompt 0x...:` + `cache disk footprint:` all intact | **PASS** |
| **ARM 3** (`arm3_sleep_wake`) | `--sleep-idle-seconds 3` -> destroy-flush to L2 -> wake restore | `slept=True`, `prompt_cache_l2 restore hit`, wake `prompt_n=4`, byte-for-byte greedy identical to ARM 2 cold | **PASS** |
| **ARM 4** (`arm4_fp_ctkv_f16`, `arm4_fp_ub_256`) | KV type & ubatch geometry fingerprint rejection (`-ctk/-ctv f16`, `-ub 256`) | `-ctk/-ctv f16` (`fp=42c01e2cdd7030c3`), `-ub 256` (`fp=4d6d19085f67d1c0`) both != `9fd9179685fc9af1`; each `loaded=0 skipped=1` | **PASS** |
| **ARM 4** (`arm4_qsa_keys_only`) | `qwen4exp` `LLAMA_QSA_KEYS_ONLY=1 -> 0` fingerprint rejection | `fp1=9e483e7b142f1739` != `fp0=fb44d084dcf30e38`, `loaded=0 skipped=1`, zero restore errors | **PASS** |
| **ARM 5** (`arm5_corrupt_payload`, `arm5_corrupt_meta`) | 1-bit payload flip (`offset=len/2`) & 1-bit metadata flip (`offset=132`) | Both logged expected checksum mismatch (`payload checksum mismatch` / `metadata checksum mismatch`), fell back cleanly to fresh prefill with byte-for-byte greedy identity | **PASS** |
| **ARM 6** (`arm6_quota_rehydrate`) | Tight `-cdisk 290` LRU eviction + L1 RAM re-hydration | `evicting oldest L2 file` triggered, final disk usage `206.7 MiB <= 290 MiB`, `tmps=0`; re-hydration arm hit disk once (`disk_hits=1`) then served subsequent hit from L1 RAM (`ram_hits>=1`), byte-for-byte greedy identical | **PASS** |
| **ARM 7** (`arm7_ckpt_reuse`) | `LLAMA_SERVER_CKPT_REUSE=1` vs `=0` regression check (`Qwen4-35B`) | Greedy output identical across 3 shared-prefix branches, `created_on=4 < created_off=6`, `superseding=0` | **PASS** |

*(Also verified in pre-amend `r540` gate run: `-sm tensor` split mismatch rejected with `loaded=0 skipped=1`, and tight-RAM default-OFF eviction bounded `worst_res=333.09 / 360 MiB` with `spares=1`, `evict=2`.)*

### Untested on This Host (For Maintainer Linux ROCm 10.2 Verification)

- Linux build & `scripts/validate-set.sh` full patch-series CI
- `gfx1100` (`fingon`) and `gfx1151` (`halo`) runtime runs (this host has `gfx1201` only)
- Full Linux runs of `scripts/gate-cache-ram.sh`, `scripts/gate-park-idle-slots.sh`, `scripts/gate-kv-admit.sh`, `scripts/gate-prefill-logits.sh`, and `scripts/gate-ckpt-reuse.sh`

---

## Ready-to-Fold Documentation Drafts

### `ENVIRONMENT.md` §63 Draft

```markdown
## 63. Server L2 NVMe/disk prompt-cache persistence — `--cache-disk-path` / `-cdisk` (`--cache-disk`)

**Off by default; enable with `--cache-disk-path <dir>` (default quota `-cdisk, --cache-disk 32768` MiB when
`--cache-disk-path` is set; `-1` for unlimited, `0` disables L2).**  When enabled, prompt-cache states evicted
from `--cache-ram` (or flushed during `--sleep-idle-seconds` sleep / server shutdown) are spilled atomically to
`<dir>` as `.kvcache` files, re-indexed on server restart when the layout-derived compatibility fingerprint
(schema v3) matches, and re-hydrated back into RAM on hit.  When `--cache-disk-path` is unset, L2 is inert and
stock `--cache-ram` behavior and `-lv 4` census lines are unchanged.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_CACHE_DISK_WRITE_THROUGH` | unset / `0` = spill-on-evict | tuning (policy) | `1` writes each saved prompt-cache state to L2 disk eagerly on save (while keeping it in RAM) so states survive an unclean crash before L1 eviction; only read when `--cache-disk-path` is active. |

*Diagnostics, log lines, fingerprint schema and `gate-cache-disk.sh` are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §63;
the CLI options are in the generated `tools/server/README.md`.*
```

### `DIAGNOSTIC.md` §63 Draft

```markdown
## 63. Server L2 NVMe/disk prompt-cache persistence

When `--cache-disk-path <dir>` is active (and `-cdisk, --cache-disk` is non-zero), `llama-server` emits:

- Startup index summary (`SRV_INF`, visible at default verbosity):
  `prompt_cache_l2: path=<dir> limit=<L> MiB scanned=<S> loaded=<N> skipped=<K> disk=<D> MiB fp=<16-hex> wt=<0|1>`
  where `fp` is the schema-v3 layout-derived compatibility fingerprint incorporating
  `llama_memory_state_layout_hash()` (target and draft, covering per-layer K/V/recurrent/indexer tensor
  presence including `LLAMA_QSA_KEYS_ONLY`, tensor types, row bytes, `v_trans`, `n_swa`, `has_cell_ext()`,
  `n_rot_k/v`, `n_stream`, DSV4 state versions/ratios/sizes/rollback planes, and rollback settings) plus backend
  split and batch geometry.  Files whose stored fingerprint differs are counted in `skipped` and left untouched
  on disk.
- Per-update L2 census (`SRV_TRC`, `-lv 4`):
  ` - cache disk footprint: <D> MiB in <N> disk state(s) (total prompts=<T>), limit <L>`
  emitted beside the unchanged stock `cache footprint:` and `- prompt 0x...:` lines (using `limit none` when
  `--cache-disk -1`) so `scripts/gate-cache-ram.sh` parses identically whether L2 is off or on.
- Corruption / restore fault handling (`SRV_WRN` / `SRV_ERR`): independent XXH64 checksums guard metadata and
  payload; a 1-bit flip logs `metadata checksum mismatch` or `payload checksum mismatch`, falls back cleanly to
  fresh prefill, and quarantines repeatedly failing entries without aborting the server.

Gate: `gate-cache-disk.sh` (default-OFF `gate-cache-ram.sh` regex compatibility, spill/restart warm restore,
`--sleep-idle-seconds` wake restore, fingerprint rejection including `LLAMA_QSA_KEYS_ONLY`, 1-bit corruption
fallback, `-cdisk` LRU eviction + L1 re-hydration, and `LLAMA_SERVER_CKPT_REUSE` parity).
```
