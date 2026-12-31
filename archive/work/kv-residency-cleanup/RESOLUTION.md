# kv-residency-cleanup — RESOLUTION (closed 2026-12-31)

**Status: CLOSED and archived.**  This campaign was the residue of the KV-residency campaign
(`TODO` #118, archived as [`../kv-residency/CLOSEOUT.md`](../kv-residency/CLOSEOUT.md)).  Its one mechanism
deliverable (the residency gate, P0) shipped on 2026-11-01 as `scripts/gate-kv-residency.sh` (gate 19,
`r206`); the fixed-count pool-size question closed at `r247` (`TODO` #313).  The remaining decisions and
record hygiene are disposed of here.  **No delivery patch, block, release, env var, option or `#define`
changed**; this close-out is records only, and no gate or `validate-set.sh` run is owed (`AGENTS.md` →
*Verify*, docs-only exemption).

## Disposition

| item | disposition | detail |
|---|---|---|
| §2.1 residency gate (P0) | **DONE** (`r206`) | `scripts/gate-kv-residency.sh` (gate 19); already wired into the release gate contract.  No work left. |
| §2.2 O1 “KV-grow” | **CLOSED — not offered** | The maintainer's decision: option (b), not offered.  The grow-only VMM region is already not selectable at runtime — `llama_kv_region_buft()` (the no-window region buffer type) serves only `--fit`'s measurement probe (`g_kv_region_probe`); `kv_region_buft_pick()` deliberately takes the region only when a window is active.  Its known limit is a refusal, not a soft fallback: on a slab-armed MoE shape (`35B-A3B -ncmoe 24 -c 262144`) the slab initially maps `free VRAM - reserve`, so the KV's later growth has to fight the arena and the run refuses at ~41k cells where the plain arm completes (measured in `archive/work/kv-residency/IMPLEMENTATION.md`, KNOWN LIMIT).  The lossless `--kv-window` (`LLAMA_KV_RESIDENT_CELLS`) is the shipped alternative; shipping O1 would need a new opt-in knob, an arena-yield or headroom gate, and its own gate ladder. |
| §2.3 window for a separate non-MTP draft | **CLOSED — already satisfied by the draft models' own SWA cache** | Every DFlash/DFlash2/DSpark draft GGUF on the fleet declares `attention.sliding_window`: DFlash2 2048 (`Qwen3.8-27B-DFlash2-Q4_K_M`, `Qwen3.6-35B-A3B-DFlash2-Q8_0`, `Qwen3.8-Flash-Next-DFlash2-Q8_0`, `Qwen4-35B-A3B-DFlash2-*`), Glimmer DFlash2 2048, Inkling DSpark 1024/1025, DeepSeek-V4 DSpark 128.  `llama_model_dflash::create_memory()` delegates to the base `create_memory_attn()`, which sees `hparams.swa_type != NONE` and builds `llama_kv_cache_iswa`; its SWA half is sized `min(size_base, n_swa * (unified ? n_seq_max : 1) + n_ubatch)`, so the draft cache scales with the declared window, not `-c`.  Measured on the current `r711` tree (Qwen3.8-27B Q4_K_M + DFlash2-Q4_K_M, `-c 32768`, q8_0 KV, 1 GPU): `print_info: n_swa = 2048`, `llama_kv_cache_iswa: creating SWA KV cache, size = 2560 cells`, `llama_kv_cache: size = 26.56 MiB (2560 cells, 5 layers)`, and `every layer has a 2048-position window: a prompt is ingested from its last 2048 positions` — against the target's `size = 1088.00 MiB (32768 cells, 16 layers)`.  A generic lossy ring for a draft model with no declared SWA would mirror `--spec-draft-kv-window` (default `0`; a window the request outgrows costs decode — measured −9.7 % MTP decode on a tensor split at 105k tokens past a 65536-cell window) and there is no such model in the fleet. |
| §2.4 pool-size policy above ~200k | **CLOSED at `r247`** (`TODO` #313) | The attendance-pool size is derived from the model (one decode band of the indexer working set), not a knob; a legacy numeric value or `auto` is accepted and ignored with a WARN. |
| §2.5 O6 portable (non-RDNA) provider | **CLOSED** | The delivery is RDNA-first by policy and a non-RDNA provider has no consumer. |
| §2.5 “the target context” | **RECORDED** | The single-GPU `-c 262144` Flash-Next `runme` shape is this campaign's target; the multi-device `-ncmoe` server shape is supported by the split window (`r204`, `TODO` #124) and measured there. |
| §2.5 per-cache window exemption (`LLAMA_KV_RESIDENT_CELLS_IDX`) | **CLOSED** | Never built, and moot: the attendance pool keeps the indexer cache resident by construction. |
| §2.5 k-quant indexer keys | **RECORDED as an accepted limitation** | The 256-element superblock does not divide `idx_dim = 128`; the fused indexer scorer and derived pool serve `q8_0`, the `q4`/`q5` family and `iq4_nl`, and k-quant indexer keys stay on the chain.  Added to `TODO.md`'s accepted-limitations list so `TODO.md` alone carries it (`archive/work/kv-residency/HANDOVER.md` §12.6, `BA-POOL-DESIGN.md` §10.3). |

## Evidence: the separate-draft cache is already windowed

Command (AMD R9700, `gfx1201`, ROCm 10.2, `r711` tree, run from `~/llama.cpp`):

```bash
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ./build-rocm/bin/llama-cli \
  -m /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf \
  -md /llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 -c 32768 -ngl 99 -sm layer -mg 0 \
  -ctk q8_0 -ctv q8_0 -p "The capital of France is" -n 1 --seed 42 --temp 0 \
  --single-turn --no-display-prompt -lv 4
```

Log excerpts (draft model and its cache, target cache for contrast):

```text
print_info: n_swa                 = 2048
llama_kv_cache: size = 1088.00 MiB ( 32768 cells,  16 layers,  1/1 seqs), K (q8_0):  544.00 MiB, V (q8_0):  544.00 MiB
llama_kv_cache_iswa: creating non-SWA KV cache, size = 32768 cells
llama_kv_cache_iswa: creating     SWA KV cache, size = 2560 cells
llama_kv_cache:      ROCm0 KV buffer size =    26.56 MiB
llama_kv_cache: size =    26.56 MiB (  2560 cells,   5 layers,  1/1 seqs), K (q8_0):   13.28 MiB, V (q8_0):   13.28 MiB
common_speculative_impl_draft_dflash: - every layer has a 2048-position window: a prompt is ingested from its last 2048 positions
```

`2560 = GGML_PAD(2048 + n_ubatch, 256)` for the draft's default `n_ubatch`; the draft's KV is already `O(window)`,
not `O(-c)`.  The model files' `attention.sliding_window` keys were read directly with a GGUF header parser.

## Records

`archive/work/kv-residency-cleanup/README.md` (historical brief, status updated and links fixed),
`archive/work/kv-residency/README.md` + `CLOSEOUT.md`, `archive/work/host-expert-parity/README.md` (links
updated to the archive path), `wip/CAMPAIGNS.md` (row removed, archived note added), `TODO.md` (k-quant indexer
accepted limitation), `AGENTS.md` / `MANIFESTS.md` / `scripts/README.md` / `scripts/gate-kv-residency.sh`
(stale `wip/` path pointers updated), `WORKLOG.md` `261231.010`.  No delivery patch, release or `TODO` open item
was changed; no release/tag/push was made.
