# MEASUREMENTS — expert-bundles

This file is the campaign's scoreboard.  Every number names the box, tree, branch tip, command and arm.
Raw logs stay local; extracted numbers, commands and hashes are committed here.

## 0. Protocol

* Timing arms: idle box, never in parallel, at least 3 repetitions (use interleaved/A-B-B-A for comparisons).
* Text/hash arms: **no `-lv` at all**; census arms: **`-lv 4` separately** (never in the same arm).
* Fresh-process comparisons: pin `ROCBLAS_USE_HIPBLASLT=0` on both arms; do not add another ROCm to
  `LD_LIBRARY_PATH`.
* MoE arms: pin `MOE_EXPERT_HEATMAP=load` (and record the `.moe-heatmap` file hash) so residency prior is
  deterministic; label cold/warm page cache.  Heatmap sha256 on this box:
  `14b2fca5218d4308c796dda1dcf5b227a2c62a3b080a4244d307ffd392fb7d78` (unchanged by every run; `load` is
  read-only and the teardown logs `heat map ... is read-only; seeding from it, not updating it`).
* Multi-device: pin `HIP_VISIBLE_DEVICES`; record device count and split mode (`-sm layer` / `-sm tensor`).
* Model geometry facts for `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4`:
  target GGUF: 1048 tensors, 40 trunk blocks, **28 MoE layers** (`blk.3`..`blk.37`), 56 expert tables
  (`ffn_up_exps` + `ffn_down_exps`), 512 experts/table, top-10 routed, 1,671,168 B (1.59375 MiB) per
  expert slice, 44.625 GiB expert set; no `ffn_gate_exps`; up and down are separate 855,638,016 B tensors.
  No-hit traffic per token = 892.5 MiB; 4-token verify unique experts/table ≈ 38.84 (≈ 3.39 GiB if all miss).
  The separate MTP draft GGUF adds 2 more expert tables (`blk.40.ffn_up/down_exps`, same 512 x 1,593.75 KiB
  geometry), so a trace of a target+draft run carries 58 tables (29 layers x 2).
* Stage-0 prompt.  The long prompt is
  `archive/work/nemochonk-followup/prompts/prompt-8192.txt`
  (36,898 B, sha256 `35cb537350c204cf0ad1aa571715e8a46a25665884ad3b58a522ae1854611c48`, 8,206 prompt tokens
  including BOS on this tokenizer).  Without `--ignore-eos` the model stops at 363 generated tokens; the
  baseline arms add `--ignore-eos` to force exactly **1,024** generated tokens, as requested.
* Raw logs for this session: `/home/stew675/eb-baseline/` (local, not committed; ~57 MiB including the trace).

## 1. Environment and tree (fill in every time it changes)

| field | value |
|---|---|
| date (local) | 2027-01-01 |
| hostname / box | `radix` (primary gfx1201 box) |
| deliverable branch / tip | `wip/expert-bundles` / `9be5c2068a0f844142dd9fd5c34126f8958acb5c` before this session's docs commit |
| code branch / tip | `wip/expert-bundles` / `d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de` (no campaign code commits; same tree as `rdna-boosts`) |
| `release.json` release / base / base_tree / tree / tip | `v20-2836c22f3-r726` / `2836c22f3` / `a553bb5e775933583361db8f88d8ce9431acfbb2` / `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` / `d4d3a0e23` |
| `~/llama.cpp` HEAD / HEAD^{tree} | `d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de` / `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` |
| GPU / driver / ROCm | 1 usable device: AMD Radeon AI PRO R9700 (gfx1201), 32,624 MiB VRAM reported by ggml (iGPU gfx1036 filtered out by the arch server); kernel/driver `7.3.11-300.fc45.x86_64`; ROCm 10.2.0 (`/opt/rocm-10.2.0-gfx120X`, libamdhip64 7.17.26434) |
| RAM / CPU | 93 GiB RAM (~80 GiB available); AMD Ryzen 7 9800X3D 8-Core / 16 threads |
| model file(s) + sha256 | target `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (53,382,640,032 B) sha256 `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`; draft `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3,530,462,432 B) sha256 `36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19`; heatmap `...moe-heatmap` (233,888 B) sha256 `14b2fca5218d4308c796dda1dcf5b227a2c62a3b080a4244d307ffd392fb7d78` |
| build | `~/bin/build-llama-rocm` rc 0 (`build-rocm`, warm no-op build, 0.87 s); binaries timestamped 2027-01-01 11:11; `llama-cli --version` build 13901, commit d4d3a0e23, Clang 24.0.0 |

Common MoE environment for every arm below (runme-equivalent plus deterministic pins):
```bash
HIP_VISIBLE_DEVICES=0 \
MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
LLAMA_MTP_INGEST_TAIL=8192 GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024
```

## 2. Baseline (Stage 0) — NemoChonk MXFP4

Command family (full commands are in the B0–B8 rows):
`HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 LLAMA_MTP_INGEST_TAIL=8192 GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024 ~/llama.cpp/build-rocm/bin/<tool> -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngl 99 -ncmoe 40 -lme mirror --load-mode dio --lazy-mode off --bimodal on -c 16384 -b 8192 -ub 8192 -fa auto -ctk q8_0 -ctv q8_0 -t 15 -Cr 1-15 --cpu-strict 1 ...`

| id | arm | exact command / settings | result | notes |
|---|---|---|---|---|
| B0 | tree/build | see §1 | `~/bin/build-llama-rocm` rc 0; binaries 2027-01-01 11:11 | no code change in `~/llama.cpp` |
| B1a | prefill pp512 | `llama-batched-bench -npp 512,2048,8192 -ntg 1 -npl 1` (+ common MoE env/flags above) ×3 reps | **1327.3 / 1355.7 / 1324.8 t/s** (S_PP) | `-ntg 1` is only to make batched-bench emit rows; arena 16779 MiB initial, no draft model loaded, bimodal 9 complete layers (18 tables, 14724 MiB) |
| B1b | prefill pp2048 | same invocation, rep values | **2210.0 / 2423.3 / 2434.6 t/s** | rep 1 lower (cold/first-size effect) |
| B1c | prefill pp8192 | same invocation, rep values | **3995.6 / 4155.8 / 4367.1 t/s** | primary prefill anchor; warm batched-bench without the draft reserve |
| B2 | decode plain (`-n 1024`, 8192-token prompt) | `llama-cli -m <target> --spec-type none -f archive/work/nemochonk-followup/prompts/prompt-8192.txt --ignore-eos -n 1024 --seed 42 --temp 0 --single-turn --no-display-prompt` (+ common flags) ×3 reps, no `-lv` | **62.4 / 62.5 / 62.5 t/s** generation; prompt footer 2527.9 / 2536.9 / 2535.4 t/s; hash **4423 chars sha=8bfdf91d3633** (3/3 identical) | generation is exactly 1024 tokens; llama-cli prompt footer includes the first-pass arena/bimodal work |
| B3 | decode MTP-3 (`-n 1024`, 8192-token prompt) | same as B2 plus `-md <mtp gguf> --spec-type draft-mtp --spec-draft-n-max 3` ×3 reps, no `-lv` | **104.8 / 104.9 / 104.7 t/s** generation; prompt 2557.4 / 2558.9 / 2563.1 t/s; hash **4423 chars sha=8bfdf91d3633** (3/3 identical, equal to B2) | acceptance from the separate `-lv 4` arm: **0.68594 (688 accepted / 1003 generated), mean len 3.05**, acc/pos (0.815, 0.660, 0.579) |
| B4 | server-shaped (runme flags, `-c 16384`) | `llama-server --alias ... --model <target> --fit off --top-k 0 --port 8033 --threads 15 --parallel 1 --top-p 1.0 --min-p 0.005 --verbosity 3 --cpu-strict 1 --predict 1024 --cpu-range 1-15 --threads-http 4 --load-mode dio --cache-ram 0 --ctx-size 16384 --flash-attn auto --temperature 1.0 --batch-size 8192 --ubatch-size 8192 --n-gpu-layers all --no-kv-unified --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 64 --cache-idle-slots --reasoning-preserve --checkpoint-min-step 4096 --reasoning-budget 32768 --lazy-mode off --model-draft <mtp gguf> --spec-type draft-mtp --spec-draft-n-max 3 --chat-template-kwargs '{"reasoning_effort":"low"}' -ncmoe 40 -lme mirror --bimodal on`; POST `/completion` prompt-8192, `n_predict=1024`, `temperature=0`, `top_k=1`, `seed=42`, `ignore_eos=true`, `cache_prompt=false` | prompt **2661.72 t/s** (8192 tok / 3077.7 ms); generation **75.27 t/s** (1024 tok / 13590.4 ms); `draft_n=1344`, `draft_n_accepted=574` (logged `draft acceptance = 0.42708`, mean len 2.28); `MoE arena = 0.9399 (948020 hit / 1008660 reaches)`, arena 19214.2 MiB | server runme arm, not directly comparable to CLI (HTTP/server draft accounting); `--ctx-size` reduced from runme's 262144 to 16384 for the 8192+1024 shape; server was stopped before teardown census (B7 has the full census) |
| B5 | greedy text hashes | B2/B3 commands (no `-lv`), hashes via `scripts/extract-generated.py` | plain **4423 chars sha=8bfdf91d3633**; MTP-3 **4423 chars sha=8bfdf91d3633**; both with `MOE_EXPERT_HEATMAP=load` pinned.  Prompt hash `35cb5373…`; heatmap hash `14b2fca5…` | plain == MTP-3; 3 repeats each identical.  (Earlier prompt-8192 runs without `--ignore-eos` stopped at 363 tokens and are not the baseline.) |
| B6 | prefill-logit base | `scripts/gate-prefill-logits.sh --record --base ~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld --model <target> --kv q8_0 --ctx 8192 --chunks 1 --ub 8192 --threads 15 --extra "-ncmoe 40 -lme mirror --load-mode dio --lazy-mode off --bimodal on -Cr 1-15 --cpu-strict 1" --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,LLAMA_MTP_INGEST_TAIL=8192,GGML_CUDA_MMB_I8=1,GGML_CUDA_MMB_I8_MIN_T=1024"` | **base PPL = 6.5293**; self-compare KLD `-0.000000`, same-top-p **100.000 %**; base sha256 `a5dbcff4e39b73f10d2893b2bd04b7c207cb8ce52fcbc8cc94a512d379cc78ff` (2.0 GiB); meta at `...kld.meta` | explicit `--base` used because the auto-generated name exceeded NAME_MAX with the full pin/extra list; ROCm `rocm-10.2.0-gfx120X`, host `radix`, build `d4d3a0e23`; GPU kernel journal clean |
| B7 | `-lv 4` census (plain + MTP-3, 8192-token prompt, `-n 1024`, `--ignore-eos`) | B2/B3 commands + `-lv 4`, separate runs, logs `B7-plain-8192-ie.log` / `B7-mtp-8192-ie.log` | plain: arena **21687.8 MiB / 45696.0 host experts (47.5 %)**, final slots 13998, resident 22309.3 MiB; L1 marginal slots min/med/max 192/263/404, prior 91.23→92.45 %, settle raised 18 layers; expert cache **h=0.9371** (547967/584740), hits 547967 fills 13031 colds 23742, H2D 58607.0 MiB / ~1044 tok = **56.14 MiB/token**; host pool L2 **MIRROR 512/512, 28672 slots, 45696.0 MiB pinned, h=1.0000**; device-remap submirror hits 37668 repairs 19844 fallbacks 0 (hit 65.50 %, sync_free 100 %, timeouts 0); split-after-down 28 down-table splits, graph 86 splits; bimodal pinned **9 complete layers (18 tables, 14724.0 MiB)**; bounce ring 4.8 MiB, 13619 reuses; per-expert storage reads (bounce seed) 13622 reads / 21710.1 MiB / 4732 ms / 4587.9 MiB/s; decode_dedup off (raw=0); staged in-place 0; take-over 57568 decline_all=0. **MTP-3:** arena **19188.8 MiB / 45696.0 (42.0 %)**, final slots 12056, resident 19214.2 MiB; L1 slots 192/192/296, prior 85.63→86.37 %, settle no growth; **h=0.9570** (728275/760970), hits 728275 fills 15212 colds 17483, H2D 52107.7 MiB / ~1357 tok = **38.40 MiB/token**; host pool L2 same mirror h=1.0000; submirror hits 9233 repairs 9695 hit 48.78 %; bimodal pinned **6 complete layers (12 tables, 9816.0 MiB)**; bounce ring 4.8 MiB, 12053 reuses; seed reads 12056 / 19214.2 MiB / 4111 ms / 4674.3 MiB/s; take-over 18984 decline_all=0; draft acceptance 0.68594 (688/1003). | Both: `transport: --bimodal active -> STAGE (8188 tok)`.  **Coalesced prefill span line absent (0 reads)** and **parallel decode reads line absent (0 waves)**: this shape is a full pinned L2 mirror with no disk-backed demand misses; spans/waves are not reached.  CPU-miss pool not tested (opt-in default off).  Plain vs MTP text arms are separate (no `-lv` in B2/B3/B5). |
| B8 | routing trace | B3 command + `-lv 4` + `MOE_EXPERT_TRACE=/home/stew675/eb-baseline/nemochonk-mtp-1024-dm0.trace MOE_EXPERT_TRACE_MIB=1024 GGML_MOE_DEVREMAP=0 GGML_MOE_DEVREMAP_SUBMIRROR=0` | **19,072 records (18,984 D + 88 P), 20.6 MiB, 58 tables (56 target + 2 draft)**, 354 passes, ~17,218 tokens.  Decode unique experts/table: `n_tok=1` 10.00; `n_tok=2` **17.86** (raw 20); `n_tok=4` **26.03** (raw 40); `n_tok=13` 63.96 (raw 130); overall uniq/raw 0.6528.  Rows per unique D expert: mean **1.538** (dist 1:327140, 2:95838, 3:45564, 4:25634, 5:96, ...).  Adjacent-ID runs among unique D experts: mean **1.054**, max 5 (length 1:444824, 2:23430, 3:890, 4:38, 5:2).  Replay (`--arena-mib 19214 --seed sidecar:<heatmap> --score-band decode`): shipped h 0.9359 vs logged 0.9571 (uniform-slot model, −0.0212), static 0.9687, quota **0.9388** with MiB/token 54.59 vs shipped 57.24 (−4.6 %), window 0.9359. | **Shape caveat:** the default `GGML_MOE_DEVREMAP=1`/submirror path bypasses the decode trace hook — a trace with defaults captured only 144 records (88 P + 56 D from one pass).  Disabling devremap reaches the eager host hook and records the full decode routing; text/routing is unchanged (draft acceptance and cache h match the default MTP arm within 0.0001).  Trace contains target + draft expert tables (58 T lines).  This is the Stage-1 analysis input; Stage-1 knob A/Bs are still TBD. |

## 3. Stage 1 — existing-knob A/Bs and trace analysis

| arm | baseline | knob / value | prefill | decode plain | decode MTP-3 | text hash | notes |
|---|---|---|---|---|---|---|---|
| dedup | TBD | `MOE_EXPERT_CACHE_DEDUP=1` | TBD | TBD | TBD | TBD | |
| pool sizing | TBD | `MOE_HOST_POOL_SIZING=1` | TBD | TBD | TBD | TBD | host-pool shape |
| arena sizing | TBD | `MOE_EXPERT_CACHE_SIZING=0` | TBD | TBD | TBD | TBD | |
| CPU pool (opt-in, numeric caveat) | TBD | `MOE_CPU_MISS_POOL=auto` | TBD | TBD | TBD | TBD | do not default-on |
| arena/lme sweep | TBD | values: TBD | TBD | TBD | TBD | TBD | |

Trace analysis (Stage 1; preliminary numbers from the Stage-0 B8 trace):
* unique experts per table per token / per 4-token verify: **per token 10/10**; per 4-token verify batch **26.03 unique / 40 raw ids** mean (min 13, max 40); 2-token verify **17.86 / 20**.
* adjacent-ID runs among decode misses: **not yet isolated to misses**; among all unique routed D experts the run distribution is 1:444,824 / 2:23,430 / 3:890 / 4:38 / 5:2 (mean 1.054), i.e. almost all isolated -> span grouping on decode IDs has little to coalesce.
* per-expert row-count distribution: **mean 1.538 rows/unique expert** (1:327,140; 2:95,838; 3:45,564; 4:25,634; 5+: ~300) -> row-aware priority would focus on the repeated-top-expert minority; the exact miss-weighted split is Stage 1 work.
* up/down residency divergence under current tables: **TBD** (needs a per-table residency replay; current trace replay models uniform slots and logs shipped h 0.9359 vs logged 0.9571).
* Preliminary replay signal: quota (`--policies quota`) reads h 0.9388 vs shipped 0.9359 and −4.6 % MiB/token, while static top-f is 0.9687 — the per-layer sizing already recovers most of the static gap on the runtime arm (logged residency 0.9570), so Stage 1 should measure `MOE_EXPERT_CACHE_SIZING`, dedup and the pool/sizing knobs before committing to Stage 2–4.

## 4. Later stages — A/B ledger

| stage / session | tree | change | baseline (prefill / decode / MTP) | candidate (prefill / decode / MTP) | text / KLD | verdict |
|---|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 5. Session log

| date | session | stage/step | code tip | tree | outcome / backup manifest |
|---|---|---|---|---|---|
| 2027-01-01 | session 0 | campaign seeded; branches + plan + backup tooling | no code change | `wip/expert-bundles` @ setup commit | docs pushed; baseline next |
| 2027-01-01 | session-01-baseline | Stage 0 baseline on radix/gfx1201 (NemoChonk MXFP4, 8192-token prefill, 1024-token decode plain+MTP-3, hashes, KLD base, `-lv 4` census, full trace) | `d4d3a0e23` (no code change) | `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` | baseline recorded in §1–§2; `patches/` unchanged (0 code commits); backup snapshot `session-01-baseline` |
