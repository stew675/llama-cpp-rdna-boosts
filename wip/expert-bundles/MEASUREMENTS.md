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
| deliverable branch / tip | `wip/expert-bundles` / session-07-stage6 backup commit after this docs update (see `patches/SNAPSHOTS.tsv`; base r731 `ffc4faca`) |
| code branch / tip | `wip/expert-bundles` / `d4ea115b7985eebf14131bc4c739e0553cf8e5df` (Stage 6 opt-in prediction lookahead diagnostic; tree `6e9e6740d129a60daf711012b29180dedae0a7d0`) |
| `release.json` release / base / base_tree / tree / tip | `v20-2836c22f3-r731` / `2836c22f3` / `a553bb5e775933583361db8f88d8ce9431acfbb2` / `0015cd45800e8d654cc7e7110953f2c743310b8f` / `7ce444991` |
| `~/llama.cpp` HEAD / HEAD^{tree} | `d4ea115b7` / `6e9e6740d129a60daf711012b29180dedae0a7d0` (code base `rdna-boosts` @ `7ce444991`, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`) |
| GPU / driver / ROCm | 1 usable device: AMD Radeon AI PRO R9700 (gfx1201), 32,624 MiB VRAM reported by ggml (iGPU gfx1036 filtered out by the arch server); kernel/driver `7.3.11-300.fc45.x86_64`; ROCm 10.2.0 (`/opt/rocm-10.2.0-gfx120X`, libamdhip64 7.17.26434) |
| RAM / CPU | 93 GiB RAM (~80 GiB available); AMD Ryzen 7 9800X3D 8-Core / 16 threads |
| model file(s) + sha256 | target `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (53,382,640,032 B) sha256 `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`; draft `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3,530,462,432 B) sha256 `36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19`; heatmap `...moe-heatmap` (233,888 B) sha256 `14b2fca5218d4308c796dda1dcf5b227a2c62a3b080a4244d307ffd392fb7d78` |
| build | `cmake --build build-rocm --target llama-cli llama-bench -j 16` rc 0 for Stage 6 (`d4ea115b7`; full `~/bin/build-llama-rocm` had built the Stage 5 base at rc 0), Clang 24.0.0; binaries rebuilt 2027-01-01 ~18:12 |
| supported-quant MoE test models | gate model `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22,663,387,424 B; 41 MoE layers, 256 experts/top-8, gate/up Q4_K 589,824 B per expert, down Q5_K/Q6_K, 40 gate+up bundles / 80 of 120 tables, 40 declined down tables); 3-sibling bundle model `Qwen3.6-35B-A3B-Q8_0.gguf` (37,801,097,504 B; 41 MoE layers, 256 experts, all gate/up/down Q8_0 1,114,112 B, 40 three-table bundles / 119 of 120 tables, 1 declined) |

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

Stage-1 harness (local `/home/stew675/eb-baseline/stage1/run_arm.sh`): same box/tree/common MoE env as Stage 0,
`prompt-8192.txt` + `--ignore-eos -n 1024`, `-c 16384 -b 8192 -ub 8192`, `-lme` overridden per arm, no `-lv` on
all timing/text arms; each arm is 3 sequential `llama-batched-bench -npp 8192,8192,8192 -ntg 1 -npl 1` prefill
runs in one process + 3 plain `llama-cli --spec-type none` + 3 MTP-3 `llama-cli -md <draft> --spec-type draft-mtp
--spec-draft-n-max 3` fresh processes.  Census arms are separate `-lv 4` MTP-3 runs.  Raw logs
`/home/stew675/eb-baseline/stage1/`.  **Text hash was 4423 chars `sha=8bfdf91d3633` in every arm and every
rep**, including every sweep arm.

| arm | baseline (Stage 0 / ctrl) | knob / value | prefill pp8192 t/s (3 reps) | decode plain t/s | decode MTP-3 t/s | text hash | notes |
|---|---|---|---|---|---|---|---|
| baseline ctrl | — | default (`-lme mirror`, auto arena) | 3986.9–4115.4 | 62.4–62.5 | 104.8–104.9 | `8bfdf91d3633` | re-measured same harness as Stage 0: 104.8–104.9 MTP, 62.4–62.5 plain |
| dedup | baseline | `MOE_EXPERT_CACHE_DEDUP=1` | 3985.6–4193.4 | 62.4–62.5 | **104.4–104.5** | `8bfdf91d3633` | census: `decode_dedup=on (raw=760930 uniq=494784 skipped=35.0%)`, h 0.9342 (denominator now unique ids), fills 40136 vs 40680, H2D 38.26 vs 38.40 MiB/tok; **no win** (−0.4 % MTP, flat plain/prefill) -> do not default-on from this evidence |
| pool sizing | `-lme 32` baseline | `MOE_HOST_POOL_SIZING=1` | 2804.1–3114.3 (vs lme32 2827.7–3108.3) | 60.3–60.4 (vs 60.3) | 96.9–97.1 (vs 97.0–97.1) | `8bfdf91d3633` | partial `-lme 32` COMPLEMENT 267/512 (52.1 %); pool sizing is **flat within noise** at identical pinned bytes (mirror band is not read by design) |
| arena sizing | baseline | `MOE_EXPERT_CACHE_SIZING=0` | 4066.7–4361.0 | **61.9** (vs 62.4–62.5) | **103.4** (vs 104.8–104.9) | `8bfdf91d3633` | census: `L1 sizing=uniform`, non-cliff fit 28 layers slots 215–217 (vs marginal 192/192/296); h **0.9512** vs 0.9570, fills 41455/evictions 11159, H2D **43.56 vs 38.40 MiB/tok** -> default per-layer sizing is earning a small real decode win; keep |
| CPU pool (opt-in, numeric caveat) | baseline | `MOE_CPU_MISS_POOL=auto` | 4086.2–4343.1 | 62.4–62.5 | 104.7–104.8 | `8bfdf91d3633` | **inert on this model**: no `moe_cpu_pool:` census at `-lv 4`; `moe_cpu_pool_qtype_from_ggml()` accepts only Q4_K/Q6_K/Q8_0/IQ3_S/IQ2_S, MXFP4 maps to UNSUPPORTED -> n_overflow_tables=0, dormant.  Timings/hash identical; do not default-on; needs a supported-quant model to measure |
| lme sweep | full host fit = `-lme mirror` | `-lme 32` / `-lme 8` | **lme32 2827.7–3108.3**; **lme8 2442.7–2740.4** | **lme32 60.3**; **lme8 55.4–55.5** | **lme32 97.0–97.1**; **lme8 71.6–74.1** | `8bfdf91d3633` | lme32: COMPLEMENT 267/512 (52.1 %), 32,767.5 MiB pinned, L2 h=0.9431, coalesced prefill 4,801 reads / 12,373.9 MiB (2.58 MiB/read), parallel decode 759 waves / 2,069 experts / 3,297.5 MiB; lme8: COMPLEMENT 67/512 (13.1 %), 8,191.9 MiB pinned, L2 h=0.2972, coalesced prefill 3,544 reads / 29,191.1 MiB (8.24 MiB/read), parallel decode 3,308 waves / 10,115 experts / 16,120.8 MiB.  Spill regime: mirror = full pinned fit no disk demand; lme32 = partial pool (prefill −25–30 %, MTP −7 %); lme8 = deep disk-backed pool (prefill −35–40 %, MTP −29 %, plain −11 %) |
| arena sweep | auto arena (~19,214 MiB MTP / 21,688 MiB plain) | `MOE_EXPERT_CACHE_MIB=8192` / `4096` | **8192 3962.5–4002.8**; **4096 3181.3–3243.2** | **8192 53.7–53.8**; **4096 49.0–49.1** | **8192 87.6**; **4096 77.0** | `8bfdf91d3633` | VRAM arena is a strong decode lever: halving to 8192 costs −16 % MTP / −14 % plain (prefill ~flat); 4096 costs −26.5 % MTP / −21.5 % plain and −20 % prefill (bimodal cannot pin full layers at 4 GiB) |

Trace analysis (Stage 1; tool `wip/expert-bundles/tools/analyze-trace.py`, stdlib only, run against
`/home/stew675/eb-baseline/nemochonk-mtp-1024-dm0.trace` with the `.moe-heatmap` sidecar and 19,214 MiB arena =
215 uniform slots/table; local output `/home/stew675/eb-baseline/stage1/trace-analysis.txt`):
* **Unique experts / dedup gain:** per token `T=1` **10.00 / 10 raw** (0 %); `T=2` **17.86 / 20** (10.7 % saved);
  `T=4` **26.03 / 40** (34.9 % saved); `T=13` **63.96 / 130** (50.8 % saved); prefill `T=8188` 425.71 / 81,880
  (99.5 % saved, whole-table staging).  Dedup is structurally large on wide verify batches, but the knob A/B is
  flat/slightly negative on NemoChonk (see table).
* **Per-expert row counts (decode):** 494,516 unique-expert observations, 760,480 rows, **mean 1.538 rows/unique
  expert**; distribution 1 row: 327,140; 2: 95,838; 3: 45,564; 4: 25,634; 5: 96; 6: 64; 7: 48; 8: 40; 9: 36;
  10: 34; 11: 12; 12: 10.  Row-aware priority has a real but minority target (33.9 % of observations serve ≥2 rows).
* **Adjacent-ID runs among misses:** simulated shipped uniform cache (sidecar-seeded, 215 slots) has **h=0.9385**
  (runtime logged 0.9570 with per-layer sizing; uniform model, judge deltas); 42,579 miss runs / 43,238 miss experts,
  **mean 1.015, max 4**, runs≥2 only **643 (1.51 %)** (1:41,936; 2:629; 3:12; 4:2).  Among all unique decode
  experts the upper bound is also fragmented (mean 1.054, runs≥2 5.19 %).  Span grouping on decode misses has
  essentially nothing to coalesce on this model.
* **Residency/miss vs arena slots:** uniform sweep h / MiB-per-token = 64: 0.8259 / 155.4; 96: 0.8662 / 119.4;
  128: 0.8943 / 94.3; 160: 0.9151 / 75.7; 192: 0.9301 / 62.4; **215: 0.9385 / 54.9**; 256: 0.9517 / 43.2;
  320: 0.9679 / 28.6; 384: 0.9821 / 16.0; 512: 1.0000 / 0.0.  (Uniform-slot model traffic is higher than the
  runtime's unique-miss 38.4 MiB/tok; use the curve for shape.)  Runtime per-layer sizing raises h from 0.9512
  (sizing off) to 0.9570 and cuts H2D 43.56 -> 38.40 MiB/tok, but still leaves ~2.4 pp to the static top-f bound
  (0.981) — sizing covers the layer skew partly, not the residual per-expert skew.
* **Up/down residency divergence:** passes-layers checked 18,928; resident sets exactly equal 15,470 (**81.73 %**),
  mean symmetric difference **0.0018**; of 492,602 routed-expert checks, only **96 (0.02 %)** were resident in exactly
  one of the up/down sibling tables.  The current independent sibling policies are already in near-lockstep on this
  model/shape, so shared paired-slot residency has almost no divergence to fix.
* **Per-table hit-rate skew:** min 0.852 (`layer 4 ffn_down_exps`) / max 0.975 (`layer 22 ffn_up_exps`) / median
  0.951 under the uniform replay.

### Stage 1 recommendation (go/no-go and order)

* **Existing knobs:** keep `MOE_EXPERT_CACHE_SIZING` (default on; off costs −1.3 % MTP and +11.8 % H2D traffic);
  auto arena size is important (8192 MiB −16 % MTP, 4096 MiB −26.5 % MTP); `MOE_HOST_POOL_SIZING=1` is flat at
  `-lme 32`; `MOE_EXPERT_CACHE_DEDUP=1` is flat/−0.4 % despite 35 % skipped IDs -> **do not default-on dedup** from
  this evidence.  `MOE_CPU_MISS_POOL=auto` is inert on MXFP4 (unsupported qtype) — numeric caveat unchanged.
* **Stage 2 (logical bundles / shared wave / row-aware): GO, but scoped as the bundle registry + one
  up/down wave/event prerequisite.** Expect modest mirror-shape gains: siblings already agree 99.98 % on routed
  residency, adjacent decode miss runs are 1.51 %, and dedup is not a standalone win.  Do not use Stage 2 to flip
  dedup default-on.
* **Stage 3 (runtime host [up|down] bundle layout): GO, highest-value layout stage.** The spill arms
  (`-lme 32 / 8`) exercise coalesced prefill reads (2.58–8.24 MiB/read) and parallel decode waves (759–3,308);
  a contiguous per-expert bundle can turn two sibling reads/copies into one larger read/copy on the pinned mirror,
  partial pool and disk-backed pool, and this is where the measured headroom is.  Measure on mirror + `-lme 32`
  + `-lme 8`.
* **Stage 4 (paired VRAM slots / shared residency): GO only as the Stage 3 layout's paired-slot consumer, but
  de-prioritized on residency grounds.** 0.02 % routed-expert residency xor means paired residency has almost no
  behavioural divergence to repair; expected benefit is shared fill/event/copy overhead, not hit-rate.
* **Stage 5 (row-aware / whole-expert CPU partition): DEFER/BLOCKED on NemoChonk MXFP4.** CPU pool cannot arm on
  this weight type; numeric caveat (non-exact) remains; only test on a supported Q4_K/Q6_K/Q8_0/IQ3_S/IQ2_S model
  if the maintainer wants it.
* **Stage 6 (next-layer router prediction): CONDITIONAL/DEFER.** Mirror has no disk demand misses, 0 coalesced span
  and 0 parallel decode waves; only the spill arms (`-lme < set`, smaller-VRAM cards) show the miss pressure
  (MTP −7 % at lme32, −29 % at lme8).  Justified after Stage 3 only if spill shapes are a target; no miss stream to
  predict on the runme mirror.

## 3b. Stage 2 — logical expert bundles (session-03-stage2)

**Code (`~/llama.cpp` `wip/expert-bundles`, commit `d01ed3e0d`, tree
`421aa5c2ba8f63ee18f5061526207bb96f15c770`):** conservative sibling bundle registry in
`ggml/src/ggml-cuda/moe-expert-cache.cu` (+ header env note):
* `table_t.bundle_id`, `g_bundles` keyed by `(layer, device)`; joins `ffn_gate_exps` + `ffn_up_exps` +
  `ffn_down_exps` siblings when `n_experts`, `expert_bytes`, `host_bytes`, `wtype` and split/fused geometry
  match (transposed `ne0` is allowed, since up/down shapes are transposed by design).  Declines and records
  reasons for fused (`n_slices != 0`), split-axis/`host_pitch`/`src_off`/`host_bytes != expert_bytes`,
  `need_full`, unsupported `_exps` roles, duplicate roles, and geometry/`n_experts` mismatch.  Per-table
  fallback is unchanged.
* `MOE_EXPERT_BUNDLE=0` kill switch (default ON on the campaign branch) disables the registry, sibling
  joins, expansion and row ordering, restoring per-table behaviour; the `-lv 4` census still prints
  `expert bundles (OFF (MOE_EXPERT_BUNDLE=0))` with zero activity counters.
* Access path: `decode_run_access_waves` now wraps the existing wave engine with (a) stable row-aware id
  ordering (rows served descending; duplicates counted only when dedup is off) for bundled targets, and
  (b) eager-path sibling-target expansion guarded off for a sibling with a published remap/promise
  (`remap_n_used != 0 || taken_cpy != nullptr || dr_last_ids != nullptr`).  In the default device-remap path,
  `moe_cache_remap_dev` joins bundle siblings into the same remap kernel launch and `devremap_submirror_repair_batch`
  passes them as one set of targets to `decode_run_access_waves`, so one logical repair wave covers the bundle.
  Per-table arena/slots/residency maps are unchanged (shared paired slots remain Stage 4).
* `-lv 4` bundle census names every bundle (layer/dev/n_experts/geometry/roles/table ids), every decline with
  its reason, and activity counters (`sibling_targets`, `row_order`, `serial_accesses`, `remap_siblings`,
  `bundle_waves`/experts/MiB).

**Census findings on NemoChonk MXFP4 (`-lv 4`, MTP-3, 8192 prompt, `-n 1024`, no `-lv` text arms separate):**
* **27 bundles, 54/56 tables bundled** (target layers `L3,L4,L5,L7,L8,L9,L10,L12,L13,L14,L15,L17,L18,L19,L20,
  L22,L23,L24,L25,L27,L28,L29,L30,L32,L33,L34,L36`); 2 declines: layer `37` up `mxfp4` vs down `wtype=NONE`
  (`incompatible geometry/n_experts with sibling table(s)` — conservative per-table fallback kept).
* Pairs are `ffn_up_exps.weight` + `ffn_down_exps.weight`, `n_experts=512`, `expert_bytes=host_bytes=1671168`,
  `wtype=mxfp4`; no `ffn_gate_exps` on this model.
* Mirror default: `sibling_targets=27`, `row_order=9331/9331` reorders, `serial_accesses=379040`,
  `remap_siblings=54`; `bundle_waves=0` (full pinned L2 mirror has no disk-backed parallel wave, as in Stage 0).
* `-lme 32` spill: `bundle_waves=692` / `1907` experts / `3039.3 MiB` (total parallel decode: `751` waves /
  `2103` experts / `3351.7 MiB`); `-lme 8` spill: `bundle_waves=3114` / `10506` experts / `16743.9 MiB`
  (total parallel decode: `3237` waves / `10995` experts / `17523.3 MiB`) — the bundle path really fires on the
  spill shapes.
* Mirror default census vs `MOE_EXPERT_BUNDLE=0`: `h 0.9571 (728823/761510)` vs `0.9570 (728275/760970)`;
  fills `40678` vs `40680`; evictions `10422` vs `10424`; H2D `38.39` vs `38.40 MiB/token`; draft acceptance
  `0.68594 (688/1003)` in both.  `BUNDLE=0` restores the Stage 0 census numbers exactly.

**Measurements (same box/model/pins as §2–§3; text arms no `-lv`; each arm 3 fresh processes; raw logs
`/home/stew675/eb-baseline/stage2/`):**

| arm | prefill pp8192 t/s (3 reps) | decode plain t/s | decode MTP-3 t/s | text hash | notes |
|---|---|---|---|---|---|
| Stage 1 baseline ctrl (`-lme mirror`) | 3986.9–4115.4 | 62.4–62.5 | 104.8–104.9 | `8bfdf91d3633` | prior session reference |
| **Stage 2 bundle mirror (`-lme mirror`, default)** | **4113.5 / 3962.2 / 4015.0** | **62.4 / 62.4 / 62.4** | **104.7 / 104.8 / 104.7** | `8bfdf91d3633` | census `27 bundles / 54 tables`, same draft acceptance 0.68594 |
| Stage 2 bundle-off control (`-lme mirror`, `MOE_EXPERT_BUNDLE=0`) | 4092.3 / 3960.9 / 3956.6 | 62.4 / 62.4 / 62.4 | 104.5 / 104.7 / 104.8 | `8bfdf91d3633` | same-session control; census 0 bundles / all counters 0 |
| Stage 1 `-lme 32` spill | 2827.7–3108.3 | 60.3 | 97.0–97.1 | `8bfdf91d3633` | prior session reference (COMPLEMENT 267/512) |
| **Stage 2 bundle `-lme 32`** | **3102.6 / 2819.3 / 2856.5** | **60.3 / 60.3 / 60.3** | **96.8 / 96.9 / 96.9** | `8bfdf91d3633` | `bundle_waves=692`, within noise of Stage 1 (MTP −0.2 %) |
| Stage 1 `-lme 8` spill | 2442.7–2740.4 | 55.4–55.5 | 71.6–74.1 | `8bfdf91d3633` | prior session reference (COMPLEMENT 67/512) |
| **Stage 2 bundle `-lme 8`** | **2720.4 / 2437.0 / 2432.9** | **55.4 / 55.4 / 55.3** | **73.0 / 73.8 / 73.0** | `8bfdf91d3633` | `bundle_waves=3114`, within noise of Stage 1 |

**Verdict:** Stage 2 is **text/KLD exact** (`8bfdf91d3633` plain == MTP-3 across all arms; prefill-logit KLD
`-0.000000 / 100.000 %` vs the recorded base) and **performance-neutral within noise** on NemoChonk mirror,
`-lme 32` and `-lme 8` — consistent with the Stage 1 recommendation (sibling residency already 99.98 % in
lockstep, adjacent miss runs 1.51 %, dedup not a standalone win).  The real Stage 2 deliverable is the
conservative registry/census plus a safe shared bundle wave prerequisite for Stage 3 layout work.

**Gate set (`PLAN.md` §2.3):**

| gate | result | notes |
|---|---|---|
| `gate-prefill-logits.sh` (recorded `--base`) | **PASS** | `mean KLD = -0.000000`, same-top-p `100.000 %`, GPU journal clean (final build, log `stage2/B6-kld-compare-final.log`) |
| `gate-host-pool.sh` | **PASS 64/64** | all arms, KLD mixture and fault checks clean (bundles declined on that model's differing up/down wtypes, so per-table path) |
| `gate-moe-residency-repro.sh` | **PASS** | claim 8/8 `5b864cccc2a1`; rows-host 4/4; pressure 12288 2/2; trigger 2/2; census churn/acceptance 0.67568; clean GPU journal.  **Finding fixed during the session:** initial repair-batch sibling expansion changed the 12288 MiB MTP text (`d20fb487c150` vs `5b864cccc2a1`) by mutating a sibling after its per-pass remap was uploaded; restricted expansion to eager path with a published-remap guard and let `moe_cache_remap_dev` batch siblings explicitly.  `MOE_EXPERT_BUNDLE=0` also PASS. |
| `gate-moe-promise.sh` | **seq PASS; fault arm FAIL (environment)** | seq: no repair line, `broken=0 repaired=0`, `stale=2544`, short prompts identical.  `fault` needs `FAULT_DEVS=0,1,2` identity arena; box exposes only 1 usable R9700 (iGPU filtered), so `broken=0` and repair is not exercised; text still byte-identical to no-fault (`c16ca3874bc2`) |
| `gate-moe-cache-cli.sh` | **single-device PASS; C1/D1 FAIL (environment); F SKIP** | all A/B/E arms PASS (including `--moe-cache-mib`, sub-2048, precedence, negative-id, parse notices).  C1/D1 expect 3-device/2-device shares; this box has 1 usable device so translation reports `1 device(s)`.  F skipped (no `PREFIX_BIN` pre-fix binary) |
| `gate-moe-sizing.sh` | **FAIL (environment)** | gate expects its 2-GPU near-full Flash-Next shape; with 1 usable GPU no promotion/drop-to-0 occurs (`default promote=0`, `identity delta 0/0`); all four text hashes equal `894070e522f7`, non-cliff and hash/GPU-journal checks pass.  Sizing code untouched by Stage 2 |

## 3c. Stage 3 — runtime host-tier bundle layout (session-04-stage3)

**Code (`~/llama.cpp` `wip/expert-bundles`, commit `87eb0e81c`, tree
`16973dd5237ef49f00b204a0198ed7e7ab201fe0`):** `ggml/src/ggml-cuda/moe-expert-cache.cu` only:
* extended the Stage 2 bundle registry with host-layout geometry: `table_t.bundle_off` / `bundle_stride` and
  `bundle_t.host_stride` / `pool_eligible` / `pool_key`; sibling slices are ordered `[up | down | gate]`,
  each 256-byte aligned (NemoChonk `expert_bytes=1671168` is already 256-aligned: `host_stride=3342336`,
  zero padding bytes) and one shared host pool record holds all sibling slices.
* host pool tier: one `host_pool_t` per `(layer, device)` bundle, keyed by a stable bundle key, with slot
  stride `bundle_stride` and a source-slice descriptor per table (`src_host`, `path`, `file_offs`,
  `host_bytes`, `slice_bytes`, `bundle_off`).  One logical expert fill reads both sibling slices from the
  GGUF file/mapping into one contiguous pinned record (two underlying source offsets on mapped/pool layouts);
  batch placement and rerank fill the whole record; per-bundle ranking uses the summed sibling heat prior
  (up/down sidecars differ slightly) and the union of sibling arena complements.  The mirror bulk stage path
  copies a table's slice strided out of the packed record (`2-D` DMA, source pitch `bundle_stride`).
* updated `expert_host_src`, cold `moe_cache_get_cold`, span/read paths, `moe_cache_stage_table` /
  `stage_used_table` / `gather_host` / `upload_pageable` pool-device offsets, pool budget/overflow sizing
  (grouped by bundle key, slot stride), `pool_matches_table`, pooling/repair lookups and stage census.
* **Scope/fallback notes:** the physical `[up|down|gate]` record is active on the **pageable host-pool
  tier** (`-lme mirror`, `-lme 32`/`8`, `--host-experts pool`, all `--load-mode` arms).  Explicit pinned
  master (`--host-experts pinned` / `MOE_HOST_TIER=tensor`) and the UMA GTT store (no gfx1151 on this box)
  compute the descriptor geometry but keep the per-table host layout and report
  `host_layout=per-table fallback` in the census.  The pool->arena **sink exchange is disabled for bundle
  pools** (a shared record needs the paired-slot exchange planned for Stage 4), which is the cause of the
  small spill-arm MTP delta below.  Span coalescing remains per table (each span request reads one table's
  slice; `span_requests == span_slices`), while a bundle pool fill records its two underlying slice reads.
* `MOE_EXPERT_BUNDLE=0` restores the old per-table layout, zeroes all Stage 3 host-layout counters and keeps
  the pre-Stage 3 census (`56` pool tensors / `28672` slots / `45696 MiB` mirror).
* `-lv 4` census additions: every bundle line now carries `host_stride` and `host_layout` (`pool([up|down|gate]
  record)` or per-table fallback), and a new line reports `pools`, `slots`, `fill_requests`, `slice_reads`,
  `src_offsets`, `file_slices`, `map_slices`, `span_requests`, `span_slices`, `span_MiB`, explicitly noting
  that `[up|down]` logical fills read two underlying source ranges/offsets on mapped/pool layouts.

**Census findings (`-lv 4`, MTP-3, 8192-token prompt, `-n 1024`; text arms separately without `-lv`):**
* **Mirror (`-lme mirror`, `--load-mode dio`)**: `27` bundles / `54` tables; host layout
  `pools=27 slots=13824 fill_requests=13824 slice_reads=27648 src_offsets=27648 file_slices=27648 map_slices=0`
  (`host_stride=3342336`, `host_layout=pool([up|down|gate] record)`); host pool L2 `29 tensors / 14848 slots /
  45696.0 MiB pinned` (same bytes as Stage 2, including layer 37's two per-table fallback pools); cache
  `h=0.9571 (728823/761510)` fills `40678` evictions `10422`; draft acceptance `0.68594` — identical to Stage 2.
* **`-lme 32`**: host layout `pools=27 slots=9924 fill_requests=17666 slice_reads=35332 src_offsets=35332
  file_slices=35332 map_slices=0 span_requests=3888 span_slices=3888 span_MiB=8293.9`; host pool L2
  `29 tensors / 10636 slots / 32767.5 MiB pinned`, `h=0.6412 (19952/31115)`, fills `19097`; cache
  `h=0.9577 (728013/760200)` fills `43362` evictions `13106`; coalesced prefill `4129 reads / 8948.9 MiB /
  5615 experts`; parallel decode `1625 waves / 6137 experts / 9780.8 MiB`; bundle waves `1565 / 5923 /
  9439.8 MiB`; draft acceptance `0.68594`.
* **`-lme 8`**: host layout `pools=27 slots=2481 fill_requests=7443 slice_reads=14886 src_offsets=14886
  file_slices=14886 map_slices=0 span_requests=3408 span_slices=3408 span_MiB=27775.9`; host pool L2
  `29 tensors / 2659 slots / 8191.9 MiB pinned`, `h=0.1384 (5283/38183)`, fills `8299`; cache
  `h=0.9613 (731027/760450)` fills `50609` evictions `20353`; coalesced prefill `3558 reads / 29133.8 MiB /
  18280 experts`; parallel decode `4374 waves / 20998 experts / 33465.6 MiB`; bundle waves `4242 / 20364 /
  32455.1 MiB`; draft acceptance `0.68594`.
* **`MOE_EXPERT_BUNDLE=0` mirror control**: bundles OFF (`0` bundles), host layout line `pools=0 slots=0
  fill_requests=0 slice_reads=0 src_offsets=0 ...`; host pool `56 tensors / 28672 slots / 45696.0 MiB pinned`;
  cache `h=0.9570 (728275/760970)` fills `40680` evictions `10424`; draft acceptance `0.68594` — restores the
  Stage 0/1 per-table layout exactly.  Greedy hash remains `8bfdf91d3633` in every arm.

**Load modes / text / KLD (final committed build, text arms no `-lv`):** `llama-cli` 8192-token prompt +
`--ignore-eos -n 1024`, all arms hash **`4423 chars sha=8bfdf91d3633`**:
* `-lme mirror --load-mode dio` plain and MTP-3; `--load-mode buffered` plain; `--load-mode mmap` plain;
* `--host-experts pool -lme 32 --load-mode buffered` plain; `-lme 32` plain and MTP-3 (`dio`); `-lme 8` plain
  and MTP-3 (`dio`); `MOE_EXPERT_BUNDLE=0` mirror plain.
* **Prefill-logit KLD** vs `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld`
  (same recorded `--base`, `--model`, `--kv q8_0 --ctx 8192 --chunks 1 --ub 8192 --threads 15 --fa on --ngl 99
  --device 0`, extra `-ncmoe 40 -lme mirror --load-mode dio --lazy-mode off --bimodal on -Cr 1-15 --cpu-strict 1`,
  same pins): **mean KLD `-0.000000`, same-top-p `100.000 %`**, GPU journal clean — **PASS** (log
  `/tmp/eb-stage3-kld-committed.log`).

**Measurements (same box/model/pins as §2–§3b; each arm 3 fresh processes; text arms no `-lv`; raw logs
`/home/stew675/eb-baseline/stage3/`):**

| arm | prefill pp8192 t/s (3 reps) | decode plain t/s | decode MTP-3 t/s | text hash | notes |
|---|---|---|---|---|---|
| Stage 2 bundle mirror (`-lme mirror`) | 4113.5 / 3962.2 / 4015.0 | 62.4 / 62.4 / 62.4 | 104.7 / 104.8 / 104.7 | `8bfdf91d3633` | prior session reference |
| **Stage 3 bundle mirror** | **4412.8 / 4126.1 / 4080.2** | **62.4 / 62.4 / 62.4** | **104.6 / 104.6 / 104.7** | `8bfdf91d3633` | neutral/better prefill; census identical cache/draft acceptance |
| Stage 2 bundle `-lme 32` | 3102.6 / 2819.3 / 2856.5 | 60.3 / 60.3 / 60.3 | 96.8 / 96.9 / 96.9 | `8bfdf91d3633` | prior session reference |
| **Stage 3 bundle `-lme 32`** | **3248.2 / 2884.5 / 2902.7** | **59.8 / 59.8 / 59.7** | **92.7 / 92.8 / 92.6** | `8bfdf91d3633` | prefill +4–5 %, plain −0.8 %, MTP −4.2 % vs Stage 2 — bundle pool sink exchange disabled pending Stage 4 paired slots |
| Stage 2 bundle `-lme 8` | 2720.4 / 2437.0 / 2432.9 | 55.3–55.4 | 73.0–73.8 | `8bfdf91d3633` | prior session reference |
| **Stage 3 bundle `-lme 8`** | **2715.2 / 2375.0 / 2368.5** | **54.5 / 54.5 / 54.6** | **72.6 / 72.7 / 72.6** | `8bfdf91d3633` | prefill / plain / MTP ~−1–2 % vs Stage 2, same cause (static bundle pool without sink exchange) |
| `MOE_EXPERT_BUNDLE=0` mirror control | — | — | — | `8bfdf91d3633` | census restores per-table 56-tensor pool + zero layout counters |

**Gate set (`PLAN.md` §3.2):**

| gate | result | notes |
|---|---|---|
| `gate-prefill-logits.sh` (recorded `--base`) | **PASS** | mean KLD `-0.000000`, same-top-p `100.000 %`, GPU journal clean |
| `gate-host-pool.sh` | **PASS 64/64** | all arms, sink/KLD/pin-late checks clean (Flash-Next model declines bundles on differing up/down wtypes, so per-table path) |
| `gate-host-read-transport.sh` | **PASS 33/33** | ref/file/dio/auto text equal, transport censuses, span coupling, mlock hole/nohole (`--host-experts pinned`) all pass |
| `gate-moe-promise.sh` | **seq PASS; fault arm FAIL (environment)** | seq: no repair line, `broken=0 repaired=0`, `stale=2598`, short prompts identical. `fault` needs `FAULT_DEVS=0,1,2` identity arena; box has only 1 usable R9700 (iGPU filtered), so `broken=0` and repair unexercised; text still byte-identical `c16ca3874bc2` — same environmental limit recorded in Stage 2 |
| `gate-uma-experts.sh` | **OWED (recorded, not run)** | requires gfx1151/UMA device; this box exposes only one usable gfx1201 R9700 (iGPU filtered).  GTT-store tier remains per-table fallback |
| `check-shlib-symbols.sh` | **PASS** | all 16 shipped shared libraries in `build-rocm/bin` resolve every symbol |
| memory/accounting | **PASS** | pinned host tier bytes unchanged: mirror `45696.0 MiB`, `-lme 32` `32767.5 MiB`, `-lme 8` `8191.9 MiB`; bundle record padding `0` B (`1671168` is 256-byte aligned) |
| `MOE_EXPERT_BUNDLE=0` | **PASS** | text hash `8bfdf91d3633`, host-layout counters zero, old layout/census restored |

**Verdict:** Stage 3 runtime `[up|down|gate]` host bundle layout is **text/KLD exact** on every tested load mode
and arm and **memory-neutral** (same pinned bytes, no padding on NemoChonk), with the `-lv 4` census proving the
physical record path fires (`pools=27`, `slice_reads=2 × fill_requests` on `[up|down]`).  Mirror performance is
neutral/slightly better; spill arms `-lme 32`/`-lme 8` show a small MTP/plain delta from disabling the pool sink
exchange for shared bundle records (paired exchange is Stage 4 work).  Pinned-master and GTT-store physical
layout remain per-table fallback (GTT gate owed on gfx1151); multi-device fault arm remains environmental.

## 3d. Stage 4 — paired VRAM arena slots and shared residency (session-05-stage4)

**Code (`~/llama.cpp` `wip/expert-bundles`, commit `2ed1a4339`, tree
`33e9e865e33f3bf1716ff45449f565242a308c99`):** `moe-expert-cache.cu`, `moe-expert-cache.h`, `mm.cu`, `mmb.cu`:
* **Paired arena layout**: an arena-eligible sibling bundle allocates ONE shared slot region
  `slots * bundle_stride` (`bundle_t.arena_paired`; `table_t.slot_bundled/slot_owner/slot_stride/slot_off`).
  Every sibling's slice of slot `s` is at `arena + slot_off + s * slot_stride` (`table_slot_ptr` /
  `table_slot_stride` helpers replace every direct `arena + slot * expert_bytes` in the cache).  The owner
  table allocates/frees the shared backing (slab/GTT/cudaMalloc), siblings join it; the per-table fallback
  remains for declined/fused/split tables and incremental `g_slots_hint` allocations.  `MOE_EXPERT_BUNDLE=0`
  disables the registry and restores the old per-table arenas.
* **Consumer stride without arithmetic change**: `moe_cache_get_table` returns the paired `slot_stride`
  alongside the slice base; `mm.cu` writes it into the redirected `src0c.nb[2]`/`nb[3]` (every routed
  kernel already derives its expert channel stride from nb[2]).  `moe_cache_redirect_fused` does the same
  for both gate/up lanes.  `mmb.cu` now accepts a non-contiguous expert dimension when rows stay contiguous
  (the paired `slot_stride` geometry, matching the contiguous pre-optimize table) and its prefill-L1 kernel
  takes the L1 arena stride separately from the staged-table stride (`moe_cache_get_prefill_l1` stride).
* **Shared residency**: the bundle leader's `slot_expert`/`expert_slot` (plus `slot_prov`/`slot_land` and
  counts) is canonical and mirrored to every sibling; one shared admission/eviction/LRU policy; a miss fills
  all sibling slices into one logical paired slot (`access_bundle_locked`), with a contiguous bundle-pool
  record D2D fast path and per-sibling bounce/source handling that records each drain marker before acquiring
  the next source (fixes a shared-bounce ring tear where the up slice received down bytes).  Shared
  devremap/sub-mirror repair: the leader's lag policy drives the pair and siblings build identical device
  maps from the shared map.  Seeding uses the summed sibling heat/tally so siblings seed the same slots.
* **Paired arena->pool sink exchange**: for a `bundle_layout` pool record the demote is one contiguous
  `bundle_stride` D2H; demotes skip victims already resident in the pool (no duplicate leak/D2H), reuse free
  slots or reclaim duplicates, and the exchange is active only when the pool covers > 50 % of the tensor
  (`pool.slots * 2 > n_experts`) and `pool.slots + arena.slots > n_experts`; deep-spill pools (`-lme 8`)
  leave it inert (measured: forcing churn there cost −14 % MTP).  No per-table promote-slot retirement is
  done for paired records (the surplus duplicate invariant guarantees reclaimable slots).
* **Fallbacks / limits**: fused/split/`need_full` tables and declined layer 37 stay per-table; GTT
  prefill-in-place declines bundle-paired tables to the scheduler copy; pinned-master/GTT host layout stays
  Stage 3 per-table (VRAM pairing applies; GTT gate still owed on gfx1151).  `moe_cache_validate` level 3
  reports 0 slot content mismatches on the paired `-lme 32` arm.
* **Stage 4 `-lv 4` census**: per-bundle `vram_layout=paired([up|down|gate] slots)` or per-table fallback,
  plus `expert bundles vram slots: paired_bundles paired_slots paired_fills shared_evictions sink_demotes
  sink_MiB` (paired_slots is record slots; total table slots = 2 × paired_slots + fallback tables).

**Text / KLD (final build, text arms no `-lv`; all 8192-token prompt + `--ignore-eos -n 1024`):**
* **`4423 chars sha=8bfdf91d3633`** in every arm: plain and MTP-3 at `-lme mirror`, `-lme 32`, `-lme 8`;
  `MOE_EXPERT_BUNDLE=0` mirror plain; 3 fresh reps each.
* **Prefill-logit KLD** vs `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld`
  (same recorded `--base`/args as Stage 3): **mean KLD `-0.000000` / same-top-p `100.000 %`**, GPU journal
  clean — **PASS**.

**Census (`-lv 4`, MTP-3, 8192-token prompt, `-n 1024`, separate from text arms):**
* **mirror**: `paired_bundles=27 paired_slots=5804 paired_fills=13584 shared_evictions=11414 sink_demotes=0`
  (mirror pool exchange inert by size); cache `h=0.9587` fills `39678` evictions `11592`; host pool L2
  `29 tensors / 14848 slots / 45696.0 MiB` h=1.0000; bundle host layout `pools=27 slots=13824
  fill_requests=13824 slice_reads=27648`; draft acceptance `0.68594` — matches Stage 3 draft acceptance.
* **`-lme 32`**: `paired_fills=7789 shared_evictions=5619 sink_demotes=2701 sink_MiB=8609.4` (paired
  exchange active); cache `h=0.9593` fills `33956` evictions `5870`; pool L2 `h=0.5967 (14177/23758)`,
  `29 tensors / 10636 slots / 32767.5 MiB`; coalesced prefill `4077 reads / 9847.8 MiB / 6179 experts`;
  parallel decode `586 waves / 1609 experts / 2564.3 MiB`; bundle waves `526 / 1395 / 2223.3 MiB`; draft
  acceptance `0.68594`.
* **`-lme 8`**: `paired_fills=13407 shared_evictions=11237 sink_demotes=0` (adaptive inert: pool 84/512
  records covers <50 %); cache `h=0.9700` fills `39691` evictions `11605`; pool L2 `h=0.1339
  (5091/38025)`, `29 tensors / 2659 slots / 8191.9 MiB`; coalesced prefill `3566 reads / 29132.2 MiB /
  18279 experts`; parallel decode `3835 waves / 18908 experts / 30134.6 MiB`; bundle waves `3702 / 18265 /
  29109.8 MiB`; draft acceptance `0.68594`.
* **`MOE_EXPERT_BUNDLE=0` mirror**: bundles OFF (0/56); cache `h=0.9570 (728275/760970)` fills `40680`
  evictions `10424`; host pool `56 tensors / 28672 slots / 45696.0 MiB`; host layout counters zero; draft
  acceptance `0.68594` — restores the Stage 0/3 baseline exactly.

**Timing / B1-B3 (3 fresh reps, no `-lv`, stage4 harness; raw logs `/home/stew675/eb-baseline/stage4/`):**

| arm | prefill pp8192 `llama-batched-bench` 3 passes t/s | decode plain t/s | decode MTP-3 t/s | text hash |
|---|---|---|---|---|
| **Stage 4 mirror** | **4233.3 / 4041.2 / 4039.8** | **64.5 / 64.6 / 64.6** | **105.1 / 104.9 / 105.2** | `8bfdf91d3633` |
| **Stage 4 `-lme 32`** | **3175.1 / 2893.3 / 2888.8** | **61.0 / 61.0 / 61.1** | **96.3 / 96.4 / 96.4** | `8bfdf91d3633` |
| **Stage 4 `-lme 8`** | **2695.6 / 2449.7 / 2463.2** | **55.8 / 55.7 / 55.7** | **71.4 / 71.4 / 71.4** | `8bfdf91d3633` |
| Stage 3 reference | mirror 4412.8/4126.1/4080.2; lme32 3248.2/2884.5/2902.7; lme8 2715.2/2375.0/2368.5 | mirror 62.4; lme32 59.7-59.8; lme8 54.5-54.6 | mirror 104.6-104.7; lme32 92.6-92.8; lme8 72.6-72.7 | `8bfdf91d3633` |
| Stage 2 reference | lme32 3102.6/2819.3/2856.5; lme8 2720.4/2437.0/2432.9 | mirror 62.4; lme32 60.3; lme8 55.4-55.3 | mirror 104.7-104.8; lme32 96.8-96.9; lme8 73.0-73.8 | `8bfdf91d3633` |

**Verdict:** paired VRAM arena slots + shared residency are **text/KLD exact** (`8bfdf91d3633` everywhere,
KLD 0.000000/100.000 %), the paired census fires on all 27 bundles, and `MOE_EXPERT_BUNDLE=0` restores the
baseline layout/census.  The paired sink exchange **recovers the Stage 3 `-lme 32` MTP delta** (92.7 -> 96.4
t/s, matching Stage 2's 96.8), mirror is slightly faster than Stage 3 (plain +3.5 %, MTP +0.5 %), and `-lme 8`
holds Stage 3's MTP rate (~71.4 vs 72.6) while plain improves (55.7 vs 54.5); the deep-spill sink is
intentionally inert (its churn cost −14 %).  Mirror prefill `llama-batched-bench` is ~4 % below Stage 3
(4040-4233 vs 4080-4413, inside Stage 2's 3962-4113 range).

**Gates and oracles (`PLAN.md` §4.2):**

| gate / oracle | result | notes |
|---|---|---|
| `gate-prefill-logits.sh` (recorded `--base`) | **PASS** | mean KLD `-0.000000`, same-top-p `100.000 %`, GPU journal clean |
| `gate-host-pool.sh` | **PASS 64/64** | all arms, sink/sinkfail, KLD mixture, fault checks clean (Flash-Next declines bundles -> per-table path) |
| `gate-host-read-transport.sh` | **PASS 33/33** | load-mode/ref/file/dio/auto text equality, censuses, mlock hole checks |
| `gate-moe-residency-repro.sh` | **PASS** | claim 8/8 `5b864cccc2a1`, rows-host 4/4, pressure 2/2, trigger 2/2; census h=0.9567 fills 12745 evictions 5035, draft acceptance 0.67568, GPU journal clean |
| `check-shlib-symbols.sh` | **PASS** | all 16 shipped shared libraries resolve every symbol |
| `gate-moe-sizing.sh` | **FAIL (environment)** | gate expects its 2-GPU near-full Flash-Next shape; 1 usable R9700 -> default promote=0, identity delta 0/0; all four hashes `894070e522f7`, non-cliff and reserve checks pass |
| `gate-moe-promise.sh` | **seq PASS; fault arm FAIL (environment)** | seq: no repair line, `broken=0 repaired=0`, `stale=2598`, short prompts identical; fault needs `FAULT_DEVS=0,1,2` identity arena, box has 1 usable R9700 so `broken=0`; text byte-identical `c16ca3874bc2` (same limit as Stage 2/3) |
| `gate-moe-cache-cli.sh` | **single-device PASS; C1/D1 FAIL (environment); F SKIP** | A/B/E single-device arms pass (`B0` hash `461ca8cd0e88`); C1/D1 expect 3/2-device shares, box reports 1 device; F skipped (no pre-fix binary) |
| `gate-spec-purity.sh` | **q8_0 PASS; bf16 FAIL (environment); width probe PASS** | q8_0 prose manifest + all four q8_0 axes plain==draft; width probe both KV q8_0/bf16 pass (worst maxdiff 0); bf16 manifest/axes failed to run on 1 GPU at `-c 102400` (27B Q8_0 + bf16 KV does not fit one card; the 3-device `-sm tensor` arm owes on a 3-GPU box) |
| `gate-uma-experts.sh` | **OWED (recorded, not run)** | requires gfx1151/UMA; GTT prefill-in-place declines paired tables; GTT gate remains owed |
| MTP four-axis (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, Protocol A) | **PASS (plain == draft-mtp all 4 axes)** | R `b45673322921` 114.3 / 219.6 t/s acc `0.80585` (2121/2632); P `ad1fc521b846` 115.1 / 203.6 acc `0.72479` (1409/1944); C `d1f4e1a23de9` 120.3 / 246.1 acc `0.88465` (2178/2462); K `b99f18798b64` 126.0 / 270.8 acc `0.98148` (371/378) |
| `llama-batched-bench -npl 1,4,8` (mirror, pp16/tg32) | **recorded** | B=1 30.55 t/s, B=4 149.61, B=8 225.78 (lme32: 10.34/95.40/174.47; lme8: 7.19/64.32/100.15) |
| `moe_cache_validate` level 3 (`-lme 32`, paired, n=8) | **0 mismatches** | after-rearm checks clean; arena bytes match `slots * expert_bytes` accounting |

**Findings / fixes recorded in place:** (1) MMB graph-opt vs redirected paired tensor contiguity mismatch
caused wrong prefill text on bimodal identity layers; fixed by accepting the strided-expert geometry in
`ggml_cuda_mmb_supported_mmid` and passing the L1 arena stride into the MMB exact kernels.  (2) Acquiring
two sibling bounce sources before copying tore the up slice with down bytes; fixed by resolving/copying one
sibling at a time (drain marker recorded before the next acquire).  (3) Pairing the sink exchange initially
leaked duplicate pool slots / churned the pool on deep spill; fixed by skipping victims already pool-resident,
keeping duplicate reclaim, and gating paired exchange to pools covering >50 % with a surplus duplicate
guarantee; no per-table retirement for paired records.

## 3e. Stage 5 — row-aware and whole-expert CPU/GPU partitioning (session-06-stage5)

**Rebase / sync onto current delivery + fork state (2027-01-01, before Stage 5 work):**
* Delivery `origin/main` had advanced from r726 (`39d89f57`, campaign seed) to r731 (`ffc4faca`; releases r727-r731:
  PR #711 MoE `cpu_ids_dev` cross-stream init/rollback, PR #712 RDNA4 CPU-miss pool Q4_K/IQ3_S/IQ2_S exact parity
  + route isolation, PR #713 server UTF-8/stop-word token observations, PR #715 opt-in RDNA3_0 Q4_K strips,
  PR #716 opt-in CPU-miss pool `auto` pre-gate / idle-core budgeting / dynamic workers).  The upstream base point
  is unchanged (`2836c22f3`); the delivery/fork tip moved `d4d3a0e23` -> `7ce444991`, tree
  `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` -> `0015cd45800e8d654cc7e7110953f2c743310b8f`.
* Delivery campaign branch `wip/expert-bundles` rebased onto `origin/main` `ffc4faca`; only `WORKLOG.md`
  conflicted (campaign seed entry's `270101.013` collided with main's r727 entry).  Resolved by keeping all main
  entries r727-r731 and renumbering the campaign seed entry to `270101.023` (top of the 270101 blocks); no
  delivery patch/block changed.
* Code branch `wip/expert-bundles` rebased `--onto origin/rdna-boosts` (`7ce444991`) from the old r726 fork tip
  `d4d3a0e23`; local `rdna-boosts` fast-forwarded to `7ce444991`.  Stage 2-4 commits auto-merged with no textual
  conflict (new base touched `mm.cu`/`mmb.cu` Q4_K strips and `moe-expert-cache.cu` CPU-pool pregate/init/dirty
  tracking around, not inside, the campaign hunks); post-rebase commits are Stage 2 `1e7a0e9ba`, Stage 3
  `ead461a73`, Stage 4 `680f1b1df`.  Diff vs new base stayed the same 4 files (`mm.cu`, `mmb.cu`,
  `moe-expert-cache.cu/.h`, +2050/-291 at Stage 4).  The previously backed-up campaign series under
  `wip/expert-bundles/patches/` (session-05 snapshot) was verified intact before the rebase and is preserved in
  the delivery branch history/SNAPSHOTS; the session-06 backup re-exports the rebased series against the new
  fork base.
* Rebase verification (build `~/bin/build-llama-rocm` rc 0): NemoChonk MXFP4 8192-prompt/1024-token greedy text
  **plain `4423 chars sha=8bfdf91d3633`**, **MTP-3 `4423 chars sha=8bfdf91d3633`**; prefill-logit vs the recorded
  r726 base **mean KLD `-0.000000` / same-top-p `100.000 %`** (PASS).  The recorded base meta still names build
  `d4d3a0e23`; gate compares ROCm line/model/corpus/ctx/kv/pins, not the build SHA.
* Also note: new base PR #716 moved `MOE_CPU_MISS_POOL=auto` to a dormant pre-gate; explicit
  `MOE_CPU_MISS_POOL_PCIE_FRAC=<frac>` still arms immediately (the gate's opt-in arm), and
  `MOE_CPU_PREGATE_DISABLE=1` restores legacy auto.  This campaign made no change to that policy.

**Code (`~/llama.cpp` `wip/expert-bundles`, commit `5dbf49d8c`, tree
`1c4e644d2fa299d2b430681f1d5de730d5ec3f7d`):** `ggml/src/ggml-cuda/moe-expert-cache.cu` only (+506/-20):
* **One whole-expert bundle decision per bundle, never split.**  Added
  `cpu_pool_partition_bundle_locked` (dispatched from `cpu_pool_partition_table_locked` when the table is in a
  logical bundle; declined/fused/split tables and `MOE_EXPERT_BUNDLE=0` keep the old per-table path).  A bundle
  plan requires every sibling table to be CPU-eligible and consistent (same device/n_experts, CPU-pool active,
  stream ready, supported qtype, GPU cold source ready, same cold/L2 policy, same VRAM residency per expert);
  the shared job cap is the minimum of the siblings' `cpu_pool_table_max_jobs_locked`.  Any sibling failure or
  mixed residency declines the whole bundle to GPU-only (`fallbacks` census).
* **Row-aware / permanent-slot-earner priority.**  The plan groups rows by expert id and selects whole experts
  (all rows of an expert across all sibling tables move together): VRAM hits stay on GPU; non-cold misses are
  delegated first when L2-only is off; cold-capable ("permanent-slot earner") misses are kept on GPU in
  multi-row order, so the CPU pool takes the excess lowest-row whole experts (fewest rows first, stable expert-id
  tiebreak) up to the bundle-min cap / PCIe share.  Eager path, devremap sub-mirror repair batch, and the
  non-sub-mirror devremap kernel are all bundle-aware: repair batch validates every sibling job has the same
  routing and identical plan and drops CPU for the whole bundle if not (`split_guard` must stay 0); the kernel
  gets `jobs.bundle_cpu` + bundle-min `cpu_max_jobs` + consistency checks on slots/pool tier/sibling presence
  and runs the same deterministic whole-expert selection (identical inputs -> identical mask for every sibling);
  if any sibling is absent/ineligible/inconsistent the host suppresses `cpu_ids` for the whole bundle.
* **MOE_CPU_MISS_POOL stays opt-in default OFF** and its non-exact numeric caveat is unchanged (`r662`,
  `r728`; `GREEDY-PURITY.md` §130).  `MOE_EXPERT_CACHE_DEDUP` was re-evaluated only for the bundle decision:
  no new evidence to overturn Stage 1's flat/-0.4 % result, so it stays default OFF; any flip remains a
  maintainer numeric-policy decision, not a campaign side effect.
* **`-lv 4` census addition:** `expert bundles cpu pool: decisions=... whole_experts=... rows=...
  multirow=... perm_earners_gpu=... fallbacks=... split_guard=...` (one line after the Stage 4 vram slots line;
  zero counters on the default/off arm).

**Census on supported-quant MoE models (`-lv 4`, separate from text arms; raw logs
`/home/stew675/eb-baseline/stage5/`):**
* **Gate model Qwen3.6-35B-A3B UD-Q4_K_M (1 GPU, `-ngl 99 -sm layer -ncmoe 40 -c 2048 -b 512 -ub 512 -fa on
  -t 8 -n 32`, cache 1024 MiB, heatmap load), opt-in `MOE_CPU_MISS_POOL=auto
  MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`:** 40 bundles (gate+up Q4_K pairs; 80/120 tables; 40 down tables declined
  because down is Q5_K/Q6_K), 40 paired bundle slots; `expert bundles cpu pool: decisions=2734
  whole_experts=7166 rows=7170 multirow=4 perm_earners_gpu=2904 fallbacks=0 split_guard=0`; cache
  `h=0.7534 (22754/30203)` fills 4830 evictions 3147; `moe_cpu_pool: batches=1429 jobs=3835 weight_read=4219.9
  MiB l2_ram=7312/7360 (99.3%) gpu_timeouts=0 gpu_overflows=0 avx2=yes`; exit 0.  (Same shape before Stage 5:
  bundle per-table CPU path `decisions` line absent, batches 1461 jobs 5659; whole-expert grouping keeps the
  whole gate+up expert together and changes the opt-in row split as expected for a non-exact arm.)
* **Default / explicit `MOE_CPU_MISS_POOL=0` on the same shape:** no `moe_cpu_pool:` lines;
  `expert bundles cpu pool` line prints `decisions=0 whole_experts=0 rows=0 ... fallbacks=0 split_guard=0`
  (bundle path present, CPU off).
* **Three-sibling bundle model Qwen3.6-35B-A3B Q8_0 (uniform Q8_0 gate+up+down, 40 bundles / 119 of 120 tables,
  1 declined; 1 GPU, `-ncmoe 40 -c 512 -n 16`), opt-in CPU pool:** each bundle is
  `tables=[up,down,gate]` with paired `[up|down|gate]` slots; `expert bundles cpu pool: decisions=240
  whole_experts=961 rows=961 multirow=0 perm_earners_gpu=1281 fallbacks=0 split_guard=0`; cache h=0.5435
  fills 1405 evictions 442; `moe_cpu_pool: batches=160 jobs=639 l2_ram=959/960 (99.9%) gpu_timeouts=0
  gpu_overflows=0`; exit 0, text hash `580 chars sha=f15b4aadf56d`.  40 bundles with 3 siblings each share one
  CPU/GPU expert decision; no split (`split_guard=0`).
* **`MOE_EXPERT_BUNDLE=0` fallback on UD-Q4_K_M with CPU pool opt-in:** bundle registry
  `OFF (MOE_EXPERT_BUNDLE=0): 0 bundles, 0/120 tables`, no Stage 5 decisions, per-table CPU path runs
  (`moe_cpu_pool: batches=1440 jobs=5564 l2_ram=10437/10769 (96.9%) gpu_timeouts=0 gpu_overflows=0`), exit 0,
  text hash `797 chars sha=f2b9d2d57bbc` (non-exact arm; note this is the per-table fallback run, distinct from
  the bundled opt-in split).

**Numeric / A-B record (supported quant; MOE_CPU_MISS_POOL remains opt-in, default OFF):**

| arm (Qwen3.6-35B-A3B UD-Q4_K_M gate shape) | greedy text hash | numeric status |
|---|---|---|
| default (MOE_CPU_MISS_POOL unset) | `e378db26a5fb` | reference, inert (no `moe_cpu_pool:` census) |
| explicit `MOE_CPU_MISS_POOL=0` | `e378db26a5fb` | byte-identical to default; inert |
| opt-in `MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2` (bundled whole-expert plan) | `8924643df1ea` | **non-exact expected** (CPU vs GPU arithmetic differs while active); recorded default stays OFF |
| `MOE_CPU_MISS_POOL_INJECT_FAULT=timeout|invalid|overflow` opt-in | `e378db26a5fb` (all three == default/off) | true GPU fallback is 0-ULP; status 6/1/4 and `gpu_fallbacks>0` lines |
| pre-Stage 5 build, same opt-in arm (per-table planning) | `54dad706700c` (pre-change log) | confirms whole-expert plan changes the opt-in split, not the off/default path |

The pure scheduling path (CPU pool off) is unchanged: NemoChonk text `8bfdf91d3633` plain == MTP-3 and KLD
`-0.000000 / 100.000 %` on the final Stage 5 tree.  Only the opt-in CPU-pool arm moves numerics, matching the
`opt-in` classification in `scripts/numeric-defaults.tsv` (`r642-moe-cpu-miss-pool`; maintainer decisions
`r662`/`r728` unchanged); no default flip was made or proposed.

**Stage 5 gates / anchors (final tree `1c4e644d2fa299d2b430681f1d5de730d5ec3f7d`, commit `5dbf49d8c`):**

| gate / oracle | result | notes |
|---|---|---|
| `scripts/gate-moe-cpu-pool.sh` (default Qwen3.6 UD-Q4_K_M shape, all arms) | **PASS** (all checks) | default/off silent; opt-in armed + batches/jobs>0 + zero timeouts/overflows; auto pregate dormant (0 admits/0 bench); legacy auto bench; low-threshold pregate `tier=L2` admit+bench; timeout/invalid/overflow status 6/1/4 + `gpu_fallbacks>0`; hashes default=off `e378db26a5fb`, opt-in `8924643df1ea` (non-empty, differs expected), fault arms == off `e378db26a5fb`; GPU journal clean |
| Stage 4 text anchors (NemoChonk MXFP4, 8192-token prompt / 1024 tokens, `-lme mirror`) | **PASS** | plain `4423 chars sha=8bfdf91d3633`; MTP-3 `4423 chars sha=8bfdf91d3633`; 64.8 / 105.3 t/s |
| `scripts/gate-prefill-logits.sh` (recorded r726 base, NemoChonk) | **PASS** | mean KLD `-0.000000`, same-top-p `100.000 %`, GPU journal clean |
| `scripts/gate-moe-residency-repro.sh --quick` | **PASS** | claim 4/4 `5b864cccc2a1`, rows-host 4/4, pressure/trigger agree; census h=0.9567 fills 12745 evictions 5035, draft acceptance 0.67568, journal clean |
| `scripts/gate-host-pool.sh` | **PASS 64/64** | all arms `156 chars sha=83d058e8af9c`; sink/sinkfail, pinlate, KLD mixture and fault checks clean |
| `scripts/check-shlib-symbols.sh` | **PASS** | all 16 shipped shared libraries resolve every symbol |
| bundle/row censuses (UD-Q4_K_M opt-in; Q8_0 3-sibling; `BUNDLE=0`) | **PASS** | whole-expert decisions non-vacuous, `fallbacks=0`, `split_guard=0`, `BUNDLE=0` per-table fallback still active; see numbers above |
| `gate-uma-experts.sh` / environmental multi-device gates | **OWED / unchanged** | same 1-usable-R9700 box limits recorded in §3d; no new gate claim on gfx1100/gfx1151 |

**Findings / decisions:** (1) `MOE_CPU_MISS_POOL=auto` is dormant-by-default since r731 (PR #716); the campaign's
opt-in test arm uses explicit `MOE_CPU_MISS_POOL_PCIE_FRAC=0.2` to exercise the CPU pool deterministically, while
`auto` and the low-threshold pregate arm prove the dormant/admit paths via the gate.  (2) Whole-expert selection
uses the bundle-wide minimum job capacity and identical expert-id ordering across siblings, so a bundle with
mixed up/down geometries (e.g. Q8_0 gate+up+down) still makes one decision; missing/divergent sibling plans in
the devremap repair batch are dropped together (`split_guard`), never partially delegated.  (3) No default changed:
`MOE_EXPERT_BUNDLE` remains default ON with `=0` fallback, `MOE_CPU_MISS_POOL` remains opt-in OFF (non-exact),
and `MOE_EXPERT_CACHE_DEDUP` remains default OFF pending a maintainer decision.

## 3f. Stage 6 — optional next-layer router prediction prefetch (session-07-stage6)

**Justification check first (Stage 1/4/5 records):** the default NemoChonk mirror has full pinned L2 coverage and
no disk-backed demand misses (Stage 0/1: 0 coalesced prefill spans, 0 parallel decode waves); the miss-pressure
arms are the partial/disk-backed pools `-lme 32` (`267/512` complement, prefill −25–30 %, MTP −7 % in Stage 1)
and `-lme 8` (`67/512` complement, MTP −29 %).  `MOE_CPU_MISS_POOL` remains inert on NemoChonk MXFP4 (unsupported
qtype; only exercised on the supported-quant Qwen3.6 gate model).  Stage 6 is therefore conditional on the spill
shapes and was implemented as a default-OFF diagnostic only on the campaign branch; no delivery block/patch was
touched.

**Code (`~/llama.cpp` `wip/expert-bundles`, commit `d4ea115b7`, tree
`6e9e6740d129a60daf711012b29180dedae0a7d0`, only `ggml/src/ggml-cuda/moe-expert-cache.cu`):**
* **Opt-in diagnostic switches (campaign docs only, default OFF):** `MOE_EXPERT_PREDICT=1` enables the predict
  prefetch path; `MOE_EXPERT_PREDICT_MODE=temporal|heat` (default `temporal`); `MOE_EXPERT_PREDICT_RING=N`
  (default 32 pinned lookahead records, 2..256); `MOE_EXPERT_PREDICT_MAX=N` (default 4 predicted entries per
  next-layer trigger, 1..64).  With the switch unset the path is completely inert (default text/KLD unchanged).
* **Predictors (safe, non-synchronizing, never change the router's decision):**
  * `temporal` (default): each MoE layer's owner table asynchronously copies the decode-band routed ids tensor
    (D2H into pinned memory on the compute stream, no sync) and the preceding layer's hook uses the previous
    token's same-layer routing as the next-layer prediction (59 %/59 % raw precision/recall on the Stage 0
    trace, but all of those ids are already resident after the token they were routed on).
  * `heat`: the layer's persisted decode heat prior (`heat_rank_vec`), i.e. historical router frequency.
* **Bounded private lookahead ring:** a pinned record per `(bundle_id | table_id, device, expert)` in the Stage 3
  `[up|down|gate]` bundle geometry (or per single unsplit table under `MOE_EXPERT_BUNDLE=0`).  It is NEVER an
  arena slot and NEVER a host-pool slot, so filling/recycling it cannot evict a hotter resident; candidates
  already arena- or pool-resident are skipped.  A ready lookahead record is served directly by
  `expert_host_src` on a pageable decode demand miss (the bytes are the same GGUF slice bytes; routing/arithmetic
  are untouched) and its demand-copy event is tracked via `expert_src_done`; the ring only recycles drained
  entries.  One dedicated low-priority worker thread reads the predicted slices (buffered `pread` or O_DIRECT as
  the active pool transport) and yields while a synchronous decode I/O wave is active (`g_decode_io_active`).
* **Teardown/stream safety:** prediction buffers/events are freed in `free_table_buffers_locked`, lookahead
  slot events are retired in `moe_cache_stream_destroyed`, and `moe_cache_forget_all` waits for
  `g_pred_inflight == 0` before freeing the ring (same wait it already performs for decode waves).
* **`-lv 4` exit census:** `expert bundles predict prefetch (mode=...): layers= ids= issued= ready= failed=
  used= evicted_unused= hits= demand_misses= precision= recall= read_ahead_MiB read_ms saved_io_ms
  hit_bytes_MiB alloc_MiB skip[arena= pool= present= geom= noslot=]`.  `precision` = used entries / issued
  entries; `recall` = lookahead-hit demand slices / (lookahead-hit + unpredicted pageable demand misses);
  `saved_io` = sum of the prefetch read durations of first-hit entries (best-case I/O time the worker had
  already paid); the A/B timing is the authoritative end-to-end latency.

**Census arms (NemoChonk MXFP4, 8192-token prompt, MTP-3, `-n 256`, `-lv 4`; text/timing arms separate, no
`-lv`; raw logs `/home/stew675/eb-baseline/stage6/`):**

| arm | layers / ids | issued / ready / used | hits / demand misses | precision / recall | read ahead / read / saved I/O | skip breakdown (arena/pool/present/noslot) |
|---|---|---|---|---|---|---|
| `-lme 32` temporal (`PREDICT=1`) | 3213 / 84050 | **1** / 1 / 0 | 0 / 3342 | 0.000 / 0.000 | 1.6 MiB / 0.6 ms / 0.0 ms | 82029 / 5571 / 0 / 0 |
| `-lme 32` heat (`PREDICT_MODE=heat`) | 3267 / 1647284 | 4163 / 4163 / 4 | 8 / 3334 | 0.001 / 0.002 | **13116.6 MiB / 3008.6 ms / 2.8 ms** | 652604 / 844910 / 1225 / 162655 |
| `-lme 8` temporal (`PREDICT=1`) | 3213 / 84050 | **0** / 0 / 0 | 0 / 14504 | 0.000 / 0.000 | 0.0 MiB / 0.0 ms / 0.0 ms | 87291 / 310 / 0 / 0 |
| `-lme 8` heat (`PREDICT_MODE=heat`) | 3267 / 1647287 | 4528 / 4528 / 8 | 16 / 14487 | 0.002 / 0.001 | **14233.8 MiB / 3438.3 ms / 6.0 ms** | 516543 / 190363 / 1151 / 699818 |

Both predictive arms leave the cache/residency behaviour identical to OFF on the same n=256 runs: `-lme 32`
`h=0.9357 (147262/157390)` fills `32372` evictions `4362` paired_fills `6315` sink_demotes `2008`; `-lme 8`
`h=0.9530 (207469/217690)` fills `35012` evictions `7002` paired_fills `8910` sink_demotes `0`; the switch never
changes which experts are resident or which arithmetic computes a row.  `MOE_EXPERT_BUNDLE=0` + `heat` smoke
(`-lme 8 -n 32`, `-lv 4`) exits 0 with the single-table lookahead path active (`issued=1169 ready=1169 used=5
hits=5`, hash `778 chars sha=5c30122c10d8`).

**Timing / text A/B (NemoChonk MXFP4, 8192-token prompt, 1024 generated tokens, no `-lv`; idle box; each fresh
process; logs `/home/stew675/eb-baseline/stage6/`):**

| arm | prefill `llama-batched-bench -npp 8192,8192,8192` 3 passes t/s | decode plain t/s | decode MTP-3 t/s (3 reps) | greedy text hash |
|---|---|---|---|---|
| mirror OFF | — | 64.9 | 105.3 | `4423 chars sha=8bfdf91d3633` |
| mirror temporal ON | — | 63.8 | 103.4 | `4423 chars sha=8bfdf91d3633` |
| mirror heat ON | — | 62.2 | 103.5 | `4423 chars sha=8bfdf91d3633` |
| `-lme 32` OFF | **3179.2 / 2897.3 / 2890.9** | **61.0** | **96.2 / 96.3 / 96.4** | `4423 chars sha=8bfdf91d3633` |
| `-lme 32` temporal ON | 3177.3 / 2889.7 / 2875.4 | 60.2 (−1.3 %) | 95.0 / 95.0 / 95.0 (−1.3 %) | `4423 chars sha=8bfdf91d3633` |
| `-lme 32` heat ON | 3173.8 / 2875.5 / 2871.1 | 57.8 (−5.2 %) | 92.3 / 92.3 / 92.2 (−4.2 %) | `4423 chars sha=8bfdf91d3633` |
| `-lme 8` OFF | **2681.6 / 2464.7 / 2468.3** | **55.8** | **71.4 / 71.3 / 71.3** | `4423 chars sha=8bfdf91d3633` |
| `-lme 8` temporal ON | 2689.5 / 2453.5 / 2463.9 | 55.0 (−1.4 %) | 70.6 / 70.7 / 70.6 (−1.0 %) | `4423 chars sha=8bfdf91d3633` |
| `-lme 8` heat ON | 2686.9 / 2469.3 / 2461.0 | 52.5 (−5.9 %) | 69.2 / 69.1 / 69.1 (−3.1 %) | `4423 chars sha=8bfdf91d3633` |

**Text / KLD oracle:** default OFF and both switch-ON arms read the NemoChonk plain/MTP-3 anchor
**`4423 chars sha=8bfdf91d3633`**; prefill-logit KLD vs the recorded r726 base is **`-0.000000 / 100.000 %`**
both with the switch OFF and with `MOE_EXPERT_PREDICT=1 MOE_EXPERT_PREDICT_MODE=heat` on the mirror point
(PASS, log `s6-kld-off.log`, `s6-kld-predict-heat.log`).  The lookahead path served 8–16 real demand slices in
the heat arms and 5 in the `BUNDLE=0` smoke with byte-identical greedy text, confirming it does not alter
routing or arithmetic.

**Gates / anchors (final Stage 6 tree `6e9e6740d129…`, commit `d4ea115b7`):**

| gate / oracle | result | notes |
|---|---|---|
| NemoChonk text anchors (mirror plain/MTP-3, OFF / temporal / heat) | **PASS** | all `4423 chars sha=8bfdf91d3633` |
| `scripts/gate-prefill-logits.sh` (recorded r726 base, switch OFF) | **PASS** | mean KLD `-0.000000`, same-top-p `100.000 %`, journal clean |
| `scripts/gate-prefill-logits.sh` (switch ON, `MOE_EXPERT_PREDICT=1 MOE_EXPERT_PREDICT_MODE=heat`) | **PASS** | mean KLD `-0.000000`, same-top-p `100.000 %`, journal clean |
| `scripts/gate-host-pool.sh` | **PASS 64/64** | all arms `156 chars sha=83d058e8af9c`, sink/fault/KLD checks clean |
| `scripts/gate-moe-cpu-pool.sh` | **PASS (gate 87)** | default/off silent, opt-in armed, fault arms 0-ULP; hashes default/off `e378db26a5fb`, opt-in `8924643df1ea` (unchanged from Stage 5) |
| `scripts/gate-moe-residency-repro.sh --quick` | **PASS** | claim 4/4 `5b864cccc2a1`, rows-host/pressure/trigger agree, census h=0.9567, draft acceptance 0.67568, journal clean |
| `scripts/check-shlib-symbols.sh` | **PASS** | all 16 shipped shared libraries resolve every symbol (no header/guard change) |

**Verdict (Stage 6 CLOSED — neutral/vacuous to regressive on the spill shape):** the temporal predictor is
fundamentally **vacuous for prefetch** on this cache: every id it predicts is an expert routed on the previous
token, which the decode path already admitted into the arena or host pool (`skip[arena/pool]` ≈ 99.7 % of
candidate checks; 0–1 entries issued over 256 tokens on `-lme 8`/`-lme 32`), and the only measured savings is a
1 % overhead from the D2H/CPU prediction bookkeeping (plain −1.3…−1.4 %, MTP −1.0…−1.3 %).  The non-vacuous heat
arm predicts the historical hot set, which is also overwhelmingly already resident, so the few cold candidates it
issues are almost all false positives: **precision 0.001–0.002 / recall 0.001–0.002**, **13–14 GiB read ahead
for 256 tokens** against **3–6 ms of ideal saved I/O** and a measured **−3…−6 % decode regression** (prefill
within noise).  Since Stage 6 is neutral/regressive on both miss-pressure arms and the default mirror has no
disk misses, it is recorded and **closed as a negative result**; `MOE_EXPERT_PREDICT` stays default OFF as a
campaign-only diagnostic (no delivery env/docs change, no block/patch change), and the Stage 6 code is a
**drop/no-fold candidate** for the Stage 7 close-out (keep only if the maintainer wants the diagnostic record
on the branch).  `MOE_EXPERT_BUNDLE` remains default ON (`=0` fallback), `MOE_CPU_MISS_POOL` remains opt-in
non-exact default OFF, and `MOE_EXPERT_CACHE_DEDUP` remains default OFF.

## 4. Later stages — A/B ledger

| stage / session | tree | change | baseline (prefill / decode / MTP) | candidate (prefill / decode / MTP) | text / KLD | verdict |
|---|---|---|---|---|---|---|
| Stage 2 / session-03-stage2 | `421aa5c2ba8f…` | logical sibling bundle registry + shared access wave/row order, `MOE_EXPERT_BUNDLE` kill switch, `-lv 4` census | mirror 3986.9–4115.4 / 62.4–62.5 / 104.8–104.9; lme32 2827.7–3108.3 / 60.3 / 97.0–97.1; lme8 2442.7–2740.4 / 55.4–55.5 / 71.6–74.1 | mirror 4113.5/3962.2/4015.0 / 62.4 / 104.7–104.8; lme32 3102.6/2819.3/2856.5 / 60.3 / 96.8–96.9; lme8 2720.4/2437.0/2432.9 / 55.4–55.3 / 73.0–73.8 | hash `8bfdf91d3633` all arms; KLD 0.000000 / 100.000 % | **neutral within noise; exact; gates pass except environmental multi-device arms** |
| Stage 3 / session-04-stage3 | `16973dd5237ef…` | runtime `[up|down|gate]` host bundle record in host pool, banked slice reads, strided stage copy, Stage 3 census, `MOE_EXPERT_BUNDLE=0` fallback | mirror 4113.5/3962.2/4015.0 / 62.4 / 104.7–104.8; lme32 3102.6/2819.3/2856.5 / 60.3 / 96.8–96.9; lme8 2720.4/2437.0/2432.9 / 55.3–55.4 / 73.0–73.8 | mirror 4412.8/4126.1/4080.2 / 62.4 / 104.6–104.7; lme32 3248.2/2884.5/2902.7 / 59.7–59.8 / 92.6–92.8; lme8 2715.2/2375.0/2368.5 / 54.5–54.6 / 72.6–72.7 | hash `8bfdf91d3633` all arms/load modes; KLD 0.000000 / 100.000 % | **exact; mirror neutral, spill MTP −1…−4 % from bundle sink exchange disabled pending Stage 4; gates pass except environmental multi-device arms and UMA gate owed** |
| Stage 4 / session-05-stage4 | `33e9e865e33f…` | paired VRAM arena slots (`slots * bundle_stride`, `slot_stride`/`slot_off`), shared logical residency/admission/LRU/devremap/repair, paired pool sink exchange, Stage 4 census, `MOE_EXPERT_BUNDLE=0` fallback | mirror 4412.8/4126.1/4080.2 / 62.4 / 104.6–104.7; lme32 3248.2/2884.5/2902.7 / 59.7–59.8 / 92.6–92.8; lme8 2715.2/2375.0/2368.5 / 54.5–54.6 / 72.6–72.7 | mirror 4233.3/4041.2/4039.8 / 64.5–64.6 / 105.1–105.2; lme32 3175.1/2893.3/2888.8 / 61.0–61.1 / 96.3–96.4; lme8 2695.6/2449.7/2463.2 / 55.7–55.8 / 71.4 | hash `8bfdf91d3633` all arms; KLD 0.000000 / 100.000 % | **exact; lme32 MTP recovered (92.7 -> 96.4), mirror plain +3.5 %, lme8 deep-spill sink inert and ~Stage 3; gates pass except environmental 1-GPU/bf16/UMA + fault arms** |
| Stage 5 / session-06-stage5 | `1c4e644d2fa2…` | row-aware whole-expert bundle CPU/GPU partitioning across eager + devremap repair/kernel paths, bundle-min capacity/permanent-earner priority, sibling consistency/split guard, Stage 5 census, per-table + `MOE_EXPERT_BUNDLE=0` fallbacks; `MOE_CPU_MISS_POOL` stays opt-in | NemoChonk anchors `8bfdf91d3633` / KLD 0.000000-100.000 %; gate default/off `e378db26a5fb`; CPU-pool opt-in pre-change `54dad706700c` | NemoChonk anchors unchanged `8bfdf91d3633` / KLD 0.000000-100.000 %; gate opt-in bundled plan `8924643df1ea` (non-exact expected); fault arms `e378db26a5fb`; Q8_0 3-sibling bundle opt-in `f15b4aadf56d`; `BUNDLE=0` fallback `f2b9d2d57bbc` | pure scheduling exact (KLD 0.000000 / 100.000 %); CPU-pool opt-in non-exact as expected, default OFF; `split_guard=0`, `fallbacks=0` | **Stage 5 complete; gate 87 PASS, host-pool 64/64, residency quick PASS, shlib 16/16; CPU pool opt-in only; no default flip** |
| Stage 6 / session-07-stage6 | `6e9e6740d129…` | default-OFF diagnostic next-layer prediction prefetch (`MOE_EXPERT_PREDICT`, `_MODE` temporal/heat, `_RING`, `_MAX`), private pinned lookahead ring + low-priority worker, `-lv 4` precision/recall/bytes census; no delivery change | mirror 64.9 / 105.3 t/s; lme32 3179.2/2897.3/2890.9 / 61.0 / 96.2–96.4; lme8 2681.6/2464.7/2468.3 / 55.8 / 71.3–71.4 | mirror temporal 63.8 / 103.4, heat 62.2 / 103.5; lme32 temporal 60.2 / 95.0, heat 57.8 / 92.2–92.3; lme8 temporal 55.0 / 70.6–70.7, heat 52.5 / 69.1–69.2 | hash `8bfdf91d3633` all arms; KLD 0.000000 / 100.000 % (OFF and heat ON); temporal issued 0–1 / 256 tokens; heat precision 0.001–0.002 recall 0.001–0.002, 13–14 GiB read ahead | **Stage 6 CLOSED — neutral/vacuous (temporal) to regressive (heat, −3…−6 % decode) on spill arms; default OFF; negative result recorded; no default/block change; Stage 7 close-out next** |

## 5. Session log

| date | session | stage/step | code tip | tree | outcome / backup manifest |
|---|---|---|---|---|---|
| 2027-01-01 | session 0 | campaign seeded; branches + plan + backup tooling | no code change | `wip/expert-bundles` @ setup commit | docs pushed; baseline next |
| 2027-01-01 | session-01-baseline | Stage 0 baseline on radix/gfx1201 (NemoChonk MXFP4, 8192-token prefill, 1024-token decode plain+MTP-3, hashes, KLD base, `-lv 4` census, full trace) | `d4d3a0e23` (no code change) | `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` | baseline recorded in §1–§2; `patches/` unchanged (0 code commits); backup snapshot `session-01-baseline` |
| 2027-01-01 | session-02-stage1 | Stage 1 existing-knob A/Bs + trace analysis/analyzer (`wip/expert-bundles/tools/analyze-trace.py`) | `d4d3a0e23` (no code change) | `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` | §3 filled with dedup/pool-sizing/arena-sizing/CPU-pool/lme+arena sweep + trace analysis + go/no-go; `patches/` unchanged (0 code commits); backup snapshot `session-02-stage1` |
| 2027-01-01 | session-03-stage2 | Stage 2 logical expert bundles (registry, `MOE_EXPERT_BUNDLE=0`, `-lv 4` census, bundle-aware remap join + access wave/row ordering; fix for repair-batch stale-remap expansion) | `d01ed3e0d` | `421aa5c2ba8f63ee18f5061526207bb96f15c770` | §3b filled: 27 bundles / 54 tables, census + `BUNDLE=0` restore, mirror+`lme32`/`lme8` neutral within noise, hash `8bfdf91d3633`, KLD 0.000000/100%, named MoE gates (multi-device arms tool-limited on this 1-GPU box); backup snapshot `session-03-stage2` |
| 2027-01-01 | session-04-stage3 | Stage 3 runtime host-tier bundle layout (host pool `[up\|down\|gate]` record, slice descriptors/offsets, strided stage copy, bundle-aware source/cold/span/gather/repair paths, Stage 3 census, `MOE_EXPERT_BUNDLE=0` fallback; pinned/GTT per-table fallback) | `87eb0e81c` | `16973dd5237ef49f00b204a0198ed7e7ab201fe0` | §3c filled: mirror 27 bundles host records, 3 load modes + partial pool text hash `8bfdf91d3633`, KLD 0.000000/100%, mirror neutral/better prefill, lme32/lme8 small spill delta from disabled bundle sink exchange, host-pool 64/64 + host-read 33/33 pass, moe-promise seq pass/fault env, UMA owed, shlib pass; backup snapshot `session-04-stage3` |
| 2027-01-01 | session-05-stage4 | Stage 4 paired VRAM arena slots and shared residency (paired `slots * bundle_stride` arena region, `slot_stride`/`slot_off` consumers/kernel stride, shared map/admission/eviction/LRU/devremap/repair, paired bounce-safe fill, paired pool sink exchange, Stage 4 census, `MOE_EXPERT_BUNDLE=0` and per-table fallbacks) | `2ed1a4339` | `33e9e865e33f3bf1716ff45449f565242a308c99` | §3d filled: text hash `8bfdf91d3633` plain/MTP all mirror/lme32/lme8 + BUNDLE=0, KLD 0.000000/100%, lme32 MTP 96.4 recovered, mirror plain 64.6 / MTP 105, lme8 71.4, host-pool 64/64 + host-read 33/33 + residency-repro + shlib pass; sizing/promise-fault/cache-cli multi-device/spec-purity bf16 env limits recorded, UMA owed; backup snapshot `session-05-stage4` |
| 2027-01-01 | session-06-stage5 | Rebase campaign onto delivery/fork r731 (`7ce444991` / tree `0015cd4580…`); Stage 5 row-aware whole-expert bundle CPU/GPU partitioning (`cpu_pool_partition_bundle_locked`, bundle-min capacity + permanent-earner/row priority, eager + devremap repair/kernel sibling consistency and split guard, Stage 5 census, per-table/`MOE_EXPERT_BUNDLE=0` fallbacks) | `5dbf49d8c` | `1c4e644d2fa299d2b430681f1d5de730d5ec3f7d` | §3e filled: rebase anchors `8bfdf91d3633` / KLD 0.000000-100%; gate 87 PASS (opt-in `8924643df1ea` vs off `e378db26a5fb`, fault arms 0-ULP); UD-Q4_K_M bundle cpu pool `decisions=2734 whole_experts=7166 rows=7170 fallbacks=0 split_guard=0`; Q8_0 3-sibling bundle `decisions=240 whole_experts=961 split_guard=0`; `BUNDLE=0` per-table fallback active; host-pool 64/64, residency quick, shlib 16/16; CPU pool opt-in non-exact, no default flip; backup snapshot `session-06-stage5` |
| 2027-01-01 | session-07-stage6 | Stage 6 optional next-layer router prediction prefetch (default-OFF diagnostic `MOE_EXPERT_PREDICT`, temporal previous-token / heat predictors, private pinned `[up|down|gate]` lookahead ring + low-priority worker, demand-hit serving, `-lv 4` precision/recall/bytes census, teardown/stream cleanup) | `d4ea115b7` | `6e9e6740d129a60daf711012b29180dedae0a7d0` | §3f filled: default anchors `4423 chars sha=8bfdf91d3633` plain/MTP all arms, KLD `-0.000000/100.000 %` OFF and heat ON; gate 87 PASS, host-pool 64/64, residency quick PASS, shlib 16/16; temporal vacuous (0–1 issued, −1 % overhead), heat precision 0.001–0.002 / recall 0.001–0.002, 13–14 GiB read ahead / 3–6 ms saved, −3…−6 % decode, **Stage 6 closed neutral/regressive**; default OFF, no default/block change; backup snapshot `session-07-stage6` |
