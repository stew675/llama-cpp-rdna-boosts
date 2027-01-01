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

## 4. Later stages — A/B ledger

| stage / session | tree | change | baseline (prefill / decode / MTP) | candidate (prefill / decode / MTP) | text / KLD | verdict |
|---|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 5. Session log

| date | session | stage/step | code tip | tree | outcome / backup manifest |
|---|---|---|---|---|---|
| 2027-01-01 | session 0 | campaign seeded; branches + plan + backup tooling | no code change | `wip/expert-bundles` @ setup commit | docs pushed; baseline next |
| 2027-01-01 | session-01-baseline | Stage 0 baseline on radix/gfx1201 (NemoChonk MXFP4, 8192-token prefill, 1024-token decode plain+MTP-3, hashes, KLD base, `-lv 4` census, full trace) | `d4d3a0e23` (no code change) | `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` | baseline recorded in §1–§2; `patches/` unchanged (0 code commits); backup snapshot `session-01-baseline` |
| 2027-01-01 | session-02-stage1 | Stage 1 existing-knob A/Bs + trace analysis/analyzer (`wip/expert-bundles/tools/analyze-trace.py`) | `d4d3a0e23` (no code change) | `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c` | §3 filled with dedup/pool-sizing/arena-sizing/CPU-pool/lme+arena sweep + trace analysis + go/no-go; `patches/` unchanged (0 code commits); backup snapshot `session-02-stage1` |
