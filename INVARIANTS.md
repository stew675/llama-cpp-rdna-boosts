## r299 — the mid-run pinned-tier latch's MIXTURE is a ~1e-5 arithmetic path, gated on the LOGITS (r382 block 12 → layer `0008`; `TODO` #282 retired)

1. **`MOE_HOST_POOL_PIN_FAULT=late` must latch after the run is LIVE, not merely after the arena is sized.**  Sizing moved to registration (r254/r292), so `g_sized` is true before the pool tier is built; a `g_sized`-only latch fired on the second pool and left **1 of 141** pools built (239 MiB of a 31 GiB tier) with **2** cache-served ops of 5 069, silently not reproducing issue #278.  Keyed on the first ROUTED op too (`g_routed_op_seen`): 141 pools / 30 791 MiB built, 6 342 pre-latch fills, 151 rolled-back fills, `get_ok` 660 / `decline_all` 1 082.
2. **The mixture is a real ~1e-5 logit difference; the generated TEXT is not its criterion.**  On r269 under the field-shape latch, `llama-perplexity -c 512 --chunks 2 --kl-divergence` reads **mean KLD 0.000001, max 0.000051, 99.9 % 0.000050, same-top-p 100.000 %** (base PPL 3.6948), while 32-token greedy text flips one token (158 vs 182 chars).  It is fp32 association between cache-served and scheduler-served ops, not wrong bytes (`MOE_HOST_POOL_VERIFY=1` clean; wholesale `fail`/`late` byte-identical to `ref`).  Byte-identical text is the right oracle for a WHOLESALE fault arm, the wrong one for a mixed state.
3. **The near-tie is LAYOUT-dependent.**  On r269: 158 chars `c634f36735fa` (default offset-order prewarm), 175 `d3d1fe6b3db3` (`MOE_HOST_POOL_SINK=0`), **182 `a99ccbd97ecb` (== `ref`) with `MOE_HOST_POOL_FILL_ORDER=rank`**; `MOE_EXPERT_PREFILL_IN_PLACE=0` does not move it.  Fill order decides residency, hence the residue — why r270's `TODO` #318 ordering change "fixed" the flip with no numerics change.  Never read matching text as identical arithmetic, or differing text as a defect: use the KLD.
4. **A mixture gate must assert the mixture is REAL.**  In one run: the latch line, pools built before it, pre-latch fills > 0, rolled-back fills > 0, a byte-identical wholesale arm, and mixture KLD inside 0.005 / 98 %.  `pinlate`'s text is reported, never required.

Record: `WORKLOG.md` 261116.006.

## r298 — the in-place prefill read is a base-pointer swap; the residency-dependent text was a STALE ALIAS resolving a sibling ROLE's arena (r382 blocks 09/10/15 → layers `0008`/`0012`; `TODO` #335 + #336 retired)

1. **The in-place prefill read is NOT numerically different from the staged read.**  `gate-prefill-logits.sh --ab "MOE_EXPERT_PREFILL_IN_PLACE=0"` on the arm that really serves in place (Flash-Next GSQ-RCO IQ3_XXS, 2 devices `-sm layer`, `-ncmoe 48`, `-lm none -lzm off`, `--ctx 2048 --chunks 7`, `prompts/kld-corpus-35b-in-domain.txt`, 143 identity tables, `get_ok` 1280) reads **mean KLD 0.000000 / same-top-p 100.000 %**, base PPL 1.9143, on both builds.  Both arms choose the **same kernel family for the same op and shape** (8022 identical `mul_mat_id` dispatches: `mmq T=512` prefill, `mmvq T<=3` decode, `mmq T=42` MTP ingest) and 276 hashed results are byte-identical.  `#336`'s owed magnitude is **zero**; a logit difference can only be a *different pointer*.
2. **`moe_cache_get_table`'s alias guard MUST compare the semantic ROLE, not just device + layer.**  The consumer resolves from the scheduler's `input_cpy` ADDRESS (`g_alias_to_id`), the allocator recycles those addresses, a layer's `gate`/`up`/`down` tables share device + layer, and its routed ops are issued back to back.  The two sides also resolve by DIFFERENT keys: take-over hooks use the HOST master (right role, decline for non-identity), the redirect uses the COPY POINTER (stale alias ⇒ neighbour's arena).  Measured (Flash-Next + MTP, `-c 32768`, prior absent): `blk.43.ffn_up_exps` at T=42 (`identity=0`, remap 10 wide) returned `nan` then `-2.1e7` read from `blk.43.ffn_down_exps`'s arena (`identity=1`, device 1, layer 43); both arms collapse to `835 chars 7a3474cbe5f1` with the role check.  One in-place compare per routed op, rejecting **once** in a 24 K-token prompt (fallback is the existing `(layer, sem_role, device)` key).
3. **A cache-validating instrument cannot see a wrong POINTER.**  `MOE_EXPERT_CACHE_VALIDATE=3` byte-compared slots against the host master and read 0 `MISMATCH` over 157 sampled dispatches on the arm producing NaN.  When output is wrong but bytes validate, instrument the *dispatch* (table, width, kernel) before the data.
4. **`TODO` #335's workaround matrix is a stale-alias matrix; `GGML_CUDA_DISABLE_GRAPHS=1` is the tell.**  `DISABLE_GRAPHS=1` (a capture bakes the pointer it served), `GGML_CUDA_SLAB=0` / `MOE_EXPERT_CACHE_MIB=20000` / a smaller `-c` (no eviction ⇒ no alias churn), `MOE_EXPERT_PREFILL_IN_PLACE=0` (staged arms never redirect) and dropping the drafter (no T=42 ingest) each remove the symptom — so "removing captures fixes it" does not prove a capture defect.  `GGML_MOE_DEVREMAP=0` and `GGML_SCHED_DEVGATHER=0` do NOT move the pre-fix pair.
5. **A take-over's promise must be repairable, and it is.**  A hook returning true tells the scheduler "do not fill `input_cpy`", but the slab can take the arena between the hook and the launch.  `moe_cache_repair_copy` re-fills from the host master when the table still holds a promise for THAT buffer; `MOE_EXPERT_TAKEOVER_FAULT=1` breaks the promise on purpose and the arm is byte-identical to both no-fault arms (`595 chars c0e7e91d84c4`).  The census prints `take-over promises broken=N repaired=N`; ordinary runs read **0 / 0**.

Record: `WORKLOG.md` 261116.005.

## r297 — the prefill MoE fusions cannot fire for a cache-managed table, so `TODO` #327's coupling never existed — and what does move the text (r382 blocks 09/10 → layers `0008`/`0012`; `TODO` #327 retired, #335 opened)

1. **A routed `MUL_MAT_ID` whose weight is a HOST buffer is its own single-node SPLIT, so `gate`, `up` and `GLU` never share a graph and the four prefill MoE fusions decline for SHAPE, not for the cache.**  `ggml_cuda_try_fuse` runs per split graph; with `-ncmoe` the routed weight is on the host backend.  Split-graph census on 35B-A3B Q3_K_M, `-ncmoe 48 -ub 2048`, 2 devices `-sm layer` (`GGML_CUDA_FUSE_TRACE=1`): **117 × 1 node, 117 × 2 nodes**; multi-node splits are attention/device-resident layers (26 / 72 / 74 / 99 nodes).  The `-lv 4` census reads all four kinds at **zero** on every cache-managed arm (35B-A3B Q8_0 / Q4_K_M / Q3_K_M, Flash-Next GSQ-IQ3_XXS, `-sm layer` and `-sm tensor`, `-ncmoe 48`; `get_ok` 951-7510 in-place reads) and `pair=0/117` only on fully device-resident 35B-A3B (no `-ncmoe`).  The above-band `moe_cache_table_serves()` stand-down was **dead code**; r284's `GGML_CUDA_MMB=0` differential is MMB's **dense** GEMM (router + shared expert), not the routed GLU.
2. **The fusions carry the in-place contract anyway, three-state, and it is inert today.**  `moe_cache_fusion_serve()` answers per lane with `moe_cache_get_table()`: NONE (staged tensors) / IN_PLACE (arena copies + remapped ids) / MIXED (**stand down** — one lane's copy never filled, so only the per-op chain is correct).  Sites: the MMB routed gate+up+GLU triple, both MMQ gate+up+GLU triples (RDNA and the NVIDIA dense arm), the MMQ shared-quantize pair (`ggml_cuda_mul_mat_q_pair` takes optional `src0`/`ids`) and the MMQ `swiglu→down` fold.  Staged arms are byte-identical to r296 (35B-A3B Q3_K_M device-resident, `-ub 2048 -c 8192`, 16 tokens: `sha=86b7f9b5aa80` both builds, `pair=0/117`).  No env var added; `MOE_EXPERT_PREFILL_IN_PLACE` stays the kill switch.
3. **What moves the text is the IN-PLACE PREFILL READ itself, in two shapes — neither a fusion.**  (a) r284's coherent near-tie: Flash-Next + MTP sidecar, `-c 32768`, prior absent → `f40ae789f219` with `MOE_EXPERT_PREFILL_IN_PLACE=1` against `7a3474cbe5f1` with `=0` (prior present reads `7a3474cbe5f1` either way); no fusion fires, `MOE_EXPERT_CACHE_VALIDATE=3` reads 0 mismatches.  (b) Under VRAM pressure it is degenerate: the same arm at `-c 16384` (`free-clamped=2`) produces `82 chars sha=a753000294c9` (`…3333333…`) against the staged arm's `328 chars 7c5a512a8447`; `GGML_CUDA_DISABLE_GRAPHS=1` (`04ca2590aebf`), `GGML_CUDA_SLAB=0` (`7c5a512a8447`) or `MOE_EXPERT_CACHE_MIB=20000` (`04ca2590aebf`) each remove it.  The carrier is a **captured graph replaying an arena pointer whose table `moe_cache_evict_slab_range` stood down mid-run** (`evicted 3946.0 MiB … 12 table(s) stood down`, then `re-armed 12`); the arena validates clean (`resident=132 down=12`, 0 `MISMATCH`).  That is `TODO` #335; until fixed, a pressure text comparison must pin `MOE_EXPERT_PREFILL_IN_PLACE=0`.
4. **The `-lv 4` fusion census is the instrument.**  `report_locked: prefill MoE fusions: <kind>=<in_place>/<staged> … mixed_lanes=N` (kinds `mmb_glu`, `mmq_triple`, `pair`, `swiglu_down`) makes point 1 checkable: a residency state that reroutes a kind is the violation, and nonzero `mixed_lanes` names a broken lane-agreement assumption.

Record: `WORKLOG.md` 261116.004.

## r293 — the MTP target h-rows path is a per-platform trade, not a win (r382 block 02 → layer `0013`, GitHub issue #318)

1. **The device `h_nextn` path (upstream `#31927`) is NEUTRAL on gfx1201/Linux and NEGATIVE on Windows/HIP, so it is opt-in (`LLAMA_MTP_DEV_ROWS=1`); the default is the host readback.**  Dense Qwen3.8-27B UD-Q5_K_XL, one R9700, `-sm layer`, `q8_0` KV, `--spec-type draft-mtp --spec-draft-n-max 3`, `--seed 42 --temp 0`, three interleaved reps: at a **61 525-token** prompt **47.9 / 48.0 / 47.9 t/s** (device) against **47.9 / 47.9 / 48.0** (host) at `-n 128`; at 5 246 tokens **49.2 vs 49.2** at `-n 512`.  Reporter: **-1.3 / -1.6 / -1.5 %** at depths 62 857 / 68 767 / 100 607 on Windows 11 + one R9700 (+0.25-0.30 ms per token, ~1 ms per verify+draft round), byte-identical text and acceptance, same graph shapes and GPU time.  The cost is the **ordering handshake**: one async device->host readback replaced by a host-blocking event wait plus two blocking row copies per round.
2. **The arm was never a delivery decision.**  `r278`'s re-base brought `#31927` in, and upstream's own `if (!is_mem_shared && !chain_heads)` in `common_speculative_impl_draft_mtp` made **r281 turn it on** for every single-head MTP model.  When a base brings a new default in, that default needs its own measurement.
3. **Keeping the carry row on the device and ordering it with a stream wait is SLOWER than the host round trip it removes.**  The rewrite (one 10 KB `ggml_backend_tensor_copy_async` into the reserved carry row per round, the drafter's first step reading that row, `ggml_backend_event_wait` instead of `ggml_backend_event_synchronize` in `decode()`) measured **47.7 / 47.7 / 47.7 t/s** against **47.9 / 48.0 / 48.0**, i.e. **-0.5 %**; the stream-wait half alone was neutral (47.7 either wait arm).  Preserved in `archive/work/mtp-dev-rows/`; do not re-derive, and do not assume "remove the host sync" is a win here.
4. **The two arms may not differ in greedy text or draft acceptance.**  Only where the target's hidden rows are read moves, so text is byte-identical by construction — measured `542 chars sha=d56a982e90c2` with `79/141` accepted on the 27B and `sha=bbb051e2aeab` with `87/119` on the 4B.  Both gated by `scripts/gate-mtp-dev-rows.sh`, which also fails if a default run allocates the `h_nextn` buffer at all.
5. **A ROCm line is a codegen variable.**  A 10.0 build measures ~+0.6-0.8 % prefill here than 10.1, and the reporter measured ~2 % at depth on Windows.  Dense 27B UD-Q5_K_XL, 1 × R9700, `-sm layer`, q8_0 KV, `-ub 512`, `llama-bench -r 2`, arms interleaved 10.1 / 10.0 / 10.0 / 10.1: `pp4096 @ d32768` **872.0 / 872.6 vs 878.5 / 878.6 t/s** (+0.7 / +0.7 %), `pp4096 @ d0` **1202.9 / 1199.9 vs 1207.7 / 1206.6** (+0.4 / +0.6 %), `tg64` flat (25.38/25.38 vs 25.45/25.44 at depth, 26.90/26.90 vs 26.84/26.84 at d0).  Windows: -2.0 to -2.7 % at `d32768`, answers `-O2`, not at `d0`, about half recovered by `-Xclang -target-feature -Xclang -real-true16` (device only).  **Consequences:** never compare a prefill number across ROCm lines; a toolchain bump is a re-baseline, not a flag flip.

Record: `WORKLOG.md` 261115.010.

## r294 — the load mode is not the tier: the host-expert master, the demand transport, and `-lme mirror`

1. **`--load-mode` decides STORAGE for device weights and TRANSPORT for the pool, nothing else.**  The host experts' master is the read-only model mapping whenever the tier has holes (`host_expert_master_mapped()` = a hole set exists and `llama_mmap::SUPPORTED`), for EVERY load mode.  `-lme 30` under `--load-mode dio` pinned **48 284.6 MiB** of `ROCm_Host` with no pool, against **31 363.7 MiB** (`ROcm_HostMap` master + a 30 GiB pool) after the fix; `0 mapping memcpys` both.  A budget you cannot honour is not a budget.
2. **The demand transport is `--load-mode`, alone.**  `MOE_HOST_POOL_DIO` and `MOE_HOST_POOL_TRANSPORT` are REMOVED (one WARN, then ignored).  Mirror: `dio` → `O_DIRECT`, `buffered`/`none` → buffered `pread`, `mmap` → page cache, `auto` → adaptive ladder.  A rung stays pinnable through `MOE_HOST_POOL_TR_START`.  The only case the removed knob could express ("page cache for the model, `O_DIRECT` for the experts") is not worth a variable: `LLAMA_LOAD_RELEASE_MMAP=1` (default since r273) `munmap`s each device tensor and `posix_fadvise(DONTNEED)`s its page-cache copy after upload (`src/llama-mmap.cpp`, `unmap_fragment`).  Measured, two consecutive runs: `mmap` 9.2 / 9.2 s against `dio` 9.8 / 9.6 s — no warmth to harvest.
3. **The PLACEMENT transport must NOT follow the load mode** and keeps `MOE_HOST_POOL_PLACEMENT_MODE=dio|buffered` (renamed from `MOE_HOST_POOL_BULK_DIO`).  A placement read copies into the pool's own storage, never a cache miss.  Re-measured cold (drop_caches, `-lme mirror` = a 47.9 GiB placement): **+1 675 MiB** page cache on `dio` against **+31 796 MiB** on `buffered` — r273's 19x amplification on one env var.
4. **`-lme mirror` is the only way to ask for a covering pool, and nothing scales it.**  `auto` resolves to the whole set when it fits `MOE_HOST_LIMIT_FRAC` of MemAvailable, but that is inference; neither `MOE_HOST_LIMIT_FRAC` nor `MOE_HOST_POOL_RAM_PCT` may touch `mirror`, and it is not refused for exceeding MemAvailable.  Measured with `MOE_HOST_POOL_RAM_PCT=20 MOE_HOST_LIMIT_FRAC=5`: 47 962.5 MiB pinned, `h=1.0000`, 512/512 slots.  An explicit mirror that does not fit is the operator's call.
5. **A census that reports the PLAN is not reporting the BACKING.**  `report_host_expert_placement` printed the plan's hole set as "pageable", a lie in a materialised load (48 GiB of pinned `ROCm_Host` labelled pageable); it now names the realised backing whenever the platform cannot map.
6. **`parse_env()`'s logging never reaches the user.**  `ensure_env()` runs before the host installs its ggml log callback, so every `GGML_LOG_*` in `parse_env` was dropped — an invalid `MOE_HOST_POOL_TRANSPORT` left the pool with NO transport decision and the WARN was invisible.  Fixed at r295 (`TODO` #332 retired): the parse runs inside the `--fit` PROBE, whose log scope demotes sub-threshold levels to DEBUG; lines are now buffered and flushed late (r295 fact 1).

Record: `WORKLOG.md` 261116.001.

## r295 — `parse_env()`'s diagnostics are buffered, and the pool exchange's inertness is named

1. **`parse_env()` runs inside the `--fit` probe, whose logger is deliberately quiet.**  `ensure_env()` is called at the first cache call — on a default `--fit` run the PROBE load — and the probe wraps the logger in `common_fit_log_scope`, demoting every level below its own to `GGML_LOG_LEVEL_DEBUG`, dropped at every default verbosity.  Measured: `MOE_EXPERT_SEED=bogus` prints `is not eager|auto|lazy; using eager` with `--fit off` and nothing with default `--fit`.  Values must still be parsed early (preflight reads them, issue #136), so only REPORTING is late: `env_logf()` buffers and flushes at the first routed op, first pool build, or exit census.  **A new env diagnostic belongs in `parse_env` again**; one that must appear before those points belongs in the pool build.
2. **`demote_ok` is a pure table-geometry predicate, so on `-sm tensor` the exchange is disengaged before any attempt.**  `demote_ok = (n_slices == 0 && host_bytes == expert_bytes)` (`pool_sink_active()` requires it); a tensor split gives each device a SLICE of every expert.  Measured `-lm 99 --n-cpu-moe 47/48 --sm tensor`, `MOE_HOST_POOL_SINK=1`, `-lv 4` `CACHE_GEOM` census (`GGML_CUDA_CACHE_GEOM_DEBUG=1`): `ffn_gate_exps`/`ffn_up_exps` `split_axis=1 host_pitch=0` (`expert_bytes` 253 440 / 168 960 against `host_bytes` 422 400), `ffn_down_exps` `split_axis=0 host_pitch=180` (184 320 / 276 480 against 460 800), `n_slices=0` everywhere — so **no table is expressible**, and the census reads **0 demoted / 0 geometry declines / 0 retirements** with 141/141 pools non-expressible on 2 AND 3 devices, Flash-Next IQ3_XXS and IQ3_S.  The r294 ladder's `demoted=5399` is not reproducible with the arm's flags (recorded, not explained away).  **A gate must not encode this model's block geometry**: it asserts a retirement is paid for by a landed demote, that `0 demoted` is EXPLAINED (geometry decline, or the `sink no-demote tables (...)` line), and full inertness only where the census says no pool can express a demote.
3. **The `11-26 %` spill figure is gone from the code and docs.**  `common/arg.cpp`'s `--kv-window` help and `common/fit.cpp`'s placement hint now say the cost is linear in depth past the window (nothing at or above run depth), matching `ENVIRONMENT.md` §17.0 since r292.  Text only: `--fit`'s per-token estimate is unchanged, and the gates that print the line move no number and no token.

Record: `WORKLOG.md` 261116.002.

## r296 — the split-state walk cannot be stranded, the seqpar floor is the fused-HC band, and `mlock` composes with `-lme`

1. **A split-state cache entry is valid iff its key is present AND the tensor's raw bytes are identical; the cache VERSIONS are a performance mechanism.**  `ggml_backend_meta_get_split_state`'s non-recursive walk exists because `calculate_split_state` recurses every `src` (~500-1200 frames on qwen4exp, more than the 8 MiB stack).  Before r296 a nested lookup whose bytes changed **switched** the version, hiding every entry the walk had filled; on the root's own lookup that stranded the walk and descended the chain (the r291 stack overflow at a token-split ubatch below 128 tokens).  Fix, not to be "simplified" back: the tensor's own resolution runs **before** the walk, and a nested lookup **erases its stale entry and computes into the current version** (`ss_pin`).  Measured: recursion depth **1** on every arm (qwen4exp 2 devices `MIN=2 -ub 48 pp4096`, plus `-p 24,48,64,80,112,160,256,512` in ONE process), `GGML_META_SS_VERIFY=1` clean.  Resolving a miss from another version's byte-identical entry is still NOT done; the pin makes it unnecessary.
2. **A token-split ubatch at or below the fused hyper-connection band is not a graph seqpar can serve.**  `GGML_OP_HC_MIX`/`HC_COMBINE` assert mirrored inputs (`ggml-backend-meta.cpp:1953` ff.) and have no token-split form; selected for `nt <= HC_BF16_MAX_TOKENS` (16, BF16) or `nt <= HC_FUSED_MAX_TOKENS` (8, Q8_0).  Measured: 8 and 16 abort, 17 and up clean.  The floor is **17** (one for both families), `LLAMA_SEQPAR_MIN` clamps to it with one WARN, and the default stays **512** (-1.0 % at 128, -0.8 % at 256, +6.4 % at 512, r291's sweep).  r291's "token-scatter split-state assertion" is corrected: the line it named is the first HC_MIX assert; the token-scatter handler was never reached.
3. **`grow_to()` is a contiguous sweep from the mapping base, so a range that must stay unlocked needs per-range locking.**  `llama_mlock::grow_to(target)` locks `[base, target)`; with an `-lme` hole set the mapping-backed tensors are the holes, so an mlock load mode pinned across the whole set (`-ncmoe 48 -lme 30 --load-mode mmap+mlock`: **43.5 GiB** VmLck) and overrode the budget.  r296 adds `llama_mlock::lock_range(offset, len)` and exempts holes: **260 MiB** pinned after, against a 40 925 MiB hole set, with the pool's `30 693.8 MiB` unchanged.
4. **`--load-mode mlock`/`mmap+mlock` is a RESIDENCY request for CPU-read tensors, not a read transport and not a device-side decision.**  4B Q8_0: **4 274 MiB** pinned at `-ngl 0` (CPU inference) and **654 MiB** at `-ngl 99`.  A host-expert tier is pinned by necessity whatever `--load-mode` says (no XNACK: a device read of a host-resident expert must come from a resident page — the pinned master, or the bounded pool in front of a pageable hole).  Both statements are logged (INFO at the tier census; the hole-exemption WARN plus the `mlock:` census).
5. **A pooled KV's text is invariant across DEVICE COUNTS (and its two spellings), but it is not the resident arm's text.**  `gate-kv-residency.sh`'s multi-device section demanded `pmres == pmref` and had been red since at least r295: pooled `f260d1824ab3` / 842 chars against resident `1e944569dbd6` / 831 chars, diverging 539 characters into a coherent continuation, `LLAMA_KV_POOL_VERIFY=1` reporting `bad 0`.  Every record agrees with itself: r213 lists `f260d1824ab3` for its three 2-device arms; r284 (`GREEDY-PURITY.md` §89, after the heat-map pin) lists `b08d3dbcb1e9` for all three; today the pooled arms read `f260d1824ab3` against the resident `1e944569dbd6` — a re-baseline moved one side.  It also conflated placement with device count (text is a per-device-count reference under `-sm layer`), and the reference arm alone carries `LLAMA_QSA_DENSE_DECODE_UNTIL=0`.  The section now asserts `pmlegacy == pmres` and `pmres == pres` and REPORTS the resident number; do not restore `pmres == pmref`, and do not quote pool-on text as byte-identical to pool-off.

Record: `WORKLOG.md` 261116.003.

## r301 (2026-11-16, `WORKLOG.md` 261116.008)

1. **A server step's cost is `a·tokens + b`, and `b` decides every admission policy.**  Flash-Next field shape `b ≈ 196 ms`; dense 4B `≈ 2 ms`; a pooled/streamed KV adds a per-STEP term (measured **1 144 ms vs 878 ms** per step for the same prompt with/without `--kv-attendance-pool`, 1.30x).  Consequences: `CHUNK = n_ubatch` is a floor, not a sweet spot; the duty cycle's prefill stretch is `1 + (K-1)·decode_step/prefill_step`, spanning 1.03x to 16x for one `K`; and where `b` dominates, **fair-share chunking cannot shorten a short prompt's wait** because its 3 narrow steps cost what the baseline's 3 wide ones did (5.17 s vs 5.21 s on the pooled arm).  The gate reports it as no-room-to-improve.
2. **A prompt-progress chunk is not a token arrival, and counting it collapses TTFT.**  With `return_progress`, every step's `prompt_progress` chunk carries `tokens: [0]` and empty `content`; a harness counting "any of content/reasoning/tokens" measures arrival (0.002 s) instead of the first generated token (0.052 s on the same request).  Both admission gates skip `prompt_progress` chunks.
3. **The single-slot greedy-text oracle needs a fresh server per arm on a pooled or streamed KV.**  Cells follow page residency, and FA's summation depends on tile indices, so a near tie flips between two correct arms: `[P1]` read `643670b3ea353558` after interaction arms in one arm and `79bd7d7fd684b399` in the other, and `643670b3ea353558` on a fresh server in both.  This is `GREEDY-PURITY.md` §52 reached through a cache's *placement*.
4. **The duty cycle is safe to default on because it is capped in TIME, not steps.**  The cap is the previous prefill step's own measured wall time, bounding the stretch at ~2x (measured 2.13x dense, 1.58x streamed host-expert, 2.13x MTP, 1.10x field) while the decode burst is `K-1` tokens at the decode-only step time (16 → 137 dense, 46 → 200 MTP, 9 → 109 streamed).  A step-shape duty does not cost the expert cache: `h` 0.7358 → 0.7345, evictions 28 291 → 27 157 on a streaming arena — `TODO` #317's warning is a slab **band move**, which this is not.
5. **A block that carries a second feature is a structure debt, and the split is tree-identical.**  Block 12's admission amendment became `0016` by replaying the chain and reverting exactly the amendment's hunks in block 12 (`git cherry-pick` + `git checkout <pre-amendment> -- tools/server/server-context.cpp`): blocks 00-11 and 13-15 byte-identical, and the applied tree after `0016` identical to the unsplit tip plus the new change.  `From` ids change; compare trees, never ids.

Record: `WORKLOG.md` 261116.008.

## r302 (2026-11-17, `WORKLOG.md` 261117.001)

1. **A qwen4exp prefill-logit point needs `ROCBLAS_USE_HIPBLASLT=0` on BOTH arms.**  A base from the r301 build (default env) against a candidate with the pin reads **mean KLD 0.019670 / same-top-p 96.627 %** — 4x the limit, the issue #113 signature.  The **pre-change** build reads the identical 0.019670 / 96.627 % with the same mismatch; with the pin on both arms the pair is **0.000000 / 100.000 %**.  The carrier is hipBLASLt (a different Tensile kernel reorders a per-block score matmul), not the change — §44 at a new point.  Record the base with the pin.
2. **A fast path guarded by a device-side layout check has an invisible fallback, so its gate must assert a DELTA.**  The indexer top-k's regular-layout path validates per launch and silently falls back to the cell-level path; text and KLD stay green because the paths are bit-identical.  What separates them is time (`+2.22 %` prefill at ~84k all-VRAM, `+0.16 %` streamed) and the census (`GGML_QSA_TOPK_REGULAR_LOG=1`), so the gate asserts both.
3. **The check kernel must read back through mapped pinned host memory, not a D2H copy.**  It is part of a captured graph, where neither `cudaMemcpyAsync` D2H nor a stream sync is legal, so the kernel mirrors its verdict into mapped pinned host memory (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`) and the host prints the PREVIOUS launch's value: a census, not a barrier.  Cost is zero when unset (pool slot used, census pointer `nullptr`); a `GGML_QSA_TOPK_REGULAR=0` arm reports 0 lines.
4. **Pointing a graded kernel at mapped host memory corrupts the measurement.**  Passing the census pointer as `reg` puts a PCIe/cache-coherent read of `reg->ok` behind every thread of every pass; the graded path keeps the pool-allocated device struct, and only the check kernel writes the pinned mirror.
5. **The box is period-2 bimodal on this shape, so only an interleaved A/B is a measurement.**  The same arm read **2545 t/s** at ~24k in one phase and **1905 t/s** at ~15k in another (~25 %), while the on/off delta stayed +1.3 %, +3.5 % and +2.0 %.  The gate's 1.0 % floor carries 2x margin on the slow phase; never quote an absolute prefill rate from one run.

Record: `WORKLOG.md` 261117.001.

## r303 (2026-11-17, `WORKLOG.md` 261117.002)

1. **A post-#31028 merged qwen4exp GGUF is a SECOND graph shape, never exercised until r303.**  The converter writes `hc_{attn,ffn}_down` and `hc_*_inject` as one `blk.N.hc_*_down_inject` tensor, so `create_merged()` leaves `w_down == nullptr` and `build_hc_mix` takes its merged branch.  Every local Flash-Next GGUF is separate-tensor, so the fused-mixer gate dereferenced the null `w_down` for six releases: **SIGSEGV at `sched_reserve`** (`graph_reserve -> resolve_fused_ops`), on a target and an MTP draft.  Reproduce with `scripts/make-merged-hc-gguf.py` (row-concat; output byte-identical to the hand-built fixture); gate with `scripts/gate-hc-fusions.sh MODEL.gguf` plus `test-llama-archs -a qwen4exp`'s "merged HC" arm.
2. **A row view of the merged tensor IS the fused mixer's weight.**  The kernel addresses each weight row packed at `ggml_row_size(ne[0])`, and `ne[0]` is unchanged, so `ggml_view_2d(down_inject, n_in, n_lo, pitch, 0)` / `(..., hc, pitch, n_lo*pitch)` are the two weights; the buffer probe must use the tensor that OWNS the rows.  Worth **+11.4 % `tg128`** merged and **+15.8 %** separate; merged-vs-separate is **-2.3 % decode, +9.5-10.1 % prefill**.  Prefill logits differ by **0.017579 KLD / 96.863 % top-p** (one 324-row GEMM instead of 320+4), single-token decode bit-identical — never use `merged == separate` as a prefill oracle in either direction.
3. **`TENSOR_SKIP_IF_VIRTUAL` means "skip on the no-file path", so a synthetic fixture cannot reach a merged layout unless it NAMES the merged tensor.**  A metadata-only load creates no merged tensor, so `test-llama-archs` covered only the separate shape.  The loader now creates one the metadata names (real loads have files), and the fixture writes it.  Negative control: r302's `qwen4exp.cpp` makes that arm SIGSEGV.
4. **The HC gate must pin `ROCBLAS_USE_HIPBLASLT=0` and `MOE_EXPERT_HEATMAP=load` itself, and its default arm must not be `env -`.**  Unpinned, its seven fresh processes split 449/459/447 chars; pinned, 7/7 byte-identical.  `env -` is GNU `env -i`: the `fused_fused` default arm ran with an EMPTY environment, enumerated the iGPU on a pinned multi-device run and died with `ROCm error: invalid kernel file`, while every other arm passed.
5. **The IQ4_NL hc class no longer shows byte-identical combine arms, and that is PRE-EXISTING.**  Flash-Next IQ4_NL (chain mixer; hc weights IQ4_NL in all 48 layers): `LLAMA_FUSED_HC_COMBINE` arms read 446 `a5d0ec7b809d`, the chain 459 `9f8819c4c2c5`, with the same shas on the r302 build — the divergence predates r303, and gate 9's hard-arm invariant (r148, `GREEDY-PURITY.md`) does not currently hold on that class.  PPL is identical (2.1640), so it is ULP-class, not degenerate; it needs an owner (`TODO` #341), and the class's arms must not be quoted as a pass until then.
6. **An upstream UI asset bundle can break every fresh SOURCE configure, so the delivery fetches none.**  On 2026-11-17 `ggml-org/llama-ui`'s `latest` (75 files) had no `workbox[hash].js`, so `ui-assets.cmake:137` aborted a configure without a pre-built asset tree (`gate-per-block-build.sh`, a clean checkout, hosted CI); incremental builds never saw it.  **Corrected at r328:** the delivery builds with `LLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF` wherever it does not ship a UI (`gate-per-block-build.sh`, `scripts/scratch-tree.sh`, `~/bin/build-llama-rocm`, `UI=1` opts in), so `ui-assets.cmake` fetches nothing and runs no npm: `UI: embedded 0 assets` and a 1.8 KB `libllama-ui.a` (an embedded-UI build is 3.1 MB from a 13.5 MB generated `ui.cpp`).  The `ui-dist-cache.sh` mirror and `HF_UI_VERSION` pin are retired; the container images still build a real UI in a `web` stage (npm) and copy it in before cmake, which is `ui-assets.cmake`'s Priority 1.  That stage targets pre-r328 `tools/ui/` and moves to `ui/apps/chat` at the re-base (`TODO` #352).

Record: `WORKLOG.md` 261117.002.
## r304 (2026-11-17, `WORKLOG.md` 261117.003)

1. **A fusion whose reads are a *staged copy* may ignore an overlap with the tensor it was staged from — and must not otherwise.**  The GDN K-quant epilogue replaces the generic fusion-window check for its own window (that check declines ~29 of 30 layers, and the declines are real: the allocator places the gate `MUL` output **inside `attn_norm-N`**, the F32 layer input the projections read, on every GDN layer of Qwen3.6-35B-A3B; `GGML_CUDA_GDN_EPI_DBG` instrumentation, r304).  Harmless only because `ggml_cuda_mul_mat_vec_q` quantizes the activation to a **Q8_1 copy in a separate launch**.  Invariant: the written set must be disjoint from `dt`/`ssm_a` (weights) **and, when the activation's type is already `Q8_1`, from the activation** (no copy exists).  An F16/BF16/F32 activation with no staging copy would make the same allowance a corruption — check the kernel's read set, not its argument list.
2. **A fusion that consumes a reshaped chain needs one test arm per weight type, negative-tested.**  The r202 test covered BF16 + Q8_0 and would have passed a `2*ne01` row-count mistake in the F32 branch (the beta rows would overwrite the alpha store and the text hash can still match if store order hides it).  Dropping the doubling now fails 11/11 F32 shapes at maxdiff 0.7-1.4, which makes the F32 arm a control.
3. **The ksplit row concat's segment boundaries are protected by `launch_ksplit`'s one-row fallback.**  Its `nrows_x % rpb != 0 || nrows_x < rpb * GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS` rule forces `rows_per_block = 1`; GDN `ssm_alpha`/`ssm_beta` have 32-48 rows, far below `512 * rpb`, so no block straddles a boundary and the per-block segment id is exact.  Do not "simplify" that fallback away; it is also why decode only needs even row counts on RDNA4.
4. **`-ub 1` is not reachable from `llama-cli` on these models.**  `-b 1 -ub 1` aborts in `common.cpp`'s `get_sub_batch` (`failed to add token 0 at index 1`), unrelated to any fusion; a ubatch sweep must start at 2 and take the 1-token prefill point from `llama-perplexity --ub 1` (`gate-prefill-logits.sh`).  Run failure accounting in the parent shell — a subshell counter reported PASS with a failed arm.
5. **The F32 and BF16 gate/beta arms share one mmvf launch but not one row-count rule.**  `mul_mat_vec_f_cuda` takes `gb && gb->gb_x2 ? 2*ne01 : ne01` on the BF16 *and* F32 branch; only BF16 had it before r304.  Anything extending this launch to another `T` must extend the row count with it.

Record: `WORKLOG.md` 261117.003.

## r305 (2026-11-17, `WORKLOG.md` 261117.004)

1. **A host-expert routed `MUL_MAT_ID` is a GPU op at every ubatch width; `GGML_OP_OFFLOAD_MIN_BATCH` is not its gate.**  When the expert bank is in the delivery's host tier (`ROCm_Host` pinned / `ROCm_HostMap` pageable master), neither premise of the generic threshold holds: the GPU arm uploads no whole table (the cache serves the routed set or streams the non-resident experts), and the CPU arm reads the *same* bytes through a page fault per 4 KiB.  Between the cache band (16 on RDNA4) and 32 tokens the CPU arm was **31x** worse (2.4 vs 76.2 t/s prompt eval, Flash-Next IQ3_S, 2 devices, 19-token prompt, cold page cache), **20 %** worse even with a fully pinned master (**9950X3D**), and **7.2x** worse with the cache off.  A 436-token prompt is identical in both arms.  `GGML_MOE_HOST_OFFLOAD=0` restores the old decision; a plain CPU-buffer expert bank (`--override-tensor 'exps=CPU'`) keeps the threshold; the APU GTT store never reaches the decision.  Numbers: `benchmarks/2026-11-17-issue-323-host-expert-offload.md`.
2. **The 17..31-token window is the *server's* shape, not a benchmark shape.**  `llama-cli` with a long ubatch never shows it (436 tokens inert); a chat server's short prompt chunk, a follow-up turn's new tokens, or one slot's prefill while another decodes does.  A host-expert gate driving only `-ub 1024` cannot see this class: judge it with a `<= 31`-token prompt at the default `GGML_OP_OFFLOAD_MIN_BATCH`.
3. **An expert-bank buffer that survives as a per-device host buffer reaches the offload hook; one merged into a per-layer Meta buffer does not.**  `ggml_backend_buft_is_cuda()` is a function-pointer identity on the DEVICE buffer name, so `ROCm_Host`/`ROCm_HostMap` slices are owned by no GPU backend and pass 1's `1.off` path decides them by `offload_op` — how `-sm layer` and Flash-Next + `-sm tensor` were exposed while `Qwen3.6-35B-A3B-Q4_K_M -sm tensor` was not (its host master merges into `Meta(ROCm0,ROCm1)#...`, so buffer ownership assigns it to the GPUs).  Do not conclude from one model's `-sm tensor` arm that the decision is unreachable.

Record: `WORKLOG.md` 261117.004.

## r306 (2026-11-17, `WORKLOG.md` 261117.005)

1. **The admission chunk's cost is the UBATCH width, not the step count.**  A capped step is a `chunk`-wide ubatch instead of `-ub`-wide, and the ubatch is the unit of work (`archive/work/session-scheduling/README.md` §4.2.1): Flash-Next IQ3_XXS with host-resident experts (1 GPU, `-ncmoe 47`, 8401-token prompt) at `-b/-ub 16384` reads **683.7 t/s** with a 512-token cap against **1885.8** uncapped (2.76x); at `-b/-ub 512` the cap is **free** (826.5 vs 828.8 on a 5601-token prompt — two-point fit `b ≈ 0`, so r300's `b ≈ 196 ms` is the shape's *wide-ubatch* fixed cost, not a property of host-resident experts).  "A host-expert arm will show the chunk penalty" is true only at a wide `-ub`.
2. **A per-step cap must not apply to a step with no decode work.**  It bounds a decoding slot's ITL and a newcomer's admission wait only, so r300/r301's unconditional cap charged half the field shape's uncontended prefill (**1454 vs 3036 t/s** for 65536 tokens) for a bound nothing waited on.  The contended-only rule is safe because a wide step can never carry a decode token (the decode token is added before the budget is computed); only an in-flight uncontended step can delay it.  Test "some slot is in `SLOT_STATE_GENERATING`", not `batch.size() == 0` — slots that cannot batch together still serialise (`can_batch_with()`).
3. **The number of concurrent PROMPTS is irrelevant, and a small cap is worst there.**  The window is shared max-min fairly either way; four ~7k prompts on a 4B (`-np 4`) take 177 slot-steps / 4.89 s with a 512-token cap against **46 / 3.40 s** with the whole window (1.44x), even though the lone-prompt arm shows nothing.
4. **A greedy-text oracle is not available on a host-expert shape without pinning the residency prior.**  Six identical-config runs on Flash-Next `-ncmoe 47` produced four different texts (three hashes and a fourth length) across both binaries: `GREEDY-PURITY.md` §89 (residency selects the MoE kernel set), not the change.  This GGUF ships no `.moe-heatmap` for `MOE_EXPERT_HEATMAP=load`, so a text assertion there needs a fully resident arena, repeats with a stated spread, or `gate-prefill-logits.sh`.

Record: `WORKLOG.md` 261117.005.

## r307 (2026-11-17, `WORKLOG.md` 261117.006)

1. **A take-over promise is evidence about ONE pass, not about a buffer address.**  `input_cpy` is recycled across graphs and across decode/prefill layouts, and a promise is not always consumed: a **captured** decode graph replays without dispatching, so `moe_cache_get_table` never runs and `t.taken_cpy` is never cleared; a pass staging through the gather/stage paths does not re-promise.  Reconstructing "the copy was skipped" from a still-matching address is how 138 whole-table refills (206-450 MiB each, ~27.8 GiB, ~10.4 s) landed on every 30-34 token prompt (issue #327).  The lifetime is enforced where a pass ends (`moe_cache_pass_end`, at the end of every `graph_compute`), not at the promise sites.
2. **Which passes reach the repair is decided by the ARENA's residency, not the prompt's width.**  An identity (fully resident) table takes the take-over path and never touches the repair; the regression needed a **partial** arena (295 of 512 slots/table on the issue's shape), where `pf_in_place_locked` declines and the width guard refuses.  A gate must assert `stale > 0` (the promise path ran) as well as `broken == 0`.
3. **A captured graph's non-dispatch is the general source of un-consumed promises, and it is benign.**  On the issue's shape 6486 promises were dropped at their pass end over 92 decode steps (~70 per step): the decode graph replays its baked redirect and asks the cache nothing, so no repair is owed.  Do not read `stale` as a defect count.
4. **r305 (issue #323) made this reachable, and that is not a reason to revert it.**  Before it, a 17..31-token ubatch ran its routed MoE on the **CPU** and the GPU cache's hooks were never reached; the fix is worth 31x on the prompt (r305 item 1), so the second-order cost was paid in the promise's bookkeeping.  A width-independent rule must be re-checked against every path it newly makes reachable.
5. **A block may not name a symbol a LATER block defines.**  r305's `#323` relaxation added `ggml_backend_buft_is_cuda_host_expert()` to block 09 and identified the pageable master by comparing against `ggml_backend_cuda_host_map_buffer_type_name` — defined by **block 12** (the `ROCm_HostMap` buffer type).  The tip builds, so nothing caught it: the per-block ladder runs `--changed-from <previous tip>`, block 09's own delta is unchanged, so blocks **09, 10 and 11 were never rebuilt** and had been uncompilable since r305.  The predicate is now the pinned tier's identity in block 09 and the pageable arm in block 12.  Run the full ladder after amending an early block or touching a block that defines a symbol another block uses; grep for a symbol one block introduces for a later block's feature.

Record: `WORKLOG.md` 261117.006.

## r308 — the fused-op PROBE answers a question about a graph shape, not about the backend

Established by the `--kv-unified` kv_rows defect (gfx1151 field report; `WORKLOG.md` 261117.007, r382 block 05 → layer `0004`, gate `scripts/gate-fused-probe-splits.sh`).

1. **A fused-op probe verifies PLACEMENT, so it is only valid if its graph contains the node.**  The reserve/probe context carries `n_kv = kv->get_size()` — the whole **padded** extent (`llama-kv-cache.cpp`'s reserve constructor), never the used depth — and qwen4exp's decode arm is dense only while `n_kv < qsa_dense_decode_until` (32768 on gfx1151, unbounded elsewhere).  At a large `-c` the kv_rows probe built the SPARSE arm, contained no rows node, and with `require_observed = false` reported "enabled" having verified nothing.  `require_observed` turns "cannot verify" into "disable".
2. **Upstream's `ggml_flash_attn_ext_rows` (kv_rows) has no AMD implementation, so on this delivery it can only be disabled.**  `ggml_cuda_get_best_fattn_kernel`'s kv_rows branch returns `MMA_F16` only for NVIDIA turing-MMA with a mask; every AMD arch gets `NONE`, placing the node on the CPU.  Enabling it costs one CPU attention launch per joint layer per step plus a device→host round trip of every K/V view.  **CORRECTED at r358 (issue #363): the AMD MMA kernel does read the rows form** (MFMA/WMMA with the GQA-optimised layout), so `enabled` is now the correct verdict; the defect is the CPU PLACEMENT, which item 3's `splits` oracle catches.
3. **A CPU-placed attention node is silent, so judge it by `splits`, never text.**  Text is byte-identical (CPU rows FA computes the same thing), there is no fault, and on an APU the K/V is already host memory, so the only symptom is a 3x decode loss.  `sched_graph_realloc: … splits = N` (N > 1) at `-lv 4` is the oracle; the r307 shape read **25** splits.  At 15.5K depth, one active slot: plain 32.5 → 11.0 t/s, MTP `draft-mtp n3` 62-65 → 18.7 t/s (a speculative step is the same dense arm — verify band `n_tokens <= max(8, n_rs_batch)` — and the drafter's unified context is a second victim).
4. **Only qwen4exp on gfx1151 at `-c >= 32768` can reach this vacuity.**  gfx1100/gfx1201 have `qsa_dense_decode_until` unbounded (the probe always contains the node, declines by placement); a non-QSA model has no arm policy.  Verified: 35B-A3B Q8_0 90.2 t/s and 27B Q8_0 21.9 t/s (both embedded MTP, `splits = 1`), and the gfx1100/gfx1201 policy forced on gfx1151 with `LLAMA_QSA_DENSE_DECODE_UNTIL=1000000000` (60.9 t/s with the drafter).  An explicit value below the context reproduces the vacuity on ANY arch.
5. **`llm_fused_op_probe` (and siblings in `llama-context.cpp`) are initialized POSITIONALLY; the `/*.field =*/` designators are comments, not C++20 designated initializers.**  Appending `/*.require_observed =*/ true` as the fourth value initializes `n_seqs`, leaves the flag false, compiles cleanly and measures nothing — r308's first cut did exactly that.  List every field through the one you want, in struct order (the `kq_derived` probe is the model), and check the compiled constant (`.data.rel.ro`, or a one-line census print) when a flag "has no effect".
6. **`--kv-unified` is not itself a decode cost.**  `--kv-unified -c 32768` reads the same 32.5 t/s as `--no-kv-unified`; the field difference was the mis-probed feature.  Check the probe census before changing the cache.

Record: `WORKLOG.md` 261117.007.

## r309 (2026-11-17, `WORKLOG.md` 261117.008)

1. **A gate arm must pin EVERY switch it does not name, because one has a split-dependent default.**  `cparams.fused_dsv4_hc_post = meta_split_active` (`src/llama-context.cpp`), so a `-sm tensor` run turns DSV4_HC_POST on — and `build_hc_mix`/`build_hc_combine` take their DSV4 branch only on the CHAIN path, so `LLAMA_FUSED_HC_MIX=1`/`=COMBINE=1` makes those ops UNREACHABLE.  `gate-hc-fusions.sh`'s old reference arm therefore was not the chain on a tensor split: `LLAMA_FUSED_HC_COMBINE=0` ran DSV4_HC_POST, `=1` ran GGML_OP_HC_COMBINE, and the gate reported that as a combine disagreement (IQ4_NL 446 `a5d0ec7b809d` vs 459 `9f8819c4c2c5`, at r303 and identically at r302 — the split-dependent default predates r303).  With all four switches pinned, the true chain and every op arm on that class read **450 `bc46095cf4c6`** at `-sm tensor`: the combine op and the CUDA matchers ARE exact.  A reference arm must be the all-switches-off state, not "whatever the model defaults to on this split".
2. **The DSV4 HC pre/post ops and the fused HC_MIX op are numeric arms by measurement, not aliases.**  Both replace the same intermediate at a different reduction order: the pre/post HC16 bf16 producer slots are a documented re-baseline (**0.013217 / 96.392 %** and **0.013198 / 96.186 %** vs the chain on the BF16-hc class; **0.015568 / 96.451 %** over 20 x 512 wikitext), and the fused mixer's inject half is the fused band dot (`hc_mix_down_dots`) where the chain uses `build_lora_mm(w_inject, xn)` — **mean KLD 0.000000 / same-top-p 100.000 %**, rounding level, yet enough to flip a greedy near-tie (GSQ-IQ3_XXS `-sm tensor`: chain 449 `d62340fbf566`, mixer 449 `6a102dbc62d6`; under `-sm layer` they coincide).  A text hash is NOT a valid oracle for "the mixer fusion is inert"; an anchored arm per (class, split state) is.  Issue #228's `/hc` convention defect is a ~15-logit drift and still fails every arm.
3. **A generated text is a per-split AND per-class-state reference, so record anchors per state.**  The `defaults` arm (no env) says which state a run is in: it must equal `all_ops` (Meta device present, `fused_dsv4_hc_post` auto-ON) or `ops_no_post` (one device / `-sm layer`).  The gate prints it and picks its anchor set, so the same script works on `-sm tensor` and `-sm layer`; a change to the auto rule becomes a FAIL.

Record: `WORKLOG.md` 261117.008.

## r310 (2026-11-18, `WORKLOG.md` 261118.001)

Established closing `TODO` #344 on the Flash-Next IQ3_XXS host-expert shape (1 GPU, `-ncmoe 47`; `benchmarks/2026-11-18-host-expert-prefill-oracle.md`).

1. **A host-expert shape is a text oracle once TWO states are pinned; the heat map is not the only one.**  With `MOE_EXPERT_HEATMAP=load` **and** `ROCBLAS_USE_HIPBLASLT=0` the shape reads one text 3/3 (and 3/3 with the prior off); with the library default it reads a different one 4/4 (`296/91ef8940d66e` off vs `302/fb8da5c09068` on).  §44's per-start-library rule reaches a host-expert text arm too: pin the library **and** the prior, and report repeats as a spread.
2. **The r306 spread does not reproduce in ANY reconstructable state, and the eliminations are the finding.**  Twelve states, 42 runs: no spread *within* a state; the only carrier that moves text *between* states is the BLAS library.  At `-c 16384 -b 2048 -ub 2048` (the r306 5-step shape; partial arena, `h = 0.4593`, 6 629 fills): a **mutating** heat map (default `=1`, 5/5), the **frozen** prior (`load`) and **no** prior (`=0`) read the same text (the map is a placement prior and the pool covers the set; §89 needs a *partial* arena — 5/5 at `h = 0.46`); a **forced 8 GiB** arena and the 23.8 GiB auto arena read the same text (kills the "free VRAM varies" theory); the **r305** build (`73295b281`, pre-r307/r306) reads byte-for-byte what the r309 build reads, 6/6 each.  The r306 six-run spread was not the prior, the arena, the residency breadth, or r307's repair.  The GGUF now ships `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS.moe-heatmap` (r75 unified name).  A greedy near-tie flip (§46/§61) remains the residual explanation, which is why coverage is **mechanical** (`scripts/gate-host-expert-text.sh`: N repeats, fail on any spread) and the KLD point is the numerics verdict.
3. **The r306 admission rule's altered case is text-identical on this shape, across builds.**  The cap is unreachable on r306+, so the A/B is two binaries: r305 `73295b281` admits a 5246-token prompt in 12 steps (`512 x 9, 122, 512, 4`), r309 `87d3629df` in 5 (`2048, 2048, 634, 512, 4`) at `-b 2048 -ub 512`; both read `98/65ba627f8eca`, 2/2 each.  A lone prompt's ubatch boundaries are the consecutive 512 blocks either way.
4. **The point's identity includes its env, so the gate records it (`--pin`).**  `gate-prefill-logits.sh` applies a `K=V,...` list to BOTH arms, folds it into the base file name and writes `pins=` in the meta, refusing a compare whose pins differ.
5. **The tier has a usable KLD instrument: self-KLD `0.000000` / `100.000 %` across two processes.**  Point: `--model .../GSQ-IQ3_XXS...gguf --device 0 --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --extra "-ncmoe 47 --load-mode dio --lazy-mode mlockr -ot per_layer_token_embd.*=CPU"` (base PPL 2.8553, base sha256 `effe46712734…`, ~35 s/pass, peak RSS 71.1 GiB).  The r305 build also reads `0.000000 / 100.000 %`, so the r305..r309 delta moves nothing on 40 x 512 chunks.  The 27B release point is dense and never reaches the pool/in-place transport, so this point is the required arm for that tier.

Record: `WORKLOG.md` 261118.001.

## r311 (2026-11-18, `WORKLOG.md` 261118.003) — the fused-op probes: a verdict that is not in the log is not a verdict

Established by `TODO` #345 (the r308 vacuity CLASS), block 05's (layer `0004`) descriptor set and `scripts/gate-fused-probe-splits.sh`'s fixture ladder.

1. **`require_observed` is the wrong instrument for the remaining probes; a bare `enabled` line is the defect.**  Four descriptors carry `query_supports_op` and say HOW: `...(the probe graph contained the node and its placement was checked)` or `...(the probe graph built no such node; the acting device accepts the op, verified by ggml_backend_dev_supports_op)`.  Reachability audit (fixture ladder, `test-llama-archs -a <arch>`, gfx1201):

   | arch | HC pre | HC comb | HC post | top-k mask |
   |---|---|---|---|---|
   | `qwen4exp` | obs (fixture) / **query** (real GGUF) | **query** | **query** | **query** |
   | `deepseek4` | obs | obs | obs | obs |
   | `deepseek41` | obs | obs | obs | **query** |
   | `glm5-next` | obs | obs | obs | obs |
   | `kimi-k31`, `deepseek32`, `dots3note`, `glm-dsa`, `mistral-large4` | **query** | **query** | — (no tensor arm) | obs |

   `require_observed = true` would have DISABLED a working feature: `deepseek41` builds `TOP_K_MASK` at runtime (`deepseek41.cpp` compressed attention) but not in its 1-token probe graph; qwen4exp builds `DSV4_HC_PRE/POST` only above `HC_FUSED_MAX_TOKENS`/`HC_BF16_MAX_TOKENS` (single-token runs the fused `HC_MIX`/`HC_COMBINE` band).  For `DSV4_HC_POST` that is a NUMERIC regression: the unfused chain reads NMSE 1.74e-01 under the Meta device (r309).
2. **The direct query is faithful exactly when the backend predicate reads SOURCE TYPES, and no other probe can be built.**  `ggml-cuda.cu`'s `DSV4_HC_PRE/COMB/POST` cases are F32 type checks and `TOP_K_MASK`'s is a mask-type check (F16/F32), so a minimal all-F32 (resp. F16-mask) op answers the real question.  `ggml_cuda_lightning_indexer_generic_supported()` is **shape**-dependent (`q->ne[0] == 128`, a 64/32/4 head width), so no single probe shape answers for dsv4 (64 heads) and qwen4exp (4): that descriptor stays inert (`auto_flid = false`) and the models gate on their own geometry (`qwen4exp.cpp`'s `lightning_indexer_op_supported()` queries the real per-layer shape).  Every backend has a generic fallback for the indexer, so unsupported is SLOW, not wrong.
3. **Under `-sm tensor` the query IS the split-safety condition.**  `model.dev_layer(il)` is the Meta device, whose `supports_op` is `all_of()` over the tensor-parallel children, so one query per distinct acting device answers for every layer and device (same argument as `qsa_op_supported()`).  Query each distinct device once.
4. **The gate's `splits` bound is a property of the LAYOUT, not the probe.**  `ggml_backend_sched` counts one segment per backend boundary: 1 on a single device and on a tensor split (the Meta backend is ONE backend), **N+1** on an N-device layer split — measured 4 at NGPU=3 because the output layer is placed back on device 0.  The r308 form (`splits > 1` fails) can only pass on 1-GPU/tensor arms; its `plain`/`mtp` arms also leave `LLAMA_QSA_DENSE_DECODE_UNTIL` at the box default (SPARSE on gfx1151 `32768`, DENSE on gfx1201 unbounded), so `plain` declines by OBSERVATION on halo and by PLACEMENT on the R9700.  Pin `KVROWS_EXPECT` or derive it.
5. **`test-llama-archs -a <arch>` is the cheap per-probe oracle, with two known gaps.**  It builds each arch's graph from GGUF metadata (no model load, ~2.4 s/arch, real context → `resolve_fused_ops()`, plus a 64-token prefill and decode), which measured the table above on one box.  Gaps: **no fixture for `xing4-0` / `hy-v4`** (both build DSV4-HC / LIGHTNING_INDEXER nodes; no GGUF on this fleet), and a fixture's tensor **types are F32/F16**, so qwen4exp's `hc_mix`/`hc_combine` fused band does NOT fire and its `HC_PRE` reads `obs` while a real GSQ-IQ3_XXS/IQ4_NL GGUF reads `query` — the real-model arm is the only instrument there.  Its graph also reads `splits = 4..14` (tiny shapes fall back), so the splits assertion is real-model-only.

Record: `WORKLOG.md` 261118.003.

## r312 (2026-11-18, `WORKLOG.md` 261118.005) — the verify band's low columns are at the DRAM roof, so a "narrower tile" has nothing to win; the crossover is TYPE-shaped

Established by `TODO` #329, block 07's (layer `0003`) `mmvq-wmma.cu`, a DRAM-cold one-`MUL_MAT` sweep and end-to-end `llama-batched-bench`.  Raw tables: `archive/work/rdna4-wmma-verify/LOW-BAND-2026-11-18.md`.

1. **At 2-4 verified columns the K-split `mmvq` kernel is 92-98 % of the DRAM roof, so NO kernel can beat it there.**  One dense `MUL_MAT` (`m=88064`, `k=5120`; 253 MB Q4_K … 479 MB Q8_0, larger than the 64 MB L2 so it streams), one R9700 at its 644 GB/s spec: Q4_K reads **617.2 / 616.9 / 609.4 / 590.6 GB/s** at widths 1 / 2 / 3 / 4 (96 / 96 / 95 / 92 %), Q5_K 624 / 620 / 613 / 595, Q6_K 626 / 623 / 619 / 615, IQ4_XS 621 / 618 / 612 / 605, Q8_0 630 / 627 / 624 / 621.  Headroom in the whole low band is 0-8 %, and the tile family lands 3-8 % behind it.  A "narrower tile or dot-product form" cannot change that.  Whole-model check: at 2 columns the 27B UD-Q4_K_M step reads 34.6 ms against 30.2 ms at 1 column, i.e. 476 against 548 GB/s — the 2nd column is nearly free because it is bandwidth bound.
2. **The crossover to the WMMA tile family is type-shaped, because each K-split kernel leaves the roof at its own width.**  Tile vs K-split (µs/op): Q4_K **-1.5 % at 4, +6.7 % at 5**; Q5_K -1.5 % at 4, **+13.0 % at 5**; Q6_K **-7.3 % at 2 … -0.4 % at 7, +5.5 % at 8**; IQ4_XS **-2.5 % at 2 … +0.3 % at 8**; Q8_0 parity until **+4.4 % at 8**.  A uniform floor is wrong both ways: a floor of 7 still paid Q6_K's -0.4 % and never reached the K-quants' 5/6-column wins.  `auto` is the measured per-type floor (**5 / 5 / 8 / 8 / 8** for Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0); an explicit `N` stays the uniform calibration arm.  End to end (27B UD-Q4_K_M, `-ntg 256`, TG t/s at widths 5 / 6 / 7 / 8): 1 GPU **131.70 / 147.28 / 158.74 / 169.68** off against **132.46 / 151.62 / 168.79 / 187.26** `auto` (+0.6 / **+2.9** / +6.3 / +10.4 %); 2-GPU `tensor` **204.82 / 231.33 / 250.56 / 271.51** against **204.33 / 234.11 / 260.12 / 289.21** (-0.2 / +1.2 / +3.8 / +6.5 %); against the old uniform floor of 7 that is +2.9 / +1.5 % at width 6 and neutral (+/-0.3 %) elsewhere.
3. **Two adjacent ideas are measured and REJECTED.**  (a) Dropping the Q4_K/Q5_K min-term ("ones") MMA — half those types' tile MMA count — is worth **+2.2 % at 2 … +5.0 % at 8** for Q4_K, **+0.6..0.8 %** for Q5_K, **0.0 %** for Q6_K/IQ4_XS/Q8_0 (timing only, by zeroing the min term); at most +4-5 % on one type's winning widths for a new per-column `Σxq` precompute, and it does not move the crossover (Q4_K still -1.1 % at 2, -0.7 % at 3).  (b) A wave count that is a non-divisor of the super-block count (`k=3840` → `nsb=15`, today ONE 32-thread wave) is **±1-2 % with mixed signs**: 547.3 → 541.6 GB/s at 8 columns for Q4_K (worse), 583.4 → 597.7 for Q8_0 (better), so the exact-divisor rule stays.
4. **The family is reached by ANY dense matvec in the band, not only a draft's verify batch.**  A plain `llama-cli` prefill on a 4B Q8_0 (`-ub 512`, 12 tokens) dispatches the family **639 times of 2419 matvec ops** at a floor of 2, all before the first decode step, and its 40-token greedy text moves (`ed4ee91ec5b6` off vs `1b72606b6cf9` on) — hence the greedy-contract warning and why the purity evidence is the OFF arm plus an explicit floor.  Unchanged by r312: the 27B Q8_0 + DFlash2 `n-max 7` spec arm reads `56612340f420` off on r311 and r312; an explicit `GGML_CUDA_WMMA_MMVQ=7` reads `b7d28482ca5f` on both.

Record: `WORKLOG.md` 261118.005.

## r313 (2026-11-18, `WORKLOG.md` 261118.007) — the Q8_0 hc mixer: a launch-count change, and what an "identical output" claim has to be tested against

**Changed.**  Official block 11 (layer `0011`) only: the fused Q8_0 `GGML_OP_HC_MIX` (every unsloth UD qwen4exp file; a BF16-hc model takes `hc_mix_bf16_*`) runs 3-4 launches per hc site instead of ~8, via persistent `down_dots` counters, a planar output, a Q8_1 epilogue, `hc_mix_combine_rms_gamma_q8`, a weight-preloading up band, an up+collapse fused launch and F32 inject rows on the down grid (contributor PR #326, five switches, `ENVIRONMENT.md` §7.7).  **+7.1 % decode** (45.1 → 48.3 t/s) on `UD-Q4_K_XL` at 2 devices `-sm tensor`, +4.9 % after a 5246-token prompt, prompt rate unchanged; the contributor's +7..10 % on a different UD file holds.

1. **"Byte-identical to stock" is not the invariant; byte-identical to the *chain* is.**  The submission's arm set is stock-fused vs patched-fused, right for a *claim of no change*, and it holds (all ten `gate-hc-fusions.sh` arms read the r312 hash in the same arm on a model neither side had).  But the delivery's contract is that each fused arm reproduces its own **unfused chain** (`ggml.h`, `gate-hc-fusions.sh` HARD arms), and on a fused-mixer class the MIXER half cannot: its inject half is the fused band dot where the chain's is the lora GEMM (r309, `LLAMA_FUSED_HC_MIX` is a numeric arm).  What a change inside that family must preserve is the ARMS' own text, hence the ten-arm table rather than a single greedy hash.
2. **A default-on Q8_0 fusion needs a Q8_0 unit arm, proven to reach the kernel.**  `test_hc_combine_mix` was BF16-only, so `hc_mix_combine_rms_gamma_q8` had no unit oracle; the Q8_0 arms are worth anything only once they *bite* — perturbing the kernel (`xn * 1.5`) must fail exactly the Q8_0 arms, and it does (same for BF16).  A `1.001` perturbation does NOT bite: the case's `max_nmse_err` is 1e-3, so falsification must exceed the tolerance (r225/r238).
3. **A WIP handover can be promoted without a rebase, but not without a re-read.**  `hc-mix.cu` was byte-identical between the PR's base (r304) and r312, so the three patches applied with `git am -3`; the fold into block 11 needed one resolution, a *later* block's refactor (`planar_env` became a lambda in block 14), not the PR's code.  Every file this PR edits was already carried by `0011`, which is what made it a block amendment rather than a new block.
4. **Measured and rejected at review.**  The two redundant `_Q8` sub-switches (`GGML_CUDA_FUSE_HC_COMBINE_MIX_Q8`, `LLAMA_HC_MIX_PLANAR_Q8`) are inert both ways: the switches they duplicated already covered the Q8_0 class, and folding them changed no text on any arm.  Their per-piece A/B value is preserved by the five switches that remain.
5. **Untested, stated rather than implied.**  A merged-layout (`hc_*_down_inject`) GGUF with Q8_0 hc weights: no such file on this box, and the synthetic merged-HC fixture is F32/`hc_lr 8`, so it never reaches the fused op.  NVIDIA/CUDA, gfx1151 and Windows are likewise untested (the kernels are 32-wide with `warp_reduce_*<32>`).  `TODO.md` carries the limitation; `LLAMA_FUSED_HC_MIX=0` is the reference.

Record: `WORKLOG.md` 261118.007.
## r314 (2026-11-18, `WORKLOG.md` 261118.009) — the band for 128-dim odd-GQA heads, and why a test on the KV *cache size* is pure while a test on the used length is not

**Changed.**  Official block 05 (layer `0004`) only (contributor PR #329, @overdoingism): the RDNA4 decode/verify band takes 128-dim heads whose GQA ratio is not a multiple of 8 (5, 6, 7, 9..12) in its existing 128-dim `ncols1 <= 4` instances and its 32-column block for every query width — no new rows or instances.  Outside the band an odd ratio folds nothing (`ncols2` = largest power of two dividing the ratio, capped at 8), so a GQA 7 decode read each K/V head once per query head.  The arm is **on where it pays** (`ggml_cuda_fattn_band_wmma_h128_applies()`), and the 2-D launch is guarded on the compiled instance.

1. **`K->ne[1]` at the FA op is the layer's KV CACHE SIZE, not the used length.**  *(r315 correction: it is the PADDED USED LENGTH — `min(cells.size(), max(256, GGML_PAD(used, 256)))`, measured 256 at d0 and 5376 → 5632 while generating; the cache-size values below are the graph-RESERVATION pass.  The reasoning, the attribute's usefulness and every number stand; the crossing cost is r315 item 3.)*  Measured on the fork's graph (one-shot print in the band predicate, ricursive 65B): with a 51-token prompt the global layers read `K->ne[1]` = 8192 at `-c 8192` and 16384 at `-c 16384`; the windowed layers read **1536** = `GGML_PAD(min(size_base, n_swa + n_ubatch), 256)` = `1024 + 512` (`llama-kv-cache-iswa.cpp`), fixed for the run.  The existing wide-band gate already reads this attribute (`GGML_HIP_FA_BAND_WIDE` → `K->ne[1] >= 4096`).
2. **... which makes a kernel-family test on it width-pure, and a test on the used length a purity break.**  A verify batch moves the used length by up to `W-1` rows and the padded form (`K->ne[1] % 256 == 0`) can differ between a decode and its own verify (used 8170 → pad 8192 vs 8178 → 8192 is stable; 8190 → 8192 vs 8198 → 8448 is not), so a "decline below N cells" gate keyed on used length would split a decode and its verify across families — `GREEDY-PURITY.md` invariant 1 and §36.  Any "depth" gate must use the cache size.
3. **The band's per-layer cost does not amortize on a short cache; the crossover is `cells x passes_saved ~ 20k`.**  gfx1201, q8_0 K/V, decode width, band/tile time per op: ratio 5 (5 → 1 passes) 1.26 at 2048 cells / 0.94 at 4096 / 0.65 at 8192 / 0.51 at 16384; ratio 7 (7 → 1) 1.05 / 0.72 / 0.48 / 0.37; ratio 10 (5 → 2) 1.70 / 1.24 / 0.96 / 0.81; ratio 12 (3 → 2) 1.83 / 1.45 / 1.14 / 0.95.  Every row crosses at 16-25k, hence `K->ne[1] * ceil(ratio/ncols2_tile) - ceil(ratio/8) >= 20000` (`GGML_HIP_FA_BAND_H128_MIN_WORK`).  Verify widths already win at 1024-2048 cells, which is why a flat cell count cannot work: it would enable ratio 12 at 8192 (a 1.14 loss) or deny ratio 7 at 4096 (0.72).
4. **A windowed/hybrid model is the case that matters, and it loses at EVERY depth.**  ricursive 65B (64 of 80 layers windowed at 1024), 3-GPU `-sm tensor`, interleaved `A B B A`, `ROCBLAS_USE_HIPBLASLT=0`, tg64: unconditional band **-5.8 % d0, -5.1 % d4096, -4.9 % d16384, -4.5 % d32768**; with the work gate **0.0 % / 0.0 % / -0.9 % / -0.5 %** (residual = the 16 global layers, op-level win 0.77 at ratio 10, not surviving a weight-bound 65B).  The submission's "loss below 4-8K cells" framing is wrong: the *layer's* cache decides, so a hybrid pays at any depth.  `-c 2048` (auto declines every layer) reads the r313 text byte-for-byte (`c1e00039b55c`).
5. **The 256-dim arm has the same short-cache property and was left alone.**  q8_0 decode width, band/tile: 3.94 at 512 cells, 2.05 at 1024, 1.70 at 2048, 1.51 at 4096 for GQA 6; 2.94/2.18/1.94/1.97 for GQA 8.  Published default since r6; moving it changes kernel selection for every GQA 5..12 256-dim model, so only the 128-dim arm is gated; the follow-up is `TODO.md` #345 (measured -4.6 % at d0 and -1.5..-1.7 % at d4K..d32K on a weight-bound 3-GPU 27B decode, `benchmarks/2026-11-18-fa-band-h128.md` 5).
6. **The submission's numbers reproduce, and its oracle has a hole this release closes.**  Clean `git am`, zero conflicts.  `test-backend-ops -o FLASH_ATTN_EXT` 7333/7333 in three arms (band, `H128=0` → tile, `GGML_HIP_FA_BAND_WMMA=2`); width purity PASS, worst maxdiff 0, with f16, bf16 and q8_0 on ricursive 65B (bf16 is not in the PR's cases and is the band's third native K/V type), and PASS again in the mixed per-layer configuration (windowed on tile, global on band, P=8192).  Op claims matched (ratio 7 kv 4096 nb 1: 69.9 → 50.4 us against their 68.1 → 49.6; ratio 5 kv 45056 nb 8: 1794 → 378 against 1789.5 → 356.9).  KLD `--family-switch` on ricursive 65B (`--ub 4`, band vs tile) **0.001013 / 99.412 %** against a same-kernel control of 0.002222 / 98.676 %.  Coherence unchanged on 4B / 27B / 35B-A3B (`8d89080db673` / `da2e2d192e21` / `ae39ec41bc1e`); four MTP axes acceptance-identical to r313 on the dense 27B (352/474, 349/485, 370/422, 321/564).  **The hole**: with the gate, the PR's short-cache cases take the tile kernel, so the band's oracle is the suite run with `GGML_HIP_FA_BAND_WMMA_H128=1` (`MANIFESTS.md` gate 05); the new kv-32768 loop reaches the band in a default run.
7. **Not validated.**  A 128-dim *non-SWA* odd-ratio model with a real context (the submission's Nanbeige / Qwen2.5 case): no such file on this box, so the win is the contributor's and corroborated only at op level.  gfx1100/gfx1151 and Windows untested.

Record: `WORKLOG.md` 261118.009, `benchmarks/2026-11-18-fa-band-h128.md`.

## r315 (2026-11-18, `WORKLOG.md` 261118.010) — a band WORK gate has to key on the padded used length, and that costs one crossing; the 256-dim arm gets the gate, an adaptive `P` does not work

**Changed.**  Official block 05 (layer `0004`) only (`TODO` #345): `ggml_cuda_fattn_band_wmma_applies()` now gates the **256-dim** head class (27B GQA 6, 35B-A3B GQA 8, qwen4exp GQA 12) with `K->ne[1] * max(passes_tile - passes_band, 1) >= GGML_HIP_FA_BAND_H256_MIN_WORK` (default 20000), i.e. band from 10000 cells for GQA 6 and 20000 for GQA 8/12.  Knobs: `GGML_HIP_FA_BAND_WMMA_H256` (`auto`/`0`/`1`), `GGML_HIP_FA_BAND_H256_MIN_WORK`.  The pass computation moved into `ggml_cuda_fattn_band_passes_tile()` / `..._passes_band()` so the 128- and 256-dim gates cannot disagree.

1. **`K->ne[1]` at the FA op is the PADDED USED LENGTH.**  Corrects r314 item 1: on the 27B at `-c 8192`, a 51-token prompt reads 256 for every decode step; a 5246-token prompt reads 768/1280/…/3840 during ubatches then 8192 (multi-device prefill pad) and 5376 → 5632 while generating.  r314's 8192/16384 values come from the graph-**reservation** context (`n_kv = kv->get_size()`).  `llama_kv_cache::get_n_kv()` is `min(cells.size(), max(pad, GGML_PAD(used, pad)))` with `pad` 256 for a decode/verify batch.
2. **It is still the right attribute, and r314's measurements stand.**  It is the number of KV iterations the kernel executes (`iter_k = ceil(ne11/nbatch_fa)`), which a per-launch cost amortizes over; r314's d0 row reads 0.0 %, which only a used-length key produces (a cache-size key would have banded those global layers at d0 and read -0.9 %).  Never key on `Q->ne[1]`.
3. **What it costs: one crossing per run, where a verify batch straddles a 256-cell boundary.**  `test-logits-width-probe` at P=9980 (cells 9984 → tile for W=1..4, 10240 → band for W=5..8) **FAILs with maxdiff 0.327**; every constant-family arm passes with maxdiff 0.  Inherent to any monotone function of the used extent; already shipped for the 128-dim arm since r314; the alternative (cache size) reintroduces the shallow losses at a large `-c`.  `GGML_HIP_FA_BAND_WMMA_H256=0/1` pins the family.  `GREEDY-PURITY.md` §96/§97.
4. **The 256-dim band is a verify-width kernel.**  Per op (head 256, 4 K/V heads, band ÷ tile, best `P`): GQA 6 decode width 2.64 (q8_0) / 1.96 (f16) at 512 cells, 2.13/1.59 at 1024, 1.30/1.89 at 2048, 1.26/1.48 at 4096, 0.96/1.09 at 8192, 0.66/1.10 at 32768; verify width 8: 1.14/1.24 at 512, then 0.76/0.71, 0.39/0.47, 0.31/0.40, 0.25/0.33, 0.18/0.25.  GQA 8 and 12 lose at decode width just as hard (2.46 / 2.54 at 1024 cells) even though GQA 8 folds whole outside the band, which is why the gate's `max(…, 1)` floor gates that ratio by cells alone (deep verify row 0.45 at 8192 cells).
5. **End to end the gate wins on every 256-dim arm this box validates, except one MTP arm.**  27B tg64 44.20/44.84/44.38/43.48/41.91 → 46.13/45.65/45.18/43.55/41.90 t/s at d0/4K/8K/16K/32K (+4.4/+1.8/+1.8/0/0); 35B-A3B 130.12/134.63 → 139.72/138.82 (+7.4/+3.1); Flash-Next 72.04/72.70 → 74.25/74.35 (+3.1/+2.3); 35B-A3B `draft-mtp n3` 234.5 → 239.3 (+2.0); 27B `draft-mtp n3` at a 5.2K prompt 87.0 → 86.0 (**-1.1 %**, the band is worth ~1 % there); the deep arm keeps the band (27B `draft-mtp n7` at 20.5K 79.0 → 78.9).  Every changed arm reproduces the previous build's all-tile arm byte for byte (35B-A3B `ae39ec41bc1e` → `265c381dbc11` = its `GGML_HIP_FA_BAND_WMMA=0` text; MTP axes R `7dca501eeb0e` / `759c1a4515c6`, P `fcc0bdeb636b`, C `eb89102cb7d8`, K `a87c4318b649`).
6. **An adaptive `P` does not work on either half of its premise.**  At depth there are no idle blocks (32768 cells / 64 = 512 iterations against `P` = `nsm` = 32); at a short cache idle blocks are free and a smaller `P` serialises KV iterations (512 cells: P8 52.6 µs, P16 31.1, P32 39.2, P64 56.6, tile 15.8 — `min(nsm, ceil(cells/64))` picks 8, the worst band value).  It is not keyable (item 1).  `P` = 16 is optimal in 30 of 36 rows and the quantized default `P = nsm` is 10-20 % off — a separate tuning item, since it moves every banded model's numerics.
7. **Not validated.**  gfx1100/gfx1151 and Windows not exercised (selection-only change on kernels those classes already use, same suite as oracle); no non-SWA 256-dim model available; the class's members here are weight-bound below the gate, which is the gate's purpose.

Record: `benchmarks/2026-11-18-fa-band-h256.md`, `MANIFESTS.md` gate 05, `archive/docs/patch-notes-history.md` (r382 block 05), `ENVIRONMENT.md` §8, `GREEDY-PURITY.md` §96/§97.

## r316 (2026-11-18, `WORKLOG.md` 261118.011) — the band's fixup period `P` is ONE constant (`nsm/2`) for every K/V type: the widths disagree, and the end-to-end arm decides

**Changed.**  Official block 05 (layer `0004`) only (`TODO` #346): `ggml_cuda_fattn_band_wmma_split()` returns `max(2, nsm/2)` for every K/V type (`P` 16 on gfx1201, `nsm` 32).  The native-quantized types kept `nsm` from r92 to r315; `ggml_cuda_fattn_band_wmma_two_byte()` and the launcher's `P` fallback are gone.  `GGML_HIP_FA_BAND_WMMA_SPLIT` still overrides both families for measurement.

1. **`P` is a width compromise; the optimum differs by 2x between the widths.**  One R9700, `test-backend-ops perf`, band forced, `GGML_HIP_FA_BAND_WMMA_SPLIT` 8…96, q8_0, medians of 3, 256-dim GQA 6: at `n_q` 1 the minimum is **16** (kv 16384: 92.9 vs 99.5 at 32 and 104.0 at 8; 32768: 151.2 / 163.9 / 180.9; 102400: 425.0 / 447.5 / 558.2); at `n_q` 8 it is **8** and monotone in `P` (kv 32768: 269.5 / 279.7 / 318.4 / 344.9 / 401.1 for 8/16/32/48/96).  Same for 2-byte (f16, `n_q` 8, kv 16384: 144.9 / 172.5 / 201.2 / 254.7).  A single constant is necessarily suboptimal for one width, and `P` must not be keyed on `n_q`.  `P` 8 measured end to end and rejected.
2. **The quantized default `nsm` was 5-14 % off everywhere the band runs; `nsm/2` is better.**  kv 16384-102400, `n_q` 1: 92.9 vs 99.5, 106.1 vs 112.4, 151.2 vs 163.9, 425.0 vs 447.5 µs; `n_q` 8: 170.2 vs 179.7, 279.7 vs 318.4, 817.3 vs 840.2.  The only loss is the short cache (1024 cells, `n_q` 1: 55.0 vs 42.6, reproducible ±0.1 over three runs), which every band gate keeps off (10000 cells for 256-dim, 5-9k for 128-dim).
3. **End to end it pays only on the attention-bound arm, by ~4.5 %/step.**  3 GPU `-sm tensor`, q8_0 K/V: plain 27B tg64 43.63/42.41 against 43.52/42.61 t/s at d16384/d32768 and Ripple-65B 26.07/25.42 against 25.96/25.44 (noise, a 27B Q8_0 decode is at the DRAM roof, r315 item 5).  The 27B `draft-mtp n7` arm on the 20.5K prose prompt reads 88.9 against 75.8 t/s (**+17.1 %**) and 79.2 against 74.9 at ~10.5K (**+5.8 %**).  Decomposition: the 20.5K row's mean accepted length moved 3.26 → 3.82, i.e. 30.3 → 26.6 steps for 128 tokens, so **~4.5 %/step is the kernel** and the rest is the acceptance re-roll.  Never quote a greedy speculative arm's token-rate delta as the kernel's win.
4. **`P` 8 wins the op-level verify rows and loses every end-to-end arm.**  27B tg64 d32768 40.86 t/s, 10.5K MTP 78.33, 20.5K MTP 75.68 — all worse than P16 and than old P32 on plain decode.  A real MTP step's verify width is not the `n_q` 8 op case.
5. **The r133 comment ("verify cost flat for P 48..96 at kv 20K..200K, degrading below 32") does not reproduce; it was a DECODE-width, long-KV reading.**  At verify widths the curve is monotone (f16 256-dim kv 32768, `n_q` 8: 289.7 / 312.3 / 337.3 / 385.2 for 8/16/32/64).  What is flat above 24 is decode at long KV (q8_0, kv 102400, `n_q` 1: 467.2 / 447.5 / 457.2 / 467.4 / 491.5 for 24/32/48/64/96), and "degrades below 32" reproduces there (558.2 at 8).
6. **Both band gates stay calibrated; their decisions are unchanged in cell terms.**  With P16, band/tile is 0.85 at 16384 cells and 1.07 at 8192 for 256-dim GQA 6 (gate: band from 16384); 0.88 at 8192 and 1.06 at 4096 for 128-dim ratio 10 (gate 8192), 0.62 at 8192 (ratio 5), 0.60 at 4096 (ratio 7), 1.06 at 8192 / 0.91 at 32768 (ratio 12, gate 32768).  Every `TILE` decision is still a measured loss and every `BAND` decision a win.
7. **A numeric-order constant is width-pure by construction.**  A constant `P` cannot straddle: `test-logits-width-probe` reads **PASS maxdiff 0 on 37 arms** (both head classes, q8_0/f16/bf16, 1 GPU + `SPLIT=tensor` + `SPLIT=layer`, P 3584/4096/10240).  Prefill KLD: canonical 0.000000 / 100.000 %; `--family-switch` at a *banded* ubatch (`--kv q8_0 --ub 4`) 0.002733 / 99.243 % (27B) and 0.000823 / 98.981 % (Ripple-65B) against same-kernel controls of 0.004182 / 98.822 % and 0.004133 / 97.772 % — less divergence than a benign ubatch reordering.  The arm must be `-ub 4`.
8. **Text moves exactly where the band runs, and every moved arm reproduces a pinned alternative.**  f16 K/V coherence byte-identical to r315 on all five models.  With q8_0 at 21K the 27B moves `f7d157b1e07e` → `774d1c325068`, which is the r315 build's `GGML_HIP_FA_BAND_WMMA_SPLIT=16` arm byte for byte; `SPLIT=32` on the new build reproduces the old default.  35B-A3B and Ripple-65B do not move at that depth (P16 == P32).  MTP axes byte-identical to r315 on bf16 K/V (348/486, 357/460, 368/427, 372/375) and reproduce r315's q8_0 arms under all three `P` values (those axes sit below the gate).
9. **Not validated.**  gfx1100/gfx1151 and Windows not exercised; `P` is a fraction of `nsm` and the kernels are the ones both classes already ran.  A 128-dim GQA 5/7/12 *model* was not available (op level only).  **Open:** the 2-byte family's verify-width optimum is 8 (12-16 % faster there) and it still ships 16; one constant cannot serve both widths, and P 8 loses every end-to-end arm measured.
10. **`plain != draft-mtp` on a 3-device `-sm tensor` split is NOT the quantized-KV fold family, and not cache-type specific** (recorded 2026-11-18, `WORKLOG.md` 261118.012, issue #330; r316's first guess was the fold family and is refuted).  Disabling all six fold switches (`GGML_CUDA_KV_FOLD_Q8_0`, `GGML_CUDA_QK_ROTATE_HADAMARD`, `GGML_CUDA_FUSE_V_FWHT`, `GGML_CUDA_FA_COMBINE_FWHT`, `GGML_CUDA_QK_PAIR_FWHT`, `GGML_CUDA_FUSE_ROPE_FWHT`) leaves both texts byte for byte unchanged; a **bf16** cache shows the same divergence on the reasoning axis (`7dca501eeb0e` plain / `759c1a4515c6` draft, r315's published pair).  It needs **3 devices on `-sm tensor`**: equal on 1 device, on a 2-device tensor split and on 3 devices `-sm layer`.  `GGML_CUDA_ALLREDUCE=internal` changes both texts but does not remove the divergence.  `P` is not involved (identical at `SPLIT` 16 and 32 on r315) and `test-logits-width-probe` reads PASS maxdiff 0 throughout.  Do not attribute a plain/draft divergence to the KV type or a fold without the kill-switch arm.

Record: `benchmarks/2026-11-18-band-fixup-period.md`, `MANIFESTS.md` gate 05, `archive/docs/patch-notes-history.md` (r382 block 05), `ENVIRONMENT.md` §8, `GREEDY-PURITY.md` §98, issue #330.

## r317 (2026-11-19, `WORKLOG.md` 261119.001) — every fused MoE launch resolves the expert cache, or the take-over's skipped `input_cpy` is read stale (GitHub issue #294 closed)

**Changed.**  Official blocks 09 and 10 (layers `0008`/`0012`) only (`TODO` #327's fused-launch contract, completed).  The routed Weight fusions in `ggml-cuda-try-fuse.cu` (the 5/7- and 11/13-node `mmvq` subgraphs, per-lane scale/bias pairs for `mmvf`/`mmvq`, the 3-node `mmvf` gate+up+GLU, the NVFP4 scale fold and both bias-only arms) and the routed readers in `mmvq.cu` (shared-expert pair, MoE down fold) now resolve lanes through `moe_cache_fusion_serve()` instead of launching on the graph's tensors.  `MOE_CACHE_SERVE_MIXED` stands the fusion down; the staged branch calls `moe_cache_repair_copy()` for every lane.  The decode band got a census (`decode MoE fusions: mmvf_glu=…/… mmvq_glu=…/… (in_place/staged) mixed_lanes=…`, kinds 4/5).  No env var or default changed.

1. **A take-over promise and a fused launch do not meet.**  `ggml_backend_sched` asks `moe_cache_take_over()` before filling a split input; a true answer skips the `input_cpy` copy and leaves the expert bytes only in the arena.  The per-op `MUL_MAT_ID` dispatch redirects (`moe_cache_get_table`), but a fused launch never enters the dispatch, so every fused routed reader that did not redirect read a buffer the scheduler never wrote.  Reporter's tiny GGUF: routed `up` all zero, one `gate` expert valid per device, first bad tensor `ffn_moe_down-1` after a finite `hc` input; their branch bitmask isolated `ggml_cuda_mul_mat_vec_f` (BF16-expert gate/up path), and the same class was present at ten of the twelve routed fused sites.
2. **`MIXED` is not `NONE`, and only the per-op chain may consume it.**  The take-over is per TABLE, so one lane of a gate/up pair can be in place while the other is staged.  A decline therefore re-fills the copy (`moe_cache_repair_copy`, a no-op when no promise is outstanding) and a `MIXED` answer stands the fusion down.  Before this the `mmvq_glu` column could not say whether the fused read went through the arena.
3. **A fully resident arena can read the stale copy and still be correct, which is why this box never saw the corruption.**  With every table identity, the staged copy is the WHOLE table and stays byte-correct for the allocation's life, so the raw read lands on the same bytes (base and patched byte-identical on the 35B-A3B `-sm tensor` full-residency arm while its census reads `mmvq_glu=3/0`, 256/256 slots, `takeover=30`).  The failure needs a copy never written — a new capture/allocation, the reporter's mixed-architecture tensor split this box cannot build.
4. **The mechanism is exercised and text-neutral everywhere it can run here.**  Same-seed greedy text base vs patched, byte-identical: 4B dense 3-GPU `7972f0185e01`, 35B-A3B Q8_0 3-GPU `-ncmoe 34` (full-residency) `7399489b1685`, same model 2-GPU `-sm layer` `7399489b1685`, Flash-Next IQ3_S 2-GPU `-sm tensor` `14f3577be465` and `-sm layer` `3e2d3910b121`, Qwen3-Coder 30B 2-GPU `-sm tensor` `bdf34a354857`.  `gate-host-pool.sh` **59/59**; prefill-logit **0.000000 / 100.000 %**; MTP MoE protocol on 35B-A3B (`draft-mtp` 227.0 t/s against plain 118.2, acceptance 0.75110 = 1370/1824, identical both builds; fusion-off 0.76062 within noise); `llama-batched-bench -npl 1,4,8` flat; per-block ladder **18/18**.
5. **The reporter's patch is a correct subset, not the whole contract.**  It redirects five sites with `moe_cache_redirect_fused()` (v1) and falls back to the graph tensor on decline; safe for the exact gate+up pair only because the guard allows that pattern only when BOTH tables serve.  The per-lane scale/bias arms are misclassified as the down fold, so v1's fallback could read a lane nobody filled — hence the shipped per-table `MIXED`-aware query and repair.

Record: `WORKLOG.md` 261119.001, `archive/docs/patch-notes-history.md` (r382 blocks 09/10), `MANIFESTS.md` gates 09/10, issue #294.

## r318 (2026-11-19, `WORKLOG.md` 261119.002) — a fusion that replaces a node's output has to count readers THROUGH VIEWS, and a LoRA is such a reader

**Changed.**  Official block 10 (layer `0011`) only (GitHub issue #331): `ggml_cuda_find_mul_q8_1_matmul()` counts with the view-aware `ggml_cuda_count_uses()` and expects `1` (matmul reads the MUL directly) or `2` (a no-op reshape plus the matmul through it).  `GGML_CUDA_FUSE_TRACE=1` gains `FUSE_TRACE MUL_Q8_1 DECLINE ne=… readers=… want=…`.  No kernel, default or env var changed.

1. **The Q8_1 MUL fusion writes only the matmul's Q8_1 blocks; the F32 MUL buffer is never written.**  Its guard is a *reader* count, and it must be the view-aware one: the matmul reads a `RESHAPE` of the MUL (mmvq wants a 2-D activation), so a direct-only count cannot see anything else reaching the MUL through that reshape.  `ggml_cuda_count_uses()` counts `src == t` *and* `src->view_src == t`; the LoRA-free graph reads exactly 2 in the reshape form and 1 in the direct form.
2. **`build_lora_mm()` appends a `MUL_MAT` on the same activation, so every LoRA on a projection whose input is that MUL was silently dropped.**  Chain: `sigmoid(z) -> MUL(norm, ·) -> RESHAPE -> MUL_MAT(ssm_out)` in a GDN layer, and `silu(gate) * up -> MUL_MAT(ffn_down)` where the GLU is UNARY+MUL.  The adapter loads, `/lora-adapters` reports the scale, and the model behaves as if absent.  Measured (Qwen3.8-27B `UD-Q4_K_XL`, 1 GPU, seed 42, temp 0, 64 tokens, the published `abliteration-lora.gguf`): fused `f3e8501e7b38`, `GGML_CUDA_DISABLE_FUSION=1` `f7026ffb399a`, without the adapter `b7c2006e41dc`.  After the fix the fused LoRA arm reads `f7026ffb399a`, byte for byte with the unfused chain.
3. **A GLU node is NOT exposed, which is why only one of the reporter's three modules moved.**  `ggml_cuda_glu_q8_1_mark()`'s launcher writes the F32 GLU *and* the Q8_1 blocks, and the prefill `GGML_CUDA_FUSE_SWIGLU_MMQ` arm requires `nodes[i+1]->src[1] == node` (a direct reader), so the graph's own use count catches the adapter's second reader and the fusion declines.  The census agrees: declines all at the ssm_out activation (`ne=4096` on the 4B, `6144`/`12288`/`24576`/`258048` on the 27B) with `readers=2 want=1` (direct) and `readers=3 want=2` (through the reshape).
4. **The count is inert for a LoRA-free graph, checkable rather than assumed.**  Five no-LoRA coherence arms byte-identical to r317 (4B 1 GPU and 3 GPU `-sm tensor` `7e6229b260f6`, 27B 1 GPU and 3 GPU `-sm layer` `1acb04bd9104`, 35B-A3B `-ncmoe 34` `461ca8cd0e88`); the same arms with `GGML_CUDA_FUSE_TRACE=1` log **zero** `MUL_Q8_1 DECLINE` lines; prefill KLD `0.000000 / 100.000 %`; `gate-fusion-alias-copy.sh` keeps its anchor `3fab4da87774`; MTP acceptance on 35B-A3B 3 GPU `-sm tensor` identical to five decimals (0.76374, 695/910, mean len 3.29); `llama-batched-bench -npl 1,4,8` flat.
5. **The test adapter is synthetic on purpose.**  A published LoRA exists for one model, so a gate using one could not run on the models this box validates: `scripts/make-test-lora.py` reads the model's tensor shapes and writes rank-2 `lora_a`/`lora_b` for the requested projections from a fixed seed (`adapter.lora.alpha = 0`, i.e. scale = the adapter scale).  Two traps, each a load failure: gguf-py writes a numpy shape **reversed** into the ggml dims (`ne0 = in` is a `(rank, in)` array), and an adapter carrying `blk.<block_count-1>…` is refused with "does not exist in base model" because the appended nextn/MTP block is not addressable by name.

Record: `WORKLOG.md` 261119.002, `MANIFESTS.md` gate 1b + the block-10 row, `archive/docs/patch-notes-history.md` (r382 block 10), `ENVIRONMENT.md` `GGML_CUDA_FUSE_TRACE`, `scripts/gate-lora-fusion.sh`, `scripts/make-test-lora.py`, issue #331.

## r319 (2026-11-19, `WORKLOG.md` 261119.003) — a decode/verify KV split must be a run constant, not a function of the padded KV extent

**Changed.**  Official block 05 (layer `0004`) only (`ggml/src/ggml-cuda/fattn-common.cuh`) plus the width probe's new boundary arm (block 10, `tests/test-logits-width-probe.cpp`, the block that last touched that file).  GitHub issue #330: `--spec-type none` and `--spec-type draft-mtp` emitted different greedy text on a 3-device `-sm tensor` split.  No kernel arithmetic or default changed; one env var added (`GGML_CUDA_FA_SPLIT_CONST`, kill-switch, default on).

1. **`K->ne[1]` at the FA op is the PADDED USED extent, and a verify batch is `W-1` cells ahead of the decode of the same row.**  `llama_kv_cache::get_n_kv()` returns `min(cache, max(256, GGML_PAD(used, 256)))` and is called *after* `apply_ubatch()`, so a W-row batch at position `p` makes the extent `pad(p + W)` while the plain decode makes it `pad(p + 1)`.  Differ only in the W-1 cell window at each 256-cell multiple — where issue #330 diverged (generated position 5630: verify's extent 5888 against plain's 5632; top-2 logits bit-identical over the preceding 373 positions).
2. **The tile FA launcher's KV split `parallel_blocks` IS the summation order, so keying it on the extent breaks width purity.**  `gridDim.y = parallel_blocks`; block b owns KV iterations b, b+P, b+2P, … and `flash_attn_combine_results` sums the P partials in block order.  The efficiency search stops one below `ntiles_KV` whenever two candidate counts print the same integer efficiency (measured `ntiles_KV` 176, P 175 against 176; 525/576 and 528/576 both 91 %), so P = 175 put iteration 175 in block 0 and added it before iterations 1..174.  Logit move: up to **0.232868** (q8_0) / **0.196008** (bf16) in the width probe's boundary arm; a 0.04 near-tie flipped in the text.
3. **The fix is `min(P_const, ntiles_KV)` for `Q->ne[1] <= 8`, where `P_const` is the search's one-full-wave value (`nsm * max_blocks_per_sm`), and it is exact by construction.**  Deep KV: P fixed, a longer extent only appends fully-masked iterations (exact no-ops) and the combine order is fixed.  Shallow KV: P = `ntiles_KV`, one iteration per block (ascending), trailing blocks neutral (`M = -inf` → `expf(-inf) = 0`, added as exactly 0).  The `ntiles_KV = P_const` crossing is exact because the round-robin split is one iteration per block there too.  The RDNA4 band kernel pins its own P (`nsm/2`, r316); this is the tile path the band declines below its work gate.
4. **Only the 3-device `-sm tensor` LAYOUT's text moved, onto the ascending order.**  Post-fix manifest A plain == draft `c1f9d0b3f5b6`, B `2fbc183348a8` (3 GPU tensor, 27B Q8_0, `-n 512`); the old plain pair (`120c74935967` / `7dca501eeb0e`) is reproduced exactly by `GGML_CUDA_FA_SPLIT_CONST=0` on the same binary.  In A the plain arm moved onto the draft's text; in B both moved (draft `759c1a4515c6` → `2fbc183348a8`) because the old search keyed *every* band batch on its own padded extent.  4B 1 GPU `-sm layer` `be6407e421c8`, 27B 2 GPU tensor `b1c84ba23a2c`, 27B 3 GPU `-sm layer` `f59aa0be6536` unchanged (the last two are issue #330's published hashes).
5. **The class is not device-count specific; the LAYOUT exposes it.**  The width probe's boundary arm fails pre-fix on the 3-device tensor layout (`ndst_eff = 3`, `bpw = 576`) and passes pre-fix on layer (its `ndst_eff` makes the old search pick `ntiles_KV`).  A gate must run a tensor split *and* a prefix straddling a 256-cell multiple: the probe's flat arm at a 256-multiple prefix (256/4096/10240) puts every width in one padding block and cannot see it.
6. **The split was never the parallelism.**  tg128 on 3 GPU tensor is flat to 131k (d0 46.6, d8k 45.6, d32k 42.3, d65k 39.3, d98k 36.8, d131k 34.6 both arms) and `pp512` is identical; at deep KV the pinned value is the split the old search already returned when it did not trip the off-by-one.
7. **The gate is `scripts/gate-spec-purity.sh`.**  Manifest A (q8_0/prose) and B (bf16/reasoning) must read one text, with a non-vacuity check (draft Generation t/s >= 1.2x plain) and a `--control` arm that runs the pre-fix split and requires DIVERGENCE.  It also runs the probe's flat + boundary arms.  The four-axis MTP protocol ran on 1 GPU at `-n 3000` and 3 GPU `-sm tensor` at `-n 1000` on BOTH cache types; plain == draft on every axis with healthy acceptance (0.53656/0.80437/0.86819/0.99200 and 0.57755/0.81776/0.86555/0.99200).

Record: `WORKLOG.md` 261119.003, `benchmarks/2026-11-19-fa-split-boundary-purity.md`, `GREEDY-PURITY.md` §99, `ENVIRONMENT.md` `GGML_CUDA_FA_SPLIT_CONST`, `MANIFESTS.md` gate 36, `archive/docs/patch-notes-history.md` (r382 blocks 05/10, the probe), issue #330.

## r320 (2026-11-19, `WORKLOG.md` 261119.004) — a fusion's overlap test must test the buffers the kernel READS, and a deferred gather makes the state node dead (PR #316)

1. **`m.state` is not always the state the conv reads.**  `gdn_conv_norm_match()` folds the GDN q/k l2 norm pair into the direct conv kernel and refuses a layout where a SCALE output overlaps `x`, `w`, the conv output or the conv state, because the kernel writes the normalized outputs while streaming them.  With a **deferred conv-state gather** (`ggml_cuda_gdn_conv_gather_deferrable`) that last test is wrong: `ggml_cuda_gdn_conv_direct` reassigns `state` to `root->src[0]->data`, indexes it with the gather's row id (`state_ids`), and never dereferences `m.state->data`.  The matcher now takes the context and, exactly then, tests the **cache tensor** (`root->src[0]`) instead of the dead `GET_ROWS` node.
2. **The allocator does place the q output there, so the refusal was real and reachable.**  q SCALE output is `128*nk*T` floats against the state's `3*C`, so the spans collide from `T = 6` (27B: 20 480 B per row against 122 880 B).  A matcher census on r318 read `T=6,7,8 deferred=1 base=overlap_state` on `test-logits-width-probe` (`KV=q8_0`), `T=6,7,8` on `--spec-type draft-simple`, `T=6,9` on `ngram-cache`, `T=16` on `ngram-map-k`, `T=8/11/16` on `ngram-mod --spec-ngram-mod-n-max {7,15}` — every non-store speculator verify arm at width 6+ loses the norm fold in every GDN layer.
3. **It is inert in every arm that takes the rollback store.**  `--spec-type draft-dflash` (the submitter's scenario), `draft-dflash,ngram-mod` and `draft-mtp-adaptive` n9 on 35B-A3B run `GDN_CONV_STORE ...` and never enter the matcher: that kernel already writes `q_out`/`k_out`.  The PR's "every T=8 DFlash2 verify call refused" was true of its 2026-11-03 tree and false since **r244** (2026-11-09, PR #292 / upstream #31660), six days before the r289 cut.
4. **Nothing changed the reach between r289 and r318.**  `gdn-conv.cu`, `gdn-conv.cuh`, `gdn-conv-store.cu`, `gdn-conv-store.cuh` are byte-identical between the trees (materialised and diffed), and the only GDN-related dispatcher delta is the unrelated gate/beta epilogue fusion.  The `WORKLOG.md` r289 review's "no production arm reaches it" was too strong for another reason: it widened `ngram-mod` with `--spec-draft-n-max`, but the ngram family's width knob is `--spec-ngram-mod-n-max`, and a dense model with no arena is never band-clamped, so `ngram-mod` reaches `T=8..16`.
5. **The win is real but tiny, and that is the decision.**  5 interleaved pairs, 1 GPU, 27B UD-Q4_K_M, `ngram-mod --spec-ngram-mod-n-max 15 --spec-ngram-mod-n-match 45`, `-n 2048`, greedy: 38 692.4 → 38 685.6 ms (**-0.018 %**, inside ±0.03 % wall-clock resolution), against 39 262.4 ms fold-off (+1.47 %, an upper bound that also moves the `T=1` decide).  The refusal is rare (the ngram draft is 10-15 tokens deep only occasionally); `ngram-map-k` agrees (67.1 vs 67.1 t/s against 66.0 fold-off).  Ships as a matcher correctness fix with a measured ~0, not a decode win.
6. **A matcher-decision change moves no hash, so the probe arm needs a census to be non-vacuous.**  The width probe reads `width_purity=PASS` and byte-identical `W=1..8` hashes both before and after (dense 27B and MoE 35B-A3B, `P=3584`/`P=4096`, against `GGML_CUDA_DISABLE_CONV_FUSION=1` and each fold kill switch).  The non-vacuity evidence is the matcher census (`base=overlap_state` → `folded`).

Record: `WORKLOG.md` 261119.004, `GREEDY-PURITY.md` §100, `archive/docs/patch-notes-history.md` (r382 block 10), `ENVIRONMENT.md` `GGML_CUDA_FUSE_GDN_CONV_NORM`, PR #316.

## r321 (2026-11-19, `WORKLOG.md` 261119.005) — a fused MoE launch's STAGED answer is a PLACEMENT, not a stand-down, and it owns the broken-promise repair (issue #332)

1. **A single-lane caller is served exactly when its ONE lane is.**  `moe_cache_fusion_serve()` is asked per lane and five sites pass `gate == nullptr` (the decode `MUL_MAT_ID` + weighted-`MUL` down fold, the three single-lane routed bias/scale folds, the RDNA3_5 MMQ `swiglu -> down` fold).  Written `gate_ok = gate == nullptr || lane_serves(gate)` that is vacuously true, so a STAGED table answered `MOE_CACHE_SERVE_MIXED` (one lane "served", one not) and every gate-less fusion stood itself down while its table was staged — residency selected the kernel set again, the impurity `TODO` #327 removed for gated sites.  The answer must be `gate == nullptr ? up_ok : lane_serves(gate)`.
2. **The reach is "neither in place nor served by the published slot-remap", not "staged".**  On r320: 35B-A3B UD-Q3_K_M, 1 GPU, `-ncmoe 24 -c 8192` reads `mmvq_glu=166/0 mixed_lanes=112`; with a 5 246-token prose prompt `121/0 mixed_lanes=80` (`pair=0/176` both); with `MOE_EXPERT_TAKEOVER_FAULT=1` (every promise broken inside its pass) `0/0 mixed_lanes=200`.  A **small** arena (`MOE_EXPERT_CACHE_MIB=2048`, `-ncmoe 40`) and the reporter's Flash-Next IQ3_XXS 2-device `-sm tensor -ncmoe 47` both read `mixed_lanes=0`, because the eager tier serves every table it holds slots for.
3. **The STAGED answer must be REPAIRED, and the serve query is the only place that can own it.**  A promise can be broken by a mid-pass eviction between hook and launch, and a fused launch never passes `ggml_cuda_mul_mat_id`'s per-op repair.  `moe_cache_fusion_serve()`'s NONE answer re-fills every staged lane it just read; the three site-local repairs (`mmvq.cu` ×2, `fuse_serve_routed`) are removed and `gate-moe-promise.sh` still reads `broken=<n> repaired=<n>` with `repaired == broken` and text `c0e7e91d84c4`.  The MMQ shared-quantize pair, the MMB routed triple and the two MMQ triples had **no** repair, so a both-lanes-staged broken-promise state would have read an unfilled buffer; it was not observed to move text here (the fault arm's 216 repairs happen on other paths) and is now covered by construction.
4. **The newly-fused launches are bit-identical to the per-op chain.**  112/80/200 launches move from stand-down to fused with text unchanged: `ba65a38cf871` (35B-A3B 1 GPU `-ncmoe 24`), `cd5e36218bd2` (5 246-token prose, with and without `MOE_EXPERT_TAKEOVER_FAULT=1`), `ecc56835cf49` (Flash-Next 2 x R9700 `-sm tensor`), `a3a1a32d95c2` (35B-A3B `plain` == `draft-mtp`), `efdb7608a8c9` (35B-A3B 2-device `-sm tensor`, plain == draft), `7e6229b260f6` (dense 4B, 1 and 3 GPU).  MTP acceptance identical to the digit on all four Protocol A axes (0.67763 / 0.76233 / 0.86491 / 0.99467); prefill KLD 0.000000 / 100.000 %.
5. **A fix that touches a block-10-owned contract belongs in block 10, even when the edited line is block 09's.**  The first cut amended block 09 (which writes `moe_cache_fusion_serve()`) and `gate-per-block-build.sh` failed rung 1/3 with `error: use of undeclared identifier 'moe_cache_repair_copy'` — that function and every fused site are block 10's.  The per-block ladder makes the ownership question decidable: "the block that owns the behaviour and the symbols it needs", not "the block that created the line".

Record: `WORKLOG.md` 261119.005, `GREEDY-PURITY.md` §101, `archive/docs/patch-notes-history.md` (r382 block 10), `MANIFESTS.md` gate 28, issue #332, `scripts/gate-moe-promise.sh`.

## r322 (2026-11-19, `WORKLOG.md` 261119.006) — the band's fixup period must FILL the machine, and a tensor split's per-device tile count decides how (issue #333)

1. **`gridDim = (tiles, P)`, so `P` alone does not set the block count.**  The RDNA4 band launches one block per (output tile, interleave phase); `tiles = ntiles_z_gqa * K->ne[2] * Q->ne[3]`, and a **`-sm tensor` split cuts `K->ne[2]`**, so adding devices *lowers* `tiles`: qwen4exp (2 K/V heads, GQA 12) is 4 tiles per device on one GPU but **2 on two**; 27B (4 K/V heads) is 2/1/1 on three.  The 32-column band row is an 8-warp block whose runtime `max_blocks_per_sm` is 3, and the measured saturation point is **2 blocks per SM**: at r316's flat `P` 16, a 2-tile device launched 32 blocks on 32 SMs and a 1-tile device only 16 (half idle).  Symptom per op (q8_0, `n_q` 1/4): 291.7 → 215.0 us at 2 tiles and 278.2 → 138.0 at 1 tile (kv 102400), 69.0 → 65.8 at 2 tiles (kv 16384), 5-26 % in every other row.
2. **The rule is a warps-in-flight target; the tile count is a legal input.**  `P = max(nsm/2, ceil(nsm * blocks_per_sm / tiles))`, `blocks_per_sm = max(1, 16 / nwarps)`: 2 blocks/SM for the 8-warp 256-dim row, 4 for the 4-warp 128-dim one, ~16 warps resident per SM.  Measured per-tile-count optima (1/2/4/8/16 → `P` 64/32/16/8/4 on 256-dim, 2 → 64 on 128-dim) are exactly that; `nsm/2` is the floor, so a device with 4+ tiles keeps r316's value.  `tiles` depends only on K/V head count, GQA ratio and `Q->ne[3]` (`ntiles_x` is 1 for every width 1..8), so it is one value per shape and never keyed on `n_q` or KV extent (`GREEDY-PURITY.md` §98.5).
3. **A per-device `P` is fine; a per-width one is not.**  The three devices of a 27B `-sm tensor` run take `P` 32/64/64, i.e. three summation orders inside one layer, and that is not an impurity: each device's attention output is its own heads and never crosses a device.  A per-width choice would be; the width probe (`PASS`, worst maxdiff 0, q8_0 and bf16) plus `plain == draft-mtp` on the 3-device 27B (`58439631ccc9`) and 2-device qwen4exp (`35699210a30e`) prove they do not differ.
4. **The fixup combine is proportional to `P`, so "more blocks" is not free.**  On a 27B trace: 8.8 us at `P` 16 → 31.3 us at `P` 64, against an FA kernel that fell 150.4 → 75.2 us.  The op table prices it, and the 1-tile rows' optimum drifts from `P` 32 (16-32k) to `P` 64 (102k) as its share falls; one constant cannot follow that, and the saturation point is the compromise.
5. **A short greedy speculative arm cannot resolve a step rate.**  `-n 128` at mean accepted length ~2.8 is ~45 steps, so one step of arithmetic resolution is 2 %: the same 27B pair read -3.4 %/step at `-n 128` and **0.0 %** at `-n 512` (31.5 ms/step both, 188 against 191 steps for 512 tokens).  Quote the long arm and derive steps as `tokens - accepted`.

Record: `WORKLOG.md` 261119.006, `GREEDY-PURITY.md` §98, `archive/docs/patch-notes-history.md` (r382 block 05), `MANIFESTS.md` gate 05/36, `ENVIRONMENT.md` §8, issue #333, `benchmarks/2026-11-19-band-split-blocks-per-sm.md`.

## r323 (2026-11-19, `WORKLOG.md` 261119.007) — an FFN's GLU may take its GATE, and only its gate (contributor PR #334 item 1)

1. **The saving is the whole gate buffer; the allocator's own preconditions make it safe.**  `GGML_OP_GLU` in `ggml_op_can_inplace()` reuses `ggml_gallocr_allocate_node`'s existing rule — same layout and exactly one reader with no views — so nothing is special-cased: the two-input form's output has the gate's layout, and the one-input (split) form halves `ne[0]` and can never qualify.  Measured on Qwen3.8-27B UD-Q4_K_XL (1 GPU, `-ub 2048 -fa 1 -c 16384`): ROCm0 compute buffer **624.97 → 475.37 MiB (-149.60, -23.9 %)**; on the host-expert MoE shape (35B-A3B Q8_0, 2 GPUs `-sm tensor -ncmoe 40 --host-experts pool`) greedy decode **121.6/121.6/121.7 → 130.5/130.2/130.1 t/s (+7.0 %)** over three interleaved pairs.  A dense 27B on 3 devices `-sm tensor` with `draft-mtp n7` is neutral (109.3 vs 109.2 t/s).
2. **Only `src[0]` may be offered, and CANN is why.**  Every streaming GLU kernel reads both operands before writing the element at the same index (CPU `ggml_vec_*glu_*` without `restrict`; CUDA/HIP `unary_gated_op_kernel` where the same layout makes `i == j0 == j1`; Metal `kernel_*glu`; Vulkan / SYCL / WebGPU / OpenCL one element per invocation), so `dst == src1` would be numerically safe there — but CANN's gated GLU is a **chain** (`aclnn Silu` into dst, then `aclnnInplaceMul(dst, src1)`), which with `dst == src1` squares a destroyed up operand.  `ggml_gallocr_allocate_node()` therefore stops its parent scan at `src[0]`; `dst == src0` is the in-place `GGML_OP_UNARY` path every backend already runs, and gate/up are symmetric in an FFN.  The unit case (`tests/test-alloc.cpp::test_glu_inplace`) asserts the up is never taken and is negative-tested by offering both (`x[2]->data != x[1]->data` fails).
3. **It moves no token, so the gate is the buffer and the text, not an acceptance rate.**  Same-seed greedy text byte-identical ON/OFF on a dense 4B, a dense 27B (1 GPU and 3-device `-sm tensor` + `draft-mtp`), the 35B-A3B host-expert shape and the CPU backend, equal to r322 (`b065f37593b3` / `707c7bec1465` / `5d485275db6d` / `54e07e5a163c` / `1acb04bd9104`); prefill logits bit-identical (mean KLD 0.000000, same-top-p 100.000 %) at 1 and 3 devices `-sm tensor`.  Judge it on the compute buffer it saves (a size that stops moving means the FFN layout stopped giving the gate a single reader) plus the ON/OFF text pair — `test-backend-ops` cannot see a memory-layout decision.
4. **It changes which fusion windows can overlap a dead scheduler copy, so the leaf-copy gate pins `GGML_GLU_INPLACE=0` for its trace arms.**  With the rule on, the fused `MUL_MAT_ID(gate) MUL_MAT_ID(up) GLU` window's output takes the gate's memory, so it can no longer land on the host-expert scheduler copy the window still reads (issue #287); `scripts/gate-fusion-alias-copy.sh` declines **0** classes on the default env where r322 declined 1 (`GLU<-NONE/copy@268435456`).  The protection is still required where the rule does not apply (a second gate reader, the split form, the switch off), so the decline assertion moved to the pinned arm (which still logs it) and the default arm's count is printed, never asserted: a decline is the protection firing, so requiring zero would punish it.

Record: `WORKLOG.md` 261119.007, `benchmarks/2026-11-19-glu-inplace.md`, `archive/docs/patch-notes-history.md` (r382 block 00), `MANIFESTS.md` gate 00/37, `DIAGNOSTIC.md` §1.1b, `scripts/gate-glu-inplace.sh`, PR #334.
## r324 (2026-11-19, `WORKLOG.md` 261119.008) — the MoE weighted reduction is computed without fma contraction, and its fold outranks the MUL-only fold (contributor PR #335)

The expert weighted reduction has two implementations of one arithmetic — the standalone `moe_weighted_reduction_f32_vec4`/`_f32` kernels and `mul_mat_vec_q_moe`'s `fusion.red_dst` fold — and a precedence rule against `ggml_cuda_moe_down_fold_try_fuse`.

1. **"The same expression" is not "the same arithmetic": the ROUNDING MODE is part of the claim.**  Both sites accumulate `sum + (x * scale) * w`, which HIP clang contracts into `v_fmac_f32`; no unfused graph does.  The fold matched the standalone kernel exactly and **neither matched the `MUL`/`VIEW`/`ADD` chain**: r323's MoE decode text was not the chain's on qwen35moe, qwen3moe *and* gemma4 (`bd111389f051` vs the chain's `abed0bf40d87` on 35B-A3B Q4_K_M).  KLD against the fully unfused graph at `-ub 512` was **0.006613 / 96.627 %**, with the unfused base logits byte-identical on both builds (sha256 `0a4a69973ab8…`, base PPL 7.1177).
2. **`__fmul_rn` / `__fadd_rn` do not work; `#pragma clang fp contract(off)` does — and only in the right place.**  HIP lowers the intrinsics to plain ops and contracts those.  The pragma is legal only at file scope or **at the start of a compound statement** (so every site opens a block), needs a toolchain default of `-ffp-contract=fast-honor-pragmas` (HIP clang's is; clang-CUDA's plain `fast` and nvcc ignore it, so a non-AMD backend keeps the contracted arithmetic), and survives `__forceinline__` template instantiation — verified in the ISA (`v_fmac_f32` against `v_mul_f32` + `v_add_f32`), including through a helper.
3. **ONE knob for two implementations that replace each other.**  `GGML_CUDA_MWR_EXACT` drives both the fold's sum (`fusion.red_contract = !ggml_cuda_mwr_exact()`) and the kernels (`mwr_acc<exact>` template).  Two switches are a trap: `EXACT=0` alone leaves the fold exact and the kernel contracted, a state no release shipped.  The pair must be *proven* to revert: `GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0` reproduces r323 bit for bit (`bd111389f051`), while `EXACT=0` alone is its own third text (`0e1e59e500e8`) — the knob's non-vacuity check.
4. **A fold may only displace another where it can SERVE the node, so the predicate lives at the ARMING site.**  The precedence change makes `ggml_cuda_moe_down_fold_try_fuse` stand aside for an armed node, worth a launch per MoE layer (`MWR FOLD` 1 of 83 armed sites on r323 → 163 of 163 here, `MWR FOLD ASIDE` matching, `MWR FOLD DECLINE` 0).  `ggml_cuda_mwr_fold_mark` armed from the graph pattern alone, but the fold needs `warp_size == 32`, `ne[2] == ne[3] == 1`, a contiguous down output and `ne[0] <= 2*GGML_CUDA_MOE_RED_CNT-2` = 8190; a disagreement (CDNA warp 64, large `n_embd`, `ne[3] != 1`) would cost the MUL fold and buy nothing.  The conditions live in `ggml_cuda_mwr_fold_serve_ok()`, enforced where the node is **armed**, so "armed implies servable" holds by construction.  `GGML_CUDA_MWR_FOLD_FIRST` defaults **off** outside `GGML_USE_HIP` because nvcc ignores the pragma and the fold would be the less exact of the two.
5. **A short `-ub 1` KLD window cannot see this class; the greedy text and a census can.**  The submitter's decode row read ≈0 on the unpatched build and concluded "already exact" while the same-seed 256-token text differs.  512 sequential steps over 2 chunks do not accumulate what 256 greedy tokens do.  `GGML_CUDA_MWR_DEBUG` prints `MWR EXACT exact|contracted` once, plus `MWR FOLD` / `MWR FOLD ASIDE` / `MWR FOLD DECLINE` / `MWR FUSED`.

Measured: KLD 0.006613 / 96.627 % → **0.000000 / 100.000 %**; default text now EQUALS the fully unfused chain on 35B-A3B Q4_K_M, Qwen3-Coder-30B-A3B and gemma-4-26B-A4B; dense 4B unchanged (`18d8b09cd3d3`); tg128 **+3.3 %** on 35B-A3B Q4_K_M (121.66/121.71 → 125.90/125.33), **+2.2 %** on Qwen3-Coder-30B-A3B, flat on gemma4, pp512 flat.

Two side findings, fixed in the same change.  **The release prefill-logit base moves**: against an r323 base the gate reads 0.006513 / 96.392 % (canonical), 0.006874 / 96.627 % (`-ub 512`) and 0.006412 / 96.588 % (3-device `-sm tensor`), so it is re-recorded at r324 — the new build *is* the unfused chain.  **`gate-server-arms.sh` was not reproducible and had two defects**: it never pinned `MOE_EXPERT_HEATMAP` (each run started from the prior the previous run wrote into the model's `.moe-heatmap`), and it fired both slots simultaneously (admission order was a race).  With `MOE_EXPERT_HEATMAP=load` and a fixed-order stagger each build reproduces its numbers exactly (twice on r323 and r324); the `35b10` arm's *second slot* still moves (a fixed-time stagger lands at a variable point in slot 0's prefill), so its text is reported, not asserted; its acceptance checks stay hard (`TODO` #349).

Record: `WORKLOG.md` 261119.008, `benchmarks/2026-11-19-mwr-exact.md`, `archive/docs/patch-notes-history.md` (r382 block 10), `MANIFESTS.md` gate 37, `ENVIRONMENT.md` §8 (`GGML_CUDA_MWR_EXACT`, `GGML_CUDA_MWR_FOLD_FIRST`, `GGML_CUDA_MWR_DEBUG`), `scripts/gate-mwr-exact.sh`, `GREEDY-PURITY.md` §102, PR #335.

## r325 (2026-11-20, `WORKLOG.md` 261120.002) — the MoE device gather's block count is a DECODE-band constant, and a prefill ubatch wants 4x more of them (r382 block 09 → layer `0008`, `TODO` #350 retired)

1. **`moe_cache_gather_kernel`'s parallelism is `n_experts * n_split`, and `n_split = 8` was chosen for the decode band** ("~64 concurrent blocks for the usual 8 routed experts").  A *prefill* ubatch routes essentially every expert (8-of-256 per token over >= 512 tokens saturates the set), so 8 blocks per expert each carry a 0.6-1 MiB copy and the copy runs pipeline-limited instead of link-limited whenever the per-call volume is small — worst at HIGH residency, where the non-resident set is small.  `n_split = 32` (`MOE_GATHER_NSPLIT`): **+7.5 %** prefill on 1 x R9700, Q8_0 at 84 % residency (2307.9/2307.2 → 2480.8/2480.8 t/s, interleaved), **+2.3 %** on Q4_K_M at an 8000 MiB arena, **neutral (+0.4 %)** on a 3-device `-sm tensor`.
2. **A pure launch-shape change: same bytes, same order per byte, different partition.**  Greedy text byte-identical (`572 chars sha=40e29c2b46b6` on Q8_0) and `gate-prefill-logits.sh --ab "MOE_GATHER_NSPLIT=8"` reads **-0.000000 / 99.990 % top-p** — an exact fallback.  A gather change owes no numerics apology; it owes the fill-path gates (`gate-host-pool.sh` 59/59) because it sits on the same transport.
3. **The optimum is flat, not fitted.**  The 2026-11-18 sweep put Q8_0's peak at 16-32 (48 → 2252 ms, 128 → 2342 ms on the old arm) and Q4_K_M flat across 8..32; 32 is a safe default, not a model-specific choice.  `MOE_GATHER_NSPLIT` is the A/B knob, clamped to 1..256.
4. **Scope: a 1-GPU host-expert-tier win.**  On a 3-device `-sm tensor` each device gathers a third of the volume and the constant is already enough parallelism (4125.8 → 4141.4 t/s, noise).  A release quoting "+7.5 % prefill" must say which shape.

Record: `WORKLOG.md` 261120.002, `archive/work/prefill-transfer-overlap/` (pass 9 + the r325 re-measurement), `archive/docs/patch-notes-history.md` (r382 block 09), `ENVIRONMENT.md` §2.

## r326 (2026-11-20, `WORKLOG.md` 261120.003) — the graph-replay width band is a TOKEN COUNT, not "a verify"; a moving width pays a capture per width, and a captured graph may no longer grow the FA staging arena (r382 block 10 → layer `0011`, contributor PR #336)

1. **The band `ggml_cuda_graph_is_multi_token()` compares against was `MMVQ_MAX_BATCH_SIZE` (8) by accident of r20's argument.**  r20's rule was "only a true PRE-FILL (a varying ubatch) skips capture, because capture never amortises there" and used 8 as the boundary.  That is wrong for **4 slots x `draft-mtp n3` under `LLAMA_SPEC_ALIGN` — a fixed 16-row verify every step**.  Measured (gfx1201, ROCm 10.1.0, 27B UD-Q4_K_XL, 8 interleaved runs per arm): **178.1 → 184.3 t/s (+3.5 %)**, every run of one arm above every run of the other; 4B Q8_0 +1.8 %; `llama-batched-bench -npl 16` +1.2 % on both models with npl 1/4/8 untouched (+-0.1 %).  `GGML_CUDA_GRAPH_MAX_TOKENS` (default 16) is that band.
2. **The delivery default is provably untouched — a text claim, not a rate claim.**  `--spec-draft-n-max 7` can produce at most an 8-row verify, so the `GGML_CUDA_GRAPH_TRACE` census is **identical** at `=8` and `=16` (1 GPU `direct=53 replay=1713 capture=18 properties_changed=14`, 3 GPU `-sm tensor` `3657/21819/813`) and the same-seed text byte-identical; `ngram-mod` likewise.  A change here owes a *census-identity* arm for the default path.
3. **"It pays where the width repeats" is exact, and a bare width threshold is only safe because the delivery default cannot reach it.**  A moving width captures once per new width: 3 devices `-sm tensor`, `--spec-draft-n-max 15`, captures **150-240 → 1350-1430 (9x)**, `properties_changed` 279 → 1053-1926.  That shape's **rate is bimodal in BOTH arms** (9 runs span 46.5-57.6 t/s, acceptance 0.1395 vs 0.166-0.168) because above an 8-row verify the text is not run-to-run stable (§11) and draft depth follows the drifting acceptance.  A "capture only when the width repeated" rule does NOT fix it (the depth saturates; the width stays 16 while the FA mask extent moves).  Accepted limitation: needs `n_max >= 8` (a user already outside the purity band); `=8` restores r325 bit for bit.
4. **A token count is not a verify: 9..16-row PRE-FILL ubatches are captured too.**  A short prompt, prefill tail or small `-ub` produces them; `-ub 12` over a 5298-token prompt captures **21** graphs at `n_tokens=12` and reads **+1.2 %** prefill.  Any future argument about prefill graph capture must be made on the *token count*.
5. **A captured graph must never grow the FA staging arena — the old justification is retired.**  The arena's scratch is outside the node allocation, pool budget and `--fit`, and `fattn-common.cuh` argued it was safe "because a multi-token graph is never CUDA-graph captured".  With the band at 16 that is false: above 8 rows a native-capable K/V cache STAGES, so a 9..16-row staged FA op can be inside a capture (the `-ub 12` arm logs the capture-time staged call once).  The rule is now `ggml_backend_cuda_context::capturing`: no growth from inside a capture (CUDA `cudaMalloc`/`cudaFree` return `cudaErrorStreamCaptureUnsupported`; HIP's relaxed mode tolerates them), so the call reads the K/V cache natively — same arithmetic, same tokens, no scratch.  A growth *between* calls still frees the old arena only after `ggml_cuda_graph_mem_freed()`.
6. **The gate's negative test is part of the evidence.**  `scripts/gate-graph-replay-width.sh` PASSes on r326 and **fails 3 of its 5 checks on the shipped r325 binary** (no 9..16 capture in the default arm, the kill switch changes nothing, no pre-fill capture).

Record: `WORKLOG.md` 261120.003, `benchmarks/2026-11-20-graph-replay-16-tokens.md`, `archive/docs/patch-notes-history.md` (r382 block 10), `ENVIRONMENT.md` §7.4, `MANIFESTS.md` gate 38.

## r327 (2026-11-20, `WORKLOG.md` 261120.004) — one FA KV-group bitmap per graph evaluation: exact, worth nothing on this box, and OPT-IN (r382 block 10 → layer `0011`, contributor PR #337)

1. **The packed bitmap is a function of the mask's CONTENTS and the producer's arguments, so one graph evaluation needs one build, not one per attention layer.**  With a unified KV cache every layer of a decode step classifies the same cells: on a dense 27B with 16 attention layers, 16 `cudaMemsetAsync` + 16 `flash_attn_mask_to_KV_blocks` launches per step become one, and the census reads `built=1 reused=15`.  It is **bit-identical** by construction — the reused words are the same words — and measured: same greedy text as the previous build in both arms, `test-backend-ops -o FLASH_ATTN_EXT` 7381/7381 with the switch ON.
2. **It is worth NOTHING on gfx1201, and that is why it ships off.**  2-slot `--kv-unified` server, 27B UD-Q4_K_XL, q8_0 K/V, a 25.7 k-token parked slot, 3 greedy decodes: **31.89 t/s on, 31.85 off, 31.87 on the release build** — the 15 launches removed per step are free on Linux.  Its case is launch COST (Windows/WDDM, where this repo measured launch-bound moves at +16-19 %), a platform the delivery does not validate.  A first-class switch defaulting OFF, not a "beneficial feature turned off": the promotion test is a measured win on a supported configuration.
3. **Reach is narrower than "every attention layer".**  A single-sequence batch takes the *DERIVED* bitmap (`kq_block_skip_derived`, host-classified) and never the packed form; the packed form needs a multi-sequence ubatch or the RDNA4 band at depth (`K->ne[1]*saving >= 20000`).  `test-backend-ops` (one attention node per graph) and `llama-bench` (`-p`/`-n`, one sequence) read `built=0`; the reachable shapes are a server with a resident second slot and a co-batched prefill (`built=10 reused=150` measured).
4. **A per-graph-evaluation cache keyed on the producer's ARGUMENTS is safe only while those arguments ARE the inputs.**  Key: `n_kv`, `n_tps`, `s31`, `s33`, `n_tiles`, `n_streams`, `n_mask_streams`, template parameter `ncols1`, plus the mask tensor + its `data` pointer (`n_groups` follows from `n_kv` and `FATTN_KQ_STRIDE`).  A band tile/KV-split change reaching the producer through those moves the key with it (r319/#330 and r322/#333 did, needing no change); a change to what the producer *computes from* them must extend the key.  The contract is written at the declaration and in `archive/docs/patch-notes-history.md` (r382 block 10).
5. **A decline must be counted, and the OFF arm must not read all zeros.**  One shared 64 KiB buffer per context means four legitimate declines (another stream of the same evaluation, a bitmap over 16384 words, an allocation that would land inside a capture, a failed allocation) and a fifth (no evaluation started), each with its own counter; `calls` increments **before** the switch is read, so `reuse=off calls=16` proves the arm reached the code (the contributor's first form reported `built=0 reused=0 fallback=0` when off).  A failed 64 KiB allocation DECLINES rather than aborting.  A replayed graph repeats its captured decisions and is not counted, so a captured 16-layer step reports `built=1 reused=15`.

Record: `WORKLOG.md` 261120.004, `archive/docs/patch-notes-history.md` (r382 block 10), `ENVIRONMENT.md` §7.4, `MANIFESTS.md` gate 10.

## r328 — an anchor row is only as good as the arm it calls "the reference"

**An HC-class generated text is not portable across a numerics change, and a gate that does not anchor its reference arm cannot tell a moved chain from a moved fused op.**  `gate-hc-fusions.sh` graded `chain_chain` as "the true chain" and anchored only the five numeric arms; the two `fusedmixer` rows were recorded at r308.  The class's text then moved for *every* arm somewhere in **r290..r319** (`bin-r289` still reads the r308 row, `bin-r320` already the current one), so the numeric anchors went stale and the gate went red — on released r327 exactly as on the r328 tree, with byte-identical numbers (`local`: chain 444 `a512ee68c4b3`, pre 443 `c8db61d5dcc8`, post 449 `6a102dbc62d6`; `meta`: chain 449 `6a102dbc62d6`, pre 444 `a512ee68c4b3`).  With no chain anchor the symptom read like "the re-base moved the HC chain", which is how R11.2 became a release blocker for a whole rung and was blamed on the re-base.

1. **Anchor the reference arm.**  A row of anchors is a *relative* statement; the reference is the absolute one and tells you the row is stale.
2. **Re-derive a row together.**  Re-anchoring one arm to the current text erases a real move; re-anchoring the whole row (chain included) is a dated statement of shipped behaviour.
3. **Suspect the gate before the re-base.**  A red gate on a re-based tree needs the previous release's own binaries on the same arm set first — `LLAMA_CLI=…/bin-r327/llama-cli ./scripts/gate-….sh`.  Two minutes of that refuted a carried blocker.

Record: `RUNGS.md` R18.4, `archive/work/upstream-rebase-261120/COLD-START.md` §8, `WORKLOG.md` 261121.003.

## r329 — a census assertion cannot fail on a binary that predates it: anchor the binary too

**A gate asserting a *census line* cannot go red on a stale binary — it reads a run that never emitted the print and reports the absence as a mechanism defect.**  `gate-uma-experts.sh` and `gate-prefill-server-slots.sh` defaulted to `~/llama-scratch/build-rocm` (the `apu-expert-gtt` campaign tree, pre-block-15), and the 2026-11-21 arch validation on `halo` launched them with no `LLAMA_CLI`/`LLAMA_SERVER`.  The r328 release thus certified a **2026-11-12** build of `7efb30ae5`: `gate-uma-experts` reported 48/49 with `FAIL ref: the GTT sizing fills did not report the placement queue`, because that build's `apply_heat_seed_locked` prints `… ranked by the %s band)` and the r277 transport tail (`, X MiB in Y ms (Z MiB/s, queue|serial)`) did not exist; the `strings` check that "proved" the format was run against **the other binary** (`build-r328/bin/libggml-hip.so`).  With the delivery binary the gate reads **49/49** and 120 placement-queue seed lines, and the slots gate reads 3 checks / 0 failures.  Both gates now print `<binary>` + `--version` (build + commit) as line 1 and default to `~/llama.cpp/build-rocm`.

1. **A gate prints the binary it certifies.**  `<path>` and `--version` on line 1, always — a census arm cannot detect a stale anchor for you.
2. **`strings`/`nm` evidence is evidence about *that file*.**  Check the log's own `build NNNNN (sha)` line first (printed at `-lv 4`; `--version` prints one cheaply).
3. **A default that points at a campaign tree outlives the campaign.**  When a campaign is promoted into a block, its gate's default path and header comment are part of the promotion (the delivery-side twin of the `wip/` no-stub rule).

Two facts established alongside:
* **`align_draft_caps()` already equalizes the band-derived caps inside the call.**  `TODO` #356's premise is wrong on a `-ncmoe` host-pool shape: `llama_model_moe_cache_band()` answers **0** (a full-residency pool is not an arena), so `LLAMA_SPEC_ALIGN_WIDTH_BAND` (16) is the bound and every two-drafting call logs one width — `aligned draft depth seq N: 3 -> 5 (width band 16, drafting 2, hard 5)`.  The 2 surviving split steps are **prefill/decode boundary** steps (one slot's last prompt chunk cannot merge with the other's verify batch, and padding would advance the recurrent state), which no cap policy can align.  `NCMOE_SPLIT_MAX=2` stays.
* **The `>RAM` arena's ceiling on a 123 GiB APU is the budget.**  `gate-prefill-server-slots.sh`'s default `-lme 90` on the 122B-A10B Q8_0 (~200 GB) puts a 90 GiB anonymous store on a >RAM mapping: 94 GiB anon → the kernel OOM-killed `llama-server` and 7 desktop tasks.  At **`-lme 85`** with default `--lazy-mode auto` both arms complete and the in-place band engages (159 calls × 75 tables, 3351 slot admissions, 1113 landing / 2238 reclaiming a non-routed resident); A's text identical `ee7c607ad86e` and A *faster* with the knob on (2.28 → 2.47 tok/s).
* **A generated file is a delivery artifact; its check belongs next to the generator.**  `tools/cli/README.md`, `tools/completion/README.md` and `tools/server/README.md` are written by `llama-gen-docs` from `common/arg.cpp`, so every block adding an option owes a regeneration.  The r328 set shipped them last regenerated at **block 02**: `llama-gen-docs` rewrites all three (`34 insertions(+), 14 deletions(-)`), and a consumer cannot see `--kv-window`, `--kv-attendance-pool`, `-lme`, `--wmma-verify`, `-ib`, `--spec-draft-mtp-vocab`, the `-ncmoe` LAST-N wording, `--load-mode buffered` or `relaxed-tensor`.  Fixed by regenerating into block 16 (the last OFFICIAL block touching `common/arg.cpp`) and by `scripts/check-gen-docs.sh`, which runs the generator built from the tree under test and fails on a rewrite.

Record: `WORKLOG.md` 261121.007, `archive/work/r328-followups/` (§3 rows and `logs/`).

## r331 — a shrunk rung, and an undefined `GGML_CUDA_CC_*` name, are both invisible to every build here

1. **A re-base rung that lands fewer files than the patch it replaces has dropped something until proven otherwise, and the per-block build ladder cannot see it (issue #345).**  Block 00's `ggml/src/ggml-alloc.c` half (+121/−2: `GGML_GLU_INPLACE` with the `n_src_inplace` gate-only rule, W4's unused-view release, and the `layout_fp` fingerprint `ggml_gallocr_needs_realloc()` requires for issue #183) was dropped by the r328 re-base's R00 cherry-pick (`37 files → 34 files`) with no decision row and no fixup-ledger row, so r328 and r329 shipped without it while the block's text, `ENVIRONMENT.md`, the per-block gate table and `tests/test-alloc.cpp`'s `test_glu_inplace` still described it — **r329's `test-alloc` aborts at `test-alloc.cpp:704`**.  Two facts make it a class: (1) `scripts/gate-per-block-build.sh` proves each rung *compiles*, and a missing file's hunks inside other files compile fine, so an 18/18 `--all` ladder is green over it — only the block's own behavioural gate runs the rule, and neither release ran `gate-glu-inplace.sh` (the block-00 row names it for "every release that touches block 00", and a re-base touches all 18); (2) the deliverable is reproducible from the previous release: restoring the r325 chain's file gave a r331 tree whose `ggml-alloc.c` is **byte-identical at every one of the 18 rungs** (`git show <rung>:…` pairwise).  Reconcile each rung's changed-file set against the patch it replaces and treat a shrunk set as a defect until a decision row names the retirement — instrumented since r341 by `scripts/check-rung-file-sets.py` (gate 38, `patches/FILE-SET-RETIREMENTS.tsv`; `TODO` #358 retired).
2. **An undefined `GGML_CUDA_CC_*` name in `#if __CUDA_ARCH__ == …` reads as 0: the guard is silently false, the block compiles out with no warning, and only the target arch notices.**  Upstream renamed `GGML_CUDA_CC_DGX_SPARK` → `GGML_CUDA_CC_GB10` (both `1210`, `ggml/src/ggml-cuda/common.cuh`) between r325's fork point `4f9dfa0e3` and r328's base `919794500`.  Block 10's `mmvq-ksplit-body.inc` kept the old spelling, so its early weight-load prefetch compiled out on GB10 (`mmvq-ksplit-body.inc:169`, issue #345's second finding) — **inert on every HIP target**, which is why no gate can see it.  The check is a source audit: every `GGML_CUDA_CC_` token used in the tree must be `#define`d in `common.cuh`, and the grep must include `*.inc`.  Audited clean at r331 apart from this site (now `GGML_CUDA_CC_GB10`).  The same re-base pass also lost `ggml_cuda_should_fuse_rope_set_rows()`'s `GGML_CUDA_DISABLE_ROPE_SET_ROWS` kill switch (restored; a bisect knob, `DIAGNOSTIC.md` §7.3).

Record: `WORKLOG.md` 261121.010.

## r332 — per-block independent buildability is NOT a delivery property (the maintainer's decision 2026-11-21)

1. **The set is the artifact.**  `apply-all.sh` applies every block and ONE `all` build of the applied tip proves it (6-10 min cold, ~10 s warm).  A block is a LAYER on its predecessors — it owns its functionality but has no standalone build/apply guarantee.  The r2 rule ("every block commit builds the `all` target on its own") was retired after it cost **35-55 min per re-base and weeks of wall time over the project's life**: the per-rung configure alone is ~30 s x 18, the FA template-instance set recompiles per rung when a widely included header moves, and on a 16-core box a re-base ladder measured 31 min even fully warm.  What the rule was credited with, it did not cover: a block uncompilable **in the applied set** fails the set build (the only thing a consumer compiles), and a file a re-base silently dropped is invisible to *any* build — the file-set reconciliation's job (`TODO` #358, which would have caught r328's `ggml-alloc.c` loss).  The walker (`scripts/gate-per-block-build.sh`) is kept as a bisection tool (`--changed-from <previous release tip>`) and called by nothing in the release or per-push flows.  Cost: a regression that makes an intermediate tree uncompilable while the tip compiles is no longer detected by construction (the r305-r307 class); a bisect that needs it runs the walker on demand.

Record: `WORKLOG.md` 261121.011, `MANIFESTS.md` gate 5, `AGENTS.md` → *Build the fork*.

## r334 — an RDNA2-only change is INVISIBLE to this box's default build, and the narrow `RMS_NORM` is bit-identical by reduction order, not by luck (r382 blocks 05/08/10 → layers `0004`/`0007`/`0001`)

Contributor PR #338.

1. **`GPU_TARGETS=gfx1201` does not compile the RDNA2 device pass at all.**  `RDNA2` is `#define`d in `ggml-cuda/vendors/hip.h` from `__gfx1030__`, so `#if defined(RDNA2)` code is excluded from every gfx1201 code object — a normal `all` build proves nothing (it will accept a `#error` inside such a block).  A change there needs a second configure with `gfx1030` in the target list, and the gate is proved by putting a `#error` inside it and checking the two builds disagree (done for both `norm.cu`'s narrow branch and `mmvq-moe.cu`'s rows-abreast loop).
2. **The one-warp narrow `RMS_NORM` reproduces the wide launch's bits because `block_reduce`'s multi-warp path is a 5-step warp butterfly with `+0` in the upper lanes, not a pairwise tree over the warp sums.**  Warp `w`'s sum lands in lane `w`, lanes `n_warps..31` hold `+0`, so the butterfly over 32 lanes collapses to `(s0+s2)+(s1+s3)` — for 4 and for 8 warps (warps 4..7 are exactly `+0` at `ncols <= 128`, and adding `+0` is exact).  Any change to `block_reduce` or `warp_reduce_sum` breaks it; so does `fmaf(x, x, 0.0f)` instead of `x*x`, because contraction into the first butterfly add is part of the order.
3. **The RDNA2 FA tile caps were a workaround for `launch_fattn`'s `GGML_ASSERT(max_blocks_per_sm > 0)`, and that assert is only unreachable while the manual RDNA2 occupancy figure is non-zero.**  `launch_fattn` computes `4*waves_per_simd/waves_per_block` (integer division) and only replaces HIP's 0 when its own value is larger, so a kernel wide enough that `4*waves_per_simd < waves_per_block` still aborts.  The caps were removed on the contributor's full `FLASH_ATTN_EXT` suite; that suite, not the removal, is the fact.

Record: `WORKLOG.md` 261121.013, `archive/docs/patch-notes-history.md` (r382 blocks 05/08/10), `ENVIRONMENT.md` §7.4.

## r335 — a block's MOVED COPY of an upstream function can drift from its own fork point, and no build or gate here sees it: the next re-base reconciles it

1. Contributor PR #339.

**Block 10 (layer `0011`) splits the fusion dispatcher out of `ggml-cuda.cu` into `ggml-cuda-try-fuse.cu`, so the delivery carries a *copy* of `ggml_cuda_can_fuse`.**  Upstream `31953bcf7` ("ggml : add BF16 support to RMS_NORM (CPU, CUDA)", #32135) relaxed that matcher's `RMS_NORM` type checks **in the hub**, and the block's copy predates it, so on **r324-r327** a BF16 `RMS_NORM` + `MUL` graph hit `GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32)` — an abort on **every** HIP/CUDA device — while each release's own base accepted an F32 or BF16 norm.  The block's *removal* hunk in `ggml-cuda.cu` kept applying across re-cuts, so nothing flagged it, and every gate here is blind (no RDNA2/`gfx1030` device; text arms use F32 norms; reachable on any device only from a BF16-norm graph).  Consequences: (1) **a default-set defect can be introduced by an upstream commit between re-bases and removed by the next with no patch at all** — re-run a repro on the current release before cutting a fix, and name the release revision; (2) for each region a block *moved* rather than edited, diff the block's copy against `git show <base>:<upstream-file>` and treat a difference as a defect until a decision row explains it.  On r334 the `RMS_NORM + MUL (+ ADD)` branch and the `RMS_NORM + SCALE` arm are byte-identical (2944 bytes) to `919794500:ggml/src/ggml-cuda/ggml-cuda.cu`, `RMS_NORM + MUL + ROPE` is F32-only on both, and `test-backend-ops -o RMS_NORM_MUL_ADD` reads 124/124 with the BF16 and BF16-residual arms passing (gfx1201).

Record: `WORKLOG.md` 261121.014, `archive/work/can-fuse-bf16-rms-norm-r324/`.

## r336 — the `ROCBLAS_USE_HIPBLASLT=0` pin is nearly free on qwen4exp because BF16 dense GEMMs are MMB's, and a *version* gate would be the wrong switch

Contributor PR #340.

Facts, all gfx1201 / ROCm 10.1 / 2-GPU `-sm tensor` / Flash-Next GSQ IQ3_S (host experts `-ncmoe 47 -lme 47`):

1. **The gate is the user's pin, not a ROCm version.**  `mmb_hipblaslt_off()` reads `ROCBLAS_USE_HIPBLASLT` and the arch default is an RDNA4 field gated on it, so with hipBLASLt enabled the census is **0** BF16 dense launches and the default path is bit-identical (prefill-logit `-0.000000 / 100.000 %`, identical greedy text on the 4B 3-GPU arm (`7e6229b260f6`) and Flash-Next (`c75182eb1697`)).  With the pin, 80+ launches (the log caps at 80) and `GGML_CUDA_MMB_BF16_DENSE=0` returns to 0.  The pin is only *needed* below `c50ea60130f` (hipBLASLt 1.5 = ROCm 10.2), so a version check would remove the win from a 10.2 user who pinned for another reason (a hipBLASLt OOM at tight slab headroom, `runme`'s documented workaround) and give a sub-10.2 user who did not pin nothing.  Limitation: a box where hipBLASLt is *absent* (rocBLAS falls back with the variable unset) is not detected; `GGML_CUDA_MMB_BF16_DENSE=1` is the escape hatch.
2. **The pin's prefill cost drops 13-23 % → 1-4 %**: 1691 → **2196 t/s (+29.9 %)** on a 5.2k-token prompt, above the hipBLASLt-enabled arm's 2027; decode flat (55.2/55.9 → 55.0/56.1 t/s at `-n 128`).
3. **The change is provably prefill-only**: the W=1..8 width probe on the same pinned model reads `width_purity=PASS (worst maxdiff 0)` on flat and boundary arms and every per-width `row0/row1` hash is identical to the base build.  A BF16 dense path with a 33-token floor cannot reach the decode band.
4. **Three of its four pieces are bit-identical by construction**: `SMALL_TILE` (geometry only, K sum order unchanged), `PRODUCER_BF16` (RNE copy == the conversion it replaces) and `HC16=1` (the reverted slot write) each read **0.000000 / 100.000 %** on the pinned prefill-logit point; `TINY_BF16_XH` alone moves numerics (**0.014143 / 96.402 %** against the F32-read arm) because reading the activation's bf16 copy rounds it — the one piece judged at logit level.
5. **The pinned-mode family switch is smaller than the library gap it sits inside**: pinned-vs-r334-pinned **0.013781 / 96.427 %**, while r334's own default-vs-pinned pair is **0.015033 / 96.24 %** and r336's is **0.014772 / 96.41 %** — the pinned arm moves marginally *towards* the default.  A pinned base needs one re-record on landing, never a cross-release hash identity claim (`GREEDY-PURITY.md` §44 addendum).
6. **The hc gate's BF16 side copy was dead on RDNA4 and 84 MB per call** (`2*T*10240` at `T 4096`): its readers only take it where a graph marks the output BF16-only and every marking pass is `GGML_CUDA_CC_IS_RDNA3_5`-gated, so `hc16` off on RDNA4 is output-neutral (`HC16=1` A/B 0.000000 / 100.000 %) and worth **+0.4 %** prefill with hipBLASLt **on** (2594 → 2604 t/s, 3 reps) — the only part a consumer gets by default.
7. **The same facts hold on ROCm 10.2, with a larger effect**: both builds remade against `/opt/rocm-10.2.0-gfx120X`, 10.2-vs-10.2 gives the same coherence hash as 10.1 (`7e6229b260f6`), prefill-logit **-0.000000 / 100.000 %**, the same census `0/80/0/0`, and pinned prefill **+33.3 %** (1553/1662/1648 → 2146/2169/2164 t/s) against +29.9 % on 10.1.  **A fresh-start arm on the two shapes §44 names is now vacuous by construction**, because `mmf32` (§47) claims the `m <= 256` F32 GDN `ssm_alpha`/`ssm_beta` and router shapes — measured 10/10 and 6/6 one class on **both** ROCm lines with hipBLASLt enabled ("no spread", i.e. no evidence about the library; `TODO` #362 keeps the arm map).

Record: `WORKLOG.md` 261121.015, `benchmarks/2026-11-21-mmb-bf16-pinned.md`, `archive/work/mmb-bf16-pinned-r325/`, `ENVIRONMENT.md` §10.2, `archive/docs/patch-notes-history.md` (r382 block 06).

## r337 — a tier's own hole set is not the only way its master can be mapping-backed: an arm REFUSED a plan still has to declare its holes (r382 block 15 → layer `0015`)

GitHub issue #347.

**Since r294 the host experts' master is the read-only model mapping whenever the tier has holes (`host_expert_master_mapped()`), and `--load-mode` has no say.**  The APU GTT **arena** arm is the counter-example: it records `host_experts_store_arena` and deliberately leaves `host_experts_plan_done` false (it has no pinned tier to balance, so `-lme`'s hole set is not its plan), so the predicate read "not mapped" and `llama-model.cpp` allocated a **pageable full copy of the whole expert set**, on every `--load-mode`, from r294 to r336.  Numbers (gfx1151 `halo`, 35B-A3B Q4_K_M, `-lme 4`, 18 662.5 MiB expert set): one `ROCm_HostMap` buffer of **18 662.00 MiB** and peak `RssAnon` **23 649 MiB** before, per-range host-pointer buffers over the mapping (176/144 MiB) and **4 987 MiB** after — text identical (`627b2ebd7792`) either way; the reporter's Flash-Next set (40 925.6 MiB, `-lme 28`) was a **46 800 MiB** copy on a 780M.

1. **A predicate answering "is this tier mapping-backed" must be satisfied by EVERY arm that keeps tensors in the mapping**, including one with no plan; the arena now records its tables in `host_experts_holes` and the predicate accepts `host_experts_store_arena` as a hole source, so there is still exactly one decision.
2. **An `mlock` must not pin a tier's fill source** (`TODO` #333's rule) — the arena's holes are `host_expert_is_hole()`s too, so `--load-mode mlock|mmap+mlock` skips them and counts the bytes instead of sweeping the whole set.
3. **`use_mmap` is not a storage decision, and neither is a plan.**  r294's rule was "the load mode does not decide where the master lives"; its twin is that the master predicate is keyed on the TIER, and the arena tier's forced mapping was necessary but never sufficient (the arm's own comment claimed the copy was avoided; it was not).
4. **The tier's census must not name the other tier**: on the arena the pageable-master line said "pool-backed `--host-experts pool`" and a `host pool PLACEMENT reads` line printed where the preflight says the pool does not apply.  Both now say the arena / stay silent.

Gates: `gate-uma-experts.sh` **49/0** (12 arms one text, `pfverify` spans still equal to the mapping, the `>RAM` arm 85 861.7 MiB / 2 919 evictions), `gate-prefill-server-slots.sh` **3/3** (159 in-place calls at `LME=85`; also 120 at `LME=60 -ub 512`), prefill-logit **-0.000000 / 100.000 %** on the arena arm and **0.000000 / 99.990 %** on the default point (bases from the pre-fix build, same ROCm line), coherence 4B `7e6229b260f6`.  The discrete host pool is unaffected (an `IGPU`-only flag).  The slots gate at a tight budget: its `ip` arm fails as "the scenario did not exercise the change" because the in-place admission's bound is `|used| <= slots` and a ~3548-token ubatch routes nearly every expert (`LME=60` default ubatch = 564 declines / 0 calls against 120 calls at `-ub 512`), so `LME=85` is the arm to run.

Record: `WORKLOG.md` 261121.016, `archive/docs/patch-notes-history.md` (r382 block 15).

## r338 — an FFN split granularity is a reduction order; the delivery default stays at `lcm(blck_size,128)` and the even split is opt-in (r382 block 09 → layer `0008`, contributor PR #342)

**`-sm tensor` splits an FFN tensor at `lcm(blck_size, 128)`, and at 2 devices that floors a 640-wide expert set's share from 320 to 256 (256/384).**  Lowering to `lcm(blck_size, 64)` when the size divides evenly gives 320/320 and measured **+7 % `draft-mtp` decode / +4 % prefill** on 2-device Flash-Next; it is `-of tp-ffn-even` (`LLAMA_TP_FFN_EVEN=1`), **default OFF**.

1. **The granularity is the grouping, so it is a reduction-order change and must be judged as one.**  On the 2-device Flash-Next point it reads mean KLD **0.013963 / 96.467 %** against the recorded base — 2.8x the prefill-logit limit — but the same point's `-ub 4096` vs `-ub 3840` reordering control reads **0.015248 / 96.516 %** and moves base PPL +1.21 % against the change's +0.59 %.  A reordering, not an approximate path; still far above "rounding level", so it is opt-in (`GREEDY-PURITY.md` §104).
2. **The 64 floor is MMB's, not a preference.**  `mmb_supported_mm`/`_mmid` decline `K % 64 != 0`, so a lower floor would silently drop MMB on the down projection.  At the *affected* MoE shapes MMB is not on the down (`routed=0`; the census shows only the F32 routers), so the floor currently protects dense shapes.
3. **The reach is arithmetic and must be enumerated.**  On this box it fires for every Flash-Next quant and its MTP drafts at **2** devices, `gpt-oss-20B-MXFP4_MOE` at **3**, and gemma-4-26B-A4B / Inkling-2-Mini at 3-4.  It is **inert** for every 3-GPU shape the delivery validates (35B-A3B 512-wide, 27B 17408-wide, 4B/9B/122B, DeepSeek-V4, Gemma4 12B/31B/E4B) and for Flash-Next at 3 and 4 devices (640 % 3 != 0; 160 % 64 != 0).
4. **The tag layer is the discoverable spelling of an env-only switch.**  `-of <tag>` sets the switch the feature already reads; the table in `common/common.cpp` is the single place a tag exists, and giving a feature a real option later means deleting its row.  A tag ENABLES only — there is no "off" form, because every tag's feature is off by default — and `LLAMA_ARG_OPTIONAL_FEATURES` is the arg's own env form.
5. **A default run must remain bit-identical, and that is the gate.**  After promotion the prefill-logit point reads **-0.000000 / 100.000 %** and the 2-device greedy text is unchanged (`c420dfe04c42`).  The enabled arm's text is a *separate* per-device-count reference (`cbdb63954bbb`), never a both-arms-equal claim.
6. **The generated docs are owed by the block that adds the option, and land in the last official block that touches `common/arg.cpp` (block 16), never in `0300`.**  `scripts/check-gen-docs.sh` is the check (r329).

Record: `WORKLOG.md` 261121.017; `benchmarks/2026-11-21-ffn-even-split.md`; `scripts/gate-ffn-even-split.sh` (`MANIFESTS.md` gate 37); `GREEDY-PURITY.md` §104; `ENVIRONMENT.md` §4.1.

## r339 — the hc mixer's band kernels: a per-token grid is redundant work, and the emulated butterfly is a fixed expression (r382 block 11 → layer `0010`, contributor PR #344)

**The Q8_0 `GGML_OP_HC_MIX` (`hc_mix_q8`) is a decode/verify-band op (`nt <= 8`), and two of its three kernels re-derived per token what the band shares.**  `hc_mix_down_dots` ran one block per `(row, token)`, re-reading the whole 3.5 MB `w_down` once per token; `hc_mix_up_collapse_q8` emulated eight reference blocks per fused block, holding 16 KB of LDS partials and running a butterfly per `(warp, token, row)` for a sum with only two non-zero terms.  Restructured (`hc_mix_down_dots_mt<NT>`, `hc_mix_up_collapse_q8_rows<NT>`), the op reads **33.1 → 21.6 us/run at `nt 4`** and the output is **bit-identical**.  Both default-on, kill switches `GGML_CUDA_HC_DOWN_MT=0` / `GGML_CUDA_HC_UP_ROWS=0`.

1. **A band op may serve the band from one weight read; the reduction order must be preserved, not the grid.**  In the multi-token down kernel the per-token item order, dp4a dot, warp butterfly and fixed-order sum of the 8 warp partials are the per-token kernel's, so `lo`/`inject`/`y_v` are unchanged.  The F32 inject rows keep one block per `(row, token)`: they read a whole `hc_dim` row (~10x a down row) and a token loop would set the kernel's tail.
2. **A completion counter's SCOPE follows what it guards, not its previous allocation.**  The `v = silu(lo/hc)` quantize needs all 32 rows of a q8_1 group; with one block serving every token it can count per GROUP instead of per `(token, group)`, because each block writes `lo` for every token before incrementing, so the 32nd increment implies all NT groups are complete.  `y_v` stays bit-identical, and the per-stream persistent counters still reset in the completing block.
3. **An emulated reference reduction is a fixed expression, and deriving it is cheaper than running it.**  In the reference (rpb 16, vdr 2, lane `4*g + p`, items `8*warp + g + 64*m`) a row's 10 items fall in **exactly two** 8-item chunks — one warp's partial each; every other lane contributes `+0.0`.  The gate is the xor-16/8/4 tree over `g` then the xor 2/1 tree over `p`, per chunk, then their sum, and only the `4x32` gates per token need LDS.  A `static_assert` pins the geometry (`vdr == 2`, 4 lanes/item): a future dense VDR must revisit this kernel rather than mis-index it.
4. **`GGML_CUDA_HC_UP_FUSE` is subordinate to the rows kernel.**  With `HC_UP_ROWS` on (default) the sub-block count is not read — the rows kernel is one 512-thread shape — so `HC_UP_FUSE=2/3` no longer changes the launch; `HC_UP_FUSE=0` (two-launch path) is unaffected.  A knob a newer default shadows must say so where it is documented.
5. **A 32-bit shuffle mask is not a portable mask.**  The submission's five `__shfl*_sync(0xFFFFFFFF, ...)` calls are a HARD build error against HIP's `amd_warp_sync_functions.h` (`sizeof(MaskT) == 8`) on ROCm 10.1, 10.2 **and** 7.14 — the delivery's `ggml_cuda_shfl()`/`ggml_cuda_shfl_xor()` wrappers (64-bit full mask, same lane moves as DPP-XOR) are the only sanctioned form.  "Measured on ROCm 10.1" is a claim about a build; check that the build exists.
6. **The instrument is the perf table plus the acceptance census, not an end-to-end t/s on a host-expert shape.**  This box has no fully-resident Q8_0-hc qwen4exp config (the only two are 106/130 GB), so `tg128` reads **+2.3 %** against the op's real win; the four-axis `draft-mtp` acceptance is identical to the digit (0.96652 / 0.36678 / 0.63463 / 0.78675 with equal totals and mean lengths) while generation moves +3.7 to +6.3 %.

Record: `WORKLOG.md` 261121.018; `benchmarks/2026-11-21-hc-mix-band-kernels.md`; `ENVIRONMENT.md` §7.7; `archive/work/hc-mix-q8/pr344/` (the submission verbatim, mask fix marked).

## r340 — the fusion-alias gate's text oracle, and the hipBLASLt candidate container (tooling + toolchain, no patch change)

1. **A fused launch and its unfused chain are one kernel SET only while nothing else selects between them.**  The issue-#287 gate asserted `fused == GGML_CUDA_DISABLE_FUSION=1` text at `-ub 14` and held from r239 to r323; at the r328 base the **unfused chain** moved (194 chars `dfe59c9c5257`) while the fused arm kept the r239 anchor (193 `3fab4da87774`).  Cause: the chain's per-op `MUL_MAT_ID` is placed and partitioned under block 09's host-offload relaxation (issue #323, `GGML_MOE_HOST_OFFLOAD`, ON since r307): `GGML_SCHED_DEBUG=2 -lv 5` counts **958 splits** with it and **1443** without; `GGML_MOE_HOST_OFFLOAD=0` reproduces the anchor in the chain 3/3.  `GGML_OP_OFFLOAD_MIN_BATCH=1` and `=999` both read the *chain* text, so it is the partitioning's kernel-set choice, not CPU-vs-GPU.  The divergence is rounding level — mean KLD **0.000002** / same-top-p **100.000 %** (0.000008 with the gate's pins) — one near-tie at the end of a 40-token run, so a text hash is the wrong instrument: the oracle is the KLD and the exact-bytes claim belongs to the fused arm's own anchor.  The same-kernel `-ub 8` reordering control reads **0.003746 / 93.701 %**, which makes 0.001 / 99.9 % a decidable limit.
2. **hipBLASLt 1.5 has no per-start solution choice on the shapes we reach, and the delivery barely reaches hipBLASLt at all.**  With `HIPBLASLT_LOG_LEVEL=4 HIPBLASLT_LOG_MASK=1` (`HIPBLASLT_LOG_MASK=160` of the 2026-10-21 record emits nothing today): ROCm 10.1.0 (1.4.1) offers **18 candidates** per call for the F32 GDN `ssm` shape (`140215, 140219, 140218 …`, tag `Equal`, one `getAllSolutions sol-idx` line each), while ROCm 10.2.0 (1.5.0) offers **exactly one** (`getBestSolutions(): sol-idx = 138457`, tag `Others`, no list) in 320/320 calls over 8 starts.  Meanwhile the delivery default (block 06's `mmf32` claiming the F32 router/GDN shapes, block 10's GDN epilogue fusion removing the per-layer `ssm` GEMMs) dispatches **0** hipBLASLt GEMMs on a 35B-A3B prefill and 40 with `GGML_CUDA_MMF32=0`.  Consequence: §44's pin is *not needed* on 10.2 for these shape classes, stays a valid control on <= 10.1, and can be retired only on a line whose candidate list has been measured (`scripts/check-hipblaslt-lottery.sh`); an arm that reads one logits class says nothing — 68 starts on 10.1 and 52 on 10.2 across five arms read one class each, including a gemma4 F32 router arm and two BF16 dense prefill arms.

Record: `WORKLOG.md` 261121.020 (the gate oracle) and 261121.021 (the lottery + validated lines); `GREEDY-PURITY.md` §44 addendum (r340); `BASELINE.md` (*Validated ROCm lines*); `MANIFESTS.md` gate 25.

## r341 — the re-base file-set reconciliation: a shrunk rung is caught by comparing ITEM SETS, not by a build, and the noisy leg is the symbol, not the line count

`TODO` #358 retired.  `scripts/check-rung-file-sets.py`, wired into `validate-set.sh` (check 9) and `validate-gpu.sh` (step 1b); `MANIFESTS.md` gate 38; decision rows in `patches/FILE-SET-RETIREMENTS.tsv`.

1. **The instrument is the item set, and the comparison is against the PREVIOUS RELEASE, not the fork.**  Each block reduces to five item kinds — files it touches with added-line counts, `#define` names it adds, env names it reads (`getenv("NAME")`), long options it adds to `common/arg.cpp`, and the block itself — compared with the same block of the release being replaced.  Restoring from the tree is the other direction and does not work: the r331 restore started from "the old chain's file" and *proved* it byte-for-byte, which is only possible because the old patch still existed.  The old side defaults to the newest `v*` tag before `HEAD` (`--old` overrides); a **shallow clone skips loudly** — hosted tier-1 has no tags, tier 2 (full clone, `radiance`) and the release flow run it for real, and a full clone with no resolvable tag is a FAIL.
2. **The file leg alone is not enough, and the r328 incident says why in three parts.**  `ggml/src/ggml-alloc.c` went 275 → 155 added lines across the set (block 00's 120 gone, blocks 09/10/12 unchanged), so "file touched by the old set and by no new block" misses it.  What fires is the **block-level** file drop combined with a set total that did not grow (SHRUNK), and independently `LOSS` on `GGML_GLU_INPLACE`, the env switch the lost half defines.  The same two legs catch the second r331 finding (a lost `GGML_CUDA_DISABLE_ROPE_SET_ROWS` inside a file the block still edits) — a build, the op suites and every text arm are blind because the switch is presence-only at the call site.  The third (renamed `GGML_CUDA_CC_DGX_SPARK`) is a *decision* row, not a loss.
3. **The line-count leg is calibrated, and 50 % is not a guess: 70 consecutive release transitions, two firings.**  r263..r339 (every adjacent tagged pair): `0 unexplained` on **68**; the exceptions are r325->r328 (the real defect: 3 LOSS + 5 SHRUNK, i.e. the three r331 findings plus the block-12 -> block-16 server move and the D1 `mmf.cu`/`mmf.cuh` retirement) and r287->r288 (the block re-org: 2 blocks renumbered, a documented decision).  A per-block-file drop of `--shrink-pct` (default 50) counts only when the *set's* total for that file did not grow, so a hunk that merely moved blocks is `MOVED`/INFO and never fails; the `mmid.cu 204 -> 100` re-cut lands exactly on the boundary and is a review item.
4. **A decision row is scoped to the transition that made it.**  A row names the `from-release` it was decided against and applies only while comparing against that release, so it cannot suppress a later release's finding by (block, kind, item) coincidence; rows from another transition are counted and printed, never silently ignored.  `patches/FILE-SET-RETIREMENTS.tsv` is a **live ledger**; the durable record is the `WORKLOG.md` entry.
5. **A chain is the DEFAULT blocks only.**  `--new-chain <repo> --new-base <sha>` reads the block chain out of a llama.cpp checkout (block number from each commit's `rdna-boosts: block NNNN:` subject, `block 00`..`block 16` and `block 0300` normalising to the four-digit prefix).  After porting a rung, `--rung NNNN` reconciles that rung alone; optional `01xx` artifacts are dropped from the comparison rather than reported as GONE by construction.  Reconciling the fork's own `rdna-boosts` branch against the release tag it was cut from reads **0 findings, every per-block added-line count equal** — an absolute oracle for "the branch and the patch set are the same set", which the tree hash already gives and this now gives per block.

Record: `WORKLOG.md` 261121.022; `MANIFESTS.md` gate 38; `scripts/README.md`; `patches/FILE-SET-RETIREMENTS.tsv`.
## r342 — a `#if defined(SYSTEM_MACRO)` guard silently compiles a feature out, and a NEED that MOVES to a new file is invisible to every per-file diff (issue #348)

**The defect.**  `server_prompt_cache::take()` moved to `tools/server/server-slot-sched.cpp` at the r328 re-base.  Its huge-page branch was guarded by `#if defined(__linux__) && defined(MADV_HUGEPAGE)`, and `#include <sys/mman.h>` stayed behind in `server-task.cpp`, where the function used to live.  `MADV_HUGEPAGE` was therefore undefined in the new file, the branch dropped out of every Linux build **with no diagnostic**, and `LLAMA_SERVER_CACHE_HUGEPAGE` (default on, PR #248) did nothing from r328 to r339: a 64 MiB+ prompt-cache state buffer went back to 4 KiB zero filling.  The only detector was `nm -D --undefined-only libllama-server-impl.so | grep madvise`, and only a reporter ran it (issue #348).

1. **A guard on a system macro is the trap, not the safety.**  `defined(MADV_HUGEPAGE)` reads as "is the header here?", but the answer is silently "no" when the include is missing, and a missing `#if` branch is not a build error.  **Rule: guard the OS (`#if defined(__linux__)`), never the macro a system header declares** — a lost include then becomes a compile error.
2. **A need that MOVES is invisible to a per-file diff.**  `check-rung-file-sets.py` (gate 38) reconciles files, `#define`s, env vars and options: the include was still present, in the file the code had LEFT.  Nothing about the *inventory* changed.
3. **A build cannot see it** (the branch is not compiled) and **a text/logit gate cannot either** (the surviving path is correct, just slower).  Only a mechanism census or an import survey exposes it.

**The instrument.**  `scripts/check-system-headers.py` (check 10 of `validate-set.sh`): a table of symbol → declaring header plus the macro families (`MADV_*`, `MAP_*`, `POSIX_MADV_*`, `O_DIRECT`, ...), each checked against the file's **include closure** (project headers followed transitively), plus the guard rule above.  Scope matches `check-windows-portability.sh`: a file the delivery adds is judged whole, an edited upstream file on the lines it inserts (upstream has module-local `mmap()` and string literals full of `O_DIRECT`).  Negative control: the r339 tree reports exactly the two `server-slot-sched.cpp` sites, the fixed tree none.

**The same re-base dropped a second thing of the same shape (fixed at r342).**  Block 02's `throw` rejecting `draft-mtp` + `draft-mtp-adaptive` (one impl class, one `ctx_dft`, so two impls advance the same draft context twice) vanished at r328 too: it was a statement inside a re-expressed hunk — not a file, `#define`, env var or option — and a missing `throw` builds and runs.  **Rule: a behaviour that guards a configuration must be TESTED, not grepped** — `tests/test-spec-type-exclusion.cpp` asserts the pair throws, each type alone does not, and the neighbouring DFlash-family rule still throws (no model needed: the rejection precedes every context use).  A scan of the whole r327 → r339 transition (delivery-owned identifiers, then delivery-owned lines against the new base) found nothing else beyond that pair and the known r331 items.

**Numbers (gfx1201, dense 4B Q8_0, `-c 32768 -np 2 --cache-ram 4096`, five ~11K-token prompts so the unified KV evicts a ~0.9 GiB slot state).**  `madvise@GLIBC_2.2.5` present in `libllama-server-impl.so` (absent on r339); `AnonHugePages` from `/proc/<pid>/smaps_rollup` **1 142 784 kB** at the default and **0 kB** with `LLAMA_SERVER_CACHE_HUGEPAGE=0`; whole-slot saves **20.74 / 20.78 / 21.46 ms** against **54.23 / 52.78 / 49.65 ms** (-61 %).  The r173 numbers (3.47 GiB alloc+zero 470 → 125 ms; a 100K-token save 828.1 → 497.0 ms) still stand.  A MoE host-expert shape cannot isolate this measurement: its `AnonHugePages` is ~48 GiB from the block 09/15 pool.

Record: `WORKLOG.md` 261122.001; `MANIFESTS.md` gate 10 / block 02 + block 12 rows; `ENVIRONMENT.md`; `archive/docs/patch-notes-history.md` (r382 blocks 02 and 12).

## r343 — the slab headroom is sized for allocations made AFTER the slab extends, and a second context's graph is the big one

1. **Fact.**  `GGML_CUDA_SLAB_HEADROOM_MIB`'s default is `1408 + 128 x n_gpu` MiB (1536 / 1664 / 1792 on 1 / 2 / 3 GPUs), raised from `1152 + 128 x n_gpu` (1280 / 1408 / 1536) so **one GPU now gets the value that used to be the 3-GPU one**.  The headroom is the steady-state free VRAM the `slab_extend` reclaim leaves outside the slab, drawn on by *every allocation made after the extension* — including one that cannot be redirected and is not a prefill transient.

**Why it moved, measured.**  A **second context's graph** comes up mid-run (a draft context; the two-arm server's decode arm) and its reserve is a single large allocation.  The 2-row decode graph asks for **741.48 MiB in ONE allocation**; at 1280 it failed with `ggml_cuda_device_malloc: 741.48 MiB allocation failed ... the movable-boundary slab holds the VRAM; the arena cannot yield physical back to the driver` → `failed to reserve graph buffers` → `ret = -2`, on the *first 2-row step* (a 1-row decode step had run for 5.5 s immediately before), while `GGML_CUDA_SLAB_HEADROOM_MIB=1536` ran the identical shape with zero OOMs.  So r206's sizing (T = a prefill transient, ~300 MiB + one hipBLASLt workspace) is not the right T for this class.

**Cost, measured.**  The slab leaves 256 MiB more outside, so its arena is 256 MiB smaller — always: `size(VA)` 28.12 → 27.88 GiB, arena 27904 → 27648 MiB on a `-c 8192` shape.  Downstream cost depends on what bounds the expert cache.  On the campaign's product shape (35B-A3B Q4_K_M, `-ncmoe 40 -lme auto`, `MOE_EXPERT_CACHE_MIB=5000`, `-c 16384 -b 2048 -ub 512`) it was **free**: expert-cache arena 4957.1 MiB, `h` 0.7159, fills 17738 and evictions 9578 **identical** at 1280 and 1536, decode flat (51.12 vs 51.36 t/s) — the withheld MiB came out of the slab's unclaimed reserve.  Where the arena bounds the cache, r206's ~1 pt of hit rate per GiB held back applies.  It also makes the slab **decline** on a card packed to the edge slightly more likely — the documented r206 trade.  **No cold-shape text oracle exists for this default**: `-c 8192` greedy text read 3 distinct hashes in 3 cold runs *of the same arm* (and text follows arena placement, `GREEDY-PURITY.md` §89, whenever residency changes), so a 2-arm text comparison on a cold short-prompt shape is vacuous — use a warm oracle.

**Rule.**  When sizing anything that must fit *after* the slab has extended, size for the widest allocation that can appear then (a second/third context's graph reserve, per active-slot width), not for the widest prefill transient.  A `ret = -2` from `llama_process` on the first step that changes a context's batch WIDTH is this class; raising `GGML_CUDA_SLAB_HEADROOM_MIB` is the lever that does not cost arena on a budgeted shape.

Record: `WORKLOG.md` 261122.005; `ENVIRONMENT.md` §1.3; `archive/work/prefill-decode-arms/RESULTS-2026-11-22.md` pass 5 §4.

## r344 — on an APU GTT **arena**, the read transport is the page-cache decision, `dio` keeps the mapping, and the warning that should have named it never fired (r382 block 15 → layer `0015`, issue #347 follow-up)

1. **`--load-mode` pins the ARENA's read transport like any host tier** (`src/llama-model-loader.cpp:1745-1779`, `moe-expert-cache.cu:2626-2706`): `mmap` / `mmap+mlock` / `mlock` => `POOL_TR_MAP`, **pinned, no monitor**.  Every arena miss is then a `memcpy` out of the pageable model mapping, so expert pages enter the page cache as **MAPPED** pages; on a box whose page cache cannot hold the set (a cgroup `memory.max`, a >RAM model) that cache is the only elastic tier and it churns.  Measured (gfx1151, ROCm 10.2, GSQ-IQ3_XXS 40 925.6 MiB set, `-lme 24`, `MemoryMax=44G`, no swap, cold cache, 5 298-token prompt + 64 greedy tokens): `mmap` 216.7 t/s prefill / 9.7 t/s decode, 17.4 GiB mapped GGUF, 16.54 M refaults, 8 772 major faults; `buffered` 265.4 / 18.6, 0.7 GiB, 4.04 M, 152; `auto` (forced map start) 255.4 / 18.0, 3.4 GiB, 5.53 M; `dio` 205.6 / 15.7, 0.9 GiB, **0** refaults.  `-lme 28`: `buffered` 314.6 / 21.5, `dio` 291.8 / 20.4.  The census names the fill cost: `direct slot fills ... 4 668 MiB/s` (buffered) against `per-expert mapping reads (bounce) ... 1 482 MiB/s` (map) and `per-expert storage reads (bounce) ... 1.93 GiB/s` (dio); the prefill span stream is 6.9 GiB/s buffered against 3.65 GiB/s O_DIRECT.
2. **`dio` does NOT drop the mapping on the ARENA arm.**  `plan_gtt_expert_store()` force-maps the model as the arena's fill master (`use_mmap = true`, with a WARN), whatever the load mode, so `--lazy-mode on` still serves the PLE from the mapping and `anon` stays arena + ~0.2 GiB.  The mapping is forced only in the **arena** arm; on the **placement** arm (budget covers the set) `dio` still means no mapping, and the lazy PLE would become resident.  Do not generalise the one to the other.
3. **The `buffered` vs `dio` order is the DRIVE's O_DIRECT latency, not a universal rule.**  On this box's Crucial T500 `buffered` wins at 24 GiB (+29 % prefill, +18 % gen) and 28 GiB (+7.8 %, +5.4 %); at a 36 GiB cap they tie on generation (15.7 both) and `buffered` is +7 % prefill.  `dio` removes every file-page refault, so its window is a tight page-cache budget or a controller with low O_DIRECT latency (the maintainer's SN850X finding); `buffered`'s window is a drive where deep buffered reads and the direct slot fill are much faster.  All three transports read the same text (`96533be7cb80`), and text is not a transport oracle.
4. **The pinned-transport memory-tight warning never covered the arena.**  It required `planned_pool > 0`, and the arena has no host pool, so the one shape it exists for ran silently.  It now also fires for `g_gtt_arena && transport == map`, names the budget and the per-device set, and points at `buffered`/`auto`.  `gate-uma-experts.sh` grew `mapwarn` (must fire) and `bufferedwarn` (must not) and asserts each arm's named transport; 54/0 with every text arm still `4f29f1e4a4d6`.

Record: `WORKLOG.md` 261122.004; `ENVIRONMENT.md` §20; `archive/docs/patch-notes-history.md` (r382 block 15); issue #347 follow-up.

## r345 (2026-11-22, `WORKLOG.md` 261122.005) — the MoE gather's `n_split` cost the ROUTING SCAN, not the copy shape: one used-expert bitmap makes a deep split the best arm at both residency extremes (r382 block 09 → layer `0008`, issue #350)

1. **`moe_cache_gather_kernel`'s parallelism is `n_experts * n_split`, and its per-block USED TEST was `O(n_used * n_tok)` — the same routing scan duplicated up to `n_experts * n_split` times.**  Copies shrink with `n_split`; scans do not, so the terms move opposite ways as residency falls.  Measured 1 x R9700, gfx1201, `-b 2048 -ub 2048`, the reporter's shape (Flash-Next IQ3_XXS, 512 experts/table, arena 21881.8 MiB of 40012.5 MiB host experts = **54.7 % residency**, `-ncmoe 47 -lme mirror`, 17 624-token prompt): `n_split` 32 reads **1671.7 t/s** against **1719.3** at 4 and **1727.0** at 8 — the shipped r325 default was the worst arm (issue #350's ~19 % on Windows, 2.8 % here).  One bitmap pass (`moe_cache_gather_mask_kernel`, per-block shared-memory bitmap + one atomic per WORD; a global atomic per id measured 0.11 ms/call) makes 32 the BEST arm: **1741.0** (+4.1 % over the shipped default), and on the released tree with no knobs **+3.6 to +4.4 %** across two 3-pair sets (1669.4/1668.3/1674.5 → 1740.8/1730.4/1720.2 and 1676.5 → 1748.5/1751.3).  At 84 % residency (35B-A3B Q8_0, 256 experts) 32 goes 3722.3 → **3777.6** (+1.5 %).
2. **The bitmap is a TEST replacement, not a copy change, and the text says so byte for byte.**  `172 chars sha=de61b9b1bed7` (low residency) and `206 chars sha=cf7f8b23f404` (high residency) are identical across bitmap on/off and `n_split` 4/32; `gate-prefill-logits.sh --ab "MOE_GATHER_MASK=0"` on the reporter's shape reads **-0.000000 / 100.000 % top-p**.  A gather change owes the fill-path gates (`gate-host-pool.sh` 58/58) and the exact-fallback KLD point, not a numerics apology.
3. **Gate the pass on the scan volume it replaces, not on the split alone.**  The condition is `n_experts * n_split * n_used * n_tok >= 1e8` ids, measured: 6.7e7 ids reads **-1.2 %** (512 experts at `n_split` 8) and **-2.3 %** (256 at 16) because the pass is then latency on the critical path, while 1.34e8 reads **+0.7 %** (512 at 16), **+1.5 %** (256 at 32) and **+4.1 %** (512 at 32).  `n_split` 4-8 stay exactly the pre-r345 path (so the documented A/B arms keep their numbers), and the decode/verify band is five orders of magnitude below the threshold (a 9..16 row verify is 2.1e6 ids), so no decode op pays a launch and no captured graph changes shape.
4. **A constant tuned on one residency is not a constant; find out which term it is buying.**  The bitmap turns `n_split` 64 at 84 % residency from **3412.6 t/s (-8 % against 16)** into **3817.8 (+12 % over that same arm)**, localising r325's gain to the SCAN.  Keep the constant at 32 (best at both extremes once the scan is gone) and `MOE_GATHER_MASK` as the kill switch.
5. **A lazily-allocated device buffer on a gather path must FAIL SOFT.**  `gather_mask_get` returns null on a failed `cudaMalloc` and the caller falls back to the scan, so a first use inside a graph capture is a slower call rather than a capture-time allocation.

Record: `WORKLOG.md` 261122.005, `benchmarks/2026-11-22-gather-bitmap.md`, `archive/docs/patch-notes-history.md` (r382 block 09), `ENVIRONMENT.md` §2 (`MOE_GATHER_MASK`, `MOE_GATHER_NSPLIT`), `GREEDY-PURITY.md` §104, issue #350.

## r346 (2026-11-22, `WORKLOG.md` 261122.027) — the two-arm server: a memory module that does not implement the shared view is SILENTLY blind, a second context's reserve must be DECLARED, and the pair's residency class is the arena's

Promoted the `prefill-decode-arms` campaign as the two-arm server (`--prefill-decode-arms`, `--prefill-decode-arms-mode off|on|auto`, **default OFF / opt-in only**).  It was official block 17 from r346 to r351 and is **withdrawn at r352**, frozen in `archive/work/prefill-decode-arms/artifact-r382/` (never applied; today's `0017` is the CLI/args layer).  The engineering facts:

1. **Every memory module must implement the shared view, or the pair is blind — the failure is SILENT GARBAGE, not an error.**  `create_memory()` gave the decode arm a shared view of the plain KV and the plain hybrid memory; `llama_memory_hybrid_idx` (qwen4exp: attention KV + recurrent state + lightning indexer KV) and `llama_kv_cache_iswa` (gemma4, sliding window) did not, while the server still printed `KV shared, one allocation owner`.  The decode arm then ran on an **empty** attention cache and an empty indexer cache, so an **82 615-token** request answered as if only its tail were present ("the model cannot see the files") and gemma4 emitted `COCOCOCO…` on **1, 2 and 3 GPUs**.  Both are one bug class, found twice (the second by the coverage matrix, not a gate).  The engine's `W create_memory: ... implements no shared view -- this context has its OWN cache` line existed and **nothing read it**; it is load-bearing now, and `mem_other_used` makes it impossible to lie.  A co-owner must be **forwarded to both children** of a composite memory (an iswa pair has one allocation owner PER cache, so the request-boundary handshake must ask both), and an existing **mirror** path (gemma4's assistant) must keep passing `other_coowner = false`.  After the fix: 30 shared layers in the log, `h-on` == `h-off`, content byte-identical to the single-context server.
2. **A second context's graph reserve must be DECLARED before the arena claims the space, and a PARTIAL declaration fails.**  The movable-boundary slab is created at load; the decode context's graph reserve arrives after it.  On a host-expert tier that made the arena refuse the second context (`the decode arm's step failed`, `SLAB_INIT ... aux=0`).  The reserve is now declared up front the same way an embedded MTP head's draft context declares its own, with **no KV term** (the pair shares one cache): a flat **3584 MiB** via `MOE_EXPERT_CACHE_AUX_RESERVE_MIB`, and a manually set `GGML_CUDA_SLAB_RESERVE_MIB` still wins.  Measured need for the *derived* form (follow-up, `TODO` #366): 1792 MiB Flash-Next, 9.52 MiB on the 4B.  *(Superseded in part by r350: the pair accepts a speculator, so the derivation charges the decode arm's reserve PLUS the draft context's — two separate late contexts — instead of keeping the larger.)*
3. **A BUDGETED arena puts both arms in one RESIDENCY CLASS; an `auto` arena does not.**  A text reference is per device count, per split **and per residency class** (§89): with `MOE_EXPERT_CACHE_MIB=13653` (40 GiB total) the expert cache's hit rate is **identical between arms** (`h` 0.9352 / 0.9352) and the pair's text equals the single context's; against an `auto` arena the two arms land in different classes and the comparison is not an oracle.  A host-tier text claim must name the budget; the maintainer's `-c 204800 --parallel 3` 3-GPU tensor shape passes there too.
4. **The indexer pool is laid out from CELLS and is PER CONTEXT, so a restore or handover must stale it.**  A checkpoint restore moves a sequence's attention cells behind the pair's derived indexer pool, so a `cache_prompt` repeat could not see the prefix it had just reused even after the shared view was fixed.  The handover re-derives it; a memory whose second cache MIRRORS the attention cells must also never be told to park the attention cache alone (block 12's r146 rule, restated because the pair reaches it).
5. **Default OFF is bit-identical, and the oracle is a REPRODUCTION of the previous release's record, not just an A/B.**  Flag off, both ROCm lines: prefill-logit KLD **0.000000 / 100.000 %** and the same `base_sha256` as the r343-era reference (`ce8bb26f…`), 4/4 shipped shapes byte-identical, and the MTP four-axis protocol reproduces the **r328 record's text hashes and acceptances exactly** (`218515b89b31`/`a87c4318b649`/`27d74f92ec5c`/`6fa43035b8d9`, acceptance `0.34306`/`0.96652`/`0.63593`/`0.73478`, q8_0 `3a70dd34be92`/`b29f3176fa31`/`45f5e6db9dc2`/`a87c4318b649`).  A block touching `create_memory()`, the KV allocator and the memory modules the *draft* context also uses owes all of that.
6. **The pair's own contract.**  Prefill/decode overlap costs **-21…-24 %** prefill (flat from `-ub 2048` up; `-ub 4096` is the sweet spot) to hold a decoder at 47-49 ms p50 / 64-78 ms p95 through a 2-5 s prefill where the single context stalls 300-880 ms; a `-sm tensor` hybrid state boundary took the **serialised** move (~74.6 ms, 112.57 MiB) because a meta-aware device copy was a follow-up (**superseded by r347**: a 1.4-1.9 ms device copy); a co-batched two-slot pair is **stress only, never a text oracle** (§63); `-ib` and `LLAMA_SERVER_PREFILL_DUTY` are **deprecated and inert** on this path; and the pair refuses `--spec-type` (**superseded by r350**), so speculative decoding with the arms was a separate campaign.

Record: `WORKLOG.md` 261122.027, `archive/docs/patch-notes-history.md` (r382 block 17), `ENVIRONMENT.md` §23, `archive/work/prefill-decode-arms/` (`RESULTS-2026-11-22.md` passes 2-18), `MANIFESTS.md` block-17 row.

## r347 (2026-11-22, `WORKLOG.md` 261122.036) — the two-arm server becomes SAFE to run: five structures it shares from two threads, a reserve it creates TWICE, and a state handover the Meta buffer can finally copy

The two-arm server's amendment (same block, no new block, no renumbering).  `TODO` #373, #365 and #366 all shipped with it.

1. **The pair runs two `llama_process()` calls on structures never shared before; each had to be given a lock or an owner.**  Five, all reproduced before fixing (`archive/work/prefill-decode-arms-followups/repro-373/`): the **KV cell map** (`apply()` and `init_batch()`'s rollback snapshot — the qwen4exp `qwen4exp.cpp:1138` abort with the children ~1078 cells apart, and a libstdc++ red-black-tree SIGSEGV inside `llama_kv_cache::prepare()`); the **Meta split-state cache** (per *buffer*, hence shared through the KV cache's buffer: the released build's SIGSEGV in `ggml-backend-meta.cpp`); the **async-input ring** (`cudaDeviceSynchronize()` on its wrap path); the **VMM pool's peer grant** (all peer descriptors in ONE `cuMemSetAccess` + `CU_CHECK`); and the **synchronous host paths** (`cudaStreamPerThread` is HIP's sentinel for the legacy default stream, which a peer context's graph capture claims).  Fixes: `llama_memory_i::apply_mutex()` (one lock per memory **GROUP**, shared through `create_memory()` — a take reads the PEER's map, so `seq_state_take()` and `alloc_sync()` are deliberately unlocked and rely on the server's quiet window); the split-state cache per **view slot** (`[4][8]`) with the slot bound for every graph build/alloc (`meta_bind_view_slot()`); the ring waiting on each **origin's own** stream; the pool grant best effort with a per-pool mask and `ggml_cuda_peer_copy_ok()` answering for pools as well as slabs; and `ggml_cuda_host_stream()`, one private non-blocking stream per **(thread, device)**, for every synchronous host path.  **A lock per memory INSTANCE would not have been enough**: the pair shares one map, so the lock lives with the group.
2. **A second context's graph reserve must cover TWO late narrow views: the post-prefill re-reserve and the decode context's first one.**  The flat 3584 MiB (r346) covered one.  Measured on Flash-Next `-ncmoe 48 -c 131072`, arena 13.3 GiB, 3 slots, 71k + 23k + 800: **3584 fails, 4096 fails, 5120 clean**, both views 1430.2 / 1430.6 MiB — hence `common_arms_dec_reserve()` = flat floor + a **width-keyed tier** (`0` at `-ub <= 1024`, 1536 MiB at `>= 2048`, +256 per doubling).  A *reserve* is capacity, not state; too small and the arena refuses a graph (a hard failure), too large and VRAM is wasted, and width predicts it.
3. **The Meta buffer had no copy hook, so a `-sm tensor` hybrid paid a full host round trip at EVERY request boundary — now a device copy.**  `seq_state_take()`'s 2-D row views are built **out of graph**, so no `simple_tensor` container knows them and the host paths cannot resolve them; that is why `cpy_tensor`/`cpy_tensor_n` were null and `can_take_batched()` refused.  The hook is per **child**: the split state of the view's ROOT (registered) says which byte range of a row belongs to which child.  **Both sides of the copy are children of the SAME layout, so a child's covered rows are ONE contiguous range even when the split state is segmented/repeated** — Qwen3.8-Flash-Next's state is one segment **repeated 3 or 5 times** (identically on both sides), and walking that interleaving costs `nr[0]` copies per row per child: a planner that walked it measured **3.5 ms**, one that copies the child's range **1.4-1.9 ms**, against **72-77 ms** serialised (112.57 MiB).  `LLAMA_RS_VERIFY_TAKE=1`: **0 of 118 039 420 bytes differ**, cell metadata included; a serial greedy turn gives **byte-identical** per-take destination dumps (`LLAMA_RS_VERIFY_TAKE_DUMP=`) and identical text.  A shape the planner cannot express is staged through the host via the root — **never partially copied**, because a half-moved recurrent state is fluent-but-wrong text (§89).  `cpy_tensor` (singular) stays null on purpose: `can_copy_tensor()` is satisfied by either hook, and adding it would reroute the KV-park and state-staging copies that take the host path.
4. **A sequential arms oracle cannot see a request-boundary defect; that is a gate gap.**  Every arms oracle the campaign had (16/16 coverage matrix, soak, reuse gate) drove requests **one at a time**, so nothing ran two arms' prefills at once.  `scripts/gate-arms-soak.sh boundary` (gate 17b): two prefills in flight plus a decode, pad buckets shrunk to 256, `BB_ROUNDS >= 3`, and a fourth **sequential fresh** request compared against a single-context server.  **A text claim about the pair is only valid on a serial, greedy arm** (§63/§38): at temp 0.7 two arms differ in sampled tokens from kernel-shape noise alone, and their per-take dumps differ because cell placement follows the interleaving.
5. **A small model over a 3-way split is NOT a shape anyone runs, and it faults on the released build too** — a 4B on 3 devices `-sm tensor` with the pair dies in `llama_kv_cache::find_slot()` (null deref at `+0x6a0`, `segfault at 25 ip … libllama.so[3561d0]`) with or without the fix set.  The boundary arm must **not** default to the fast 1-GPU soak model; it defaults to the validated 35B-A3B hybrid split.  A gate arm's *shape* has to come from a validated configuration.
6. **`TEMP` in the environment breaks the ROCm 10.1 runtime at LOAD, inside its LLVM-based JIT.**  A harness variable `TEMP=0` (hipBLASLt's Tensile cache path) made every model load die with a stack-write fault in `libLLVM.so` (`segfault at <addr> ip … libLLVM[…815cd9] error 6`, a write at `sp`), reproducibly; a 64 MB stack made it *survive* — a stack exhaustion in the JIT.  The harness variable is `ARM_TEMP` (`WORKLOG.md` 261122.014 had the `hipStreamCreateWithFlags` face of the same landmine).

Record: `WORKLOG.md` 261122.036, `archive/docs/patch-notes-history.md` (r382 block 17), `ENVIRONMENT.md` §23, `MANIFESTS.md` gates 17/17b, `archive/work/prefill-decode-arms-followups/` (§W2/§W9 + `repro-373/`).

## r348 (2026-11-22, `WORKLOG.md` 261122.038) — a cross-model `ctx_other` is a DRAFT, never a memory co-owner: the two-arm server's generic arm threw on every separate MTP head (issue #351)

The two-arm server's amendment (same block, no new block, no renumbering).  GitHub issue #351, reproduced and fixed on this box with the reporter's own shape.

1. **`ctx_other` has TWO meanings and only one needs the same model.**  The generic arm lifts the gate so a second context of the SAME model can view the first one's memory (the one place a decode can be submitted while `llama_process()` is open).  A context of a DIFFERENT model is a DRAFT head: the external shared-NextN MTP GGUF (`-md` / `--spec-draft-model`) loads as its **own `llama_model`**, borrows the target's `token_embd` / `lm_head`, and `common_speculative_init_result` sets `cparams.ctx_other = ctx_tgt` **unconditionally** (`common/speculative.cpp`) — so r346's same-model check threw at the draft context's construction: `ctx_other must be a context of the same model`, then `failed to create MTP context`, and the server never reached readiness (also with `--prefill-decode-arms` off, because the check is in the constructor).  The arch-gated arms above it (gemma4-assistant, eagle3, dflash, qwen4exp) are exactly the drafts that ASK for a cross-model `ctx_other`; a plain NextN MTP head is not one, so it fell into the generic arm.  **Rule: the generic arm adopts a same-model `ctx_other` only; a cross-model one is declined (its own cache, the pre-r346 behaviour) and `ctx_other_share_memory` with a cross-model `ctx_other` is refused.**  Deliberately NOT "adopt it anyway": adopting flips every `cparams.ctx_other != nullptr` site (`sched_alt_for()`'s second scheduler, the slab's narrow-2 draft routing, `params_mem.kv_pool`) for a shape that has run without it since the block existed — an unvalidated behaviour change on hardware this repo does not validate (the reporter's 780M).
2. **The draft really drafts, and it changes no token.**  Flash-Next GSQ-RCO IQ3_S + the Unsloth shared Q8_0 MTP head, `--spec-type draft-mtp --spec-draft-n-max 2`, `-ncmoe 48`, pins `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0`: `--spec-type none` and `draft-mtp` read the SAME greedy text byte for byte on 1 device (`552 chars e7aae6034b4f`) and 3 devices `-sm tensor` (`645 chars af9171d90336`), repeated; draft acceptance **0.77-0.85**, mean accepted length 2.5-2.7, decode **34.0 → 48.0 t/s** (1 GPU) / **40.0 → 65.3 t/s** (3 GPU tensor).  The external head is inert to the target's text and worth +41..+63 % decode on this shape.
3. **A gate that can take an external head and defaults to an embedded one cannot see this class.**  `DRAFT=` / `-md` is optional in `gate-state-pipe.sh`, `gate-ckpt-reuse.sh`, `gate-park-idle-slots.sh` and `gate-spec-ckpt-device.sh`, so r346's ladder drove them all with an embedded head and stayed green while every separate-MTP-head server was dead at load.  `scripts/gate-draft-ctx.sh` is the missing arm: the external head must load, its text must equal `--spec-type none`, the `-lv 4` census must show the constructor's DECLINE line and a non-zero acceptance, and no same-model refusal may appear.  Negative-tested on r347: **8 of 11 checks fail** (exit 1).

Record: `WORKLOG.md` 261122.038, `archive/docs/patch-notes-history.md` (r382 block 17), `MANIFESTS.md` gates 17 (TIER A) / the block-17 row, `scripts/gate-draft-ctx.sh`, `GREEDY-PURITY.md` §106.

## r349 (2026-11-22, `WORKLOG.md` 261122.039) -- a diagnostic log line is COMPILED code on every platform: `ssize_t` is a type, so a portability lint that only knows calls and keyword macros cannot see it (two-arm server amendment 2, PR #352)

1. **The Windows build break was in a `LLAMA_LOG_INFO` argument list, behind an opt-in diagnostic.**  The two-arm server's serialised state-move VERIFY prints a differing byte offset with `"first at %zd"` through `(ssize_t)`; MSVC/UCRT never declares `ssize_t`, so the Windows HIP toolchain stops at `src/CMakeFiles/llama.dir/llama-context.cpp.obj` with `error: use of undeclared identifier 'ssize_t'`.  Every r348 gate ran on Linux/ROCm, where the line is fine.  Fixed as `(long long)` / `%lld` (the offset is never negative, and the `(size_t) -1` "no difference" sentinel still prints `-1`, verified on the boundary arm with `LLAMA_RS_VERIFY_TAKE=1`).
2. **`check-windows-portability.sh` was blind by construction.**  It had a CALL rule (POSIX functions), a keyword-MACRO rule (`near`/`far`/`pascal`/`cdecl` from `<windows.h>`) and the include-closure check; `(ssize_t) first` is neither a call nor a macro, it is a *type name in a cast*.  The script now carries a third rule on the same Windows-compiled lines: **POSIX-only type names** (`ssize_t` today, the tuple is where a second goes), with comments/literals stripped and `pool_ssize_t` untouched (no word boundary).  Negative control: the **r348** tree reports exactly one site (`src/llama-context.cpp:7284`); r349 is clean.
3. **A "verify-only" or "log-only" line is not exempt from the build.**  A hunk is not "unreachable" because it needs an env var — the compiler reads it on every platform the file is compiled for, and the only instrument for the Windows half is `scripts/check-windows-portability.sh` (run by `validate-set.sh`, checks 7/10) or a reporter's build log (`issue #231`, `#306`, `#310`, now `PR #352`).

Record: `WORKLOG.md` 261122.039, `scripts/check-windows-portability.sh`, `scripts/README.md`, `MANIFESTS.md` (the portability-gate row), `AGENTS.md` scripts row, `archive/docs/patch-notes-history.md` (r382 block 17).

## r350 (2026-11-22, `WORKLOG.md` 261122.040) — a speculator ON the two-arm server: the drafter reads the hidden rows of the context that RAN the batch, a verify batch is a co-batched shape, and the pair's text oracle also needs the SAME idle-slot parking policy (`TODO` #364)

1. **A drafter's target side is per-CONTEXT, not per-model.**  The pair refused `--spec-type` because it evaluates generation on `ctx_dec` while every drafter read `params.ctx_tgt` (the context the speculator was constructed with).  The rows a drafter consumes (`llama_get_embeddings_nextn`, `..._ith`, `..._rows`, the eagle3/dflash layer inputs) exist only in the context that just ran the batch, so `common_batch` now carries its `ctx` and `common_speculative_process()` reads the rows from it; a second target context is registered with `common_speculative_add_target_ctx()`, which also enables the nextn output there.  A batch from an unregistered context is REFUSED with a warning (drafting degrades, the text cannot) rather than read stale.  **A hidden-row read is only valid on the context that produced the last batch.**
2. **The verify width is a DECODE-ARM property, and it must be declared twice.**  `ctx_dec` was sized `n_batch = n_ubatch = n_parallel` (a 1-row-per-slot decode).  A speculative step is a verify batch of `n_parallel × (n_draft + 1)` rows (3 slots at `n_max 3` = 12 rows), so the context is sized for that and its output limits raised to the whole width (every verify row is an output).  The slab reserve follows in the SAME change: `common_arms_dec_reserve()` is the decode arm's own graph reserve, so a speculator on the pair is charged the **sum** of that and the draft context's reserve — before r350 the two were disjoint and the code kept the larger, which under-charges by a whole draft context.
3. **The draft context's own `llama_process()` is a second DECODE-band context.**  The rule "never two decode-band contexts: the per-table `GGML_MOE_DEVREMAP` map is process-wide" was written for two arms; on the pair with a drafter there are three contexts, and the prefill arm's prompt-ingest runs the draft's heads on the main thread *while the decode arm steps*.  That is bracketed by the same `arms_quiet` handshake a request boundary uses (the decode arm enters no step until the ingest ends).  Measured cost: once per prompt ubatch, bounded by one draft ingest.
4. **A speculative slot's state does not cross the request boundary.**  The draft, the draft candidates, the target checkpoint and `spec_is_replay` all describe the batch the OTHER arm ran, so the forward handover and the reverse take both clear them (`spec_slot_reset()`), and the prefill arm's `post_decode()` accept loop skips any slot the decode arm owns.
5. **The pair-vs-single text claim is only an oracle under the SAME placement policy.**  Measured 2026-11-22 (27B Q8_0, `-ctk q8_0 -ctv q8_0`, 3 devices `-sm tensor`, `-np 3 --kv-unified`, three cold requests in one process): the pair read `38169dcc3325` on the second request and the single-context server `c3bf1df7aa1d`.  The mechanism was **not** the pair or the speculator: `LLAMA_SERVER_PARK_IDLE_SLOTS` is ON in the single server, so it parked the finished slot's cells and placed the next sequence at cell 0, while the **co-owner guard declines parking on the pair** (`idle slot parking: not supported by this KV cache`) and the sequence was appended at cell 5309.  `LLAMA_KV_DEBUG_CELLS` names it (`seq=1 ... runs=0-528` against `runs=5309-5837`), and the SAME single context with `LLAMA_SERVER_PARK_IDLE_SLOTS=0` reads `38169dcc3325`.  **A pair-vs-single text pair must pin the parking policy** (or compare first-request-per-process only) — `GREEDY-PURITY.md` §38's placement artifact, reached through block 16/17's parking guard.
6. **What the pair still refuses, and why.**  The layer-input drafters (eagle3/dflash/dspark/dflash2/lilicorr) read the target's per-layer inputs through a device buffer bound to ONE context and a warm-up decode; a gemma4 assistant shares the target's KV instead of keeping its own, and that cache already has two co-owners.  Both are refused at start-up with a message.

Record: `WORKLOG.md` 261122.040, `scripts/gate-arms-spec.sh`, `MANIFESTS.md` gate 39, `archive/docs/patch-notes-history.md` (r382 block 17), `ENVIRONMENT.md` §23, `GREEDY-PURITY.md` §107.

## r351 (2026-11-23, `WORKLOG.md` 261123.001) — a shared library LINKS with a symbol nobody defines, and which linker refuses differs: a guarded DEFINITION with an unguarded CALLER is a consumer-side break no build here sees (two-arm server amendment 3, issues #353/#354)

1. **A `.so` may carry undefined symbols, so "the library target built" is not a link proof.**  r347's crash-#373 work added `ggml_cuda_pool_peer_copy_ok()` to `ggml-cuda-vmm.h`, DEFINED it inside `#if defined(GGML_USE_VMM)` in `ggml-cuda.cu`, and called it unconditionally from `ggml_cuda_peer_copy_ok()` in `ggml-cuda-slab.cu` (a backend-shared file, so the call is in every configuration).  `GGML_USE_VMM` is off for `GGML_HIP_NO_VMM=ON` — the HIP **default** — so from r347 to r350 a stock `-DGGML_HIP=ON` build produced a `libggml-hip.so` that linked and then failed every executable linking it: `ld.bfd: libggml-hip.so.1.0.0: undefined reference to ggml_cuda_pool_peer_copy_ok` (issue #353, gfx1103 / ROCm 7.16 / GCC 15.2; `test-backend-ops`, `test-sleep`, ...).  The same break existed on the NVIDIA `GGML_CUDA_NO_VMM=ON` path.  The reporter's fix: a no-VMM definition that answers "fine" (no pool, so no pool range can hold the destination), defined unconditionally.
2. **WHICH LINKER refuses is a property of the box, and ours does not refuse.**  GNU ld.bfd checks a shared library's undefined symbols by default; lld (what ROCm's clang drives here) does **not**.  Measured on the pre-fix tree, both arms of one no-VMM build: `nm -DC libggml-hip.so` reads `U ggml_cuda_pool_peer_copy_ok`, `clang -fuse-ld=bfd` on an `int main()` FAILS with the reporter's message, and the same link with the default (lld) **succeeds**; `cmake --build` returned 0 because the library was relinked and the executables were up to date.  So a green ladder here is not evidence, and the class needs the loader's own report: `scripts/check-shlib-symbols.sh` runs `ldd -r` (linker-independent) over every shipped library and fails on any `undefined symbol:`.  After the fix every library in both builds resolves every symbol; the same check names the symbol on the pre-fix tree (negative control).
3. **A guard that is ASYMMETRIC is a link break; a guard that is symmetric is invisible to any build.**  The caller here was unconditional, so one configuration's build (and `ldd -r`) sees it.  A caller and a definition both behind the same `#if` compile out together and no build of either configuration notices: that class owes a build of the OTHER configuration whenever a guard, a header-declared API or a configuration predicate changes (`MANIFESTS.md` gate 40).
4. **A "never expected" fallback that returns the function it is in is a stack overflow, not a fallback.**  Both of `ggml_cuda_host_stream()`'s fallbacks (an out-of-range device id, a failed `cudaStreamCreateWithFlags`) returned `ggml_cuda_host_stream()` — the pre-r347 behaviour they meant was `cudaStreamPerThread`, and the comment said so (issue #354).  They now return the sentinel directly, and the failed-create arm CACHES it (`streams[device] = cudaStreamPerThread`), because a failed stream create is not transient.
5. **Both r351 changes are unreachable in a default run, which is why the numbers are identical.**  The no-VMM definition is not compiled in the delivery's build (`GGML_HIP_NO_VMM=OFF`), and the fallback streams are only reached where the old code recursed.  Prefill-logit **mean KLD 0.000000 / same-top-p 100.000 %** against the recorded 10.2 base, same-seed greedy text unchanged (`111 chars sha=7e6229b260f6`), and the no-VMM build reads the same text as the default build.

Record: `WORKLOG.md` 261123.001, `scripts/check-shlib-symbols.sh`, `MANIFESTS.md` gate 40, `archive/docs/patch-notes-history.md` (r382 block 17).
## r352 (2026-11-23, `WORKLOG.md` 261123.002) — a BLOCK can be withdrawn without moving a byte, and a page fault that will not reproduce is a report, not a fix

1. **A withdrawal is verifiable when the artifact reproduces the old tree exactly.**  The two-arm server block left `patches/` at r352.  The check is not "the block still builds somewhere": it is that applying the beta artifact to the new default tree produces the **previous release tree byte for byte** (default tip `e695c46ce` / tree `0d2f70e6c`; `archive/work/prefill-decode-arms/artifact-r382/prefill-decode-arms.patch` applied alone → tree `8851b0d02`, r351's `.tree`).  That proves the withdrawal removed exactly the block and nothing else, so a default checkout is the r351 tree minus that block.  The block → `0300` **order** changed (`0300` used to sit on top of the block and now sits directly on block 16); both orders give the same tree, so the two patches are textually disjoint, which makes the re-cut a `git am` and not a port.
2. **The optional artifacts had to be rebased, and one was not a clean apply.**  `0100` (two-lane prefill) conflicts in `src/llama-context.cpp` wherever the withdrawn block's crash-#373 bookkeeping sat (`memory->apply_mutex()`, `meta_bind_view_slot()`): the conflict is *context*, not content, so keep 0100's change and **drop the block-17 lines** — verified by the tree relation (old `0100` tree vs new = exactly the block's 3682/367/30, one line less than the block's own 3683 because an unresolved block blank line sat inside a hunk).  `0101` re-applied with `git am -3`, no conflict, reconciles exactly (3683/367/30).  An optional artifact is cut against the current default tree, so this rebasing is part of every release.
3. **A withdrawn block is a `GONE` finding, and one decision row closes it.**  `check-rung-file-sets.py` reports the block as `GONE` (30 files) and nothing else: its files, defines, env vars and options read as *lower totals* without individual `LOSS` rows, because a row is emitted only for an item no block of the new set carries.  The row is `v18-919794500-r350	0017	block	0017	<reason>` in `patches/FILE-SET-RETIREMENTS.tsv`, scoped to the transition it was decided in.
4. **A page fault that will not reproduce does not get a speculative fix.**  The r350 cache-off host-tier fault (`WORKLOG.md` 261122.040 §3) was re-tested at r352 on seven arms — `-sm layer` at 1 and 3 GPUs, `-sm tensor` with `-ncmoe 8` and `48`, the recorded 3-slot server command on **both** the r351 build and the block-free build, and the same shape with the pinned tier forced off two ways (`MOE_HOST_POOL_PIN=0`, `MOE_HOST_POOL_PIN_FAULT=late`) — every one **clean** (467-469 t/s prefill on the server arm, 11.2-11.6 s per cold 5.2k-token POST).  The failing state must be narrow: the default host-expert tier is AUTO/POOL, so the expert master is the **pageable** read-only model mapping (`ROCm_HostMap`, 62 400 MiB here) and the only device-readable copies are the bounded **pinned per-expert pool** (62 256 MiB, 144/144 sources registered) and the per-table pinned bounce ring; `expert_host_src()` *declines* (returns false) rather than handing out a pageable pointer, and forcing the pinned tier off does not fault.  A reproduction needs a path bypassing `expert_host_src()` or a mid-run pinned refusal not treated as a decline — neither identified, and no gate added (a gate anchored on a fault that does not fire is vacuous, `MANIFESTS.md` requires non-vacuity).  Open with control arms recorded (`TODO` #374).
5. **The withdrawal does not change the tag arithmetic.**  `n_blocks` is the official count and the `v<N>` prefix is derived from it (`scripts/make-release.sh`), so removing the 18th official block moves the release from `v18-` to `v17-`; `n_default` follows (`18`), and `validate-set.sh` / CI read the counts from `release.json`.

Record: `WORKLOG.md` 261123.002, `patches/FILE-SET-RETIREMENTS.tsv`.

## r353 (2026-11-23, `WORKLOG.md` 261123.004) — a fold's matcher can be dead on the models the delivery validates, and a dead matcher moves no hash: the SILU GDN output-norm fold (r382 block 10 → layer `0011`, contributor PR #357)

1. **`ggml_cuda_gdn_norm_gate_match` accepted a SIGMOID gate only, so the fold never fired on qwen35 or qwen35moe.**  r102 (PR #200) built the fold for qwen4exp's GDN output gate, which is `ggml_sigmoid`; qwen35 / qwen35moe / qwen3next / clover-moe `build_norm_gated()` emits `ggml_silu`, and the census proves it: `fused sigmoid=0 silu=0` on r352 for both families, i.e. two launches per GDN layer per decode step (48 layers on the 27B) ran for nothing on the delivery's own models.  The kernel (`unary_gated_q8_1_norm_kernel<op>`) and `ggml_cuda_op_unary_mul_q8_1`'s dispatch already took `op_silu`, and `ggml_cuda_can_fuse({UNARY, MUL})` already admitted SILU — the missing dimension was purely the matcher's op predicate (`GREEDY-PURITY.md` §108).
2. **The widening is bit-identical; the instrument is the exact-fallback KLD at every width the fold reaches** (`GREEDY-PURITY.md` §60 rule 2): the in-kernel norm reduces like `rms_norm_f32`'s strided path, so `gate-prefill-logits.sh --ab "GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0"` reads **−0.000000 / 100.000 %** at `--ub 1` (the decode graph, where the fusion fires 96 times), `--ub 4` (48) and the canonical prefill point, and the canonical point against a base from the r352 build on the same ROCm line is **0.000000 / 100.000 %**.  Greedy text unchanged: 27B UD-Q4_K_XL `2d0d685256cf`, 35B-A3B UD-Q4_K_M `abed0bf40d87` (the r324 anchor), 3-GPU `-sm tensor` `9051286a12ae`, and a two-slot `--kv-unified` server's two concurrent greedy answers.
3. **A dead matcher is a MECHANISM defect, so the gate is a census, and the OFF arm needs its own counter.**  `GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1` logs `fused sigmoid=<n> silu=<n> declined silu=<n>` from the context destructor; on r353 the 27B reads `96` (`-ub 1`) / `528` (`-ub 8`) fused-SILU with `declined=0`, and `GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0` reads `fused silu=0 declined silu=528`.  Both counters are taken **at the gate node** (an earlier revision counted the decline at the `RMS_NORM`, costing a full match per norm in an A/B arm) and the declined one is computed only while the census is on.  The two counts need not be equal: a two-slot unified server measured `fused=384` against `declined=672` because the arms capture different numbers of graphs — non-zero on both is the invariant.
4. **The multi-sequence guard is unchanged and keeps this out of the r108 class.**  `xn->ne[3] != 1` refuses a fold on a multi-sequence ubatch, so no arm reaches the shape `GREEDY-PURITY.md` §49 covers; `tests/test-fusion-gate-beta-multiseq` still reads 77/77, and a two-slot unified server answers identically with the switch on and off.
5. **The win is small and at depth, not at depth 0**: tg128 **+0.5 %** (27B UD-Q4_K_XL, d8192) and **+0.9 %** (35B-A3B UD-Q4_K_M, d8192) over two interleaved rounds on one R9700 (ROCm 10.2), depth 0 within the run-to-run spread (+0.1 % / +0.5 %, the 35B-A3B's first run after load the low outlier), and `llama-batched-bench -npl 1,4,8` +1.1 / +0.1 / +0.05 % with pp512 flat.  The mechanism is two launches per GDN layer per step, so the win scales with a launch's cost, not the model.

Record: `WORKLOG.md` 261123.004, `archive/docs/patch-notes-history.md` (r382 block 10), `GREEDY-PURITY.md` §108.

## r354-wip (2026-11-23, `WORKLOG.md` 261123.007) — the synchronous host-copy stream is the stream a graph capture OWNS, a refused peer descriptor poisons an all-descriptors grant, and a `.so` links with a symbol nobody defines (`prefill-decode-arms` v2 STEP 1)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 1; nothing in `patches/` changed (`release.json` untouched).  `r354-wip` is the campaign's handle, not a revision number.

1. **`cudaStreamPerThread` is the legacy DEFAULT stream on HIP, and a graph capture claims it.**  Its value is `(hipStream_t) 2` — the sentinel, not an identity — and HIP resolves it to the current device's legacy default stream at issue time.  Two contexts cannot both use it: while one thread captures, the other's host copy is refused with `operation not permitted when stream is capturing`, and the device is poisoned for **every** later launch (`operation failed due to a previous error during capture`).  Measured on the 3-device `-sm tensor` pair from `llm_graph_input_ple::set_input`.  One context never reaches it, because only the capturing context issues host copies and the capture path does not upload — which is why this can sit in the delivery for years and appear only with a second context.  Every synchronous host↔device path must issue on a **private per-(thread, device)** stream (`ggml_cuda_host_stream()`), including the pinned bounce and 2-D staging paths, `cpy_tensor`/`cpy_tensor_n` and peer-staged copies, the KV-region row moves, the async-input ring **and** `batch-copy.cu`'s multi-tensor `set_tensor_n`/`get_tensor_n`.
2. **A helper that replaces the sentinel must resolve the device the way the sentinel did, and fail without recursing.**  Resolve against the **current** device (a caller that has not selected its device was already copying to the wrong one); on a failed `cudaStreamCreateWithFlags`, return `cudaStreamPerThread` **directly**, cache it, and never call back into the helper — a recursive "fallback" is a stack overflow (issues #354).  A host-side `cudaDeviceSynchronize()` is the same class in the other direction: illegal while another thread captures, and a barrier on work the caller does not depend on, so a wrap that needs "every origin's copies have landed" synchronises each **origin's own** stream.
3. **A refused peer descriptor poisons an all-descriptors `cuMemSetAccess` call.**  The movable-boundary slab learned it at r92: grant the owner alone, then each peer **on its own**, keep the mask of what was granted, and let the copy path stage the pairs the driver refused.  The VMM **pool** did none of that — it granted every descriptor in one `CU_CHECK`ed call, so one refusal aborted the process (`HipVMM Failure: invalid argument`).  Unreachable with one context (pools are created and grown during load and the first reserve, before the arena fills); reachable when a second context's pool grows at request time with the arena full.  The owner's descriptor must be **located**, not assumed first: the list is in device order, so for device 1 or 2 the front is a peer.
4. **A shared library is allowed to carry undefined symbols, so a guarded DEFINITION with an unguarded CALLER breaks the consumer, not the build** (issue #353; r351 records the delivery-side version).  The caller (`ggml-cuda-slab.cu`) is backend-shared, the definition was inside `#if defined(GGML_USE_VMM)`, so `libggml-hip.so` linked and every executable linking *it* failed.  Which linker refuses differs — GNU ld.bfd checks a shared object's undefined symbols, lld does not — so `scripts/check-shlib-symbols.sh` (`ldd -r`, linker-independent) on **both** configurations is the instrument.
5. **A text-only oracle is vacuous for this class.**  "The greedy text did not change" is equally consistent with the helper having returned the sentinel it was meant to replace.  The non-vacuity check is structural: link the built library and assert the returned handle is a real stream (`0x558a…`), not `hipStreamPerThread` (`0x2`), not the default (`0x0`), stable across calls and distinct per device and per thread — `wip/prefill-decode-arms-v2/gates/probe-host-stream.cpp`.

Record: `WORKLOG.md` 261123.007, `wip/prefill-decode-arms-v2/` STEP 1.

## r355-wip (2026-11-23, `WORKLOG.md` 261123.008) — a context can BORROW another context's `llama_memory`, and a guard written against `cparams.*` tests what the constructor DECIDED, not what the caller ASKED (`prefill-decode-arms` v2 STEP 2)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 2; nothing in `patches/` changed.

1. **"Shares the KV" must be structural, not per-module.**  `llama_context_params::ctx_memory` gives a context the owner's `llama_memory_i` object **itself** (`llama_get_memory(borrower) == llama_get_memory(owner)`), so every memory module — `llama_kv_cache`, `llama_memory_recurrent`, `llama_memory_hybrid`, `llama_kv_cache_iswa`, the qwen4exp indexer pool, and anything later — shares by construction.  The alternative (a second module taught to *view* the first's cells) makes sharing an opt-in per module, and a module not taught reads an EMPTY cache while the log says it is shared — fluent wrong text, no crash, no gate.
2. **The borrower owns nothing: `llama_context` keeps `memory_own` (unique_ptr) and `memory` (raw pointer to its own or the borrowed object).**  Every graph builder and `llama_memory_*` call reads `memory`, so there is one code path and no per-context shadow.  Freeing the borrower must not release the memory, so teardown order is part of the API contract: **the owner outlives the borrower** (verified: the owner still decodes after the borrower is freed; a borrower that freed the memory fails there, one that freed it twice aborts).
3. **A guard on `cparams.<x>` tests the constructor's DECISION, not the caller's REQUEST.**  `cparams.ctx_other` is zeroed by the constructor and re-adopted only for the four architectures that need one (gemma4-assistant, eagle3, dflash, qwen4exp), so a "ctx_memory and ctx_other are mutually exclusive" guard written against `cparams.ctx_other` was **dead on every other model** — it would have refused the contradiction exactly where `ctx_other` is meaningful and silently allowed it elsewhere.  Guards on a request belong on `params.*`.  Caught by the probe, not by any text gate (both arms read the same text).
4. **A text oracle cannot see a dead borrow either.**  Two contexts on one memory and two on two memories both produce identical greedy text for a single request; the difference appears only when the second context reads the first's cells.  The instrument: identity of the two `llama_get_memory()` pointers, a **negative control** (two unborrowed contexts must hold *different* memories), and a decode whose rows are written by one context and read by the other (`gates/probe-ctx-memory.cpp`).

Record: `WORKLOG.md` 261123.008, `wip/prefill-decode-arms-v2/` STEP 2.

## r356-wip (2026-11-23, `WORKLOG.md` 261123.009) — a prepared batch's cells look EMPTY in the cell map, a shared library's undefined symbol is a link break, and a `const` searcher that allocates (`prefill-decode-arms` v2 STEP 3)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 3; nothing in `patches/` changed.

1. **`prepare()` ROLLS THE CELL MAP BACK, so "the cell map says free" does not mean free.**  Between a `prepare()` and the decode that commits it (`apply_ubatch(..., trial)` places each ubatch, then `v_cells` and `v_heads` are restored), the cells a batch will write are **empty** to every other search.  A single-context run never sees it; with two contexts both searches get the same cells and both batches write them — fluent wrong output under load, not a crash and not a text change.  **The only mechanism that closes it is a reservation bitmap that outlives the rollback** (one per stream/cell, enabled only when the cache is shared), with three release paths: a real `apply_ubatch`, `prepare()`'s failure path, and the batch context's DESTRUCTOR (a cancel/abort gets no cooperation).  A handed-out cell already reserved must be an `GGML_ASSERT`.
2. **The reservation is invisible to every text oracle, and a two-thread soak does not exercise it either.**  Two arms on one memory read the *same* text with and without the bitmap (identical digests), because the collision needs two batches that are **prepared and not yet applied**, a state the public API does not expose.  The decisive instrument is a deterministic set-algebra probe on the cache: `prepare(A)` then `prepare(B)` must be **disjoint** — without the bitmap it is `[0..511]` twice.
3. **`llama_memory_i`'s lock must be a MEMBER of the object, not a `shared_ptr` handed around.**  One object, one lock; an `apply_mutex()` accessor means no caller can forget to share it and no per-context shadow exists.  Bookkeeping only (µs at a ubatch boundary), released before the graph build and compute — a measurable hold means the lock is in the wrong place (the previous attempt measured a 2.85 s starvation).
4. **A composite memory must FORWARD `notify_borrowed()` to every module it holds** (hybrid attn+recurrent, the indexer, iSWA base+swa, dsa/dsv4/msa).  A module that never hears it keeps `n_borrowed == 0` and silently stops reserving; `llama_memory_hybrid_idx` must call its PARENT's forwarder, not `llama_memory_i::notify_borrowed()`, or the base's two caches are skipped.
5. **`gate-park-idle-slots.sh` needs `ROCBLAS_USE_HIPBLASLT=0` on its own shape, and the delivery's lottery check does not cover that shape.**  Unpinned the gate fails `park != lazyoff` on 3 of 4 requests, with the random-divergence signature (`park == parkoff` on some requests); the pin makes it pass twice on the same build, `MOE_EXPERT_HEATMAP=load` does not.  `scripts/check-hipblaslt-lottery.sh` reads `NO-CHOICE` because it measures the 27B Q8_0 *default* call sites, while the gate drives the Flash-Next host-tier IQ4_NL shape — §44's "stability is config-dependent".  A fresh-process comparison on that shape needs **one request in flight**: even pinned, two concurrent 2-slot arms differed across runs (147 vs 188 chars) because the interleaving picks the batch composition and that picks the kernels.

Record: `WORKLOG.md` 261123.009, `wip/prefill-decode-arms-v2/` STEP 3.

## r357-wip (2026-11-23, `WORKLOG.md` 261123.010) — a view slot keyed on a ROLE breaks at three contexts, a `static` selector is not a thread's, and 2 slots cannot express 3 contexts (`prefill-decode-arms` v2 STEP 4)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 4; nothing in `patches/` changed.

1. **The Meta backend's view slot must be an IDENTITY (per context), never a ROLE.**  The backend keeps a rotating PAIR of view containers per (buffer, slot) and a graph must be built *and* resolved under the same slot.  Posting `alt ? 1 : 0` encodes "the second scheduler of `ctx_other`", and a pair plus a drafter is **three contexts and two roles** — so the decode and draft contexts shared a pair.  It works today only because they are used sequentially on one thread; the container is per **buffer** (shared by every thread), so sequential use is luck, not a contract.
2. **A selector that picks state inside a BUFFER must be `thread_local`.**  `g_meta_view_slot` was a plain `static int`: with per-context slots and two threads building graphs, both write the same selector and one context resolves another's views.  The thread that builds a graph is the thread that resolves it.
3. **2 slots cannot express 3 contexts.**  `n_view_slots` is 8 (four pairs), a pair is created on first use (an unused slot costs nothing), and both the setter and the container accessor assert the range.  A fifth concurrent context must WARN that it wraps — sharing a slot silently is the defect returning.
4. **A reserve builds a graph too.**  Binding the slot only in the alt-scheduler switch leaves a reserve with no alt-state change under whatever slot the thread last posted, so it is bound at the top of `sched_reserve()` as well as in `sched_alt_select()`.
5. **The versioned split-state cache is not a view slot and needs no per-slot index.**  It survives graph alternation by VERSION (8, keyed on the tensor bytes the state was computed from), which is what upstream's SIGSEGV fix introduced; indexing it per slot would be a second mechanism for one job.
6. **A per-context diagnostic line at INFO changes every single-context startup log.**  The view-slot base is logged at DEBUG, and the pair's census goes on the BORROW line (which exists only when it matters), so the default path's startup shape stays byte-identical — which is what lets that shape be an anchor at all.

Record: `WORKLOG.md` 261123.010, `wip/prefill-decode-arms-v2/` STEP 4.

## r358-wip (2026-11-23, `WORKLOG.md` 261123.011) -- a recurrent module's per-batch placement is MODULE state that a graph reads, and a getter that RESETS an index is a race with a second graph (`prefill-decode-arms` v2 STEP 5)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 5; nothing in `patches/` changed.

1. **`llama_memory_recurrent` kept this batch's graph-visible state on the MODULE** (`head`, `n`, `rs_z`), so two contexts building graphs read each other's placement.  It now returns a `placement` from `find_slot()` and the CONTEXT stores it.  `head` deliberately stays on the module: it is also the SCAN HINT (where the next search starts), genuinely module state, and keeping its **value** — not just its meaning — is what makes the single-context path bit-identical (A5's acceptance counts moved by zero).
2. **A graph-time getter that mutates is a race, not a style problem.**  `s_copy()` reset `rs_idx[seq]` as a side effect, so the value depended on HOW MANY TIMES the input had been set for one apply.  The reset moved to `apply()` (under the memory lock) and the per-cell rollback index is staged there; the getter only reads.  The intended semantics is the staged one (the index belongs to the cell; the reset exists so the *next* apply starts fresh), and it is what a second live graph needs.
3. **A recurrent cell holds a whole SEQUENCE's state, not a token.**  A 32-token batch for one sequence occupies ONE cell (`n = 1`), and the 27B's recurrent store is `n_seq_max` cells wide (4).  Any oracle expecting `n == n_tokens` here is wrong; the distinguishing quantity is **which cell**, and whose sequence lives in it.
4. **The non-vacuity instrument for a placement extraction is two LIVE contexts read at one instant** — prepare two batch contexts against the shared memory, apply both, keep both alive, read `(head, n, rs_z)` from each.  Extracted: two different placements.  Not extracted: both read the module's one value (the STEP 4 build prints `head=1 n=1 rs_z=1` for BOTH).
5. **The rollback plane is the sensitive instrument for a recurrent change, and its acceptance COUNTS are the strictest form.**  The four-axis draft-acceptance counts (`#gen drafts`/`#acc drafts`/`#gen tokens`/`#acc tokens`) reproduced bit for bit; a byte-identical text with different counts would have meant the rollback indices moved.

Record: `WORKLOG.md` 261123.011, `wip/prefill-decode-arms-v2/` STEP 5.

## r359-wip (2026-11-23, `WORKLOG.md` 261123.012) -- `LD_LIBRARY_PATH` beat the build's `RUNPATH`, so a 10.2 build ran on 10.1's hipBLASLt and every cross-process text comparison became a coin flip (tooling)

*No delivery revision:* `scripts/` + the workflows; nothing in `patches/` changed.

1. **`LD_LIBRARY_PATH` is searched BEFORE a binary's `DT_RUNPATH`.**  A gate that defaulted it to another ROCm install ran the build against that install's runtime, silently — every soname matches.  Measured 2026-11-23: the delivery's gates defaulted to the retired `/opt/rocm-10.1.0-gfx120X/lib` while `~/bin/build-llama-rocm` links **10.2.0**, so `libamdhip64`/`librocblas`/`libhipblaslt` all came from 10.1.  The rule is now `scripts/rocmlib.sh`: resolve the lib dir from the **build's own RUNPATH** (`$ROCM_LIB` is the explicit override), never a hardcoded tree.
2. **The symptom was per-PROCESS text non-reproducibility, and it looked exactly like a placement bug.**  With the 10.1 runtime the same gate arm (`park`, identical args) read three different texts across four fresh runs, so a gate comparing three arms across three processes failed whenever two drew different classes — 1-2 failures in every 2-4 runs, with the pattern moving.  The tell is that the **same arm** disagreed with itself; a placement defect would make `park == parkoff` everywhere, consistently.
3. **That is the §44 mechanism, and it is a property of the LIBRARY, not the pin.**  10.1.0 ships hipBLASLt **1.4** (`libhipblaslt.so.1.4`, 9.2 MB, the pre-`c50ea60130f` per-shape candidate container); 10.2.0 ships **1.5** (3.4 MB).  Under 1.4 each fresh process picks its own solution; `ROCBLAS_USE_HIPBLASLT=0` hid it by bypassing the library, and pointing `LD_LIBRARY_PATH` at the build's own tree removes it **with hipBLASLt enabled** (2 runs x 3 arms byte-identical, 3 runs pinned done previously).  A delivery gate must never pin the library as a *substitute* for pinning the environment.
4. **A gate that compares text must state WHICH per-process variables are pinned.**  Two matter on a host-tier MoE shape: the hipBLASLt runtime (§44) and the expert-cache residency prior (`MOE_EXPERT_HEATMAP=load`, §89 — residency selects the MoE kernel set).  `gate-park-idle-slots.sh` now derives its library path from the build and needs **no** `ROCBLAS` pin; the residency prior remains the caller's job where a gate's model has a writable `.moe-heatmap` sidecar.
5. **A residual, real concurrency effect survives the toolchain fix.**  On the Flash-Next host-tier shape with **two requests in flight**, one slot's greedy answer varied across three fresh 10.2 runs (`b2e646545bd9` once, `c60b5a919c9b` twice) while the other was stable — the interleaving picks the batch composition and that picks the kernels (DESIGN V8).  A **byte** text claim on such a shape belongs at one request in flight; concurrent arms carry the non-text claims.
6. **A gate's mechanism check must assert the CURRENT rule.**  `gate-draft-ctx.sh` grepped for the withdrawn two-arm server's `is a context of ANOTHER model (a draft head)` decline message, deleted at r352 — and the delivery's rule for a cross-model head is adopt-as-a-draft with its **own** cache, so the absence of a decline line asserted nothing.  The faithful check is the positive fact and arch-agnostic: **>= 2 distinct KV-cache geometries at load** (`(N cells, L layers)`), since a draft that viewed or aliased the target's memory would print one.

Record: `WORKLOG.md` 261123.012, `scripts/rocmlib.sh`.

## r360-wip (2026-11-23, `WORKLOG.md` 261123.013) — a policy flag is not a state flag, one predicate must serve the reserve AND the creation, and a log normalizer that drops a line form hides exactly what it should catch (`prefill-decode-arms` v2 STEP 6a/6c)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 6a/6c; nothing in `patches/` changed.

1. **`mmproj_use_gpu` is a POLICY flag (default ON) and says nothing about whether a projector is loaded.**  A pair-refusal predicate that tested it refused **every** shape for "multimodal input".  Only `params.mmproj.path` says a projector exists.  A predicate gating a *capability* must test the state, never the policy that would apply if the state were present.
2. **The reserve derivation and the context creation must call ONE predicate.**  The previous attempt computed an arena reserve from `params` alone and then consulted a separate refusal list when creating the second context, so a refused pair still left the arena several GiB smaller (V2).  `common_arms_pair_possible()` is pure and returns the REASON, so "why not" is loggable from either caller and the two cannot drift.
3. **A landing that creates the second context but routes nothing to it is worth its own oracle.**  With the decode arm created and idle, the pair's text is byte-identical to the single-context arm on 4B/1-GPU and 27B/3-GPU `-sm tensor`, so the *routing* landing (6d/6e/6f) starts from a proven-inert base and any text change is attributable to the routing.
4. **A log normalizer that keeps only one line FORM silently drops the rest.**  `norm-log.sh` matched `<level> <component> <function>:` and therefore dropped every single-tag library line (`llama_context:`, `llama_kv_cache:`, `resolve_fused_ops:`) — exactly the lines carrying a cache geometry, a memory identity or a fusion decision.  Keep every form and mask the volatile parts (addresses → `PTR`, decimals → `N`).
5. **`mmproj`, LoRA, backend sampling and `--sleep-idle` are per-context state machines, not shapes a second context can share.**  They belong on the pair's refusal list *by construction*: each assumes it is the only user of its context's sampler, adapters or load/unload state.

Record: `WORKLOG.md` 261123.013, `wip/prefill-decode-arms-v2/` STEP 6a/6c.

## r361-wip (2026-11-23, `WORKLOG.md` 261123.014) — a round implemented twice is a round that drifts; the shared step must take the CONTEXT that ran the batch (`prefill-decode-arms` v2 STEP 6d-1)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 6d-1; nothing in `patches/` changed.

1. **The sampling/emit/stop block of a server round is the part two arms must share; the batch composition is the part that may differ.**  `post_decode()`'s inline block became `slot_step(slot, ctx, tok_idx)`, and its `ctx` parameter is load-bearing: it is the context that RAN the batch, so `common_sampler_sample()` reads the right output buffer and `common_token_to_piece()` the right vocab without a branch.  A duplicated emit block drifts on the first change to either arm.
2. **A step that may finish a slot needs a return value the two callers can each act on.**  One caller is an `iterate()` lambda (it must `return` from that slot), the other a loop body (it must stop stepping that slot and take the next); `bool slot_step(...)` (false = finished and released here) is the smallest shape that serves both without a callback.
3. **A speculative verify round is NOT the same step and must not be folded in.**  It emits `n_accepted` tokens with per-position probabilities from the verify batch's rows, so it keeps its own loop; sharing `slot_step()` would mean passing a row list and a per-row prob mode — a second implementation wearing the first one's name.
4. **An extraction is only worth landing if it is provably inert.**  Same-slot text identity (2 slots, pair OFF and ON), the same hashes on a second shape (27B, 3 GPU tensor), a byte-identical startup shape and the delivery's slot-lifecycle gate (park) all had to hold *before* the routing was written on top.

Record: `WORKLOG.md` 261123.014, `wip/prefill-decode-arms-v2/` STEP 6d-1.
## r362-wip (2026-11-23, `WORKLOG.md` 261123.015) — a handover with no arm to receive it spins the server at 94 % CPU, `i_batch` belongs to the arm that batched the slot, and the pair's win is a LATENCY win (`prefill-decode-arms` v2 STEP 6d-2/6e/6f)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 6d-2/6e/6f; nothing in `patches/` changed.

1. **A handover that runs when the receiving arm does not exist takes the slot out of the only batch that would run it.**  `post_decode` handed every freshly generating slot to `ctx_dec` even when the pair was OFF (`ctx_dec == nullptr`), so the slot left the prefill arm's batch, nothing decoded it, and the main loop spun at **94 % CPU** with no output — a hang, not a crash, invisible to any text oracle.  Every "move a slot between owners" call must be gated on the owner existing, and the pair-OFF path must be byte-for-byte the old one.
2. **`server_slot::i_batch` belongs to the arm that BATCHED the slot, so the other arm must not read it.**  It is a row index into *that arm's* batch; read from the other arm it samples the wrong row, or a row with no logits (`GGML_ASSERT(logits != nullptr)` in `common/sampler`).  The ownership flag is a memory-safety property of the batching code: every iterate that touches a slot checks the arm first.
3. **Diagnosing a server hang: bisect the campaign commits, then `gdb` the live process.**  The repro (5-token prompt on `-np 2 -c 8192 --kv-unified`) failed on the working tree and passed on every committed landing back to the base, localising it in minutes; `thread 1 bt` named `pre_decode`'s lambda and 94 % CPU distinguished a spin from a deadlock.
4. **The pair's win is LATENCY, and it needs the wide chunk it exists for.**  4B/1 GPU with a 5246-token prefill: `-ub 2048` → decoder ITL **20.27 → 15.68 ms/token (−23 %)** and prefill **+25 %** (4935 → 6147 t/s, no longer paying for the decoder's rows), byte-identical output; at the default `-ub 512` the same measurement is **flat** (13.25 vs 13.16) because the decoder never waits for a whole chunk.  A gate must report the ubatch with the number.
5. **A concurrent multi-slot arm cannot carry a byte text claim.**  On the 27B 3-GPU tensor shape the pair matches the single-context server **exactly** at one request in flight; with two, one slot's answer varies run to run — on the unmodified delivery too (the interleaving picks the batch composition, the composition picks the kernels, V8).  Byte claims at one request in flight; concurrency carries the non-text claims.

Record: `WORKLOG.md` 261123.015, `wip/prefill-decode-arms-v2/` STEP 6d-2/6e/6f.

## r363-wip (2026-11-23, `WORKLOG.md` 261123.016) -- the pair FAULTS a host-expert shape under load, a census in a destructor must go to stderr, and a refused pair must reserve NOTHING (`prefill-decode-arms` v2 STEP 6e)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 6e; nothing in `patches/` changed.

1. **(CORRECTED at r364-wip: the mechanism is a slab work-base alias, not the remap — see r364-wip item 1 and `WORKLOG.md` 261123.017.  The refusal this item introduced has been removed.)**  **The two arms may NOT overlap when the prefill arm's step remaps process-wide device state.**  A 4-slot soak of the pair on 35B-A3B Q8_0 `-ncmoe 40` (host expert tier) faulted the GPU (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rms_norm_mul_rope_f32_qk_pair`) and aborted the server: the prefill arm's step remaps the MoE expert tables while the decode arm reads them.  The barrier deliberately does not serialise the two arms' `llama_process` calls (that overlap is the feature), so on a host-expert shape the overlap was deemed UNSAFE as built; the interim refusal of `-ncmoe > 0` in `common_arms_pair_possible()` was removed with the correction, and `gates/gate-arms-multislot.sh` reproduces the fault.
2. **A census printed from a destructor must go to STDERR.**  `~llama_kv_cache`'s reservation census at INFO was silently dropped at teardown (the log callback is already gone — the delivery's own rule for destructor diagnostics).  A gate asserting a teardown census reads "absent" and cannot tell that from a real failure.
3. **Never SIGKILL a server whose teardown you are about to measure — and never wrap it in an inner `timeout`.**  `timeout` forwards the signal it receives to its child, so a TERM to the process group reaches the server TWICE and its "second interrupt" path exits without running a destructor.  One signal, then wait for exit; the outer `timeout` is the bound.
4. **A reserve must be charged only when the thing it reserves for will exist.**  `COMMON_ARMS_RESERVE_MIB` (256, measured 157-235 MiB/device) is charged only when the pair is possible: the np=1 arm prints "reserves NOTHING".  V2's defect was the opposite and is now unrepresentable.
5. **A concurrent multi-request gate cannot carry a byte text claim, and its gate must say so.**  `gate-arms-multislot.sh` asserts survival, completion, the ownership census and the widest batch; the byte claims live in `gate-arms-n1-memory.sh` (one request in flight) and `gate-arms-itl.sh` (a fixed pair of requests).

Record: `WORKLOG.md` 261123.016, `wip/prefill-decode-arms-v2/` STEP 6e.

## r364-wip (2026-11-23, `WORKLOG.md` 261123.017) -- two live compute buffers must never share a slab work base, and a per-context routing flag must be per-thread (`prefill-decode-arms` v2 STEP 7a)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7a; nothing in `patches/` changed.  Corrects r363-wip item 1.

1. **Two contexts' COMPUTE buffers must never be given the same slab work base.**  `ggml_cuda_slab_work_alloc()` has one "narrow" (decode/verify) base at offset 0 and assumed ONE live narrow view per device.  A second `llama_context` keeps its own persistent compute buffer, so the pair's decode arm landed on the prefill arm's 1280 MiB view; one arm's prefill overwrote the other's activations and the K rope wrote KV rows at a garbage index.  Measured (35B-A3B Q8_0 `-ncmoe 40`, np 4, `GGML_CUDA_WORK_ALLOC_DEBUG=1`): `WORK_ALLOC ... narrow=1 ret_off=0.0 MiB` twice, 3 ms before `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rms_norm_mul_rope_f32_qk_pair`.  The delivery fixed this class once for the MTP draft (the `narrow2` top region; "without this they both aliased at base 0"); the rule is now **one pinned auxiliary region per extra context, stacked downward from the top of the VA, with the arena ceiling at the lowest pinned offset** (`DESIGN.md` I9).
2. **A "which context is allocating" flag must be per-thread, not process-wide.**  `g_slab_compute_narrow2` was a global set around a reserve; with two arms reserving on two threads the prefill arm inherited the decode arm's flag, was routed into the aux region, found a live view, fell back to `cudaMalloc` and failed the graph reserve (1280 MiB OOM) 1.3 s into the soak.  It is now a `thread_local` slot derived from the allocating context's own identity (`ctx_other` → draft, `memory_borrowed` → borrowing context).  Same pattern as r355-wip's per-context Meta view slot.
3. **An aux region's pinned offset must be passed to its commit, not recomputed.**  The pin releases `g_slab_mutex` to evict arena tables (the eviction re-enters the slab); recomputing the offset after re-taking the lock can land on a different ceiling if another context pinned in that window, so the commit validates the passed window against the other slots and declines instead of overlapping.
4. **The fault was NOT the MoE expert remap.**  Rung 1 of the ladder (both Q/K deferral fusions off, `GGML_CUDA_ROPE_QK_PAIR=0 GGML_CUDA_QK_PAIR_FWHT=0`) still faulted — in the *unfused* `rms_norm_mul_rope_f32<256,false,__half,0,0,false>` — and the arena-eviction lines that suggested the remap are the boundary moves of the second view.  `GGML_CUDA_QK_PAIR_FWHT=0` alone cannot disable the `rms_norm_mul_rope_f32_qk_pair<...,0,0>` instantiation: `fwht_n=0` is the PLAIN pair, whose switch is `GGML_CUDA_ROPE_QK_PAIR`.
5. **A "grew past the reserve expectation" WARN at teardown is not a new finding.**  `~llama_context` prints `compute buffer size ... does not match expectation` on the 4B `--concurrent` shape; it is present on the pre-change build too (stashing the change and re-running the A6 arm), so it is not a regression of this step.

Record: `WORKLOG.md` 261123.017, `wip/prefill-decode-arms-v2/` STEP 7a.

## r365-wip (2026-11-23, `WORKLOG.md` 261123.018) -- the VRAM outside the slab is the slab's *growth fuel*, not spare capacity, so an auxiliary compute buffer must come out of the arena (`prefill-decode-arms` v2 STEP 7b)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7b — a measured NEGATIVE result; 7a's pinned region stands.

1. **`GGML_CUDA_SLAB_HEADROOM_MIB` is load-bearing, and it is not interchangeable with arena.**  It is what `slab_extend` maps the arena's physical FROM; spending it on anything fixed starves arena growth.  Measured (35B-A3B Q8_0 `-ncmoe 40`, np 4, pair ON, headroom 1536): an aux compute buffer of 1280 MiB outside the slab leaves ~256 MiB, the arena cannot grow, `alloc_table_locked: arena alloc failed` fires 42 times, the cache disables those tables, and the run aborts inside a graph capture (`ROCm error: operation failed due to a previous error during capture`).  The same 1280 MiB taken from the ARENA (a pinned aux region) passes with one transient arena failure.  An auxiliary context's compute buffer is charged to the arena, deliberately.
2. **`GGML_CUDA_SLAB_NARROW2=0` is not a working fallback on a slab-armed host-tier shape.**  It places the aux buffer outside the slab — the same wrong budget — and the control arm aborts identically with no 7b code in the tree.  It remains an A/B switch for the *draft* path where the cushion is not the binding constraint, not a "quick fix".
3. **A deferred owner reserve does not help.**  The slab is created inside `llama_context`'s constructor (`sched_reserve()`, `src/llama-context.cpp`), so "allocate the aux buffer before the slab exists" postpones that reserve; the aux buffer would then be allocated from the same outside VRAM (the slab has not taken it only if the slab is also smaller).  The only variant that keeps the arena intact is a bigger reservation (`GGML_CUDA_SLAB_RESERVE_MIB`), which shrinks the slab at creation — the same arena loss.

Record: `WORKLOG.md` 261123.018, `wip/prefill-decode-arms-v2/` STEP 7b.

## r366-wip (2026-11-23, `WORKLOG.md` 261123.019) -- the prefill -> decode compute-buffer drop is a process-wide mutation and races a second context's graph capture; a host-tier soak must pin the expert-residency prior (`prefill-decode-arms` v2 STEP 7d)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7d.

1. **A compute-buffer drop must not run while another context is inside `llama_process()`.**  The drop releases the wide-prefill layout: it moves the movable-boundary slab's work boundary and re-arms stood-down MoE arena tables.  With a second context capturing its graph on another thread, the capture fails: `ROCm error: operation failed due to a previous error during capture` at the next kernel launch (then `operation would make the legacy stream depend on a capturing blocking stream` in the async-input ring, a consequence).  INTERMITTENT: on the two-arm server, 35B-A3B Q8_0 `-ncmoe 40` np 4 — PASS 3/3, then FAIL 3/3, then FAIL 1/PASS 1, and **PASS 3/3 with `LLAMA_DROP_COMPUTE_BUFFERS=0`**.  A text/hash oracle cannot see it: the run either aborts or is correct.  Exposure removed for the pair by `llama_context_disable_compute_buffer_drop()` (both arms), cost nil (arena 25537 MiB and expert hit-rate 1.0 identical to the drop-on arm).  The proper answer for a future second-context design is a barrier around the drop, not a permanent disable.
2. **`MOE_EXPERT_HEATMAP` DEFAULTS TO WRITING the persisted map**, so two host-expert runs in a row start from different residency priors — and residency selects the MoE kernel set (r89).  That flipped a gate's outcome between two sessions of the SAME binary (the map was rewritten at 17:06:20 by the session's own soaks).  A host-expert gate must pin `MOE_EXPERT_HEATMAP=load`.
3. **A "PASS 3/3" is not a stable-rate claim when the arm is intermittent.**  Re-measuring the same binary after the environment drifted (item 2) reversed the verdict; a soak gate's record should state the repeats and the prior it pinned.

Record: `WORKLOG.md` 261123.019, `wip/prefill-decode-arms-v2/` STEP 7d.

## r367-wip (2026-11-23, `WORKLOG.md` 261123.020) -- an auxiliary compute region must be charged to the slab RESERVE up front, and the slab's `mapped` is not the arena's extent (`prefill-decode-arms` v2 STEP 7c)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7c.

1. **Charge an auxiliary context's compute region to the slab reserve, not to the arena's headroom.**  With `reserve = headroom + aux` the region is mapped from the **unmapped VA spare** and no arena table is evicted at load (measured: 1 → 0 `arena alloc failed` lines on 35B-A3B `-ncmoe 40` np 4, the region at `[26.31, 27.56] GiB` labelled `unmapped VA spare`).  Taking it from the headroom (STEP 7b) starves `slab_extend` and aborts (r365-wip); taking it from the arena (unreserved, STEP 7a) costs one eviction pass.  The figure is shape-dependent (1280 MiB on that shape, 512 MiB per auxiliary context on Gemma4 26B-A4B + MTP), so the slab logs it once per slot with the reserve that would host it.
2. **`ggml_cuda_slab::mapped` is the slab's VMM extent, not the arena's.**  An aux region pinned ABOVE the arena grows `mapped`, so a second pin's eviction test ("is the arena mapped over my window?") reads the slab and evicts tables that are not there (measured: Gemma4, both regions 512 MiB, slot 1 reported `1024 MiB evicted` with the arena's mapped top exactly at slot 1's base).  Track the arena's extent separately (`mapped_arena`: seeded at init, grown by `slab_extend`, never moved by a pin) and read it in `arena_top()` and in the pin.

Record: `WORKLOG.md` 261123.020, `wip/prefill-decode-arms-v2/` STEP 7c.

## r368-wip (2026-11-23, `WORKLOG.md` 261123.021) — a `thread_local` slot that selects state inside a SHARED buffer must be bound on every path that builds or resolves a graph, not only when a state variable changes (`prefill-decode-arms` v2 STEP 7e)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7e (a defect in this campaign's STEP 4).

1. **A "the requested state is already the current state" early return is not a statement about a `thread_local` selection.**  STEP 4 made the Meta backend's view slot a per-context identity and bound it in `sched_reserve()` and after the early return in `sched_alt_select()`; the main scheduler's state is the default, so the ordinary `llama_process()` path returned before binding and the slot stayed whatever the **last context on that thread** had bound.  Two contexts whose graphs share one Meta buffer then build, allocate AND resolve under each other's view containers, and the view lookup yields a null tensor: `GGML_ASSERT(tensor)` in `ggml_backend_tensor_set_async` (measured: Flash-Next GSQ-RCO IQ3_S + the external shared MTP head, 3 devices `-sm tensor -mg 0`; the delivery build reads 86 chars `be69e274b66d`, the campaign's STEP 4 build aborts rc=134; binding before the early return plus at the top of `graph_compute()` restores the delivery's text).  Bind where the graph is built/resolved, not where a flag changes.
2. **A gate's shape can be the reason a defect survives it.**  `scripts/gate-draft-ctx.sh` owns the external draft head and passed on the broken build, because its arms are 1 device `-sm layer` (no Meta backend in the path) while the arm it documents as negative-tested at r348 — 3 devices `-sm tensor` — is the one that broke.  A gate that validates a *feature* on the cheapest shape does not validate the *splits* the feature is used on.

Record: `WORKLOG.md` 261123.021, `wip/prefill-decode-arms-v2/` STEP 7e.

## r369-wip (2026-11-23, `WORKLOG.md` 261123.022) — a gate's non-vacuity line is what catches a silent fallback, and an anchor's PROVENANCE decides what it can prove (`prefill-decode-arms` v2 STEP 8)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 8.

1. **A "plain == drafter" text comparison is vacuous when the drafter never initialised, so a gate must assert the MECHANISM (`#gen drafts > 0` AND `#acc drafts > 0`) and name the initialisation error.**  Measured here on a HARNESS bug: the Flash-Next adaptive arms were first run at `--spec-draft-n-max 2` (copied from `scripts/gate-draft-ctx.sh`, whose `draft-mtp` arm is not adaptive).  The adaptive controller's `n_min_adaptive` default is **3** and landed WITH its validation in delivery **block 02** (`git log -S n_min_adaptive`), so max 2 is self-contradictory: the library says so (`E failed to initialize speculative decoding context: invalid adaptive draft range: n_min_adaptive=3, n_max=2`) and continues as a PLAIN run with 0 drafts — on the campaign build and on the delivery tip `089f90067` alike.  The SAME arms at `--nmax 7` draft and accept on both models (73..213 drafts per axis).  **No delivery change** (the maintainer's decision, 2026-11-23): an invalid flag pair is rejected loudly enough, and `draft-mtp-adaptive` is a shipping feature this campaign must not constrain.  A harness that drives it must use a valid ceiling.
2. **An inertness anchor is only evidence if it predates the change, so the gate must print each anchor's provenance.**  A1/A2/A3 and the 4B server startup shape were recorded at STEP 0 on the r353 delivery tree; phi-4's row and the other three startup shapes were recorded at STEP 8 and are a regression LOCK, not evidence of inertness.  Recording an anchor after the fact and calling the gate green would launder the change it is supposed to catch — so `--record` refuses to overwrite an existing row and every row prints its provenance.
3. **A gate must not hold the GPU flock across a harness that takes the same flock.**  `flock` is not reentrant across processes: the gate's whole-run lock plus `mtp-axis.sh`'s own lock deadlocked silently (the box idle for 5+ minutes with `flock -w 900 9` waiting on the gate's own fd).  Hence `mtp-axis.sh --no-lock` for a caller that already holds it.

Record: `WORKLOG.md` 261123.022, `wip/prefill-decode-arms-v2/` STEP 8.

## r370-wip (2026-11-23, `WORKLOG.md` 261123.023) — a context that BORROWS a memory must inherit the memory's KV types: `llama_cparams::type_k`/`type_v` have no default initializer, so an unassigned one is stack garbage (`prefill-decode-arms` v2 STEP 7f)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7f (a defect in this campaign's STEP 2).

1. **`llama_cparams::type_k`/`type_v` are plain `ggml_type` fields with no default initializer, assigned ONLY in the context's own-memory branch.**  A borrowing context carried uninitialized stack, and the graph builders that pick between quantized-aware attention arms read it: qwen4exp's `qwen4exp_qsa_sparse()` hands `cparams.type_k` to `qsa_op_supported()`, which builds a probe tensor of that type, so the value reached `ggml_new_tensor_4d` and aborted at `GGML_ASSERT(type >= 0 && type < GGML_TYPE_COUNT)` (measured: Flash-Next + the pair on 3 devices `-sm tensor`, 2 of 3 runs; the instrumented values differed per run — 21900, 22095 — hence intermittent, and invisible on models whose builders never read the field, i.e. 27B and 35B-A3B).  **Rule:** a field that selects a code path and has no default initializer must be assigned on EVERY branch of the constructor.  A borrower's KV types are a property of the memory it borrows: mirror the OWNER's, not the requester's tag (verified with `-ctk q8_0 -ctv q8_0`: both arms read the same text).
2. **A defect that only bites when a *second* consumer exists is invisible to every single-context gate, and a shape matrix is the instrument that finds it.**  STEP 8's five gates all passed on this build, including a 3-device `-sm tensor` four-axis arm, because the field is only read by a builder the *borrower* reaches differently (a probe at `n_ubatch = 3` vs 512).  STEP 9's per-shape matrix read the same binary 3x per arm and caught it at 2/3.

Record: `WORKLOG.md` 261123.023, `wip/prefill-decode-arms-v2/` STEP 7f.

## r371-wip (2026-11-23, `WORKLOG.md` 261123.023) — a byte claim inside the ITL gate is a lottery, and one run of a throughput harness is a measurement, not a rate (`prefill-decode-arms` v2 STEP 9)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 9.

1. **The one gate whose point is two requests in flight cannot also make a byte claim.**  `gate-arms-itl.sh` asserts a decoder's ITL through a 5k-token prefill — two requests, deliberately.  The concurrent arm's batch composition (and so the kernel set) depends on arrival timing, so answers are timing-dependent even on the UNMODIFIED single-context server (r362-wip item 5).  Measured: one run read `36216e77db27` (off) vs `68584f8dcc40` (on); 3 repeats per arm then read `36216e77db27` **6/6**; at `-ub 4096` the *OFF* arm read `3c54ba65350c` where the 512/2048 arms read `36216e77db27`.  A hard text check there reports a near-tie as a defect; keep the byte claim at one request in flight and print the hashes as INFO.
2. **A single run of a throughput harness is a measurement, not a rate — and it can be wrong in both directions.**  One ITL run read `-ub 2048` as 1028.8 ms (off) → 961.9 ms (on), −6.5 %; the 3-repeat set puts the same arm at 1300-1310 ms → 964-1088 ms, −22.8 %.  The pair's own number was stable; the baseline was the outlier.  The measured trade (4B, 5246-token prefill against a 64-token decode): `-ub 512` ITL −6.8 % / prefill +20.0 %, `-ub 2048` −22.8 % / +24.1 %, `-ub 4096` −23.9 % / +19.4 % — the win grows with chunk width, and prefill is FASTER because the decoder's row no longer joins its batch.

Record: `WORKLOG.md` 261123.023, `wip/prefill-decode-arms-v2/` STEP 9.
## r372-wip (2026-11-23, `WORKLOG.md` 261123.024) — a per-BUFFER cache inside a shared backend is shared state: the Meta split-state cache must be partitioned by view slot like the containers are (`prefill-decode-arms` v2 STEP 7g)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7g (a defect in this campaign's STEP 4).

1. **STEP 4 partitioned the Meta backend's view CONTAINERS per view slot and assumed the split-state cache went with them; the cache is a per-BUFFER member (`split_state_cache[8]` + one `_cur`/`_used`/`_tick`), and the buffer is the tensor-split backend's, shared by every context on those devices.**  `get_split_state()` WRITES it while walking a graph (erases, recycles an LRU version with `clear()`, moves `_cur`), so two contexts computing at once resolved split states through one version pointer and one thread cleared a version the other held an iterator into: SEGV in `ggml_backend_meta_get_split_state`, measured on the decode arm's thread 2 of 3 runs (Flash-Next, 3 devices `-sm tensor`, np 2, one slot decoding while another prefills).  **Rule:** a cache on a per-BUFFER object is shared state the moment two threads compute; partition it by the same selector the containers use (the `thread_local` view slot), including its version bookkeeping.  Invisible with one request in flight (every sequential gate passed) and on one device (no Meta backend armed).
2. **The same measurement found a second, still-open blocker: hipBLASLt inside a graph capture with a second context.**  `Hip error: 'operation would make the legacy stream depend on a capturing blocking stream' (906)` from `hipblaslt.cpp` in `ggml_cuda_graph_evaluate_and_capture`, on the decode arm, 2 of 3 runs, *after* the cache fix.  Disabling either hipBLASLt (`ROCBLAS_USE_HIPBLASLT=0`) or the capture (`GGML_CUDA_GRAPH_MAX_TOKENS=0`) removes it, at very different cost on that shape: capture-off reads **22.9 ms/token** (ITL −57.5 % vs the single-context arm), hipBLASLt-off **41.2** (ITL −13.8 %).  This is the STEP 7d family (a process-wide/library hazard vs a second arm's capture): remove the exposure before promotion; which escape the pair pins is a design decision, not a gate.

Record: `WORKLOG.md` 261123.024, `wip/prefill-decode-arms-v2/` STEP 7g.

## r373-wip (2026-11-23, `WORKLOG.md` 261123.024) — the ITL win is the CHUNK WAIT it removes, so it is shape-dependent: −57 % on a shape with a 2 s chunk against a 23 ms decode, −6 % on one whose own decode is 64 ms (`prefill-decode-arms` v2 STEP 9)

1. *No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 9.

Measured with 2-3 repeats per arm, slot A decoding 64 tokens while slot B prefills 5246 tokens (`baseline/itl-arm.sh`): 4B Q8_0 1 GPU `-ub 2048` 20.38 → 15.74 ms/token (**−22.8 %**, prefill +24.1 %); Flash-Next 3 devices `-sm tensor` `-ub 4096` 53.83 → 22.89 (**−57.5 %**, prefill +21.8 %); 27B Q8_0 3 devices `-sm tensor` `-ub 2048` 64.45 → 60.30 (**−6.4 %**, prefill +35.6 %).  The single-context ITL is `own decode cost + the chunk waits it eats`, and the pair removes the waits — so the *relative* win is largest where a chunk is long against a short decode, shrinking to ~6 % where decode is already 64 ms/token.  PREFILL is faster on every shape (+18…+36 %): the decoder's row no longer joins its batch.  A shape matrix quoting one number for "the pair's speedup" is wrong by construction.

**Confirmed at delivery defaults after STEP 7h's barrier** (hipBLASLt ON, capture ON): 27B 3 devices `-sm tensor` `-ub 2048` 64.51 → 59.64 ms/token (**−7.5 %**, prefill +31.4 %) and `-ub 4096` 64.03 → 60.93 (−4.8 %, +25.1 %); Flash-Next `-ub 4096` 53.99 → 23.31 (**−56.9 %**, +21.7 %).  The barrier removed an abort (r374-wip) and did not change the shape dependence.

Record: `WORKLOG.md` 261123.024, `wip/prefill-decode-arms-v2/` STEP 9.

## r374-wip (2026-11-23, `WORKLOG.md` 261123.025) — the library call that cannot run during a capture is its LAZY HANDLE CREATION, and the thread that aborts is not the thread that failed (`prefill-decode-arms` v2 STEP 7h)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 7h.

1. **A HIP library that touches the LEGACY (blocking) stream cannot be used while another thread records a graph — and on this ROCm line the call that trips is `hipblasCreate`, not the GEMM.**  Creation initialises hipBLASLt, which synchronises the legacy stream, and it happens lazily on the FIRST GEMM of every (context, stream, device) — exactly what a freshly started decode arm issues while the prefill arm records.  Guarding the GEMM dispatch alone left the abort at 2 of 3 runs; guarding creation took it to 7 of 7 clean, and no GEMM is ever recorded INTO a capture on that shape (an instrumented run logged zero).  **Rule:** when a library is not capture-safe, guard its *initialisation* as well as its dispatch.
2. **The aborting thread is not the failing thread.**  The sticky HIP error surfaced on the capturing thread's next kernel launch (`ggml_cuda_op_swiglu` → `unary_gated_cuda`), while the library error was set by the other arm.  Three hypotheses were killed by measurement: exclusive GEMMs did not move the failure rate; an instrumented build showed zero BLAS calls inside any capture; the stack alone pointed at a `swiglu` launch.  A crash whose stack names a kernel launch is evidence about the *sticky* error, not the failing call — instrument the boundary (who creates what, when).
3. **The trigger is a conjunction, so every single-variable probe comes back "clean":** it needs two arms that overlap, a graph capture, AND hipBLASLt.  With one request in flight (every gate), or capture off, or `ROCBLAS_USE_HIPBLASLT=0`, the shape passes — five gates and a 7-shape matrix were green on the same binary.  A concurrency defect on a two-context design needs an arm with two computes in flight.

Record: `WORKLOG.md` 261123.025, `wip/prefill-decode-arms-v2/` STEP 7h.

## r375-wip (2026-11-24, `WORKLOG.md` 261124.001) — a DRAFT context may keep no `ctx_other`, and then it shares the target's compute base (`prefill-decode-arms` v2 STEP 10)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 10.

1. **`cparams.ctx_other` is not "am I a draft context" — the constructor keeps it only for the archs that need a target VIEW** (`gemma4-assistant`, `eagle3`, `dflash`, `qwen4exp`; `llama-context.cpp`, "TODO: more generic").  An **embedded MTP head of a qwen35 target** (the 27B/35B MTP shapes, the delivery's own MTP path) has its own `tok_embd`/`output`, so `ctx_other` is `nullptr` and `slab_aux_slot()` returned 0: the draft's compute buffer took the same slab narrow base as the target's.  On the single-context server that is SAFE only because the two contexts are serialised on one thread (both buffers are scratch, dead between steps); with two arms it is two live views of one base.
2. **Measured**: 35B-A3B Q8_0 `-ncmoe 40`, pair + `draft-mtp-adaptive` n_max 7, 4 slots, `GGML_CUDA_WORK_ALLOC_DEBUG=1` — `GRAPH_RESERVE ctx=<draft> is_draft=0` and `WORK_ALLOC need=512 narrow=1 ret_off=0.0` (base 0) for the draft while the decode arm held its own region, and `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rms_norm_mul_rope_f32_qk_pair` 15 s into the soak (40/40 requests failed).  **Rule:** a context running CONCURRENTLY with its target needs its own compute scratch, and the flag must be explicit (`llama_context_params::ctx_aux`), because the arch-derived `ctx_other` answers a different question.
3. **The same class covers `draft-simple`** (its own model, no `ctx_other`): the spec init sets `ctx_aux` for every draft context it creates **when the pair is live** (`ctx_tgt_alt != nullptr`), and only then, so the single-context layout (and every A1-A6 anchor and rate) is untouched.

Record: `WORKLOG.md` 261124.001, `wip/prefill-decode-arms-v2/` STEP 10.

## r376-wip (2026-11-24, `WORKLOG.md` 261124.001) — an allocation and a cross-stream event wait are NOT capturable by another thread: the capture barrier must cover both (`prefill-decode-arms` v2 STEP 10)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 10, extending r374-wip's barrier.

1. **A device allocation may not overlap another thread's graph capture.**  The driver refuses it and POISONS the capture; every later launch fails with `operation failed due to a previous error during capture` — so the aborting thread (`hipStreamSynchronize` inside `ggml_backend_cuda_buffer_set_tensor`) is not the failing one (r374-wip item 2 again).  Measured: 4 slots on the host tier + a drafter, the prefill arm re-reserved 3 x 768 MiB while the decode arm captured its verify graph → 40/40 requests failed.  **Rule:** `ggml_cuda_capture_excl_guard` (EXCLUSIVE, skipped on the recording thread, whose own pool allocations are part of the capture) in `ggml_backend_cuda_buffer_type_alloc_buffer` — the slab path maps VA and evicts arena tables, so it is an allocation too.
2. **A dependency on another stream's work is not capturable either**: `hipStreamWaitEvent` issued while a graph is recorded fails with `dependency created on uncaptured work in another stream`.  Same fix, SHARED side: `ggml_backend_cuda_event_wait` and the peer staging copy (`ggml_cuda_peer_copy_staged`, which waits on its own `d3d`/`done` events).  Measured once in three soaks.
3. **Reserve a lazily-reserved second context UP FRONT at its widest batch** (`llama_graph_reserve` at pair creation): it removes both window classes on every shape (the widest layout is allocated before either arm has anything in flight) and lets the slab's aux region be sized from the real layout (r377-wip).

Record: `WORKLOG.md` 261124.001, `wip/prefill-decode-arms-v2/` STEP 10.

## r377-wip (2026-11-24, `WORKLOG.md` 261124.001) — the slab's AUX regions: a slot off-by-one, a pin that could not grow, and a hole that was "mapped" but absent (`prefill-decode-arms` v2 STEP 10)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 10 (`ggml-cuda-slab.cu`, the file blocks 12/15 own).

1. **The floor call passed a 1-based slot where the CUDA side takes 0-based** (`slab_aux_slot()` returns 1/2, the alloc path does `g_slab_compute_aux - 1`, `llama-context.cpp` passed it un-subtracted).  So `slab_aux_floor` pinned a PHANTOM region one slot up — visible as `could not map ... aux narrow-3` on a shape with ONE aux context — and the real region was always sized by the first ALLOCATION.  **Rule:** two call sites of one 1-based/0-based convention must be fixed together.
2. **An aux region could not grow, and the first request is NOT always the widest layout** (the pin's comment claimed it was).  Measured: the pair's decode arm reserves its prompt graph first (768 MiB) and its verify-width graph after (1280 MiB) → the pin refused the second for the whole run and the buffer took a plain `cudaMalloc` *while the arena had given up 1280 MiB for it*.  Now: a pin grows when nothing is live at its slot, and the commit maps only the new part below the old base.
3. **A second aux region stacks BELOW the first, into the hole the first pin left.**  `s.mapped` jumps to the pin's END, so the VA between the arena's top and the pinned base counts as mapped and has no physical behind it → a device write there is `HSA_STATUS_ERROR_MEMORY_FAULT` ("Page not present"), measured at LOAD in `ggml_cuda_ain_batch` with a 512 MiB draft region under a 1280 MiB borrowing region.  The commit now maps a region entirely below the extent (and declines if the range really is mapped).  **Rule:** `mapped` is an extent, not a map.
4. **The census line is the operator's mechanism**: after these fixes the log reads `3328 MiB would host every auxiliary region (headroom 1536 + aux 1792)` on the 35B-A3B pair+MTP shape, which is the `GGML_CUDA_SLAB_RESERVE_MIB` to set (zero evictions at that value, both regions from the unmapped spare).

Record: `WORKLOG.md` 261124.001, `wip/prefill-decode-arms-v2/` STEP 10.

## r378-wip (2026-11-24, `WORKLOG.md` 261124.001) — re-admitting a drafter to two contexts: what the text oracle must assert (`prefill-decode-arms` v2 STEP 10)

*No delivery revision:* `wip/prefill-decode-arms-v2/` STEP 10.

1. **A text claim alone is VACUOUS for a drafter on the pair.**  If the drafter reads the wrong target context (the prefill arm's rows instead of the batch's), every draft is garbage, every one is rejected, and the text is unchanged — the run looks perfect and the feature is silently dead.  The gate must assert drafts were **accepted** (`#gen drafts > 0` AND `#acc drafts > 0`) as well as the decode-arm census.  Measured non-vacuity on the pair: 34/25, 32/26, 32/26 (48-token arms) and 74-181 drafts with 73-161 accepted (600-token axes).
2. **A verify step emits up to `n_max + 1` tokens, so a soak's "two decoders shared one decode batch" check needs more rounds to see the overlap**: at 16 tokens per request a decoder finishes in ~6 decode-arm steps, and one of eight 10-round soaks never saw `widest batch >= 2` (no fault, no error — the CHECK failed).  20 rounds: 2/2.
3. **The pair's four-arm claim is `pair+draft == pair+none == single+draft == single+none`**, one fresh process per arm, one request in flight, `-lv 4` (server text comes over HTTP, so the census cannot pollute it).  Identical on 3 devices f16 (`f2753e13e419`), 3 devices q8_0 (`f2753e13e419`) and 2 devices f16 (`0f06ed90e017`).

Record: `WORKLOG.md` 261124.001, `wip/prefill-decode-arms-v2/` STEP 10.

## r379-wip (2026-11-24, `WORKLOG.md` 261124.002) — the two-arm reserve is a COUNT of auxiliary compute regions, one per auxiliary context (`prefill-decode-arms` v2, the maintainer's decision)

*No delivery revision:* `wip/prefill-decode-arms-v2/`.

1. **A reserve for "the pair" is the wrong shape: what the arena must hold back is ONE pinned compute region per auxiliary context.**  `common_arms_reserve_derive()` returns `{n_aux, bytes}` and the log names the arithmetic; it replaced the flat `COMMON_ARMS_RESERVE_MIB` (1280 MiB for "the decode arm") so a third decode-band context is charged without editing a constant.
2. **Do NOT count a context twice.**  A speculative drafter's context needs a region too, but its charge is `common_draft_reserve_derive()`'s `compute` term (derived, or the flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` fallback), so `n_aux` counts only the decode arm today.  Counting both withholds 2560 instead of 1280 MiB of arena on the measured shape — reserve 6144 vs 4864 MiB, with nothing using the difference.
3. **Measured, and the number to expect:** 35B-A3B Q8_0 `-ncmoe 40` np 4 + `draft-mtp-adaptive` n_max 7 (host expert tier, slab armed) — regions: decode arm 1280 MiB at 32 verify rows, draft 512 MiB; arena reserve 4864 MiB; arena 17467.5 → 16192.5 MiB vs the pair off, hit rate 0.9173 → 0.8968, generation 52.94 → 48.22 t/s, text identical.  The slab's calibration line states the total to set (`3328 MiB would host every auxiliary region (headroom 1536 + aux 1792)`), and the region grows with the verify width (`n_parallel x (n_max+1)`), so a much wider verify batch is a re-measurement.

Record: `WORKLOG.md` 261124.002, `wip/prefill-decode-arms-v2/`.

## r380-wip (2026-11-24, `WORKLOG.md` 261124.003) — a stale TOOL binary beside a fresh `libllama` segfaults, and the delivery sweep owes the whole-set build FIRST (`prefill-decode-arms` v2 STEP 11/12)

*No delivery revision:* `wip/prefill-decode-arms-v2/`, `archive/work/prefill-decode-arms/artifact-r382/`.

1. **`llama-perplexity` (and `llama-gen-docs`) segfaulted with ESegv on start, and it was a STALE BUILD ARTIFACT — not a defect in the change under test.**  The tools are thin execs plus a `libllama-<tool>-impl.so` plugin linked against `libllama`; the campaign only rebuilt `llama-cli`/`llama-server`, so those two plugins were 8 hours older than the `libllama` later landings changed (a struct layout moved), and they died before printing a line.  **Rule:** build the whole `all` profile (`~/bin/build-llama-rocm`) BEFORE the gate ladder; when a tool segfaults on start, read `ls -la build-*/bin` before the diff.  Four `llama-*-cli` binaries from an older CMake config (`llama-{minicpmv,qwen2vl,llava,gemma3}-cli`, 2026-11-21) are still there and unused.
2. **`check-gen-docs.sh` FAILing on a campaign tree is the EXPECTED answer when the campaign adds an option** — the rows appear in `tools/server/README.md` and nothing else.  The delivery's rule (one regeneration, folded into the last block touching `common/arg.cpp`) means the regeneration belongs to the CANDIDATE, and the check is green on the applied candidate tree.
3. **A `beta/` candidate is `format-patch` output, cut against the RELEASE TREE, and neither is optional.**  `apply-all.sh --include-beta` runs `git am <beta>/*/*.patch` AFTER the release blocks (strictly, one commit each), so (a) a base-relative patch cannot apply, and (b) a plain `git diff` is not `git am`-able ("Patch format detection failed").  Both were true of `HANDOVER.md` §12.1's `git diff <base>` instruction; the previous artifact (30 files, release-tree-relative) was the counter-example.
4. **The candidate is `release.json.tree -> campaign tree` (`27db9bfd4 -> 84ffb1ef1c`, 42 files, +2854/-715) and the replay is the proof it is the campaign:** `apply-all.sh` at `919794500` reproduces `.tip` `089f90067` exactly, the 19 `steps/` replayed in chronological order reproduce the campaign tree `14dfb1f64` exactly, and one `git am` of the candidate on the release tree reproduces `84ffb1ef1c` exactly.
5. **A gate whose default model is ABSENT fails as a `no model at ...` usage error, and that reads exactly like a defect.**  `gate-kv-residency.sh`'s `MODEL_POOL` (`.../Flash-Next/GSQ-IQ3_XXS/...`) and the `-Q8_0` MTP sidecar its `DRAFT_POOL` derives were both missing at the sweep's start, while `gate-draft-ctx.sh` already defaulted to `GSQ-RCO-IQ3_S` — so the sweep first ran the gate on `GSQ-RCO-IQ3_S` (PASS), then, with the model tree restored, on **its own defaults** (PASS, 89.07 % pool hit rate).  **An environment gap, NOT delivery gate debt** (the name is the gate's own documented shape, its arms are self-referential, no anchors to re-record; `TODO` #369 covers the three gates whose anchors DO bind them to a model class).  Check that every gate's default model exists BEFORE the ladder; read a failure as `check the box` first, `check the diff` second.

Record: `WORKLOG.md` 261124.003, `wip/prefill-decode-arms-v2/` STEP 11/12.

## r381-wip (2026-11-24, `WORKLOG.md` 261124.004) — a slot teardown must QUIESCE the arm that may be mid-round on it (`prefill-decode-arms` v2 STEP 13, from a beta tester)

*No delivery revision:* `wip/prefill-decode-arms-v2/`, `archive/work/prefill-decode-arms/artifact-r382/`.

1. **A main-thread `release()` of a DECODE-owned slot is a data race, and `server_slot::release()` had no arm guard on the CANCEL path.**  Aborting one of two long generations (a client disconnect → a `SERVER_TASK_TYPE_CANCEL`) released the slot the decode arm had ALREADY collected for its round: `reset()` zeroed `stats` (`t_start = 0`, `n_gen = 0`) and the task, and the arm's per-slot step — which runs after `llama_process()` returns — saw `n_gen == 0`, took the first-token branch, and aborted at `GGML_ASSERT(t_start > 0)` (`tools/server/server-common.h`).  **Rule:** taking a slot away from an arm is two steps, both under the arms mutex — (a) clear the ownership so no LATER round claims it, (b) wait for the round that already holds it.  `release_slot()` is that; the claim (`server_slot::arm_busy`) must be taken in the SAME critical section that COLLECTS the round's slots, and cleared on every exit path (an uncleared claim deadlocks the next release).
2. **Reproduce with `pair OFF` before blaming the feature, and the other way round:** the same recipe died 2 of 2 with the pair ON and survived 25 of 25 with it OFF — that pair of numbers classifies a crash as the arms path.  `gates/gate-arms-cancel.sh` is the regression instrument: it fails on the pre-fix build (round 2) and passes after, and it asserts non-vacuity (`the decode arm is generating: 2158 step(s), 25 handover(s), widest batch 2`) because an ABORTED request never sets `finish_pending` and so can never print the census line.

Record: `WORKLOG.md` 261124.004, `wip/prefill-decode-arms-v2/` STEP 13.

## r382-wip (2026-11-24, `WORKLOG.md` 261124.004) — the FD ceiling: RCCL's IPC rings cost ~646 descriptors per context, and `FD_SETSIZE` is not raisable for a prebuilt library (`prefill-decode-arms` v2, beta tester report)

*No delivery revision:* the measurement only; the fix is not landed.

1. **A `-sm tensor` split on 3 devices + the pair aborts with `*** bit out of range 0 - FD_SETSIZE on fd_set ***`, and it is descriptor exhaustion, not memory.**  Measured on Flash-Next `-ncmoe 48` + the attendance pool: **686 fds (646 `/dev/shm/nccl-*`) with the pair OFF, 1356 (1292) with it ON, 568 with 2 devices, 10 on one GPU.**  Every `llama_context` brings up its own RCCL comm layer (`GGML_CUDA_ALLREDUCE=auto` inits RCCL EAGERLY, host-expert shape or not), so a second context doubles the rings past `FD_SETSIZE` = 1024.  The DELIVERY alone already sits at 646/1024 on this shape.
2. **`FD_SETSIZE` cannot be raised for the offender.**  It is a compile-time constant of the TU that expands `__FD_SET` (glibc's inline check), and the `select()` is inside a PREBUILT library — there is no `select()` in this tree (vendored httplib 0.67 is thread-per-connection).  `ulimit -n` is unrelated (524288 here).
3. **`GGML_CUDA_ALLREDUCE=ce` removes the whole class: 11 fds with the pair OFF and 11 with it ON.**  The CE chain never brings RCCL up.  It is a supported selector value and its large-tensor arm measures FASTER than RCCL's on a 3-device config (pp2048 2227 vs 2187 t/s), but `ggml-cuda.cu`'s dual-arm default prefers the RCCL ring for host-resident experts, so it is a trade until the pair stops carrying a second RCCL.
4. **Do NOT "fix" this by sharing one communicator between the two contexts.**  The two arms compute concurrently (that is the feature) and a collective's ORDER must match on every rank; two unsynchronised arms cannot guarantee that, and any local lock orders them differently per rank.  The sound directions are a per-context all-reduce chain for the decode context (it only reduces decode-sized tensors) or a smaller RCCL descriptor footprint.

Record: `WORKLOG.md` 261124.004, `wip/prefill-decode-arms-v2/`.
## r383-wip (2026-11-24, `WORKLOG.md` 261124.005) — ONE RCCL comm layer per process: an auxiliary context must never add another (`prefill-decode-arms` v2 STEP 14, from a beta tester)

*No delivery revision:* `wip/prefill-decode-arms-v2/`, `archive/work/prefill-decode-arms/artifact-r382/`.

1. **A second `llama_context` on a `-sm tensor` split aborted with `*** bit out of range 0 - FD_SETSIZE on fd_set ***`, and it was the FD COUNT, not memory.**  RCCL's IPC rings cost one `/dev/shm/nccl-*` descriptor per peer per channel = **646 open fds per comm layer** on 3 devices; the delivery alone is at 63 % of `FD_SETSIZE` (1024).  Measured: 686 fds (pair off), 1356 (pair on), **2026** (target + MTP draft + decode arm), 568 (2 devices), 10 (1 GPU).
2. **`FD_SETSIZE` is not raisable for the offender.**  The range check is glibc's inline `__FD_SET`, expanded in the CALLER's TU, and the `select()` that trips is inside a PREBUILT library (RCCL/ROCr) — there is no `select()` in this tree and the vendored httplib is thread-per-connection.  `ulimit -n` is unrelated (524288 here).
3. **The rule: an AUXILIARY context uses the copy-engine chain; exactly one RCCL comm layer exists per process.**  "Auxiliary" is the identity `slab_aux_slot()` already defines (`ctx_memory` borrower, `ctx_other` draft view, `ctx_aux`); `llama_context` asks for CE for it (a capability-probed, consume-once backend proc) AND ggml-cuda refuses a second `ncclCommInitAll`, so the invariant does not depend on the request arriving.  Free where it applies: an auxiliary context only reduces decode-sized tensors, which every chain routes to the internal pipeline; the PREFILL context keeps the ring (pp2048 809 vs 604 t/s on CE, `ggml-cuda.cu`).  After: 686 / 686 / 686 (base / pair+drafter / pair+drafter) = **0 extra fds**, text unchanged.
4. **Behind it (OPEN then, FIXED in r384-wip):** a 2-D read with `n_copies > 1` of a row-split (vocab-split) 2-D tensor aborted with `invalid argument` (`331092 bytes x 5 copies, tensor pitch 331092, host pitch 993280`).  The first reading — "the Meta backend's chunked path hands a per-device read a range past that device's slice" — was **WRONG**: the per-device arithmetic is exact for that shape.  The refusal is the peer grant a 2-D device->host copy needs on the destination's pinned allocation.

Record: `WORKLOG.md` 261124.005, `wip/prefill-decode-arms-v2/` STEP 14.

## r384-wip (2026-11-24, `WORKLOG.md` 261124.007) — a 2-D D2H copy into a pinned buffer ANOTHER device owns is refused on this box: row blocks are read as 1-D copies (`prefill-decode-arms` v2 STEP 15)

*No delivery revision:* `wip/prefill-decode-arms-v2/`, `archive/work/prefill-decode-arms/artifact-r382/`.

1. **The Meta backend's 2-D arithmetic was not the defect.**  Measured at the abort, `result_output` = f32 `ne=[248320,5,1,1]`, `nb[1]=993280`, `split_state.axis=0`, `n_segments=1`, `nr[0]=1`, `ne[] = {82773,82773,82774}` — per-device chunks 331092 / 331092 / 331096, summing exactly to the meta row (993280) and `ggml_nbytes` (4 966 400).  `simple_offset = i_start*chunk_size_j` and `n_copies = i_stop - i_start` are correct, and **device 0's copy of the same arguments succeeded**.  (A multi-segment/multi-repeat state never reaches that branch.)
2. **The refusal is the peer grant on the DESTINATION.**  `AMD_LOG_LEVEL=3` names it before HIP returns: `rocdevice.cpp: Allow p2p access failed - hsa_amd_agents_allow_access with err 4096` → `hip_memory.cpp: hipMemcpy2DAsync: Returned hipErrorInvalidValue`.  A `hipMemcpy2DAsync` D2H asks the runtime to grant the COPYING device's agent access to the destination's pinned allocation.  llama.cpp's pinned output buffer is ONE device's `ROCm_Host` allocation (`llama_context::output_host_buft`) read from every device of a `-sm tensor` split, so every non-owner needs a grant — and this box refuses these grants (it refuses `hipMemSetAccess` too, which is why `ggml_cuda_peer_copy_ok` / the staged peer copy exist).  Device 0 owns it and needs nothing: the observed asymmetry.
3. **A 1-D copy of the same bytes is accepted from every device.**  In the aborting process, `n_copies` 1-D copies of the same block succeeded on device 1 straight after the 2-D form was refused.  A REPEAT of the identical 2-D call also succeeded, so the refusal is state-dependent — never use "the 2-D copy failed" as a probe, and never rely on a retry.
4. **The rule: the CUDA backend issues NO 2-D device->host copy into host memory** (already recorded for the movable-boundary slab — r183/r253 — and the mixed KV region — r204/#313).  `ggml_cuda_rows_to_host()` serves a tight block (both pitches = the width) or a single copy as ONE 1-D copy; a big synchronous block through the device-staged form (2-D device-to-**device** gather into the reading device's own staging buffer — no grant needed — one 1-D D2H per chunk into that device's own pinned chunk, then a host scatter); and the ASYNC form (which must not synchronize) or a small block as one 1-D copy per row.  The write direction needs no change: every pitched upload goes through the device's own pinned slot (`splice_pin_ring`, `ggml_cuda_stage_pin`).
5. **Reachability: it is the ORDINARY logits readback, not a state save.**  The caller is `process_ubatch` → `ggml_backend_tensor_get_async(backend_res, t_logits, …)` for a ubatch with 5 output rows.  That multi-row verify batch is composed by the two-arm decode arm's draft verification: the pair-OFF control on the identical shape never produces it (`not engaged: ubatch of 2/8/13 tokens`), which is why the pair-OFF reproducers "survived".  It is nevertheless DELIVERY code (`ggml-cuda.cu`), reachable by any multi-row read of a split tensor into a pinned host buffer — see `TODO` #376.
6. **A standalone HIP probe cannot reproduce it** (`wip/prefill-decode-arms-v2/repro/probe-hip-2d-copy.cpp`: every argument combination, cross-device destinations, 1..6 copies, mapped/default flags, in-flight pairs — all succeed on an idle box).  The refusal depends on the machine's grant state, so the gate is end-to-end (`gates/gate-arms-state-split.sh`) and the driver log is the primary evidence.

Record: `WORKLOG.md` 261124.007, `wip/prefill-decode-arms-v2/` STEP 15.

## r385-wip (2026-11-24, `WORKLOG.md` 261124.009) — a disabled compute-buffer drop silently costs CUDA graph capture, and that is ~half the decode rate: fence the drop, do not disable it (`prefill-decode-arms` v2 STEP 16)

*No delivery revision:* `wip/prefill-decode-arms-v2/`, `archive/work/prefill-decode-arms/artifact-r382/`.

1. **With the pair on, uncontested decode was half of the single-context rate and the pair was innocent.**  On the maintainer's `runme` shape (Flash-Next GSQ-IQ3_XXS, `-ncmoe 47`, pool, `-sm tensor` 2 devices, `-np 2`, `draft-mtp`, `-ub 4096`, 1000 tokens): pair off **83.2 t/s**, pair `auto` **45.9 t/s** — and the same single-context server with only `LLAMA_DROP_COMPUTE_BUFFERS=0` reads **46.5 t/s**.  Identical draft counts (1298/565) everywhere, so it is not speculation; it holds with experts on the GPU, so it is not the arena.
2. **The mechanism: no compute-buffer drop → the slab's wide band stays armed → ggml-cuda refuses to capture.**  `ggml_cuda_graph_compute` will not start a capture while `ggml_cuda_slab_wide_available()`, and the band-armed warmup branch sets `capture_deferred` **without a log line** (silent even under `GGML_CUDA_GRAPH_TRACE=1`).  The pair had disabled the drop outright (STEP 7d/7f) to keep its process-wide mutation away from the other arm's capture, so it never captured: 0 captures against 2922 in the single-context arm.
3. **The rule: fence the drop, never disable it.**  `llama_context_set_drop_boundary()` is called around the whole `drop_now` block and the two-arm server implements it with `arms_peer_boundary[]` — the drop waits until the OTHER arm is between steps and keeps it out for the mutation.  The capture barrier alone is NOT sufficient: it fences captures and library GEMM calls, while a REPLAY is one `cudaGraphLaunch` whose GEMMs are never dispatched.  The calling arm is not waited for (the drop runs inside its step).
4. **Result:** 45.9 → **88.4 t/s**, 3140 captures, arena 31 551 → 37 199 MiB (stood-down tables return via `moe_cache_rearm`), prefill 66 → 116 t/s, single-context unchanged.  Any future "disable X to avoid a race" decision: X usually also disables a *reclamation*, and the reclamation is where the rate lives.
5. **`ggml_cuda_graph_mem_freed()` is what makes the capture side safe** (`TODO` #70): an eviction bumps the graph memory generation, so a capture that baked a freed arena address is invalidated instead of replayed.  A *replay already dispatched* is the residual hazard, which is why the fence is the step boundary, not the barrier.

Record: `WORKLOG.md` 261124.009, `wip/prefill-decode-arms-v2/` STEP 16.

## r355 (2026-11-24, `WORKLOG.md` 261124.011) — a fusion matcher can pay its whole-graph reader counts TWICE per layer, and on a graphs-off harness that is a decode tax (r382 block 10 → layer `0011`, contributor PR #361)

1. **The defect was the r353 fold's own, and it only showed on one configuration.**  `ggml_cuda_gdn_norm_gate_match()` ends with three whole-graph reader counts — `ggml_cuda_count_uses()` for the `RMS_NORM` and its `MUL`, and the gate `MUL`'s inside `ggml_cuda_find_mul_q8_1_matmul()` — and after r353's SILU widening it ran on Qwen3.x, the delivery's own GDN families.  It ran **twice per GDN layer** (the skip at the norm, the gate node), and the gate then counted its `MUL` a third time: **seven graph walks per layer** against one for the unfused gate.  Measured on the 10.2 build, 27B tg128, `GGML_CUDA_GCDBG=1`: `try_fuse` **1 323.3 ms** over 258 `graph_compute` = **5.13 ms per call**.
2. **Where the cost is paid decides whether you can see it.**  A captured, replayed graph pays **nothing** (the node loop is not run), so with default graphs on the fold costs a flat 0.00 t/s: 32.15 / 32.18 t/s and `pp512` 1447/1450 in both arms.  With `GGML_CUDA_DISABLE_GRAPHS=1` it is **31.13 → 31.77 t/s (+2.1 %)** once the walks are gone (`fuse` 752.4 ms, 2.91 ms per call).  That is the class issue #359 reported as −1.8 %: **the reporter's server harness sets `GGML_CUDA_DISABLE_GRAPHS=1`**, so a "host-only, bit-identical, invisible" change was a real regression on a documented configuration.  Rule: a host-time claim is per *serving mode* — replayed, direct and recaptured are three products, and a graphs-off arm is the only one that prices the matcher.
3. **A matcher may not re-decide at a later node what an earlier node already decided, unless the invariant is stated and tripwired.**  The skip records the gate index (`gdn_norm_gate_at`) and the gate node trusts it.  Sound only because the skip's match proved the pending norm has **exactly one reader** (the gate's `MUL`), so no other node can produce that decision; the dispatcher's `i < gate_at` guard keeps every other fusion out of the window.  Both conditions must be written down — the assert (`direct || nodes[s+2]` is the `RESHAPE` over the gate `MUL`) is the tripwire, and it must run **before** the pending state is cleared.
4. **A peek past a node is a read, and the reshape branch is the live one.**  The submitted form derived the fused matmul as `nodes[s + 2]->op == MUL_MAT ? nodes[s + 2] : nodes[s + 3]` — no bound on `s + 3`, assert after the read.  On every measured shape the gate `MUL` is followed by a no-op `RESHAPE` then the matmul (**7 354 of 7 354** decisions took that branch, `direct=0`), so the unguarded read is the taken path.  Bound it.
5. **The decision was verified by re-running the OLD matcher, not by arguing.**  An instrumented arm called the pre-change `ggml_cuda_gdn_norm_gate_match()` at every gate node and compared `r`, the norm tensor and the matmul: **7 354 decisions, 0 mismatches** across qwen35 dense (1 GPU and 3-GPU `-sm tensor`, graphs on and off), qwen35moe and qwen4exp/Flash-Next.  For a "same decision, cheaper" change this is cheaper than a KLD ladder and stronger than text alone, and it covers the SIGMOID arm no gate here can build at full size.

Record: `WORKLOG.md` 261124.011, `archive/docs/patch-notes-history.md` (r382 block 10), issue #359.

## r356 — TQ1_0 / TQ2_0 on the GPU: the bit-identity to the CPU is a property of the ACCUMULATION, and the arm that was supposed to prove it was a placement (block `0009` since the r383 layer restructure; `0017` when this was learned, contributor PR #358)

1. **A "bit-identical to the CPU" kernel must reproduce the CPU's arithmetic AS COMPILED, not the arithmetic in the CPU's source.**  `ggml_vec_dot_tq{1,2}_0_q8_K` writes `sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sumi0), d), sumf)`; a Release clang/GCC build of `ggml-cpu` emits `vmulps` + `vaddps` and **no `vfmadd`** for it (disassembled, `-march=native`).  The GPU's per-Q8_K-block accumulation must be an **unfused mul and add** (`TQ_FADD(TQ_FMUL(dot, y.d*x.d), acc)`).  The submitted patch used `fmaf`, and its claim ("`LLAMA_TEST_OP_NMSE=1` … every error exactly 0") did not reproduce: **25 of 61** `MUL_MAT` cases read ≈1e-14.  After the fix **305/305 `MUL_MAT` and 84/84 `GET_ROWS` values read exactly 0**, on gfx1201 and gfx1151, at no rate cost (TQ2_0 tg128 181.5 → 180.7, TQ1_0 198.2 → 197.7 t/s).  `GET_ROWS` needed nothing: it dequantises, it does not reduce.
2. **The failure has a diagnostic SHAPE, and the shape is the whole test.**  With a fused accumulation every `k=256` case (one block, one addition onto a zero accumulator) is exactly 0 and **every** `k>256` case is not.  A bit-identity arm must include a multi-block length; `scripts/gate-tq.sh` prints this `k=256`-vs-`k>256` split before it fails (`GREEDY-PURITY.md` §109).
3. **`GGML_CUDA_TQ=0` is a PLACEMENT, not a reference, and a text hash across the two placements is not an oracle.**  Moving the TQ matmuls to the CPU changes nothing about the TQ dot product — the op oracle reads exactly 0 in both `-sm layer`/`-sm tensor` splits and on both boxes — but it also moves that block's neighbouring ops onto the CPU, so the arms are different configurations (§38/§82).  Measured: on gfx1201 the default, `GGML_CUDA_TQ_FUSE=0` and `GGML_CUDA_TQ=0` arms read one text at 64 and 200 tokens (all 539 characters shared); on **gfx1151** the first two agree at both lengths and the CPU arm shares a prefix then settles into a different repetition basin on this degenerate 1.58-bit model (326 vs 538 characters) — with NMSE still 0/305 there.  The gate's HARD text arm is `default == TQ_FUSE=0`; the CPU arm is reported with its shared prefix.
4. **The block also removes an abort it was not written for.**  On r355 a TQ model on a 3-GPU `-sm tensor` split dies at `ggml-backend-meta.cpp:1460: GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]))`, because every TQ matmul was placed on the CPU and the Meta split states diverged; with the block the split runs and the census is live on each device (`small=442 mma=221 vec=262 vec_fused=195` per device on a 10.1 build; `mma=2210` on the 1-device wide-prefill arm).  The kill-switch configuration on a split is still that abort/hang and is not a supported configuration, so the gate does not run it there.
5. **The int8-WMMA prefill path needs a contiguous weight and must DECLINE, not assert.**  It converts TQ1_0 to TQ2_0 with one kernel over the tensor, so a strided `TQ1_0` `src0` keeps the small-batch kernel (which takes every batch) rather than tripping the conversion's contiguity assert.  Every split the delivery validates hands it a contiguous slab; the decline is for the class.
6. **The default path is untouched, measured three ways.**  Text: 4B `1c5d32ac537d` on 1 GPU and 3-GPU `-sm tensor`, 35B-A3B `461ca8cd0e88` on 3-GPU tensor, identical to r355; on gfx1151 the dense text is `1c5d32ac537d` on both builds.  Prefill logits: KLD **0.000000 / 100.000 %** against a base from the r355 build on this ROCm line.  Rate: pp512 at parity over five interleaved rounds (spread ±190 t/s both builds), tg128 +0.08 %, `npl 1,4,8` within 0.7 %.  A fusor added to block 10's dispatcher and a node reorder in `graph_optimize` both run for EVERY graph, so this neutrality is the evidence they are inert.
7. **An arch with no MMA kernel is not a smaller version of the same test.**  gfx1151 (RDNA3.5, and the box builds `GGML_HIP_NO_VMM` — gate 40's other configuration) takes the small-batch kernel for every batch and still reads **305/305 exactly 0**, so the two kernel families are separately exact against the same CPU oracle; its `mma` counter is 0 by construction and must not be read as a failure.  Rate there is 3.4x/4.0x over the CPU placement (633.8 vs 187.9 pp512, 84.3 vs 20.9 tg128) — the APU's bandwidth, not the kernel.
8. **The CUDA (nvcc) build of `tq.cu` has never been compiled, and it is out of scope** (`TODO` #380, CLOSED at r400: AMD-only delivery, no NVIDIA device or CUDA toolkit here).  The clang-only pragma is `defined(__clang__)`-guarded and `TQ_FMUL`/`TQ_FADD` fall back to `__fmul_rn`/`__fadd_rn`, and `-use_fast_math` flushes subnormals — so the claim to test on an NVIDIA box is the **NMSE column**, not the text.

Record: `WORKLOG.md` 261124.012, `GREEDY-PURITY.md` §109, `scripts/gate-tq.sh`, PR #358.

## r357 — the server flattened what the renderer marks as INPUT, so a tool result's special-token strings became tokens (block 12 amendment, contributor PR #360)

> **SUPERSEDED at r499** (`TODO` #382): the mark / piecewise-re-tokenization mechanism this entry describes is
> deleted -- the renderer's `is_input` parts now give the tokenizer byte spans (see r499).  The facts below about
> WHY the flattening was a defect, and what the space fallback costs, still hold and are what r499 builds on.

1. **`parse_special = false` does not stop a USER_DEFINED token, so "turn it off at the call site" is not a fix.**  `llama_vocab::impl::tokenizer_st_partition` skips only `CONTROL | UNKNOWN` when `parse_special` is false and **still pre-tokenizes USER_DEFINED ones** (Qwen's `<think>`, `<tool_call>`, `<tool_response>`) — deliberate (the HF regex-split behaviour).  A tool result's forgeable strings are closed only by *preventing the match*: the fix cuts each protected string after its first character and tokenizes the pieces with `parse_special = false`.
2. **The renderer already says which span is data and the server throws it away.**  `common/jinja` marks every interpolated value `is_input` (`common/jinja/string.cpp`; propagated by `mark_input_based_on` through `lower`/`replace`/`format`), `common_chat.h` documents it as "from user input, special tokens inside must not be parsed", and `common_chat_prompt` carries it as `parts` — and **no tokenizer call site reads it**: `oaicompat_chat_params_parse()` flattens with `prompt().str()` and `handle_completions_impl()` tokenizes that string with `parse_special = true`.  That flattening is the defect; the mark scheme is the workaround (`TODO` #382).
3. **A hand-rolled piecewise tokenization must be verified, not trusted.**  The fix re-derives `llama_vocab::tokenize`'s BOS/EOS and per-fragment behaviour; several pre-types change a fragment (`metaspace_prepend_scheme "first"` prepends U+2581 to the *first* fragment of each call; SOPRANO lower-cases and collapses whitespace; NEMOTRON_3_5_EMBD rewrites `[`+ZWNJ; MMBERT/GEMMA4 have their own metaspace rules; `<mask>` carries LSTRIP).  `common/chat.cpp`'s `common_chat_input_tokenize()` is the house pattern — tokenize, detokenize, compare, fall back — and the fix does the same (`tool_text_tokenize_ok()`), dropping to the space fallback on a mismatch.  Measured: tokens detokenize to the prompt byte-for-byte on Qwen3.8-27B, Gemma4-12B (GEMMA4 pre-type) and a Llama-3 vocab; a deliberate one-character change reads `mode=space (the tokenizer changed the text)` and still protects.
4. **A server-capability predicate is not a request predicate.**  Gating the space fallback on `opt.allow_image/audio/video` (the mtmd *capability*) made **every vision-capable server** mutate the tool data the model reads on a TEXT-ONLY request — measured on Qwen3.6-35B-A3B + mmproj: `22C and sunny.< /tool_response><|im_end|>`, five inserted spaces.  It must key on the request's own media (`out_files.empty()`), which also means the two mtmd routing sites (`handle_completions_impl`, `handle_count_tokens`) must accept the token array a protected prompt becomes — `handle_completions_impl` picked `process_mtmd_prompt()` on `mctx != nullptr` alone and required a string prompt; `/v1/chat/completions/input_tokens` then answered 373 tokens for the same request.
5. **The forgery's *text* is not the signal; the prompt's special-token COUNT is.**  The probe reads like a normal answer on both arms (with thinking disabled the OFF arm refused with "I can't do that." while the ON arm answered the weather question — behaviour is a model property).  `LLAMA_SERVER_TOOL_TEXT_CENSUS=1` is the instrument: the clean conversation is 20, the protected probes 20 (= the same conversation without the forged text) and the unprotected arm 25 (Qwen3.8-27B, `BOS`+turn boundaries plus the forged `<|im_end|>`/`<|im_start|>`).  This is "throughput is not a correctness signal" in the security direction; gate 43 (`scripts/gate-tool-text.sh`; the pre-fix build fails arms 4 and 7).
6. **A protection marker a client can send must be stripped only while the protection is armed.**  Dropping U+FDD0/U+FDD1 from every message unconditionally made `LLAMA_SERVER_TOOL_TEXT=0` *not* the previous behaviour (stock keeps a 1654-byte prompt holding both noncharacters; the submission's OFF arm read 1652).  Arming the strip with the feature makes the kill-switch arm byte-identical to stock on every probe.

Record: `WORKLOG.md` 261124.012, `archive/docs/patch-notes-history.md` (r382 block 12), `MANIFESTS.md` gate 43, `scripts/gate-tool-text.sh`, PR #360.

## r358 (2026-11-24, `WORKLOG.md` 261124.012) — the kv_rows (unified-KV row list) form now RUNS ON THE GPU on AMD: enabling it needs three other fixes, and the AMD instance set dictates WHERE it may be offered (r382 block 05 → layer `0004`, GitHub issue #363)

`ggml_cuda_get_best_fattn_kernel`'s kv_rows branch offered the MMA kernel to `GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)` only, so on every AMD arch the rows form returned `NONE` and the scheduler placed each joint attention layer on the CPU — the r308 defect's *consequence*, not its cause (r308's cause was the vacuous probe).  A `--kv-unified` AMD server therefore decoded with a CPU attention launch per joint layer per step.  `--kv-unified` is on by default whenever the slot count is auto, so this was the common server configuration.

1. **The AMD MMA instance set decides WHERE the rows form may be offered, not just whether the arch has MMA.**  Every AMD instance in `flash_attn_ext_f16` is compiled out unless the GQA-optimised layout is chosen (`AMD_WMMA_AVAILABLE`: `ncols1*ncols2 < 16 || ncols2 == 1` → `NO_DEVICE_CODE`; `AMD_MFMA_AVAILABLE`: `ncols1*ncols2 < 16`), and that layout is exactly what `gqa_opt_applies` selects in the ncols dispatcher.  Without the gate, an MHA graph (or any `gqa_ratio == 1` shape, which falls through to `switch_ncols1<..., 1>`) launches a kernel that returns without writing its output: no abort, no log, an unusable result.  Same trap shape as r308: an *arch*-shaped predicate where the condition is *layout*-shaped.
2. **A compacted K/V row list breaks every place that assumes `mask->ne[0] == K->ne[1]` — the delivery's own padding makes that false, not just multi-slot occupancy.**  The rows form's mask has `n_kv_cols = kv_rows->ne[0]` columns while `K->ne[1]` is the padded extent of the cells in that stream; they coincide only by luck.  The batch-wide packed fully-masked-group bitmap asserted equality and sized from `K->ne[1]`; with `LLAMA_KV_N_PAD_PREFILL` (default 8192 on a multi-device split once used passes 4096) or a second resident slot's cells, a >8-row prefill ABORTS (`GGML_ASSERT(mask->ne[0] == K->ne[1]) failed`, measured on a 2-slot `--kv-unified` server, 275 + 5246 tokens, gfx1201).  Both follow `n_kv_cols` now (a no-op without the rows form).  Had the assert been relaxed alone, the bitmap would have been built for the wrong group count and the kernel would have read past its word run.
3. **A native (non-staged) K/V read must index through the row list.**  The q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl and bf16 MMA loaders honoured `indices` only in their `use_sparse` arm, so at the `<= 8`-row widths (native read chosen: `native_width`, and on RDNA3_5 at every width) a quantized or bf16 KV cache would have read rows `k_VKQ_0 + i` — silently wrong text, no fault.  They take `use_indices` now, like the half2 loader.  Measured: q8_0 and bf16 caches read the SAME greedy text with `GGML_CUDA_FA_KV_NATIVE=0` (staged) and by default (native), and both equal the f16 arm.
4. **A tuned fast path that never had an index arm must DECLINE the rows form, not inherit it.**  The RDNA4 band's 2-D launch passes a null index list into `process_tile` (its round-robin blocks read rows by position) and its q8_0 fetch-ahead ring is row-addressed.  Both are declined for `dst->src[5] != nullptr`, which costs the band's decode win on `--kv-unified` head-128/256 RDNA4 shapes and is still a strict improvement over the CPU fallback; the shape falls through to the stream-k MMA path, which is what upstream runs with the rows form on NVIDIA (the band is RDNA4-only).
5. **A box property can flip a gate's expectation; grade the invariant, not the verdict.**  `gate-fused-probe-splits.sh` asserted "no arm may log `Flash Attention over K/V rows enabled` on AMD" — the *symptom* of "no AMD kernel reads the rows form".  The invariant is that the rows form must never be PLACED ON THE CPU and never add a backend segment, so the gate now grades (a) no `... is assigned to device CPU` line for the rows form, (b) `splits` within the LAYOUT's bound, (c) `sparse` declines by observation (arch-independent), and (d) `dense-always`/`mtp-rdna34` by placement OR `enabled` (`KVROWS_EXPECT=enable|obs|place` pins the box).  Measured (gfx1201, 3 GPUs `-sm layer`, Flash-Next GSQ-IQ3_XXS, bf16 KV, `-c 32768 -np 2`, 5246-token prefill + 48 greedy tokens): all six arms `splits = 4` (= the bound), `plain`/`dense-always`/`mtp`/`mtp-rdna34` `enabled`, `sparse` by observation, every arm's text **`f6f0a8fd998b`** = the sha r311 pinned for the same-regime arms.  Negative controls: a `... assigned to device CPU` line, a stripped audited-probe verdict and `splits = 25` each still FAIL.

Record: `WORKLOG.md` 261124.012, `archive/docs/patch-notes-history.md` (r382 block 05), `scripts/gate-fused-probe-splits.sh`, GitHub issue #363.

## r359 (2026-11-25, `WORKLOG.md` 261125.002) — the `--kv-unified` K/V-rows form is a LOSS on RDNA at every shape this box can reach, and it silently costs the derived kq mask: it is opt-in (r382 block 05 → layer `0004`, GitHub issue #365)

r358 made the rows form run on the GPU on AMD (issue #363).  The reporter then measured it as a 17 % decode loss at 90k on a single R9700 and asked whether it should be declined where the band applies.  The answer is stronger: it loses everywhere measurable, so the delivery's default went back to the dense form and the rows form became `LLAMA_KV_ROWS_DISABLE=0` (upstream's "do not disable" = the opt-in; unset/`1` = off).

1. **A rows graph cannot take the derived (materialised-mask-free) kq mask — enabling the rows form silently DISABLES the derived form, and the derived form is cheaper.**  The two are alternatives by construction: a rows graph builds `ggml_flash_attn_ext_rows` and no plain `ggml_flash_attn_ext` node, so the derived-mask probe's graph never contains its op and r308's `require_observed` disables it.  Measured on gfx1201, 27B Q8_0, `-kvu -np 2`, `-lv 4`: rows on → `derived kq mask flash attention was not used in the probe graph, set to disabled`; rows off → `derived kq mask flash attention enabled`.  A rows graph therefore MATERIALISES `n_kv_rows x n_tokens` f16 of mask per ubatch and host-fills it, where the dense form allocates none and derives causality from positions.  This is the mechanism behind the reporter's Flash-Next arm, where the `LLAMA_KV_ROWS_DISABLE=1` run lost ~7 GiB of expert arena: the switch changes the mask form, not just the attention kernel.  qwen4exp (Flash-Next) has neither probe reachable through its own graph, so it reads the dense form either way (r308 item 3) — do not assume a Flash-Next A/B is isolating the FA kernel.
2. **The rows form is the stream-k MMA kernel, and at decode width the MMA family loses to the band/tile family at EQUAL work — the compaction does not beat that.**  gfx1201, ONE R9700, `--kv-unified -np 2`, `-ctk/-ctv q8_0`, 94428-token prompt, greedy (`--temp 0 --top-k 1`), same-seed text identical across every arm:
   * Qwen3.8-27B-UD-Q5_K_XL, `-c 131072`, prompt into slot 0 (row list == the whole extent): rows on pp 833.6 / tg 14.74 vs rows off pp 847.1 / **tg 23.41** (+59 %).  Then a 5246-token prompt into slot 1 while slot 0 stays resident (row list 18x shorter, the shape the rows form exists for): 1219.3 / 25.96 vs 1223.2 / **27.23** (+5 %).
   * Flash-Next GSQ-RCO-IQ3_XXS (host experts, `-ncmoe 47 --host-experts pool`), **2000 generated tokens**: 1992.7 / 28.40 vs 1998.0 / **39.24** (+38 %), and 1689.0 / 44.65 vs 1687.1 / **48.15** (+8 %) on the compacted shape.  A 32-token tail reads 14.80 / 18.20 on the same arms: the first few dozen steps after a 94k prefill are still settling the expert arena's resident set, so a short greedy arm understates this model's tg by ~2x and the LOSS by 15 points.  Text: L1 identical (`5e9cb91147dd`), S2 differs (`dc97a530611c` dense vs `6379caff5414` rows) once a near-tie reaches a family switch — a text comparison ACROSS forms is not a purity claim (item 3).
   * Same length check on the DENSE model (27B, no arena to settle): 23.41 / 27.25 dense and 14.76 / 25.99 rows at 2000 tokens against 23.41 / 27.24 and 14.73 / 25.95 at 32 — unchanged, text identical (`fa78a9826423`, `383dd3732894`).  Short arms are legitimate there; on a host-expert MoE they are not (`WORKLOG.md` 261125.003).
   * Inside the MMA family alone (`GGML_HIP_FA_BAND_WMMA=0`, dense model): rows 14.74 vs dense 21.78 — the row list itself costs ~32 % at equal work (`use_indices` in the native q8_0 loader is a per-row gather where the dense arm reads tile rows contiguously).
   An 18x compaction does not pay for the kernel-family switch, let alone a 1x one.  A user who wants the form can have it (`LLAMA_KV_ROWS_DISABLE=0`) and it is still correct there (r358's three fixes) — it is just not the delivery's default.
3. **The opt-out must be measured on the shape the REPORT is about, and the two forms are a family switch, so text is the wrong instrument.**  `-kvu` coherence (27B Q8_0, 20 greedy tokens, 1 GPU and 3 GPUs `-sm tensor`) reads `42 chars sha=bdebe52759ef` on the r359 default and the same on an r356 build (whose AMD rows form was declined by the probe) — the default is byte-identical to pre-r358.  Within the rows form, r358's gate text equality still holds; ACROSS the forms a difference is expected and not evidence of a defect.
4. **A delivery default flip must be pinned by its gate, not left to the probe's phrasing.**  `gate-fused-probe-splits.sh` gained a `default` arm (no env at all) that must log `K/V rows attention: dense form`, never a rows-form claim, and read the same greedy text as `rows-off`; every arm exercising the form asks for it explicitly.  Measured (gfx1201, 3 GPUs `-sm layer`, Flash-Next GSQ-IQ3_XXS, bf16 KV, `-c 32768 -np 2`, 5246-token prefill + 48 greedy tokens): 7 arms, `default` + `rows-off` identical, every graph `splits = 4`, no CPU placement, no GPU fault.

Record: `WORKLOG.md` 261125.002, `archive/docs/patch-notes-history.md` (r382 block 05), `GREEDY-PURITY.md` §114, GitHub issue #365.
## r360 — a `--fit` reserve charged for a code path the context cannot reach is not conservative, it is a LAYER COUNT (r382 blocks 09+10 → layers `0008`/`0011`, GitHub issue #367)

The FA prefill staging arena is a raw device allocation outside the compute-graph reserve, so `llama_context::memory_breakdown()`'s no_alloc (`--fit`) path charges a per-device compute reserve for it.  Until r360 that reserve was a FLAT `2 * GGML_CUDA_FA_STAGE_MAX_MB` (1024 MiB at the 512 MiB default) for **every** device except RDNA3_5, gated only on `-fa` + a non-F16 K cache — charged on the delivery's own default `-ctk q8_0 -ctv q8_0`, where the kernels read the cache **natively** (`ggml_cuda_fattn_tile_type` returns q8_0, so the launcher's `need_f16_K/V` are false) and the arena never grows.

1. **The symptom is invisible on a roomy card and is the whole story on a tight one.**  `--fit` spends the reserve on nothing, so it offloads fewer layers: at an ~11 GiB `--fit-target`-derived budget a 27B UD-IQ3_S projects 1539 MiB of compute and `-ngl 55` against 515 MiB and `-ngl 62` without it (a same-tree upstream build at the same base: 541 MiB / `-ngl 59`); on the reporter's 12 GiB gfx1031 that layer difference is 4.0 t/s against upstream's 15.5.  **A fit-accounting change is a placement change, so it needs a placement arm, not a text arm** (text is identical either way).
2. **The reserve must ask the LAUNCHER's predicate, not the arch.**  r360's bound calls `ggml_cuda_fattn_kv_pair_native_host`, which is `ggml_cuda_fattn_tile_type` on a probe tensor — literally the `need_f16_K` test of `ggml_cuda_flash_attn_ext_get_f16_extra_data` — so a policy switch (`GGML_CUDA_FA_KV_NATIVE=0`) turns conversion and reserve on together and the pair cannot drift.  A future KV type, staging arm or `ggml_cuda_fattn_tile_type` change owes an arm in `scripts/gate-fit-staging.sh`.
3. **The answer is the same on RDNA2.**  gfx1036 (a real RDNA2 device here) reads a q8_0 pair natively: its fit projects 495 MiB for both the f16 and q8_0 arm and 1519 MiB for `GGML_CUDA_FA_KV_NATIVE=0`.  "RDNA3_5 is the only arch that reads natively" was a leftover from when the native q8_0 arm was RDNA3_5-only, and it under-charged nobody else while over-charging everyone.  The predicate is per device: `-ctk bf16 -ctv bf16` projects 515 MiB on gfx1201 (bf16 MMA, tile type BF16, nothing converted) and 1519 MiB on gfx1036 (no bf16 MMA, so the pair stages and the reserve is the same 1024 MiB).  At the default `--fit-target` the same 27B reads `-ngl -1` on r359 and r360.
4. **What still costs a reserve, and the risk.**  A pair that really stages (mixed K/V, bf16 without bf16 MMA, `GGML_CUDA_FA_KV_NATIVE=0`, `GGML_CUDA_FA_STAGE_MAX_MB=0`) reserves the same way.  The accounting is an ESTIMATE of an allocation the compute buffer does not contain (a live run's compute buffer reads 118.89 MiB at `-c 16384`/`-ub 512` on the 27B), so a native pair now fits up to ~1 GiB tighter — covered by the default `--fit-target` margin of 1024 MiB per device.  Gates: `scripts/gate-fit-staging.sh` (r359 build as negative control), `gate-prefill-logits.sh` 0.000000 / 100.000 %, byte-identical greedy text on 1 GPU, 3-GPU `-sm tensor` and a 16K-context q8_0 prefill.

Record: `WORKLOG.md` 261125.004, `MANIFESTS.md` gate 44.

## r361 — a PENALTY NO LONGER STANDS THE EXACT TOP-K FAST PATH DOWN — and it is reproducible because a penalty is a per-token transform over a BOUNDED, OBSERVABLE set (r382 block 12 → layer `0008`/`0012`, GitHub issue #366)

1. **The set is the logit-bias set plus the penalties sampler's last-n window, and both are readable from the chain.**  `llama_sampler_penalties_get_params()` / `..._get_window()` (read-only, added for this) expose the sampler's parameters and its `(token, count)` entries, so the fast path reads the chain's own state instead of keeping a second copy of the map — a second copy drifts (the `penalty_last_n` the sampler clamps, the ring buffer's eviction, `llama_sampler_reset`).  The window is re-read once per sample, so an `accept` between two samples is seen.
2. **The ORDER is bias → penalty, and the adjusted value is computed on the BIASED logit.**  `common_sampler_init` adds the logit-bias sampler before the user's list, and `llama_sampler_penalties_apply` is the piecewise `x <= 0 ? x * r : x / r` followed by `x -= count * freq + (count > 0) * present`.  Reproducing the transform on the raw logit, or the penalty before the bias, moves the ranking by a hair — no crash.
3. **The fast path hands the chain RAW logits, never the adjusted ones.**  The chain re-applies bias and penalty to the `k` survivors, so their values stay bit-identical and only the candidate array is smaller; handing over pre-adjusted logits would round every kept token twice.  Its oracle is `GGML_LF_FAST_TOPK=0` (the pre-r361 arm for any penalised profile) and its census `GGML_LF_FAST_TOPK_CENSUS=1` — text identity alone is not evidence, because two arms can both have fallen back.  A window past 256 distinct tokens (a very large `--repeat-last-n`) falls back per sample and moves no token; a penalty that runs AFTER top-k is deliberately not reproduced; two penalties samplers in one chain stand the fast path down.

Measured: +4.3 % MTP decode here (3× R9700 `-sm tensor`, 78.26 vs 75.00 t/s), the reporter's 5.7 % on a gfx1201+gfx1100 pair, and byte-identical text against the full-vocabulary arm on 7 profiles including a 700-token run that crossed the cap.  Gates: `scripts/gate-fast-topk-penalties.sh` (`MANIFESTS.md` gate 45); knobs `DIAGNOSTIC.md` §27; rule `GREEDY-PURITY.md` §110.

Record: `archive/work/fast-topk-penalties/`, `WORKLOG.md` 261125.005, GitHub issue #366.

## r362 — a POOL-BACKED HOST-EXPERT TIER GATHERS EVERY ROUTED TABLE AT EVERY WIDTH, so the slab's whole-table staging ring holds nothing for it — do not reserve its hole out of the expert arena (r382 block 10 → layer `0011`, GitHub issue #368)

1. **Two independent statements only contradict each other on a host-expert shape.**  `sched_input_gatherable`'s **mode 1** (`GGML_SCHED_DEVGATHER` unset, the default) says a POOL-backed routed table is gathered at *every* prefill width, because that tier has no device-readable host master and whole-table staging is the slow path by design (`archive/work/host-pool-speed` §18.2); `h2d_stage_region_bytes()` sizes a fixed, non-evictable H2D staging hole from the largest host-weight table and the ubatch — 6656 MiB at `-ub 8192`, scaling as `1800/n + ub/(1.7 n²)` MiB.  The hole sits *above* the narrow floor, so the wide (prefill) compute view can only be placed behind it: the slab's work boundary moves from 3264 to 11776 MiB, the arena hands `moe_cache_evict_slab_range` everything in that range, and **8500 MiB / 51 whole tables stand down at every prefill** plus their 54-table re-arm at the drop — residency the prefill re-reads from the host on every ubatch.  Measured (1× R9700, Flash-Next GSQ-RCO-IQ3_XXS, `-ncmoe 47 --host-experts pool -c 131072 -ub 8192`, 89199-token prompt): 1895 t/s prefill / 34.18 t/s decode with the hole, 1958 / 34.94 without (+3.4 % / +2.2 %), and the cache-hit revisit 728 → 902 t/s because it no longer re-evicts 6778 MiB / 41 tables.  The hole stays reserved for a non-pool tier and an explicit `GGML_SCHED_DEVGATHER=0`, where staging really is the transport.  **A hole nothing reads is not free** — it is arena, and on a partial-arena tier it is exactly the residency the prefill streams back.
2. **On this box the expert cache's RESIDENCY IS NOT A TEXT INPUT on a pool-backed host-expert shape, and it is not the prefill's lever either.**  Nine fresh server starts at the reporter's flags (`-c 131072 -np 2 --kv-unified -b 8192 -ub 8192`, 89199-token prompt) read ONE text (`98c4f67d6ed9`) and ONE state: arena 20397 MiB of 40012.5 (51 % residency, `L1..L48 261/512`, no identity table), pool `h=1.0000`, gather 1794 calls — and the same text with the arena at 0 / 512 / 12000 / 20397 / 26000 MiB, with the gather off (ring staging), staging off (serial), `GGML_CUDA_MMB=0`, the slab off, the PLE resident, and a pinned master.  So the reporter's two texts are **not** explained by which experts the arena holds (§89's corrected doctrine reaches this shape); the next things to compare on their box are the BLAS state, the PLE's lazy reads and the *set* of tables standing down — why `MOE_EXPERT_CACHE_TABLES=1` exists.  The one lever this box showed is the ring hole.

Record: `benchmarks/2026-11-25-issue-368-pool-tier-ring-hole.md`, `WORKLOG.md` 261125.006, `DIAGNOSTIC.md` §28.

## r363 — the POOL'S WRITER RULE ONLY COVERED THE BATCHES THAT RESOLVE: a prefill chunk writes the mirror and left every resident page it touched STALE, so a second request over a shared prefix read the FIRST request's K/V (r382 block 14 → layer `0014`, GitHub PR #369)

1. The mirror is authoritative and the pool only holds copies, so "a page is re-filled here when the batch that wrote it also resolves" (`wids` in `kv_pool_mark_kernel`) covers the decode band and nothing else.  A prefill ubatch — and the QSA dense/shortcut arm, `shortcut && n_kv <= width`, which covers the first ~2051 cells of *every* request — writes cells whose blocks are still resident from the previous request and never queues them for re-fill; the block table says "resident", the map step hands the reader that slot, and the pool serves the old bytes.  Measured on r362 (2× R9700 `-sm layer`, Flash-Next GSQ-RCO-IQ3_XXS `-ncmoe 24 -c 65536`, `--kv-attendance-pool on`, `LLAMA_KV_POOL_VERIFY=1`, an 18 140-token request then a 4 123-token request sharing its prefix, `cache_prompt: false`): **225-228 M mismatching words**, a 90-entry prompt answered as "91 entries", the wrong text reproducible under `LLAMA_KV_POOL_DROP=0` — **and every arm of `gate-kv-residency.sh` was green**, because each arm is ONE `llama-cli` request in one process and nothing ever re-prefilled over a resident page.  `kv_pool_invalidate()` is not the missing piece (it is for in-place rewriters: the K-shift and a state restore, and it is complete); the missing piece is the non-resolving WRITER.  A non-resolving batch now **drops** the blocks it wrote (`ggml_kv_pool_drop`, the same `GGML_OP_KV_POOL` with op param 1 = 1): the kernel stores `tbl[cell/page] = -1`, the next resolve claims and fills them from the mirror, and the stale `inv[slot]` is harmless (a later claim clears `tbl[prev]` only through `atomicCAS(&tbl[prev], cand, -1)`, which cannot fire once the block has moved).  In-graph on the compute stream, allocates nothing, costs a `n_tokens`-wide launch per layer per prefill chunk (measured: prompt 34.5 vs 34.9 t/s, decode 36.5 vs 36.5 — noise; the pool's per-id hit rate moves 89.5 % → 84.3 %, the cost of being correct).  With the drop the pooled arm reads the **resident sparse arm's text byte for byte** (`5c4eb5da3364` == pool-off `LLAMA_QSA_DENSE_DECODE_UNTIL=0`), `bad 0`; **the reference must force `LLAMA_QSA_DENSE_DECODE_UNTIL=0`** — gfx1201's default decode arm is DENSE, so the default-dense text legitimately differs (`3a6ad0505fc6`).  Kill switch `LLAMA_KV_POOL_DROP=0` (`DIAGNOSTIC.md` §17.1); gate `scripts/gate-kv-residency.sh`'s two-request section (`pstale_ref` / `pstale_res` / `pstale_ctl`, whose control arm must read > 0 mismatches or the section is vacuous).

Record: `WORKLOG.md` 261125.007, `archive/docs/patch-notes-history.md` (r382 block 14), GitHub PR #369.

## r364 — a ROW-BLOCK DEVICE->HOST READ MUST NEVER BE A 2-D COPY ON ROCm, because a 2-D D2H into host memory needs a PEER GRANT of the destination's pinned allocation to the copying device's agent (r382 block 14 → layer `0014`, GitHub PR #369 follow-up / `TODO` #376)

1. `hipMemcpy2DAsync` D2H asks the runtime for `hsa_amd_agents_allow_access` on the destination (`hipMemSetAccess` for a VMM allocation); `ggml_backend_cuda_host_buffer_type()`'s buffers — the context's output buffer (`output_host_buft`) and the state stage above all — are ONE device's allocation read from every device, so a copy issued by a non-owner needs that grant.  On a box whose slabs leave the driver no room it is REFUSED (`Allow p2p access failed - hsa_amd_agents_allow_access with err 4096`, the same refusal `ggml_cuda_peer_copy_ok`/`ggml_cuda_slab_peer_copy_ok` exist for) and the copy returns `invalid argument` — a hard abort: measured on the two-arm beta campaign as `2-D read of 'result_output' failed (invalid argument): 331092 bytes x 5 copies, tensor pitch 331092, host pitch 993280 (ROCm1 buffer)`, where device 0's twin copy (the allocation's owner) succeeded.  **The delivery had this too, and diagnosed it wrongly**: `TODO` #124's abort was recorded as "the arguments are what the caller got wrong" and answered with a diagnostic that printed them.  `ggml_cuda_rows_to_host()` now serves all three sites (the CUDA buffer's synchronous 2-D read, the KV region's row helper, `ggml_backend_cuda_get_tensor_2d_async`) with: ONE 1-D copy for a tight block; the device-staged chunked form (2-D device-to-DEVICE gather into the reading device's own staging buffer, one 1-D D2H per chunk into that device's own pinned chunk, host scatter) when the call may synchronize and the block is above `ggml_cuda_bounce_min()`; one 1-D copy per row otherwise (the async form, which must not synchronize, and blocks whose row exceeds the 64 MiB staging pair).  The async form also now selects its own device (`ggml_cuda_set_device(cuda_ctx->device)`, which its write twin always did).  Text-neutral: `gate-state-pipe` 1.48-1.62x of the synchronous arm, `gate-meta-seg-drain` `e2dde701fc04` on both arms, the eight coherence arms unchanged.  **(r379) The reason is now structural for the destinations the batched state copy allocates: `state_stage_dev()` is one PACKED pinned region per simple device of the split (region 0 alone on a non-split output device since r498 deleted the single region), so every state read's destination is owned by the device that fills it, the row pitches are its own, and the 2-D form is not merely avoided but *incomprehensible* to the caller.  The output and layer-input destinations are the exception and stay as they are, one device's allocation (converting them is a loss; `archive/work/state-stage-per-device/README.md` §5 step 6).**

Record: `WORKLOG.md` 261125.008, `scripts/gate-state-pipe.sh` + `scripts/gate-meta-seg-drain.sh`, GitHub PR #369.

## r365 — a unified cache's admission is a PRE-LAUNCH decision, and it belongs to the scheduler's oracle, not to a new defer site (r382 block 16 → layer `0016`, GitHub PR #370)

The default server is `-np -1` ⇒ 4 slots and `kv_unified = true` (`server.cpp`), and with a unified cache every slot may use the WHOLE context — so "a slot is free" says nothing about whether a prompt fits.  Two prompts whose sum exceeds the context used to be launched together, and the failure lands in **decode**, where nothing can recover it: the retry loop can only clear IDLE slots (`try_clear_idle_slots` skips a processing one), so it halves `n_batch` to 1 and aborts a *running* slot (measured on r364, `-c 8192 -np 4 --kv-unified`, two ~4.8k prompts: both HTTP 500 "Context size has been exceeded."; the same two alone: both 200).

1. **The only point at which a request can be held back is BEFORE `launch_slot_with_task()`, which commits the prompt** — a fit check is a pre-launch veto, not a per-step budget (block 16's fair share divides the step and is orthogonal).
2. **The veto must be SLOT-INDEPENDENT:** the accounting sums the *running* slots' held cells, and the candidate is always an idle one, so `server_slot_sched::select()` asks the context's oracle once, before choosing a candidate, and the refusal travels the existing `plan.id_slot == -1 → queue_tasks.defer()` path — one defer site, so `pop_deferred_task()` and `/metrics`' `n_tasks_deferred` cover it for free.
3. **IDLE slots must not be charged:** the launch path parks the residents then `try_clear_idle_slots()` clears them for want of room, so an idle slot never has to be waited for.  A realtime slot waiting for audio must not be charged either: it is `is_processing()` but holds no batch work (`update_slots()`' `all_idle` counts it idle for the same reason), and charging it defers a task no release can rescue.
4. **The reply reserve is `min(n_ctx / n_parallel, n_ctx_slot())` cells** — the per-sequence share a non-unified cache would give each slot — capped by the request's own `n_predict`; an admission HEURISTIC, not a bound (a reply that outgrows it can still fill the cache and fail as before).
5. **The wake must be provably spin-free:** a release wakes exactly one deferred task, and a task re-offered and refused again would wait for an unrelated request, so `update_slots()` re-offers one when **no** slot is processing — with nothing processing the popped task is always admitted, so the loop makes progress.  Counting an audio-waiting slot as busy on admission but idle on the wake is how a wake spins at 100 % CPU.
6. **A task that was never launched is answered at termination:** `server_context::terminate()` drains `queue_tasks_deferred` (`server_queue::take_deferred_tasks()`) and aborts the running slots.  Without it a SIGTERM while a deferred task existed never returned — the exit hung inside HIP's teardown (`__hip_module_dtor` → `amd_comgr_destroy_metadata`), because `server_http_context::join()` waits for an HTTP worker still waiting on a result nothing will produce.  PRE-EXISTING (the stock "no free slot" deferral escaped it only because the release path launches then aborts); making deferral ordinary made it reliable.

Text: a deferred-then-admitted request produces the SAME tokens as when it runs alone (measured: `gate-kv-admit.sh`'s purity arm, both answers `1dfd5ced6f3e` with `cache_prompt: false`, the deferred request re-prefilling all 5246 tokens).  Gate: `scripts/gate-kv-admit.sh` (`MANIFESTS.md` gate 46); knobs `ENVIRONMENT.md` §29 / `DIAGNOSTIC.md` §29.

Record: `WORKLOG.md` 261125.009, GitHub PR #370.

## r366 -- the slab's WIDE (prefill) band is armed by the prefill PASS, never by the carved H2D ring hole (GitHub issue #368, the r365 follow-up)

1. `ring_armed` was `ring_region > 0 && wide_off > narrow_floor && boundary >= wide_off`, and it is what `ggml_cuda_slab_wide_available()` and `ggml_cuda_slab_wide_aux_alloc()` gate on, so a slab that carves NO ring hole — which r362 made the pool-backed host-expert default — had no wide band at all.  Two silent consequences: (a) every prefill-only transient that lives in the band (the FA staging arena, the CUDA pool's large allocations under `GGML_CUDA_POOL_WIDE`, the MMB activation cache, the chunked-GDN/QSA3 `wide_scratch`) falls outside the slab onto the outside headroom (~1536 MiB on one GPU), and a starved cushion is a slow path or an allocator failure, never a diagnostic; (b) `ring_wide` also required `ring_region > 0`, so a prefill view was classified NARROW and *learned* `narrow_floor` as its own size (measured 1792 → 3328 MiB, the `compute buffer 1536 → 2875 MiB` a reporter sees as a reallocation), permanently: the band could not be re-armed and the arena lost the difference at every decode.  So *"the hole is arena nothing reads"* (r362) is true of the RING and says nothing about the BAND — the ring is one consumer of the band, not its definition.  The rule now: `wide_armed` is `ring_requested && narrow_floor > 0 && boundary >= (placement + the view's extent)`, and `ggml_cuda_slab_wide_place()` is the ONE placement rule (`narrow_floor + ring_region` above a carved ring, base 0 when none is carved, the pre-hierarchy layout) used by both `work_alloc` and `ggml_cuda_slab_seed_floor`.  The ring keeps its own gates (`ring_slot_capacity()`, `arena_alloc_transient()` require `ring_region > 0`), so a pool tier still stages nothing and r362's win stands.  A `SLAB_WIDE_AUX ... refused: slab=1 wide_armed=0` line repeating every request is this defect, not a transient; `SLAB_STATS`' `aux_refused` and the `work=…(narrow=…)` field are the two numbers to read.  Measured on the reporter's shape (1x R9700 x8, Flash-Next GSQ-RCO-IQ3_XXS, `-ncmoe 47 --host-experts pool -ub 8192`, an 89182-token L1): 924 refusals and `narrow=3328` at the drop before, 0 and `narrow=1792` after, +1.8 % prefill / +6 % decode against r365 and +6.4 % / +19 % against the hole layout, text identical; server visits L1 1959.5 t/s / 34.37 tg and stand-downs down from 51 tables to 2.

Record: `benchmarks/2026-11-26-issue-368-wide-band-coupling.md` §5, `WORKLOG.md` 261126.001.

## r367 -- one lost boolean on `verify_band_arch` silently disabled five fusions AND two newer verify paths on every RDNA3_0 card (GitHub issue #373)

`ggml_cuda_should_fuse_mul_mat_vec_q(..., verify_band = true)` is the SINGLE gate a family of 2..8-token fusions shares, so its arch term is a single point of failure: the three Q8_1 pre-quantize fusions (`ADD` + `rms_norm`, plain `rms_norm`, gated unary), the `GLU` → Q8_1 mark, and — through the same predicate — the newer `GGML_CUDA_FUSE_GATE_BETA_VERIFY` and r304's GDN gate/beta epilogue verify band (`mmvq.cu`'s `ok()`).  The r353 re-cut rebuilt the block from a chain that had **lost** the r95/r325 `verify_band_arch = RDNA4 || RDNA3_0` term; `gdn-conv.cu`'s `verify_ok` and `cpy-batch.cu` kept their RDNA3_0 halves, so only this predicate narrowed to RDNA4 — and the function's doc comment was reflowed in the same release to say "RDNA4 and RDNA3_0", so prose and code disagreed and no gate could notice: a fusion that stops matching produces the same text and logits, only slower.

1. **A gate that no census covers must be measured, not read.**  The r95 acceptance evidence was a gfx1100 A/B against `GGML_CUDA_FUSE_Q8_1_VERIFY=0`, the only thing that separates "the band runs" from "the band is unreachable".  r367 restores it and re-measures on gfx1100 (27B Q4_K_M, MTP `draft-mtp`, `-n 700`, 3 interleaved rounds): **77.4 / 77.4 / 77.3 t/s against 74.7 / 74.9 / 74.9 with the switch off = +3.4 %**, text identical (`2cbc569a7a76`), width probe `W=1..8` identical hashes and `maxdiff 0`, `gdn_epi: verify q4_K tokens 2` present on the default arm and absent on `=0`, and the `GGML_CUDA_FUSE_GDN_EPI=0` arm's probe identical too.
2. **A re-cut is the class that loses a boolean.**  The r353 loss was invisible to the build (the predicate compiles either way), to the text gates (performance-only decision) and to `check-rung-file-sets.py` (no file, define, env var or option disappeared — a *predicate term* is not an inventory row, gate 38's known blind spot).  A re-cut owes the arch A/B of any default-on gate whose only evidence is a percentage, not only the coherence/text ladder.  Block 08 (layer `0007`) carries the amendment (it introduces the predicate; block 09's extraction carries it to `mmvq.cu`, where the delivered line lives).
3. **An optional artifact's tree must BUILD; "it applies and re-verifies" is not a compile.**  `0101-mixed-kv` carried a missing closing brace in `fattn-rdna.cuh` from the r360 re-cut to r366: r360 added `ggml_cuda_fattn_kv_pair_native_host` at exactly the spot where the artifact inserts `ggml_cuda_fattn_tile_type_V`, the rebase kept both functions, and the hunk ended at the outer function's `return` — so the artifact's inserted function became a NESTED function definition (`97 open / 96 close`), illegal in C++, which every FA template-instance TU reports as `function definition is not allowed here`.  Invisible by construction: the patch applied STRICTLY, `validate-set.sh` check 8 compared the produced tree to `release.json.optional`, the tree matched (the broken content IS the recorded tree), and optional artifacts are outside the release gate ladder.  `scripts/gate-optional-build.sh` (gate 47) applies the default set, applies every artifact in numeric order, asserts `release.json.optional_tree`, and builds the `all` target.  The class is *content drift inside an artifact*, which no inventory reconciliation sees, so the check has to be a build.

Record: `benchmarks/2026-11-26-issue-373-rdna3-verify-band.md`, `archive/docs/patch-notes-history.md` (r382 block 10), `optional/mixed-kv/README.md`, `MANIFESTS.md` gates 47/50, `WORKLOG.md` 261126.008, GitHub issue #371.
## r368 (2026-11-26, `WORKLOG.md` 261126.008) — a per-TYPE hole in a per-ARCH kernel table is invisible to every output gate, a kernel win's end-to-end size is set by where the weights live, and a text hash must be the GENERATED TEXT (r382 blocks 07/08/10 → layers `0003`/`0007`/`0011`, GitHub issue #374)

The reporter's Q5_K decode finding is real and was fixed by giving Q5_K the dense 32-element `VDR=4` dot product Q4_K already had (`vec_dot_q5_K_q8_1_vdr4_dense`, block 07; host VDR + dispatch in block 10) plus the two rows per block Q5_K and IQ4_XS were missing at the verify widths (block 08).  Their second finding — RDNA3_0's Q6_K prefill above 128 tokens going to rocBLAS — is real against upstream but **already covered by block 06 above 512 tokens**, so the deliverable part is an opt-in switch for the 129..511 band.

1. **A type that is uniformly slower than its neighbours passes every gate the delivery has.**  Q5_K computed a correct matvec; `test-backend-ops test`, the prefill-logit gate, the width probe and every text arm say "fine" because they ask whether the *output* is right, never whether a type takes a kernel its bpw does not explain.  The instrument is a **per-type µs/call sweep at the model's own shapes with neighbouring types as controls** (`test-backend-ops perf -o MUL_MAT`).  Measured: Q5_K `m 4096 k 14336` n = 1/2/5/8 `33.01/44.57/81.15/115.09 -> 22.23/27.20/51.08/70.21` µs (−33..−40 %), the model's own Q5_K shapes −29 % at n = 1, Q4_K/Q6_K controls inside 0.5 %.
2. **The dense form is an exact integer reordering, so it costs purity nothing — and the row count less than nothing.**  Merging the MoE `VDR=4` kernel's two half-chains into one chain per sub-block uses the same scale and `d8` (`|dot1| <= 16*31*127`, times a 6-bit scale < 2^22), and rows per block are a row-block decomposition, so each row's accumulation is unchanged.  `test-logits-width-probe` PASS (worst `maxdiff` 0) on `KV=f16 P=512 ub=1024`, `KV=q8_0 P=3584` and `KV=bf16 P=3584`; `gate-prefill-logits.sh` 0.000000 / 100.000 %.  The *cross-build* greedy text does move on RDNA3_0 (the K partition; `GREEDY-PURITY.md` §111) — 2 of 6 prompt arms unchanged, a Q8_0-only model byte-identical, the same asymmetry class as r170's upstream VDR bump.
3. **A kernel's µs/call win is bounded by the cache residency of the shape it was measured on, and the same kernel serves both regimes.**  The 39 % is on a 40 MB matrix that fits the 96 MiB Infinity Cache (instruction bound); a 27B model's 15.3 GiB does not fit, single-stream decode sits at the ~800 GB/s DRAM roof where the Q5_K tensors already were, and end-to-end is **tg128 +0.85 %**.  At `B = 8` (and in a verify batch) eight columns share one weight read, the shape returns to instruction bound, and the win lands: `llama-batched-bench -npl 1,4,8` **+0.9 / +3.4 / +14.7 %** at B = 1 / 4 / 8, S_TG +8.5 %, MTP decode neutral.  **Quote a kernel win with its shape class**, and never infer a single-stream decode win from a cache-resident microbenchmark.
4. **Read the DISPATCH, not the source line, before believing a path is taken.**  The Q6_K `ne11 <= 128` cap is still in `ggml_cuda_should_use_mmq()` exactly as the reporter read it — and it is **unreachable above 512 tokens on the delivery**, because block 06's MMB dense tile is dispatched first: `GGML_CUDA_GCDBG=1` on the 27B reports `mmb=7888 ... cublas` absent at `-ub 512` and `-ub 1024`, and 672 `cublas` GEMMs at `-ub 256`.  A source-level reading of a threshold is a hypothesis; the branch census is the measurement.
5. **A fresh-process text hash must be the generated text, and nothing else.**  The `[ Prompt: ... | Generation: ... ]` footer is part of `llama-cli`'s STDOUT and its t/s figures differ every run, so `sha256sum` of a whole capture reports a different hash for identical text (this session's first matrix "found" six arm differences that were six footers).  `scripts/extract-generated.py` is the only correct slice, and `-lv` must be absent from a text arm for the same reason — with `-lv 4` the same extraction returned 194 KB of census lines where the text was 7.8 KB.

Record: `archive/work/issue-374-kquant/README.md` (all tables, both builds, every gate); `GREEDY-PURITY.md` §111; `archive/docs/patch-notes-history.md` (r382 blocks 07/08/10, r368 amendments); `ENVIRONMENT.md` §14 (`-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4`) and §30 (`GGML_CUDA_Q6K_MMQ`, opt-in); `DIAGNOSTIC.md` §30; GitHub issue #374.
## r369 (2026-11-27, `WORKLOG.md` 261127.018) — the staging transport is a PIPELINE in a DERIVED slab region: the depth is a residency decision, the unit is one split input, and a cross-cutting layer is folded to the block whose text is its PREIMAGE (r382 blocks 09/10/12/15 → layers `0008`/`0011`/`0012`/`0015`, `archive/work/flash-next-prefill/`)

1. **The transport region's size is DERIVED, so a MiB knob on it can only be wrong.**  It is `unit × depth`, capped at 1/4 of the smallest staging device's VRAM, and both factors are owned elsewhere: the unit by the context (`slab_set_stage_unit`), the depth by the backend's transport authority (`slab_stage_slots`, i.e. `ggml_backend_cuda_transport_bufs`).  `GGML_CUDA_SLAB_RING_MIB` named no resizable quantity left and could only cap the region below what one buffer needs — retired, no tombstone.
2. **The UNIT is one split input — the largest host-expert TENSOR per device**, never a layer's per-role sum.  The old sum over-carved by 1.3–2.1 GiB on every measured shape (122B 1686 vs 630 MiB per buffer, 35B-A3B 816 vs 272, Flash-Next GSQ 1137 vs 450), and that extra carve is arena the wide pass must EVICT then REFILL after the drop.  Text unchanged (`43d0b1f4629e` x3), prefill neutral-to-better (35B +3.5 %).
3. **The DEPTH is a RESIDENCY decision, taken ONCE**, not a free-VRAM decision: the buffers are a carve inside the work band, so their cost is the decode hot set they take out of the arena, and free VRAM at scheduler construction knows nothing about an arena sized later.  Table: 0 = GATHER (one buffer would leave the arena below `GGML_CUDA_SLAB_MIN_ARENA_MIB`), 1 (two would), 2 (three would leave < 40 % of the host set), else 3.  0 is a real answer.  A count that follows every arena re-size flaps (1 on the priming pass, 3 once settled, 1 again, ~21 % per 1-buffer graph), so a later disagreement is logged and IGNORED — **a decision that can be re-taken is not a decision**.
4. **A cushion is not a guarantee; the overrun counter is the tuning signal.**  The region's base is the band plus N compute chunks (default 2), fixed for the run, so a band raise under it costs no VA move (`absorbed_by_cushion`); a raise past it defers to the correctness fallback (`overrun_deferred`).  A non-zero `overrun_deferred` means N is too small — raise N, never remove the fallback.
5. **An in-place consume is legal only ABOVE the graph-capture-safe width.**  A captured graph bakes the consumer's input pointer, so `GGML_CUDA_GRAPH_MAX_TOKENS` is CLAMPED to 1..32 and the in-place path requires more rows: captured ⇒ ≤32, in place ⇒ >32.  Either half alone is a use-after-free waiting for a capture.
6. **There are TWO staging forms and the selector must accept both** — backend slots (the pipeline, in-place) and the backend's own `stage_input` (the Meta backend of a `-sm tensor` split: per-device slots, filled on each device's copy stream and COPIED into the split input, because the in-place redirect is measurably wrong for a host-offloaded expert table — one layer destroyed).  Measured 2 cards 89k `-ub 8192` (`-lme mirror --lazy-mode off`): staged +8.1 % at 40 % coverage, +3.4 % at 60 %, −2.1 % at 80 %, tie at ~100 %, crossover ≈70 %.  **A structural refusal ("the gather owns that tier") is a maintainer decision, not a tuning edit.**
7. **Coverage is not the discriminator for stage-vs-gather; the EXPOSURE is.**  Flash-Next stages at 51 % while the 35B gathers at 56 %: the tie is the host bytes per token over the measured H2D link (~38 µs/token at 8.8 GB per 8192-token ubatch).  `GGML_SCHED_STAGE_EXPOSE_US` is that crossover, per device.
8. **A cross-cutting layer is folded to the block whose TEXT is its preimage, not the block its commit message names.**  Applying a tip-based hunk at an earlier rung either conflicts or silently pulls a LATER block's wording backwards; the fold was `git apply` per hunk at the earliest rung whose tree still holds the preimage, and every hunk landed (155/155, tree identical to the validated campaign tree).  Consequences: **a positional-initializer row list belongs to the LAST block that writes that list**, and a hunk whose function a later block rewrote belongs to that later block.  Blocks are layers and need not build alone (r332); the artifact is the applied SET.
9. **Two field defects this class keeps producing, both fixed here**: a fill issued BEFORE the slab had carved the region (the first staged ubatch of a prefill fell back to the serial whole-table upload: 12.32 s / 47 t/s on a 239-token prompt, 338 t/s after), and buffers sized from the FIRST split set filled, so a graph whose sets differ (231 vs 450 MiB) reallocated mid-graph and warned "this should not recur".
10. **The reproducible host-expert bench flags are `-lme mirror --lazy-mode off`.**  Per-arm spread is 0.1–0.5 % with them and up to **25 %** on the pool tier with lazy reads on, enough to invert every arm of a transport A/B; an A/B on the field shape must also pin `MOE_EXPERT_HEATMAP`.
11. **A cross-build MTP rate arm needs A B B A with the base arm's own drift as the control** — a single A-then-B pass read the candidate **-2.4 / -4.2 / -6.5 %** on the f16 arms, and the interleaved re-run puts B vs A at **-0.08 / +0.15 / -0.33 / +0.25 %** while the BASE arm's own A1 -> A2 drift is **1.02 %** (recall/mtp 189.91 -> 187.97).  Text, acceptance and pos-1 were identical in all 16 runs (`WORKLOG.md` 261127.020, `archive/work/flash-next-prefill/abba-f16.sh`).

Record: `archive/work/flash-next-prefill/` (`RESULTS-session7.md` §6-§7, `REVIEW-squashed.md` §10-§12, `HANDOVER-session8.md`, `runs/mtp4-abba-f16/`); `archive/docs/patch-notes-history.md` (r382 blocks 09/10/12/15, r369 amendments); `ENVIRONMENT.md` §1.3/§2/§31; `DIAGNOSTIC.md` §2/§28/§31; `TODO.md` #385-#391; `WORKLOG.md` 261127.018.

## r371 (2026-11-27, `WORKLOG.md` 261127.022) — the shared-expert down epilogue owed three roundings and HIP gave it one; the ISA is the only instrument that sees it (r382 block 08 → layer `0007`, GitHub issue #377)

`shexp_down_gated_q8_0` replaces `MUL` (down·gate) → `ADD` (moe_out) → `ADD` (ffn_residual) with one epilogue, so its output owes three roundings, and it computed `__fmul_rn(sum_down, gate_sig) + moe_out + ffn_residual`.  HIP clang contracts that into `v_fma_f32` / `v_fmac_f32` — `__fmul_rn` is not a barrier (§102.2) — so the epilogue rounded once where the chain rounds three times, under a comment claiming the opposite.

1. **The mechanism, measured on the delivery's toolchain.**  ROCm 10.2 / clang 24, gfx1201: of the epilogue chains ending in a `global_store_b32`, **144 of 146 were contracted** on r370 and **0 of 146** after the fix, across all **32** instantiations (4 nwarps × 8 ncols).  `<1,1>` went from `v_fma_f32 v1, v1, s4, s5` + `v_add_f32` to `v_mul_f32_e32` + `v_add_f32_e32` + `v_add_f32_e32`.
2. **A scan must be anchored on the STORE, not the reduction.**  The window "after the last `v_add_f32_dpp`" is right for `<1,1>`..`<4,8>` and wrong for `<8,8>`, where the compiler interleaves the eight-token cross-warp reduction with the dot loop and software-pipelines the stores — the window shows 1 `v_mul_f32` for 8 tokens in the FIXED object and misses the contraction in the BROKEN one.  Look back from each store for the token's `v_mul_f32` and require no contracted form between (`scripts/gate-shexp-down-gate.sh` leg 1, which fails on the r370 object with 144 findings).
3. **Decode == verify was never at risk, which is why the defect survived.**  All 32 instantiations contracted the same way, so every width computed the same arithmetic; only the *claim* was false.  "Same rounding at every width" is not evidence that it is the rounding the comment names.
4. **A single-sequence greedy arm and the prefill KLD are blind to this change, because of the fusion's arming condition.**  Same-seed greedy text is byte-identical (`2f79e37ca208` short, `a2cdef23588f` prose, on a 3-GPU `-sm tensor` arm and a 1-GPU `-ncmoe 40 --host-experts pool` arm), the canonical prefill-logit point reads `0.000000 / 100.000 %`, and a two-chunk `--chunks 2` log-prob file is byte-identical — because the fusion only arms at ≤ `MMVQ_MAX_BATCH_SIZE` (8) tokens.  At **`-ub 1`**, where every token takes it and each step's hidden state feeds the next, the pair reads mean KLD **0.001354 / 98.431 %** (PPL 4.0962 → 4.0521).  **A verify-band arm is NOT blind**: `scripts/gate-server-arms.sh`'s two-slot DFlash arm on 35B-A3B Q8_0 reproduces its r370 anchors (`50f29e574939 a56117e02dcf`, 0.60741/0.69106) and reads `10050d7d1b2f df3deb00c56b` (0.59559/0.60000) on r371, deterministically on each build — a rounding change owes a re-record, not only an ISA check; the reference text moved once, the same class as a K-partition move (§111.2), because the recorded anchors were taken on the contracted arithmetic.
5. **The unfused chain is not a text oracle for this fusion.**  The fused gate reduction (`shexp_gate_sigmoid`) has its own order difference from the standalone `MUL_MAT` (`ggml-cuda-try-fuse.cu` says so), so `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1` is a different *placement*: both arms read the same text.  The purity claim is the ISA (§102.5).
6. **A census was owed and did not exist.**  `GGML_CUDA_SHEXP_GATE_DEBUG=1` now prints `SHEXP DOWN GATE <out> ncols=N exact=1` once per fused launch (600 on a 4-token 35B-A3B Q8_0 run) and nothing under `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1`.

The fix uses the file's existing exact helpers (`mmvq_mul_rn` / `mmvq_add_rn`: inline-asm `v_mul_f32_e32` / `v_add_f32_e32` under `__HIP_PLATFORM_AMD__`, `__fmul_rn`/`__fadd_rn` elsewhere), hoisted out of the hyper-connection kernels and renamed from `mmvq_hc_*`.  Rate flat (pp512 1663.7 vs 1651.2 t/s, tg128 63.2 vs 64.3 — inside the ±2 % band); two scalar instructions in a `threadIdx.x == 0` tail loop.

Record: `scripts/gate-shexp-down-gate.sh` (`MANIFESTS.md` gate 48); `benchmarks/2026-11-27-shexp-down-epilogue-rounding.md`; `GREEDY-PURITY.md` §112; `DIAGNOSTIC.md` §32; `archive/docs/patch-notes-history.md` (r382 block 08, r371); `WORKLOG.md` 261127.022; issue #377 (@overdoingism).

## r371-wip (2026-11-27, `WORKLOG.md` 261127.023, beta artifact) — r369's staged transport is BACKEND state booked per SCHEDULER, so two concurrent contexts cannot share it; and a decode step's routed ids cannot be filled ahead (`archive/work/prefill-decode-arms/artifact-r382/` port, `TODO` #391)

`archive/work/prefill-decode-arms/artifact-r382/` (one `llama_memory_i`, two `llama_context`s computing on two threads) was cut against r368 and stopped applying at r369, which promoted the H2D staging transport.  The rebase is mechanical; the port is the transport decision, and the reason is a property of r369's design.

1. **The staged transport's state is per BACKEND, its bookkeeping per SCHEDULER.**  The pipeline's slots are one set of `0..depth-1` per backend (`stage_buffer`/`stage_upload`/`stage_wait`); the transport REGION is one carve per device whose `stage_region`/`wide_armed`/`stage_used` live on the **slab**; the Meta backend's per-device ring (`stage_input`) is the same shape.  But the prologue that sizes a slot, the per-split consume that redirects `input_cpy->data` **in place**, and the prefill -> decode release are decided by whichever scheduler is running.  Two alias one buffer (the second prologue re-sizes the slot the first is about to read) and race one release (one arm returns the region to the slab underneath the other's live wide view).  **A context computing concurrently with another context of the same model must not use it**: `ggml_backend_sched_disable_staged_transport()` (through `llama_context_disable_staged_transport()`, inherited by any scheduler created later via `sched_alt_select`).  The single-context server is untouched.
2. **The transport SELECTOR needs to know, not only the pipeline bits.**  `sched_stage_exposure_decides()` chooses between gather and **staging**; with nothing able to stage, its "stage" answer silently means the SERIAL whole-table upload.  Measured on the pair's host-expert arm (35B-A3B Q8_0 `-ncmoe 40 -ub 2048`, 5246-token prompt, gfx1201): **1436 t/s** with the selector still answering "stage" against **3855-4157 t/s** when it answers "gather" (a `no_staged_transport` flag, which is what the disarm sets).  A flag that disables a transport must reach every decision that SELECTS it.
3. **Do not release the pipeline's slots from a post-construction disarm.**  The transport is armed by a graph that runs DURING the context's own reserve (the H2D calibration probe fills the pipeline), so a release at that point runs against a slab whose wide view and narrow floor were already placed around the region: it turned a 4157 t/s run into **523 t/s**.  Nothing leaks by leaving the carve alone — the region is published and carved for every host-expert context whether or not the pipeline runs — so a disarm should clear the USE, not reclaim the VA.
4. **The pipeline gives a decode arm nothing to fill ahead — the dependency chain forbids it.**  The mechanism overlaps the fill of set *k+1* with the compute of set *k*, and a decode step's routed ids for layer *L* exist only after layer *L*'s router has run; the granularity is also wrong (one whole routed role per split vs a handful of experts per token).  The one thing the pair could use the region for is a **prefill-proof hot set**: filled from the persisted heatmap prior (which IS known ahead) and read as an eviction-proof working set for the decode arm — a new mechanism on top of `TODO` #388, not the current pipeline.
5. **The staging/pipeline is not automatically faster on a pool-backed tier.**  On the pair's 35B-A3B Q8_0 `-ncmoe 40 -ub 2048` arm the r369 default (3 buffers of 272 MiB) read **2888 t/s prefill / 71.0 t/s decode** against **3855-4157 / 71-85** for the plain transport, because a staged fill copies the whole routed table per split per ubatch (~31 GB per ubatch at 117 splits) while the arena already holds 83 % of it.  The same shape's EXPOSURE decision is also **not reproducible run to run** (`GGML_SCHED_PIPELINE=0` read 4157 t/s once and 1436 t/s later, identical flags and layout): the `moe_cache_residency` report the selector divides can arrive before or after the host pool's mirror registration.  **An A/B of the transport on a host-expert tier must report the selector's verdict (`GGML_SCHED_STAGE_SELECT_DEBUG=1`) per run.**
6. **A beta gate that parses an artifact's log wording goes stale with the artifact, and then fails a working build.**  `scripts/gate-arms-spec.sh` searched the withdrawn two-arm server's lines (`statistics draft-mtp: #gen drafts ...`, `decode ctx n_batch = ...`, `decode arm: thread up`); the v2 candidate prints `draft acceptance = R (N accepted / M generated), mean len = x`, `decode arm 0x.. with N/N` and `decode arm started (own batch of N rows)`, so all three non-vacuity checks read FAIL on a pair that reproduces the delivery's text 21/21.  Accept BOTH forms, and give the shapes a device override (`DEVS3`/`DEVS2`) so a single-GPU box can run them — the Meta `stage_input` arms then go unexercised, which must be SAID in the result.

Record: `archive/work/prefill-decode-arms/artifact-r382/README.md` (*The r369 port*), `BETA-TESTING.md`; `scripts/gate-arms-spec.sh`; `WORKLOG.md` 261127.023; `TODO` #391 (closed), #387, #390.

## r372 (2026-11-27, `WORKLOG.md` 261127.024) — a split-aware `ncols2` that is blind to the GQA ratio pads a quarter of head-256 prefill attention, and the r285 measurement that chose it is now inverted (r382 block 05 → layer `0004`, GitHub issue #381)

The prefill MMA dispatch (`switch_ncols2()`) picks how many Q heads of one GQA group share a K/V tile read.  On RDNA4 under a tensor split the delivery took the split-aware rule (r285: `gqa_ratio > 4 -> ncols2 = 8`, on the argument that a tensor-split attention is per-GPU bandwidth-bound and wants fewer K/V re-reads).  That argument never looked at the GQA group: with `gqa_ratio` 6 it runs 8 lanes of which 2 are zeroed, so **a quarter of the prefill KQ/VKQ work is padding** (at `-ub 1024`, 256 blocks of 64 columns per launch where the divisor rule needs 192).

1. **The padded lane is not free and it is not the same trade as "fewer re-reads".**  The stock AMD rule divides the group (`6 -> ncols2 = 2`, 32 Q rows per block) and pads nothing.  Measured on the 27B head-256 GQA-6 model (`pp4096`, `-ub 1024`, r2, two alternating rounds per arm): 2 x R9700 `-sm tensor` q8_0 **+1.1 / +5.7 / +7.0 %** at depth 0 / 32768 / 81920; 3 x R9700 f16 (the split-aware rule's own tuning configuration) **+1.7 / +6.2 / +6.6 %**; at the r285 `pp150000` point, `1086.5` vs `996.7` t/s (**+9.0 %**).  The gain grows with depth; the reporter's mixed RX 9070 + RX 7900 GRE pair read +4.7 % at 32k, +7.2 % at 82k.
2. **A tuning measurement is a property of the tree it was taken on, not of the rule.**  r285's table read `1219.9` (generic, `ncols2 = 8`) against `1152.3` (AMD rule) at 3-GPU pp150000 — today the same point reads `996.7` vs `1086.5`, i.e. the ranking inverted over two months of block work (derived kq mask, native K/V, the staging transport).  Re-measure a default-on tuning choice against the current tree; keep the loser reachable as an A/B arm (`GGML_CUDA_FA_RDNA4_GQA_STOCK=0`), do not delete it.
3. **Where the group already divides the change is inert, which is the check that it is the padding and not the Q blocking.**  4B head-256 gqa 4 (`+0.2 %` at d81920), 35B-A3B head-128 gqa 4 (`+0.0 %`), Gemma4-31B head-512 gqa 2 (`0.0 %`): neutral, because `ncols2 = 8` divides those groups and both rules agree.
4. **A prefill `ncols1` change is NOT bit-identical, even at constant `ncols`.**  `np` depends on `ncols` alone, but `ntiles_x = ceil(n_q/ncols1)` feeds `blocks_per_wave`, which feeds `pick_parallel_blocks()`, so the number of partial KV blocks `P` moves and `flash_attn_combine_results` adds a different number of partials.  The instrument is the prefill-logit gate's `--family-switch` mode with the same-kernel `-ub 256` control measured on the spot: **0.000542 / 98.81 %** (q8_0) and **0.000529 / 98.92 %** (f16) against a control of **0.000581 / 98.83 %** and **0.000580 / 98.86 %**.  Same-seed greedy text identical on both KV types (399 chars, sha `10a82b5559a9`) — a text arm alone would have "passed" without saying anything.
5. **gfx1100's head-256 prefill streams Q from LDS (upstream #31746).**  RDNA3 WMMA operands are mirrored, so Q in registers spills 720 VGPRs / 1312 B scratch for head 256 and Q in LDS with one K and one V batch per iteration (plus a `__builtin_amdgcn_sched_barrier` after each WMMA) spills 30 / 128 B: the call 10.16 → 6.98 ms, end to end **neutral at depth 0, +6.3 % at 32768, +11.3 % at 81920** (gfx1100, 27B Q4_K_M, q8_0 KV, ABBA, `FLASH_ATTN_EXT hsk=256 906/906`).  Gated to RDNA3_0 (RDNA3_5 keeps its own Strix Halo row, not measured by the PR).  Numerics: **0.000051 / 99.71 %** against a same-kernel control of **0.005210 / 95.9 %** — 100x tighter than an accepted reordering — yet that box's f16 greedy text moves deterministically at a 1818-token prompt (482 chars `6e2f7d2de955` -> 414 chars `0a644af79489`; q8_0 unchanged).  **A near-tie inside a 5e-5 KLD is still a text move**: quote the KLD point and control beside the hash.
6. **A preserved-mtime copy of a header into a built tree leaves dependents stale.**  `rsync -a` of a modified `fattn-mma-f16.cuh` onto a tree whose objects were built after the source's mtime rebuilt **1 object instead of 420** (`fattn.cu.o` only), so the first candidate arm was the baseline binary and read a flat 0.0 %.  `touch` the copied files (or copy without `-a`); an arm measuring *exactly* the same as the baseline is a build-plumbing question first.

Record: `archive/docs/patch-notes-history.md` (r382 block 05); `DIAGNOSTIC.md`/`ENVIRONMENT.md` §33; `CONTRIBUTORS.md` (`@mjohanning99` issue #381, `@ravel7524` upstream #31746, both `co-author`); `WORKLOG.md` 261127.024.

## r373 (2026-11-27, `WORKLOG.md` 261127.026) — a max-min share taken out of the RUNNING budget is an order bias the step rotation hides, so only the per-pass census can see it (r382 block 16 → layer `0016`, contributor PR #376)

`share_prompt_budget()`'s pass divided `budget` — what the pass's earlier slots had already taken — instead of `budget_before`, the pass's own budget the loop keeps for its stop check.

1. **The bias is `2/3 : 1/3` for two prompts, not the max-min split the block documents.**  A 2048-token pass leaves 2046 after the one-token floor, so the first slot of the rotated order took 1023 and the second 511, and the pass closed at **1365 / 682**; four slots read 748 / 560 / 421 / 316.  Dividing `budget_before` gives 1024 / 1024 (and 512 x 4), which is what the loop's comment promises.
2. **Every end-to-end number is blind, because `slot_next` rotates the order every pass.**  The pass-1 leader is the pass-2 trailer, so the CUMULATIVE allocation of two equal prompts is already even and they finish in the same step: 4B Qwen3.5 Q8_0, one R9700, `-np 2 -b 2048 -ub 2048`, two fresh 22797-token prompts — default 7.15 s (3278 / 3234 t/s), amended 7.01 s (3309 / 3309 t/s); an unequal pair (22797 + 14141) is proportional in both.  A wall-clock or throughput A/B cannot justify this fix (the r366 submission reported 45.1 -> 36.8 s on an equal pair; not reproduced).  What is observable is the `-lv 5` per-step census (`fair share: budget = <the slot's share>, added = ...`, `SLT_DBG`): `1365` / `682` alternating before, `1024` / `1024` on every pass after.
3. **The same field is what the SKEW knob weights, so the bug also inflated the skew.**  `LLAMA_SERVER_PREFILL_SKEW` is "weight the shortest-remaining slot K times against the others", i.e. a `4:1:1` window split is 1365 / 341 / 341; taken from the running budget it read 1777 / 147 / 123 whenever the skewed slot came first, and a different ratio when it did not.
4. **A share check must subtract the `FAIR=0` shape explicitly.**  With the slot-order fill the census line still prints a per-slot number, but it is the budget the slot MAY take (the whole window, for every slot) and the order bias lives in the takes (1689 + 359 measured).  So `gate-prefill-fairness.sh`'s `share split` check requires the share to be a DIVIDED window (<= 0.75 x `n_batch`) as well as equal, and both slots to have placed tokens.  Non-vacuity is a floor of 4 co-batched steps (a ~2.2k-token pair at `-ub 512` finishes in two).

Record: `archive/docs/patch-notes-history.md` (r382 block 16, r373 amendment); `MANIFESTS.md` gate 16; `scripts/gate-prefill-fairness.py` (`share_split()` / `measure_share()`); `archive/work/share-budget-r366/`; `CONTRIBUTORS.md` (`@briansp2020`).

## r374 (2026-11-27, `WORKLOG.md` 261127.027) — a runtime POLICY that replaces an upstream one owes that upstream's OFFLINE ctests, and three "inert" guards were not: a device plan read for nothing, a zero-length state copy, an abbreviation pair ordered longest-first (r382 blocks 10/12/14/16 → layers `0011`/`0012`/`0014`/`0016`, GitHub issue #382)

The reporter ran `ctest -R '^(test-kv-cache|test-fp8-kv)$'` on a CPU-only build of `v18-919794500-r368` and on clean upstream `b12597` (`919794500`): green upstream, two failures here.  Both named block 10's refusal of a mixed K/V pair for every model, but the full suite found **four** failures, each a class no existing gate can see.

1. **A policy change owes the offline test alignment in the SAME block.**  Block 10's diagnostic replaced upstream's MLA-only "model does not support different K" with a general "models require the same K and V cache types", and the check now runs BEFORE the per-architecture FP8 one, so `tests/test-kv-cache.cpp` must assert the general message for every mixed pair and the FP8 message only for the same-type pair; `tests/test-fp8.cpp`'s attention numerics can only reach the both-FP8 arm (its per-side scaling stays covered at the cache level).  `scripts/check-offline-tests.sh` (gate 49) is the instrument: the default set at `release.json.base`, a CPU-only test build, then `ctest`; the delivery's own four tests are never exempt.
2. **`llama_model::dev_layer()` is populated by a weight LOAD, so a cache-level feature may read it only when the feature is ENGAGED.**  Block 14's window plan read `dev_layer(0)` for the spill budget on EVERY cache, and its per-layer `dev_layer(il)` ran outside the pool branch: a default cache over a model built without a device assignment aborted with `std::out_of_range` from `llama_model::dev_layer` — the synthetic models `tests/test-kv-cache.cpp` constructs.  The lookups follow the request now (window: `w != 0`; budget/reserve: `n_tail != 0`; pool: pool mode only).
3. **A zero-length device-state piece is not a copy.**  Block 12's restore walks pieces by byte cursor and hands a piece to the backend as its ROOT tensor plus an offset; a cache tensor that holds nothing (`minimax-01-moe`'s `cache_r_l0` has no width on `test-llama-context`'s shape) gives a 0-byte piece on both sides, so the direct-copy branch compared an empty 1-D staging view against an empty 2-D root and `ggml_are_same_layout` aborted — on a copy of nothing, from `case_seq_cp_scatter`.  `nbytes == 0` on both sides is NOT evidence of a matching layout.
4. **An abbreviation pair is ordered SHORTEST FIRST, and the generated docs print that order.**  `test-arg-parser` requires `args.front()` to be no longer than `args.back()`, which is why `--ctk, --cache-type-k` reads as it does; block 14's `{"--kv-attendance-pool", "--kv-region-pool"}` was longest-first.  The fix moves the order, so the three generated READMEs print `--kv-region-pool, --kv-attendance-pool` and a regeneration is owed — folded into the last OFFICIAL block touching `common/arg.cpp` (block 16), never `0300`.  `scripts/check-gen-docs.sh` is what says so.
5. **The suite's remaining failures are the BOX's, and the check must name them.**  `test-tokenizers-ggml-vocabs` (git-lfs absent: pointer blobs, "invalid magic 'vers'"), `test-jinja-py` (no `jinja2`), `test-conversion-fp8` and `test-kv-cache-scales` (no `torch`) fail identically on upstream `b12597` and the delivery — 80 tests, the same four, both trees.  Exempting them by NAME (reported, never silently dropped; `--strict` requires them) keeps the check honest.

Record: `archive/docs/patch-notes-history.md` (r382 blocks 10/12/14/16, r374 amendments); `MANIFESTS.md` gate 49; `scripts/check-offline-tests.sh`; `CONTRIBUTORS.md` (`@autopeasant`, issue #382, `reported`); `AGENTS.md` (*Verify*) and `scripts/README.md`.

## r375 (2026-11-28, issue #368) — the stage-vs-gather transport is decided from a MEASUREMENT, because coverage is not the hit rate and a slower link made the old rule MORE eager to stage (r382 blocks 09/10/12/15 → layers `0008`/`0011`/`0012`/`0015`)

**The claim that was wrong.**  The selector compared the staged fill's volume, `(host - covered)` per token, over the device's calibrated H2D bandwidth, against a fixed 38 µs.

1. **`covered` is CAPACITY, not residency of the routed WORKING SET.**  It is the bytes the arena can hold; what the gather reads is what the routing MISSES.  Same model, flags and ubatch: the field shape reads an arena hit rate of **0.95 at 51 % coverage** on the reporter's box against **0.59 at 51 %** here.  The rule priced the fill against capacity and over-stated the alternative.
2. **Dividing by the link made a SLOWER link more eager to stage.**  The same bytes over a slower link read as more µs, so the rule crossed sooner — but the staged fill's cost is the same bytes over the same link.  Issue #368's direction: at 9.2 GB/s staging lost 38 % where at 14.5 and 28.7 GB/s it wins 28-30 %.
3. **A staged fill can only be repaid by the overlap**, so the break-even is a RATIO of the two volumes (fill bytes / gather-read bytes), not a time threshold.

**The rule now.**  Stage only if the fill moves no more than `GGML_SCHED_STAGE_FILL_RATIO` (default **2.0**, a 50 % overlap efficiency) times what the device gather **counted** it would read.  The gather count is exact and free: the kernel already chooses per expert between arena (D2D), pinned pool and master, so it adds one `expert_bytes` per host-sourced expert into a device counter mirrored into pinned memory behind an event and read one graph later — no synchronize, and, being a BYTE count, no warm-up bias (a wall-clock sample of the first wide ubatch is 2x off on a cold box).  Measured ratios on the 89k Flash-Next shape at `-ub 8192`: **0.80x** (PCIe5 x8, 28.7 GB/s), **1.13x** (PCIe5 x16, 55 GB/s) and **1.14x** (our slowest card, 14.5 GB/s), all STAGE; the reporter's box is above 2 and its gather wins.  The exposure test answers graphs before the first measurement.

**Three switches that lied:**
* `GGML_SCHED_PIPELINE_BUFS=0` was documented as GATHER and parsed as "unset" (`if (v < 1) v = -1;`), so the documented arm became the residency rule's 3.  `0` is a real answer now.
* r362's zero-carve rule was asked ONCE at the model-load preflight, while every late caller (`slab_set_stage_cap`, `slab_set_stage_unit`, the residency decision under the expert cache's mutex) re-derived the region from `unit x depth` and re-carved it.  A `GGML_SCHED_STAGE_SELECT=0` run carried the same 1408 MiB carve, the same three evictions (116 + 158 + 3368 MiB) and the same 20-table prefill stand-down.  The answer is LATCHED where it can be asked.  Cost of the carve on a GATHER arm (89k prefill, then 300 tokens on L1 and L2 and the natural 62-token stop on S2, one fresh server per arm): L1 prefill **1907.6 -> 1950.8 t/s (+2.3 %)**, L2 decode **36.69 -> 38.14 t/s (+4 %)**, S2 decode **48.16 against 48.18** (unchanged).  An earlier 30-token arm read an 8 % S2/12 % L2 gap; that was short-decode noise and is not a number of record — a decode claim needs 300 tokens or more.
* `GGML_SCHED_STAGE=0` then took the SERIAL whole-table upload instead of the gather, because the region was carved and the selector chose staging while the pipeline was off.  With the latch the selector's region test answers gather and `GGML_SCHED_STAGE=0` is the gather arm (measured 1899 t/s against 1876 for the selector-off arm, no page-cache thrash).

**A per-copy cost, measured.**  `utilities/h2d-latency/` reports what the link costs at model sizes, and below ~1 MiB it is latency-bound: on our cards a 64 KiB copy achieves 5.6-7.2 GB/s against a calibrated 14.5-28.7 GB/s, a 1 MiB copy 10-22.6 GB/s, and the round-trip floor is 20-35 µs.  The staged fill issues one DMA per host run of experts (~1.9 MB on this shape: `123258 host DMAs` for `235687 MiB` over an 11-ubatch prefill, ~11 200 per 8192-token ubatch), so its cost is `DMA count x per-copy cost`, not simply `bytes / bandwidth` — why two boxes calibrating within 20 % can stage at rates 40 % apart.

Record: `ENVIRONMENT.md` §31 / `DIAGNOSTIC.md` §31 (`GGML_SCHED_STAGE_FILL_RATIO`, the fallback's new meaning) and `DIAGNOSTIC.md` §28 (`MOE_EXPERT_CACHE_TABLES` is report-only); `utilities/h2d-latency/`; `archive/docs/patch-notes-history.md` (r382 blocks 09/10/12/15); `WORKLOG.md` 261128.002.

## r376 — the padded GQA-6 tile fold is a KERNEL COPY, and the RDNA3_0 MMB routed row is a LOSS on IQ4_XS (r382 blocks 05/06 → layers `0004`/`0006`)

Contributor PR #362 (`@kapojko`) and GitHub issue #385 (`@noctrex`).

1. **The padded GQA-6 tile fold is default ON (`GGML_HIP_FA_TILE_GQA6_FOLD=0` the kill switch; gate 50).**  For head 256/256, GQA ratio 6, a symmetric native q8_0 K/V pair and `n_q <= 8` on `RDNA3_0`, it pins `ncols1 1, ncols2 8` so a query row makes ONE K/V traversal instead of the three `ncols2 = 2` needs: tg64 on gfx1100 (27B IQ3_S, q8_0 K/V) **+0.5 / +0.9 / +2.6 / +4.3 / +5.7 % at d2048/8192/32768/65536/98304**, growing with depth.
2. **The isolation is a COPY, not a template parameter, for a measured reason.**  The first form compiled the fold into every `flash_attn_tile` instantiation as a runtime branch; that moved the ordinary kernels' register allocation, which moved the occupancy the launcher derives `parallel_blocks` from — on gfx1201 VGPR 140 → 94 on `<256,256,8,2,...>`, mean KLD 0.000391 / same-top-p 98.97 % and the tile path 1.4-5.7 % slower **with the fold unreachable**.  As a copy, `grep -c` on the new TU is the whole story (the kill-switch arm's decode-width log-prob file is byte-identical to the previous release on gfx1100 AND gfx1201).  It is **NOT bit-identical by construction** — unfolded `np = 4` over `nbatch_fa = 128`, fold `np = 1` over 64 — measured identical at the u16 log-prob resolution of `--kv q8_0 --ub 1` on both arches and in every text cell (gfx1100 482 chars, gfx1201 472/528 single-device and 3-GPU tensor).  The copy must be re-synced whenever `flash_attn_tile`/`flash_attn_tile_iter` change.  **RDNA4 must refuse it** (the band owns the decode depths from ~10k cells; gfx1201's obligation is non-regression — verified inert).
3. **The RDNA3_0 MMB routed (`MUL_MAT_ID`) prefill row is a LOSS on IQ4_XS.**  `c.routed = 0` on `RDNA3_0` (the same call RDNA4 already carried; `GGML_CUDA_MMB_ROUTED=1` restores it).  Measured (gfx1100, 7900 XTX, Ornith-1.5-35B-A3B **IQ4_XS**, pp2048 r3): routed ON → OFF **4854/4070/3553 -> 5060/4256/3671 t/s at d0/d8192/d16384 (+4.2 / +4.6 / +3.3 %)**, the reporter's +3.2/+3.9/+3.3 % reproduced.  **The same A/B on IQ4_NL is NEUTRAL** (5117/4267/3692 -> 5104/4246/3683), so the loss belongs to the IQ4_XS routed shape — a routed row must name the weight class.
4. **It is a kernel-FAMILY switch and the text moves on the class it wins on**: the IQ4_XS MoE point reads mean KLD **0.007396 / 96.667 %** (over 0.005 / 98 %) against a same-kernel `-ub 256` control of 0.010867 / 93.333 %, no worse than a plain reordering (`GREEDY-PURITY.md` 46, `--family-switch --allow-control-pass`), and greedy text moves at the near-tie (443 chars `7a5911eefc77` -> 428 `8d25aa669cfd`).  On IQ4_NL it is 0.001836 / 99.216 % and the text is unchanged.  `GGML_CUDA_MMB_ROUTED=1` reads 0.000001 / 100.000 % against the r375 base, so a release whose only change is this row is attributable exactly.  Decode never reaches MMB (`mmb_min_t`).  `GGML_CUDA_MMB_CFG=1`'s dump prints the arch TABLE and not the env overrides, so the proof the routed path ran is `GGML_CUDA_MMB_LOG=1`'s `MMB_GLU fused` line (2 with the routed arm, 0 without).

Record: `archive/docs/patch-notes-history.md` (r382 blocks 05/06, r376); `scripts/gate-gqa6-fold.sh`; `WORKLOG.md` 261128.001 and 261128.004; `CONTRIBUTORS.md` (`@kapojko` PR #362, `@noctrex` issue #385).

## r377 — a unified KV cache's occupied cells are the SUM of the slots' `prompt.n_tokens()`, and two CO-BATCHED requests are not a reproducible TEXT oracle (r382 block 16 → layer `0016`, contributor PR #372)

The server's own accounting is exact enough to decide "will this step fit" before the batch is built, and that is what the KV full stop uses: `-c 16384` with two 5246-token prompts leaves 5892 cells, and the cache really fills at 16384 held cells (`full` arm: the cut fires at 2963 + 2929 generated, and the stock build answers 500).

1. **A two-request pair's text depends on ARRIVAL TIMING, not on the server's configuration.**  Measured over a stagger sweep (0.05 / 0.2 / 0.6 / 1.5 s) on Qwen3.5-4B-Q8_0 at `-c 16384 -np 4 -kvu` with `id_slot` pinned: each FIXED timing reproduces its pair of hashes exactly across fresh servers, and the pair MOVES when the timing moves (0.05 s and 0.2 s agree; 0.6 s and 1.5 s each differ).  A first-token barrier does not fix it.  So `GREEDY-PURITY.md` §38/§63's ban on a concurrent-server text oracle extends to the gate: `gate-kv-admit.sh`'s full-stop arms assert the behaviour, the census and the cut's token count IN RUN, and its byte-exact-prefix evidence is a hand measurement at one `-c` (the truncated reply was a 9395/9395-char prefix of the same pair decoded 64 tokens short, and the reply that survived was byte-identical to it).
2. **The cells fought over at the boundary are within ~64 tokens of the cut**, so a reference arm meant to reproduce a truncated reply's prefix must stop at least that far below the cut (at `cut - 8` the reference itself takes the stock decode retry and its text moves).
3. **Limits of the full stop itself (recorded, not bugs):** skipped while an `n_cmpl` parent/child processes (shared prefix cells would be double-counted); it cannot help a request whose PROMPT alone exceeds the context; with `LLAMA_SERVER_KV_ADMIT=0` the reply that loses is the one that started last (17 tokens in one measured arm) because a still-prefilling prompt keeps its cells.

Record: `archive/docs/patch-notes-history.md` (r382 block 16); `scripts/gate-kv-admit.sh`; `WORKLOG.md` 261128.005; `CONTRIBUTORS.md` (`@briansp2020`, PR #372).

## r378 — the dense Q6_K VDR-4 kernel DOES win the verify band, and the RDNA4 half of the dense Q5_K VDR-4 flag (r382 blocks 07+10 → layers `0003`/`0011`, contributor PR #386 `@DanoPTT`)

The 2026-09-12 "the 32-element variants lose on the spec verify widths" verdict is about THAT kernel set and not about VDR=4 for Q6_K; this is the Q6_K counterpart of r368's dense Q5_K.

1. **The band measurement, not the width-1 one, decides a VDR arm.**  gfx1201/Linux/ROCm 10.2 at the 27B shape `m 4096 k 14336`, µs/call, A/B/A/B: VDR 2 vs VDR 4 reads 41.99/33.86 at n=1 (-19.4 %), 38.9/33.9 at n=2 (-13.1 %), 47.0/33.8 at n=3 (-28.0 %), 61.4/42.2 at n=5 (-31.3 %), 84.4/53.9 at n=8 (-36.2 %).  The `ql` layout makes the 32-element call legal — four `ql` ints are 16 consecutive bytes, so low nibbles are one 16-value sub-block and high nibbles the next, sharing `bq8_offset`/`scale_offset`/`vh_shift`/the q8_1 int group — and the `-32` offset reuses the VDR-2 kernel's one-byte `__builtin_amdgcn_perm` table.  `|dot| <= 16*32*127 = 65024` times `|scale| <= 128 < 2^24` keeps the merged integer chain EXACT, so the only numeric change is the association order.
2. **A kernel win at one column is invisible when the model is at the DRAM roof; judge a VDR arm on the batched/verify column.**  A 23.55 GiB Q6_K 27B decodes at 23.1 t/s = ~584 GB/s, at the card's bandwidth, so `tg128` is FLAT (23.10 -> 23.09); MTP `draft-mtp` reads +1.6 %, and `llama-batched-bench -npp 512 -ntg 128` reads +0.2 / +0.3 / **+6.9 %** at B = 1/4/8, where eight columns share one weight read.
3. **The opt-in's default path is provably inert, cheaply**: `#if`-guarded out, the same generated text on 4B Q8_0 (1 GPU and 3-GPU `-sm tensor`, `7e6229b260f6`), 27B UD-Q6_K_XL (`da2e2d192e21`), 35B-A3B Q4_K_M (`461ca8cd0e88`) and the 27B `draft-mtp` arm (`f2f9f9a596b7`), `gate-prefill-logits.sh` 0.000000 / 100.000 %, and `llama-batched-bench` at parity.  The flag ships OFF; `GGML_HIP_Q6K_DENSE_VDR1` reverts to VDR 1 rather than r377's 2 — a default-on re-ask would need a `VDR2` escape.  Correctness: `test-backend-ops -o MUL_MAT -p type_a=q6_K` 71/71 with the SAME max error as VDR-2 (0.0005), and wikitext PPL identical to 4 dp chunk for chunk (6.9346).
4. **The RDNA4 half of the dense Q5_K VDR-4 flag wins there too** (`m 4096 k 14336` µs/call: **41.7 -> 27.9 at n=1 (-33.2 %), 48.6 -> 32.9 at n=2 (-32.4 %), 57.9 -> 36.9 at n=3 (-36.3 %), 76.4 -> 48.5 at n=5 (-36.6 %), 94.9 -> 66.1 at n=8 (-30.5 %)**; k=5120 decode shapes -24..-29 %, k=2560 -19..-23 %, every n >= 128 inert (+-0.3 %); `tg128` +0.6 % and `llama-batched-bench` +0.7 / +2.5 / **+6.4 %** at B = 1/4/8 on 27B UD-Q5_K_XL, 19.43 GiB, also at the DRAM roof).  Op oracle 92/92 both arms with the SAME max error (0.0005), and the greedy text of the probed prompt was identical — the "greedy text moves on some prompts" claim is the RDNA3_0 measurement and must be A/B'd per prompt.
5. **`m 640 n 512 k 2560` is BIMODAL IN BOTH ARMS: ~45 µs and ~56 µs, 8 samples each (VDR 2: 55.95/45.07/54.78/44.82/44.81/44.85/54.56/54.40; VDR 4: 58.10/45.20/44.91/57.23/55.80/56.61/54.16/57.20).**  A single interleaved A/F/F/A pair there read +24.5 % / +26.2 % and was nearly reported as a regression; the basin can hold for a whole pair, so A F F A does not protect it.  **A shape whose per-process spread exceeds the effect cannot be judged from one pair — repeat and take the per-arm minimum (or report the spread).**  The same class explains the Q6_K table's single-sample `n=512` rows (`2560x512x6144` +3.4 %, `5120x512x17408` +0.3 %): "n >= 128 inert" holds, those deltas do not.

Record: `archive/work/rdna4-q6k-dense-vdr4/`; `archive/docs/patch-notes-history.md` (r382 blocks 07+10, r378); `WORKLOG.md` 261128.008; contributor PR #386 `@DanoPTT`.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.012) — a state save's shape is set by its DESTINATION, and r378 pays for that shape in copy submissions (`archive/work/state-stage-per-device/`)

Measured while assessing PR #375 on `v18-919794500-r378`, gfx1201 / ROCm 10.2, x8 pair (`HIP_VISIBLE_DEVICES=0,2`), Flash-Next GSQ-RCO IQ3_XXS, `-sm tensor -c 65536 --cache-ram 8192`, 4 slots, `LLAMA_STATE_TIMING=1`.

1. **The enqueue, not the link, is the wall time.**  In ONE save the mirrored recurrent/GDN state (73 pieces, 112.6 MiB, destination **tight**) enqueues in **0.4 ms** at 4.7 GiB/s, while the column-split KV (109 pieces, 226.5 MiB, destination **strided** into device 0's stage) enqueues in **313 ms** at 3.1 GiB/s.  The 313 ms is queued per-row `hipMemcpyAsync` submissions, of order 10^5 for this size (4 290 rows against ~109 pieces, ~0.7 us each), from `ggml_cuda_rows_to_host`'s per-row loop; the stride comes from `llama_context::state_stage()` and `output_host_buft()` allocating **simple device 0's** pinned type (`llama-context.cpp:5801`, `:4282`).  Whole save: **428.7 / 505.1 / 375.8 ms** for a 226.5 MiB state on r378 — the same class with the gate's own model (35B-A3B UD-Q4_K_M, 2 GPU `-sm tensor`, `-ncmoe 10`, `-c 16384`: a 165.3 MiB read enqueues at 305-318 ms).
2. **The tight form is one `cudaMemcpyAsync` per piece** (`ggml-cuda.cu:3926`) and needs no grant, which is why `archive/work/state-stage-per-device/` exists.  A per-device destination makes EVERY state read tight and retires the 2-D D2H (and r364's refusal class) by construction.
3. **Above `LLAMA_STATE_ASYNC_MAX_MIB` the plain per-tensor path is already fast: 84.6 / 88.3 / 77.4 ms for a 566 MiB state (~7.5 GiB/s)** — it stages per chunk.  So a "large states are slow" reading of a 2 GB save is about the per-row async read, not size: routing above-cap states onto the batched path (PR #375's `0002`, the r173-declined bands) pays an extra pinned-stage copy on a path already faster (measured **147.6 / 90.6 / 102.4 ms**, a regression).
4. **`gate-state-pipe.sh`'s 3x bound does not see this class**: r378 passes at **1.53x** the synchronous arm (64.7 vs 42.2 ms).  The ratio is the number: PR #375's first patch reads **0.45x** (18.8 ms) and **0.54x** with `KV_WINDOW=4096`, both PASS, text byte-identical on all four arms in both runs.
5. **r369's destination guarantee is what removed the old ring's occasional refusals, and it is the part that transfers**: its slots are VRAM staging for a compute consumer, so the *pipeline* does not transfer to a D2H whose consumer is the host (a ring there still needs a drain point at ring reuse and for the tail).

Record: `WORKLOG.md` 261128.012, `archive/work/state-stage-per-device/` (README + the step-0 logs).
## r379-wip (2026-11-28, `WORKLOG.md` 261128.013) — the state-copy census: the ASYNC per-row loop is the whole of the wall time, `staged` is what the synchronous path already does, and the `tight` arm is reached by nothing (`archive/work/state-stage-per-device/` STEP 0)

Measured with the campaign's own census (`steps/0000-census.patch`, lines `state stage:` and `d2h:`, gated by `LLAMA_STATE_TIMING=1`; arms in `logs/step0-2026-11-28/`), gfx1201 / ROCm 10.2, on `v18-919794500-r378` (`d4dd34a93`).  Corrects three readings of the r379-wip entries above, which were taken from aggregates and the enqueue/copy split alone.

1. **The enqueue is exactly the async per-row loop, and its population is now counted.**  One Flash-Next GSQ-RCO IQ3_XXS save at 4 321 cells (`-sm tensor -c 65536 --cache-ram 8192`, x8 pair): the column-split flush is 109 windows / 226.5 MiB, and **48 of its reads are row-block reads — 24 axis-0 windows x 2 devices**, each `512 B x 4 321 rows` at `pitches 512/1024` (a 512-B device row landing at a 1024-B destination pitch, which makes it non-tight).  That is **207 408 queued 1-D copies**, spanning **308.9 ms of the flush's 312.3 ms enqueue** (save total 427.1-434.4 ms), at ≈1.5 µs per copy of aggregate wall (~3.0 µs per copy per device stream).  The 109 pieces / "~0.7 µs each" reading is superseded: pieces are *windows*, not copies.
2. **A MIRRORED state window never enters the row-block path, and `ggml_cuda_rows_to_host`'s `tight` arm is reached by NOTHING on these shapes.**  The Meta backend's MIRRORED branch reads a whole tensor through `get_tensor_async` (one queued 1-D copy per piece, `ggml_backend_cuda_get_tensor_async`), so the mirrored recurrent state's 0.4 ms enqueue for 112.6 MiB is *that* function, not `ggml-cuda.cu:3926`.  `get_tensor_2d_async` also falls back to `get_tensor_async` when `n_copies <= 1` (`ggml-backend.cpp`), a second route into the same non-logging class.  A `tight > 0` criterion is only meaningful once the destination is packed; attribute the read forms per arm (`tight` / `staged` / `per-row`), never by timing.
3. **Above `LLAMA_STATE_ASYNC_MAX_MIB` the synchronous path takes the `staged` arm** (device gather + chunked 1-D + host scatter, `sync=1`): a 567.4 MiB state reads in **85 ms** as `48 x 512 B x 17 220 rows`.  The slow form is specifically the **ASYNC** one — a batched read may not synchronize (r364's reasoning) — not row-blocks per se.  A per-device destination lets both forms become one tight copy.
4. **On the owning gate's shape the arms are literally "gather on the device" vs "one copy per row".**  `scripts/gate-state-pipe.sh` on r378: the `sync` arm (`LLAMA_STATE_ASYNC=0`) issues **440 reads, all `arm=staged, sync=1`**; every batched arm (`pipe`, `pipe1`, `copy0`, `read1`) issues **440, all `arm=per-row, sync=0`**.  Ratio re-measured: **1.52x** (66.48 vs 43.63 ms) and **1.57x** with `LLAMA_STATE_TIMING=1`, `KV_WINDOW=4096` **0.55x** (23.94 ms) — on the *windowed* shape r378 is already faster than its synchronous arm, so PR #375's `0001` owes nothing there.  The gate's own 165.3 MiB flush is **40 reads = 20 windows x 2 devices** x 5 246 rows (209 840 copies).
5. **The wall time scales with the per-stream queue depth, not the copy count.**  The same 207 408 copies on a 3-device `-sm tensor` split (0,1,2) enqueue in **198.13 ms** against 312.29 ms on two — the read count is 48 in both and the *window* count falls from 24 to 16 (`24 x 2` -> `16 x 3`), while the destination pitch stays `512/1024`.  Which windows drop out of the 2-D class, and why the pitch stays 2-way, are for the plan query (STEP 1).
6. **A flush's census arithmetic is stated as a remainder.**  The `d2h` spans add up to the flush's MiB *minus* the windows that never enter the row-block path: on the Flash-Next save, 101.3 MiB of 226.5 MiB is the 2-D class and **125.2 MiB across 85 windows** is one queued 1-D copy each (the inertness population).  A whole-tensor census line inside `get_tensor_async` is NOT usable as evidence: that function serves non-state reads too (577-653 lines per flush interval), so it was added and removed.

Record: `archive/work/state-stage-per-device/logs/step0-2026-11-28/SUMMARY.md`, `steps/0000-census.patch`, `README.md` §1/§3.3/§5/§8/§9; `DIAGNOSTIC.md`'s `LLAMA_STATE_TIMING` row is owed at promotion.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.014) — a split plan is per COPY, not per device, and a multi-segment window cannot be made tight by moving its destination (`archive/work/state-stage-per-device/` STEP 1)

The split plan (`ggml_backend_buffer_get_tensor_split_plan`, appended to `ggml_backend_buffer_i` with a NULL member meaning "one whole-window copy") is measured by `tests/test-backend-meta-plan.cpp` on CPU-only meta devices: 24/24 cases over 2 and 3 devices x column/row/deep splits, segments+repeats, `Q8_0`, sub-windows and MIRRORED, each requiring the pieces to tile the window exactly once, every source run to stay inside the slice of the device it names, and the applied plan to reproduce the buffer's own read byte for byte.

1. **A piece is one row-block COPY, not one device.**  A multi-segment/multi-repeat window needs several runs per device (`n_segments x nr[s]`), so a `{dst_off, dst_size, src_off}`-per-device plan silently truncates a fused-QKV-style split.  The API returns `(device, dst_off, dst_pitch, src_off, src_pitch, size, n_rows)`.
2. **Packing the destination makes EVERY piece tight for a single-segment axis-0 (and axis-2) window** — the KV shape, exactly the 48 reads the census found (`512 B x 4 321 rows`, `pitches 512/1024`), and also for a quantised (`Q8_0`) column split.
3. **A multi-segment window cannot be made tight at all**, by any destination: `init_tensor_impl` scales `nb` proportionally, so the device's own row pitch spans its segments and `stride_tensor != size` whatever the destination pitch is (measured: 0 of 6-9 pieces tight *with* a packed destination).  Those reads keep the per-row form, so "every state read becomes tight" is false as a general claim and `per-row > 0` on such a window is not a failure.
4. **A row-split (axis-1) window is already one contiguous copy per device** (`stride_tensor == stride_data == size`), and MIRRORED is one whole-tensor copy on device 0 — the inertness population (125.2 MiB of the 226.5 MiB flush); neither needs a per-device destination.
5. The plan is **additive**: no caller's copy changes, shown by an identical census (`sync` 440 `arm=staged`, `pipe` 440 `arm=per-row`) and identical restored text (`b4ce96073d2d` x 5, equal to step 0) across the 1.57x -> 1.61x run-to-run ratio spread.

Record: `archive/work/state-stage-per-device/logs/step1-2026-11-28/` (`SUMMARY.md`, `plan-test.txt`, the gate's per-arm logs); `steps/0001-split-plan.patch`; `README.md` §5 items 0-1 and §8 (the steps are a DELTA series, not one cumulative patch).

## r379-wip (2026-11-28, `WORKLOG.md` 261128.015) — the state flush's windows divide into three copy classes, and step 0's 48 per-row reads are exactly the 24 single-run windows (`archive/work/state-stage-per-device/` STEP 2)

Sizing the per-device stage from the split plan makes the flush's window population explicit (`state stage: per-device N region(s), P piece(s) [pieces/window ...]`, Flash-Next nch 15 500, x8 pair):

1. **The KV flush (109 windows / 226.5 MiB) splits into `1x13, 2x24, 6x36, 10x36` windows by piece count.**  The **`2x24`** are the single-run-per-device windows — *exactly* the `48 reads = 24 windows x 2 devices` / 207 408 queued copies / 308.9 ms enqueue class the step-0 census found.  The `1x13` windows are already one whole-window copy each; the `6x36`/`10x36` are multi-segment (3 and 5 runs per device) whose pieces are one row each, so they already issue one copy per piece.
2. **`Σ needs == the flush size` holds on the real shapes** (56.5+56.1 = 112.6 MiB recurrent, 119.8+106.7 = 226.5 MiB KV), the plan's tiling property seen end to end.  That lets `LLAMA_STATE_ASYNC_MAX_MIB` stay a **TOTAL** cap: the per-region 16 MiB granule is the only overhead (240 MiB pinned for a 226.5 MiB state), not `n_dev x state`.
3. **A per-device region set is not free to hold beside the single region**: with the switch on and the copies still targeting the single region (step 2's deliberate split), both sets are pinned at once (~2x).  The step that adds the set must be the step that stops allocating the single region.
4. **Grow-only survives per region**: a later smaller flush keeps each region's larger allocation (56.5/128.0 and 56.1/112.0 MiB after a 226.5 MiB flush), so the set's sizing is a high-water mark per device, not per flush.
5. **A non-split output device never enters the path**: on 1 GPU (`-sm tensor` with one device) the count is 1 and both accessors decline (zero `per-device` lines); `-sm layer` is the same by construction (`dev_output()` is not a meta device).

Record: `archive/work/state-stage-per-device/logs/step2-2026-11-28/SUMMARY.md`; `steps/0002-per-device-stage.patch`.
## r379-wip (2026-11-28, `WORKLOG.md` 261128.016) — a per-device destination turns the whole per-row class into ONE tight copy per piece, and the host interleave it moves there is free (`archive/work/state-stage-per-device/` STEP 3)

Measured on the campaign's own code (`steps/0003-tight-read-splice.patch`, `LLAMA_STATE_STAGE_PER_DEVICE=1`), r378 tree, gfx1201 / ROCm 10.2, x8 pair, Flash-Next GSQ-RCO IQ3_XXS, `-sm tensor -c 65536 --cache-ram 8192`:

1. **The class moves in one step, and the census is the proof.**  The KV flush's 48 `arm=per-row` reads at `pitches 512/1024` (207 408 queued copies) become **144 `arm=tight` reads at `pitches 512/512`** with **zero** `per-row` and **zero** `staged`: enqueue **312.29 -> 1.77 ms**, `copy+wait` **71.40 -> 23.27 ms (9.5 GiB/s)**, `prompt cache save took` **428.30 -> 76.03 ms**, restored request's wall **1 094 -> 716 ms**.  Same-seed text byte-identical to the synchronous arm (`05b1745d26b4` / `e87d5320af4b`), and `gate-state-pipe.sh` passes with **5/5 restored cycles byte-identical** on all five arms, with and without `KV_WINDOW`.
2. **The host splice does NOT eat the win, the campaign's one predicted risk.**  The interleave becomes **207 997** contiguous host copies for a 226.5 MiB flush (one per piece per row, because the caller's blob interleaves the devices) and the timed host side *falls* from 71.4 to 23.3 ms, because the old figure was dominated by waiting on the per-row DMA pipeline, not the memcpy.  A "~30 ms" piece-count prediction was in the right order but pointed the wrong way.
3. **`gate-state-pipe.sh` at 0.45x is the `0001` fallback's number, reached from the SAVE side alone** (pipe 18.68 vs sync 41.56 ms; `KV_WINDOW=4096` 0.47x).  PR #375's `0001` measured 18.8 ms / 0.45x by patching the copy; the destination rule reaches it with the restore side still unconverted.
4. **The conversion LOSES on 3 devices.**  A 3-GPU `-sm tensor` split's synchronous save reads **59.8 / 62.4 / 55.6 ms** (its `staged` device-gather arm, no host splice) against the converted batched save's **83.4 ms** (enqueue 2.32, `copy+wait` 27.88 at 7.9 GiB/s, 144 `arm=tight`, text identical to sync).  "The per-device destination is faster" is a **2-device** statement; a multi-device rule would prefer the staged arm at 3+.
5. **Multi-segment windows are served too, without becoming tight**: one 1-D copy per piece through the `n_copies <= 1` fallback (`n_rows == 1`), so a `per-device ... (61 tight)` of 637 pieces is correct — the 576 non-tight pieces issue no `d2h:` line at all.

Record: `archive/work/state-stage-per-device/logs/step3-2026-11-28/`; `steps/0003-tight-read-splice.patch`; `README.md` §5 item 3.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.017) — a split plan is read-shaped, so a MIRRORED run needs an explicit WRITE fan-out, and the gate's shape cannot see it (`archive/work/state-stage-per-device/` STEP 4)

1. **A `MIRRORED` (replicated) slice is read from ONE device and must be WRITTEN to ALL of them.**  The read plan names `device = 0` for a mirrored window, and a restore that honours it writes one copy while every other device keeps the **previous** state, which the next compute reads: measured as a **torn restore** on Flash-Next (`A again` read `2b51628e2fb1` where the reference is `05b1745d26b4`) while the *save* was exact.  `ggml_backend_split_piece` carries a **`mirrored`** flag, and the write side fans out.  "The setter's list is the getter's with the roles swapped" is false for this class.
2. **`gate-state-pipe.sh` cannot see this class.**  Its 35B-A3B shape is all multi-segment windows (pieces/window `4x30`/`8x30`) — **no mirrored and no single-run windows** — so a restore bug touching only mirrored slices passes it 5/5.  The probe's same-seed sha arm on a hybrid model (Flash-Next) caught it: a state-path change needs both.
3. **Localising it was the read-back self-check, not reasoning**: after `sync_all`, re-read each written piece (`get_tensor_2d`) and compare with its region.  `0 of 637 pieces differ` said the write was right but *incomplete* — the fan-out, not the splice (`LLAMA_STATE_DEV_CHECK`, off by default, temporary).
4. **Removing the fallback's allocation removes the footprint**: once BOTH directions take the per-device path, `state_stage()` is never called on a switch-on run (zero `state stage: dest …` lines), so the set alone is pinned — 240 MiB for the 226.5 MiB flush instead of 480 MiB.
5. **The restore mirror is where the pair's remaining win was**: `gate-state-pipe` 0.45x (save only) -> **0.38x** (both), `KV_WINDOW=4096` 0.47x -> 0.43x, Flash-Next "A again" 715.7 -> **673.5 ms**, 3-device "A again" 680.6 -> **629.1 ms**, every arm byte-identical to its synchronous control.

Record: `archive/work/state-stage-per-device/logs/step4-2026-11-28/`; `steps/0004-restore-mirror.patch`; `README.md` §5 item 4; `tests/test-backend-meta-plan.cpp` (the `mirrored` assert).

## r379-wip (2026-11-28, `WORKLOG.md` 261128.018) — a copy-class census is the non-vacuity instrument, and the classes match the backend's arms exactly (`archive/work/state-stage-per-device/` STEP 5)

1. **The reach is provable by counting, not timing.**  The frontend's per-class counts and the backend's `d2h: arm=` counts are the *same numbers*: Flash-Next's KV flush is `tight 48 + one-row 589 + strided 0` and the run issues **144 = 48 x 3** `arm=tight` reads at `pitches 512/512`; the 35B gate shape is `tight 40 + one-row 360` and issues **440 = 40 x 11**; a 3-device run is `tight 48` -> 144.  `arm=per-row` is **0** in all.  A 440-vs-4xx mismatch would be the signal that a read escaped the path.
2. **The class that cannot be fixed is empty on every validated shape**: `strided` (multi-row with the device's own rows strided) is **0** for Flash-Next (2 and 3 devices) and the 35B gate shape, so the un-tightenable class never appears in the delivery's shapes.  A future shape that reaches it is *reported* (`per-row copies expected N`), never hidden.
3. **A guard must be checked before it is trusted.**  A "dst_pitch broken" guard fired on its first run and was wrong: the region's pitch is `size` by construction while `sl.dst_pitch` is the CALLER's window pitch, expected to differ.  A guard that fires on a correct build is worse than none.
4. **A `1x13` class and a `2x24` class on BOTH 2- and 3-GPU splits** say the KV tensors are split over **two** devices regardless of device count, while multi-segment classes scale (`6x36` -> `9x36`, `10x36` -> `15x36` = 3 runs/device either way).  That is what kept the old destination pitch 2-way on a 3-way split; the `tight` count is 48 on both geometries.  Wall time still improves with 3 devices' extra streams (198 ms of enqueue at step 0), but the copy *class* population is set by the split.

Record: `archive/work/state-stage-per-device/logs/step5-2026-11-28/`; `steps/0005-reach-proof.patch`; `README.md` §5 item 5.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.019) — this campaign fixes no abort: r364 already removed every 2-D D2H, so what is left to retire is a SHAPE and a COST (`archive/work/state-stage-per-device/`, correction before STEP 6)

Checked in the tree rather than argued (README §0/§3.7/§5 step 6 corrected in place on 2026-11-28):

1. **There is no 2-D Device->Host copy left in the CUDA backend.**  All three remaining `cudaMemcpy2DAsync` calls are `HostToDevice` (`ggml-cuda.cu`, the KV region's gathered upload and the two split-input splices); every D2H row-block read goes through `ggml_cuda_rows_to_host` (one tight 1-D copy, a DEVICE-to-device gather + chunked 1-D, or one 1-D copy per row).  So r364's refusal cannot fire and **no abort is live**.
2. **The campaign removes a COST and a SHAPE, not a defect**: the cost is r364's per-row price (207 408 queued copies -> 144 tight, 312 -> 1.8 ms), the shape is "a destination another device owns", which made a 2-D D2H tempting enough for PR #375's owner-2D arm.  `rows_to_host`'s guard stays (a pageable or foreign destination can still arrive).
3. **The output/layer-input destinations are a UNIFORMITY target with almost no cost attached.**  At `n_outputs == 1` the logits read is ONE 1-D copy per device per step (the `n_copies <= 1` fallback), and **no `d2h:` line in any full server run comes from the output path** (the 144/440 lines in step-4/5 logs are all state saves).  The multi-row population is layer-input extraction (opt-in) and batch embeddings; a per-device set for the logits would ADD a host splice per token where today there is one copy — measure the per-token cost before shipping.
4. **A campaign document can overstate its own value, and the tree is the only check**: the "the r364 abort lives in the output read" framing survived three steps because it was plausible, not verified.  One `grep` of the copy calls settles it.

Record: `archive/work/state-stage-per-device/HANDOVER-step6-7.md` §4, README §0/§3.7/§5 step 6 corrected in place.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.020) — the output read IS multi-row on every speculator step, and a per-device destination for it is a measured LOSS; a census line must name its tensor (`archive/work/state-stage-per-device/` STEP 6)

Measured on the step-5 tree with the census on (`LLAMA_STATE_TIMING=1`; in `llama-bench` it needs `-v`, because `d2h:` is a ggml `INFO`):

1. **The multi-row population is reachable, on the per-token path of every speculative arm.**  A verify batch reads the logits as **4 rows** (`d2h: dev 0/1 'result_output' arm=per-row 496640 B x 4 rows, pitches 496640/993280` — 8 reads, 4 rounds x 2 devices), the shape issue #313's abort recorded (`5 copies`), and the same read a batch-embeddings arm produces (`512 rows`, `llama-bench -p 512 -n 0 -embd 1 -v`).  At `n_outputs == 1` there is **no census line at all**: `n_copies == 1` takes `ggml_backend_tensor_get_2d_async`'s plain-`get_tensor_async` fallback, one contiguous 1-D copy per device.
2. **But the row is large, so packing it is a loss.**  The per-row form costs ~1.5 µs of submission per row; these rows are 496 640 B, so a 4-row read saves **12 µs** by becoming 2 copies and pays a host splice of the same bytes — **52 µs** at the measured 80.3 GB/s host memcpy.  From the existing `LLAMA_OUTPUT_PINNED` A/B (3 interleaved reps on the DFlash2 arm): pinned **240.4** vs pageable **227.0 t/s**, so the *pinned foreign-owned* allocation is 5.5 % **faster**, text identical (`sha=c79283fa2303`).  A per-device destination pays only when the rows are small (the state path's 512 B).
3. **The layer-input extraction is not in the per-row class on this shape**: its tensor reads as one contiguous copy.  The 17-row/1 KiB reads in the same arm are the **draft context's KV cache** (`cache_k_l*` / `cache_v_l*` views) — a fact only the tensor's name gave.
4. **A census line must name its tensor.**  A verify-batch logits read and a batch-embeddings read are both `496640 B x N rows`, so a row count cannot identify the read; `d2h:` now leads with the name.
5. **`--spec-type draft-dflash2` loaded no draft (FIXED 2026-11-28, block 09 amendment)**: `uses_dft()` did not list `COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2` (nor `…_LILICORR`), so `-md` was ignored with a WRN and such an arm silently measured `--spec-type none` — what `wip/prefill-decode-arms-v2` recorded on 2026-11-24 as "`none` == `draft-dflash2`".  Upstream #32016 added both types after the predicate was written, and the r328 re-base extended `need_n_rs_seq()` but not `uses_dft()`; the predicate now names them, and `--spec-type draft-dflash2 -md <head>` drafts (`draft acceptance = 0.95833`, text `c79283fa2303`, equal to auto-detect) while `--spec-type none -md` still ignores it.  `draft-lilicorr` has no arm here (`TODO`).
6. **A pre-existing abort, reproduced on `bin-r378base` and localised**: `llama-bench -p 512 -n 0 -embd 1` on **Flash-Next** trips `ggml-backend.cpp:817 GGML_ASSERT(offset + size <= ggml_nbytes(tensor))` from `decode`.  A one-off probe names the read: `result_embd_pooled`, `ne = [2560, 512, 1, 1]` (5 242 880 B), read as 512 rows x **10 240** floats = 20 971 520 B — the reader uses `n_embd_out()` while the tensor is `n_embd` wide, and qwen4exp sets `n_embd_out_impl = dsv4_hc_mult * n_embd` (4x).  Both halves are **upstream** (the reader 2026-10-27, that qwen4exp line 2026-08-27); at `n_outputs == 1` it silently returns 4 tensor rows as one.  Not a step-6 fix; the 35B shape is the embeddings arm.

Record: `archive/work/state-stage-per-device/logs/step6-2026-11-28/`; `steps/0006-census-names.patch`; README §3.7 amended and §5 item 6 marked DONE.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.021) — the per-device state stage is DEFAULT ON, and neither `rows_to_host` arm may be deleted on the strength of a switch-on census (`archive/work/state-stage-per-device/` STEP 7.1)

1. **The flip is verified on five shapes, not by the gate alone.**  Default: Flash-Next x8 pair — shas `05b1745d26b4`/`e87d5320af4b`, `tight 48 + one-row 589 + strided 0`, **144 `arm=tight`**, 0 `per-row`; 3 devices — `1a0016a842ef`/`e87d5320af4b`, 144 tight; **1 GPU — zero `state stage: per-device` lines** (declines on a non-meta output device, single region used); `gate-state-pipe.sh` **0.37x** and `KV_WINDOW=4096` **0.43x**, 5/5 cycles byte-identical.  The 1-GPU inertness arm was also taken on **Flash-Next itself**, host experts pinned (`-ncmoe 48 -lme mirror --lazy-mode off` fits the 70 GiB IQ3_XXS tree in one 32 GiB card with 40 925 MiB of host experts non-swappable): the single region serves the flush (`dest ROCm_Host on ROCm0, 240.0 MiB`), no per-device line and **no `d2h:` line at all** (one device means every window is one contiguous copy — 226.5 MiB in **11.73 ms**, 19.9 GiB/s), restored text equals its own `LLAMA_STATE_ASYNC=0` arm (`a2731686e343`/`e87d5320af4b`).  `state_stage_dev_count() > 1` is part of the switch's condition.
2. **The kill switch reproduces r378 exactly**: `LLAMA_STATE_STAGE_PER_DEVICE=0` gives **144 `arm=per-row`**, `state get: 109 pieces … enqueue 312.75 ms`, "A again" **1 083 ms**, same restored text.
3. **`ggml_cuda_rows_to_host`'s `per-row` and `staged` arms both still have callers.**  The kill-switch arm reaches `per-row` 144 times (the gate's switch-off run 1 760 times across four batched arms), and `staged` is what the gate's **synchronous** arms use (440 reads).  A future deletion needs a census from the arm that would lose the caller.
4. **The delivery is untouched.**  The campaign is `wip/` code with a kill switch; promotion and the switch's removal are the maintainer's, and the doc debts (`DIAGNOSTIC.md`'s `LLAMA_STATE_TIMING` row, an `ENVIRONMENT.md` row for the opt-out, the block-12 note, `CONTRIBUTORS.md` if PR #375 ships) are owed *then*.

Record: `archive/work/state-stage-per-device/logs/step7-2026-11-28/`; `steps/0007-default-on.patch`; the series `0000`..`0007` applied in order to a pristine `git archive` of the release tip reproduces the campaign tree exactly.

## r379-wip (2026-11-28, `WORKLOG.md` 261128.023) — one walker: the split geometry was described three times, and the oracle that shows it also found a write path that could not write a window (`archive/work/state-stage-per-device/` STEP 7.2)

1. **A geometry described N times diverges N-1 ways, silently.**  `ggml-backend-meta.cpp` walked the split geometry in the write (`buffer_set_tensor`), the read (`get_tensor_impl`) and, since step 1, `split_plan`.  Step 4's MIRRORED tear was one instance; the plan's comment had said the getter "keeps its own code until the state path consumes the plan", i.e. the duplication was scheduled to be removed and was not.  Both now consume the plan through one helper (`ggml_backend_meta_plan_pieces`): the geometry is interpreted once, the direction stated once (`mirrored`), and a ragged write is one one-row plan per ragged row instead of a fourth walk.  ~341 lines became ~120.
2. **The oracle must drive the IMPLEMENTATIONS, not the arithmetic.**  `tests/test-backend-meta-plan.cpp` applied the plan by hand; it now also WRITES each case's window through the buffer and scatters the same blob through the plan, requiring every device slice to match byte for byte (and fanning a `mirrored` piece out to all devices).
3. **It immediately found a write that could not happen**: a windowed write to a row-split (axis-1) 2-D tensor was impossible — the setter's chunk unit on that axis is `nb[2]`, the WHOLE tensor, so a smaller window failed its alignment asserts.  The getter carries a dedicated branch for that shape (the MTP draft head's row subset) and the setter never did; nothing in the delivery writes such a window today, so it was latent.
4. **What is NOT geometry, and must not be folded into the plan**: `SPLIT_AXIS_PARTIAL` (every device holds the same numbers and the caller's are their SUM, so a write divides by the contributor count — the plan distributes bytes, not scales them) and a fused tensor's tail zero-fill (a write *policy* that zeroes bytes the caller did not ask for, inside the first 512 bytes of each device chunk).  Both stay in the write path, named.
5. **A `ggml_nbytes(tensor) / row_stride` bound, not `ne[1]`**, is what a flat row index needs: a model load writes dims 1..3 as one contiguous row range of an axis-0 split tensor, so bounding partial rows by `ne[1]` aborts the load (the first step-8 run died in `load_all_data`).

Record: `archive/work/state-stage-per-device/logs/step8-2026-11-28/SUMMARY.md` and the gate/arm dirs; `steps/0008-one-walker.patch`; `tests/test-backend-meta-plan.cpp` (24/24, both directions); README §5 item 7.

## r379 (2026-11-29, `WORKLOG.md` 261129.001) — a split plan's destination offsets are relative to the window it was ASKED about, never to the caller's offset

1. `ggml_backend_buffer_get_tensor_split_plan(buffer, tensor, offset, size, …)` returns pieces whose `dst_off` is an offset into **the window `[offset, offset+size)` that the call named**.  A consumer that issues several plans for one caller window — a ragged write splits its window into a head row, whole rows and a tail row — must re-base every piece by `plan_offset - caller_offset`.  Reading `data + p.dst_off` is correct only when the two offsets are equal.

* **Why it is dangerous**: the state path only ever produces row-aligned windows (`pos == offset`, confirmed by the census's `row-aligned a/n`), so the wrong base is invisible on every shape a release gate or campaign arm can reach.
* **How it was found**: the one oracle case that writes a mid-row window of a fused tensor, on its first run (`got 0xb0, want 0x5c` at device 0 byte 4096 — the first byte of the *next* row, the caller's first byte written one row too low), and by nothing else in the project's history.
* **The rule**: a plan describes ONE window.  Anything that composes plans (a head row + whole rows + a tail row, a per-row clip, a splice) carries the base itself and says so where it computes the source address.
* **The same class, already measured once**: step 4's MIRRORED tear was a consumer re-deriving a *direction* from a read-shaped list; this is the offset analogue — an *origin* re-derived from a list that had one.  Both were caught by the oracle and neither by a gate.
* **Coverage that did not exist**: the fused tail zero-fill (a write policy zeroing the rest of the first 512 bytes of every device chunk when a window ends mid-row) had no test — every existing case was row-aligned.  `axis0-segments-midrow-{2,3}d` (write-only: a mid-row *read* of a fused tensor has never been supported) now holds both.

Record: `archive/work/state-stage-per-device/HANDOVER-REVIEW-AND-PROMOTION.md` §11; `WORKLOG.md` 261129.001; `tests/test-backend-meta-plan.cpp` (26/26).

## r380 (2026-11-29, `WORKLOG.md` 261129.006) — an idle slot's cells are a resource the LAUNCH path must free, not the post-launch pass; and a pinned EMPTY slot must ask the prompt cache

1. With a unified KV cache and `--cache-idle-slots`, a slot that stops processing keeps its cells until the next task starts.  Until r379 that hand-back happened AFTER `launch_slot_with_task()`, so the launching slot's restore (`update_prompt_cache`) ran against a cache the idle slots were still holding:

* a restore that needs their cells FAILS (`state_read_meta: failed to find N available cells in kv cache` -> `failed to load prompt from cache`) and the whole prompt is re-prefilled — the room-making retry (`prompt_load_with_room`) is gated on `LLAMA_SERVER_LAZY_IDLE_SLOTS`, and the eager pass is by definition the non-lazy arm, so the one arm that needs the retry is the one arm that cannot have it;
* a restore that FITS is placed above their cells, so the sequence carries that cell offset for its whole life, and any consumer whose layout check wants cell `j` at position `j` refuses every ubatch of it (the QSA indexer's regular-layout top-k path).

**The rule**: whatever a launch must take away from the idle slots it takes BEFORE the restore, and it holds out of the cache the entry the restore will consume (the `held` idiom `update_prompt_cache` already used on the lazy path), because saving the others can evict it.  Child slots of an `n > 1` task are exempt: their prefix cells are shared with the parent through `seq_cp`.

**The companion fact, measured on the same repro**: a request that PINS `id_slot` onto an empty slot never reached the prompt cache at all — `server_slot_sched::select()` set `update_cache` only on the LCP-similarity and empty/LRU branches, and an empty slot has no cells of its own to reuse, so a pinned client re-prefilled from zero.  It is reachable in the DEFAULT configuration because the lazy KV-full path (`try_clear_idle_slots`) saves the least recently used idle slot and clears it.  A pinned slot that HOLDS a prompt must keep `update_cache = false`: its cells are reused by the common-prefix path, and the save would be a multi-gigabyte host copy per request.

**Also at r380, a test-visibility fact**: `share_prompt_budget()` gives a `WAIT_OTHER` child no share, so a prompt-budget gate placed above the child check hides the wait it exists to report (upstream's `test_systemone.py::test_systemone_shared_prompt` counted 0 where it expects 2 per request, red since the gate landed).  A guard that filters slots must sit BELOW a branch that only classifies them.

Record: `WORKLOG.md` 261129.006; `archive/work/idle-clear-first/` (`logs/r379-r380/`); `benchmarks/2026-11-29-idle-clear-first.md`; `GREEDY-PURITY.md` §113.

## r381 — the staged fill is priced by its own rate at one DMA's granularity, never by the link's ceiling

The H2D bandwidth calibration (`512 MiB x3`, `H2D bandwidth calibration: <x> GB/s`) is the link's **ceiling** and the wrong number for every transport decision taken with it.  A staged fill does not move 512 MiB: it issues **one DMA per host run of experts** and the copy engine serializes them, so a fill achieves `piece / (latency + piece/bandwidth)`.  Measured (`utilities/h2d-latency/`, and the delivery's own 5 x 2 MiB pinned probe at load):

| box | 512 MiB ceiling | 2 MiB pinned copy | fill rate at 2 MiB | staged vs gather |
|---|---:|---:|---:|---|
| R9700, PCIe 5.0 x16 | 28.8 GB/s | 108 us | 19.4 GB/s | staging +19 % |
| R9700, M.2 x4 (14.5 GB/s) | 14.4 GB/s | 181 us | 11.6 GB/s | staging +34 % |
| the reporter's, PCIe 3.0 x16, Windows | 12.5-13.3 GB/s | 249-274 us | ~7.9 GB/s | staging -10 % (slow state) .. -38 % |

1. **Two boxes 8 % apart on the ceiling fill 1.5x apart, and that decides the transport.**  A fill that cannot hide behind the prefill's compute makes staging the critical path, and it does not merely fail to pay: the transport region pushes the prefill view above the always-resident decode band, so it is paid twice (eviction, then refill after the drop).
2. **The pyramid is 3456 MiB and it is the WHOLE r369 -> r368 prefill regression** (issue #389, whose reporter decomposed it as "1408 carve + ~2 GiB extra wide work").  There is no extra wide work: the prefill compute view is byte-identical in both layouts (3328 MiB on the field shape), and the delta is the region (1408) + its cushion (256) + the narrow floor (1792) the view is placed ABOVE once a region exists.  On our slow-link card: `work=` 7104 MiB and 3 698 MiB evicted with the carve against 3648 MiB and 188 MiB without.
3. **The carve follows a measurement taken at load, not a model**: below `GGML_SCHED_STAGE_FILL_GBPS` (10 GB/s) the region is not carved and the gather is the transport, latched for the run; above it nothing changes.  The delivery's own arms keep every decision by construction (default, forced-decline and kill-switch arms read one text hash; the gate asserts both layouts).
4. **A sample must not decide a whole prefill.**  The gather's per-token read is kept as the MINIMUM at the widest width (the reporter's first visit read 1.49 MB/tok against 0.14-0.18 on the other fifteen — one cold sample sat 1 % from the 2.0x threshold); a genuinely heavy start still reads its own value.
5. **A decision nobody can read is not auditable.**  The transport line is INFO at `-lv 4` (it needed `GGML_SCHED_STAGE_SELECT_DEBUG` before), and a run with no carved region says so in its own words.

Record: `WORKLOG.md` 261129.008-009; `benchmarks/2026-11-29-stage-fill-keepup.md`; `scripts/gate-stage-keepup.sh`; `utilities/h2d-latency/`; GitHub issues #388, #389.

## r381 — host link state is part of the measurement, and it explains a per-copy latency gap at equal bandwidth

The staged-fill work found a 2.2x per-copy latency gap between this box and the reporter's at **equal** large-copy bandwidth; it is not width, generation, or the chipset hop:

| measurement | this box (GPU0 / GPU1) | the reporter's (PCIe 3.0 x16, Windows) |
|---|---:|---:|
| 512 MiB pinned H2D | 28.8 / 14.4 GB/s | 12.5-13.3 GB/s |
| 4 B round trip | 37 / 39 us | **84 us** |
| 2 MiB pinned copy | 108 / 181 us | **249-274 us** |
| overhead over the transfer at 2 MiB | ~35 us | **~100-220 us** |

1. **Width is excluded by the bandwidth**, and generation by the same number: a real x4 link reads 14.4 GB/s here (GPU1), which the reporter also reads, so his link is at least as wide as an x4 slot.
2. **The chipset hop is excluded by magnitude.**  Published per-hop figures for a GPU behind an AMD chipset (B650/X670E PROM21, Windows) are **+0.57 to +0.92 us per access** (Chips and Cheese), two orders below his 47 us excess per round trip.
3. **What is left is link-power-state exit latency**: ASPM L1 is 2-100 us, L1.1/L1.2 add PLL re-lock and reach hundreds of us to milliseconds, and L0s/L1 transitions produce *correctable* errors (replay).  Deep package C-states and an enabled IOMMU add to the same class.  A community measurement on an **R9700** reports `pcie_aspm.policy=performance` worth **+10.8 %** decode on a dense model and near 0 on a MoE — exactly the shape-dependence a per-copy cost produces.
4. **This box is measured with all three host features OFF**, which is why its floor is 37 us: `/etc/default/grub` (confirmed by `/proc/cmdline`) carries `rhgb quiet iommu=off processor.max_cstate=2 pcie_aspm=off amdgpu.ppfeaturemask=0xffffffff`.  **Any number this repo quotes is under that hygiene**; a box that leaves ASPM at `powersave` (the module default) or runs the IOMMU on can differ by tens of percent on a latency-bound arm with no code change.  State the hygiene beside the number.

Record: `WORKLOG.md` 261129.008; `benchmarks/2026-11-29-stage-fill-keepup.md`; `utilities/h2d-latency/`; GitHub issue #388.

## r382 (2026-11-29, `WORKLOG.md` 261129.012) — an NVFP4 dequant product is EXACT in bf16, which is why the MMB pack's rounding is a no-op and the E2M1 table can live in registers (r382 block 06 → layer `0006`, contributor PR #379)

An `UE4M3 x E2M1` product has **at most 6 significant bits** — 4 from the scale's `1.mmm` and 2 from the (doubled) E2M1 value's `1.m` (the table is `0 1 2 3 4 6 8 12` and its negatives, i.e. `0`, `1` and `1.5` times a power of two) — and bf16 carries 8, with an exponent range fp32 shares.  So the fp32 product's mantissa ends in **>= 17 zero bits**, the low half of the bf16 conversion is exactly zero, and `mmb_pack2`'s `u += 0x7fff + ((u >> 16) & 1)` round-to-nearest is a no-op: dropping the adds (`mmb_pack2_exact`'s truncation via `v_perm_b32`) is the same bits.  Three consequences, each measured on gfx1201, gfx1100 and gfx1151:

1. `mmb_pack2_exact` equals `mmb_pack2` on every scale code x value pair (256 x 256, 0 bad).
2. The E2M1 LUT held in four registers (`mmb_fp4_lut4`: two `v_perm_b32` fill lo/hi and a third selects by the index's bit 3) equals `kvalues_fp4` on all 16^4 nibble combinations.
3. The two dequant forms — pointer and prefetched-register — agree on 1 M whole blocks.

**Do not carry this argument to another weight type without checking its scale**: it is a property of the *product*, not the pack — a type whose product needs more than 8 significand bits must keep the rounding pack.  (An `E8M0 x E2M1` pair is NOT such a type: an E8M0 scale has no significand at all, so MXFP4's product has at most 2 significant bits and the same argument holds — checked at r409, not assumed.)  The prefetch is only a scheduling change: WTYPE 15 reads its 36-byte block in `load_regs` like WTYPE 0, which is **4-byte aligned** (a 36-byte stride cannot be 16-byte aligned) and is the same `uint4`-on-a-4-byte-base idiom WTYPE 0 has always used; UB in C++ and harmless on AMDGPU, and a compiler change assuming the type's alignment would be the way it breaks.  Effect: NVFP4 dense MMB prefill **+12 to +18 %** on the platforms that reach it (gfx1100/gfx1151 by default; RDNA4's mask excludes `nvfp4`, so gfx1201 is inert unless forced), bit-identical (KLD `-0.000000`, text unchanged, `tg128` unchanged since `mmb_min_t` keeps MMB out of decode), and the only VGPR movement is the RDNA4 256x128 dense tile (241 -> 247, no new spills).

Record: `archive/docs/patch-notes-history.md` (r382 block 06), `DIAGNOSTIC.md` 10.3, `WORKLOG.md` 261129.012.

## r383 (`wip/upstream-rebase-261129/`, R05) — a re-base must not DELETE delivery code without a measured A/B: the block-05 row-list loader was worth up to 8x

The r383 re-base replaces delivery kernels with upstream's refactored equivalents.  Two of R05's replacements were "obviously free" and one was not: the delivery's **two-instantiation K/V tile loader** for the mma (the dense arm inline and select-free, the `kv_rows` row-list arm a `__noinline__` device function) was replaced by upstream's single implementation with an unconditional `indices ? … : …`.  It is *correct* either way; it was **not** free.  Measured on gfx1201 with `test-backend-ops perf -o FLASH_ATTN_EXT` over the full 134-shape matrix, delivery structure vs the single implementation:

| | |
|---|---|
| shapes faster with the delivery structure | **38** (86 within ±2 %, 6 slower by 2.6-6.7 %) |
| best | **8.0x** — hsk 128, GQA 4, kv 65536, nb 4096, f16: 1560 → 196 ms |
| q8_0 deep prefill | **2.15x** — kv 45056, nb 16: 1557 → 725 us |
| f16 pp4096 | **1.33x** — 6540 → 4914 us |
| decode (nb 1) | unchanged on every shape |

The mechanism is not the select: with a runtime `indices` in the loop the row index stops being affine, so the compiler gives up the unrolled/prefetched load ladder (`ggml_cuda_unroll<6>`).  Three rules:

1. **A re-base must not delete or re-express delivery code without a measured A/B of that code**, on the shapes it serves, with an op-level instrument (`test-backend-ops perf`) — an end-to-end `llama-bench` run is *blind*: the 4B pp2048 number moved by −0.6 % (inside noise) while the FA op was up to 8x slower on other shapes.  "Upstream's version is newer/cleaner" is not evidence.
2. **The `__noinline__` is load-bearing, in both directions.**  Inlining *both* arms costs 16 B/thread of scratch and 25 % of the kernel on the shapes that do not use rows (block 05's own measurement, `TODO` #302: 19.6 → 14.6 ms on 30B-A3B pp512); making the row-list arm a real device function leaves a call-site cost of 2.6-6.7 % on six register-bound shapes.  The delivery chose `__noinline__`; the residual six are the price of the rows form existing at all, and removing them needs the rows form to be its own kernel *instantiation* — `TODO` #396's question, not a re-base decision.
3. **The rows form is opt-in and a measured loss on RDNA** (`LLAMA_KV_ROWS_DISABLE=0`, r359), so this path exists to be *correct*: it must still be dispatched and measured, but it is not a fast path and its cost may not be paid by the dense one.  Upstream gates the indirect fetch to Turing and has no AMD chooser for rows; this tree dispatches it on AMD, which is why the two-instantiation structure is required rather than optional.

Record: `wip/upstream-rebase-261129/` R05, `TODO` #396, r359.

## r383 (`wip/upstream-rebase-261129/`, R06) — an upstream default that is width-dependent inside the decode/verify band is gated off, not adopted

The r383 re-base's base (`db1165480`) carries upstream `8d19519d4` (`#32224`), which ports the few-row MMQ kernel to RDNA3/RDNA4 with 16x16x16 int8 WMMA and **enables it by default** for a dense `MUL_MAT` from a per-type column count: Q4_K/Q5_K from 3, Q6_K from 5, IQ4_NL from 6, up to 16 (`mmq_few_wmma_ncols_range`, tuned on a 9070 XT, a 7900 XTX and a 8060S).  At the delivery's previous base the predicate required `ampere_mma_available(cc)`, NVIDIA only, so AMD never took it.

**That window is inside the delivery's decode/verify band**, so the arm is a *width-dependent kernel family inside the band* — `GREEDY-PURITY.md` invariant 1's exact prohibition.  `test-logits-width-probe` (row 0 of a W-token batch must hash the same for every W = 1..8), 27B UD-Q4_K_M (Q4_K + IQ3_S), `P=4096`, `ubatch=512`, `GGML_CUDA_MMB=0` so only the `MUL_MAT` band is under test:

| build / arm | `width_purity` | worst `maxdiff_vs_W8` |
|---|---|---|
| shipped delivery (r382), arm absent | **PASS** (flat and boundary arms) | 0 |
| r383 re-base, upstream's arm on | **FAIL** | **0.189196** |
| r383 re-base, arm off (the delivery) | **FAIL** | **0.176501** |

The third row matters as much as the second: the re-based **rung** tree is not band-pure for a second reason that is not the arm (the delivery's band-uniformity work is not applied at R06), so this is a rung probe, not proof that gating the arm made the band pure — `bin-r382` is the pure reference.  What the arm is worth, op-level (`test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'`, gfx1201, q4_K, µs/run, arm off -> arm on): n=3 74.9 -> 54.7, n=4 91.6 -> 54.9, n=6 126.1 -> 55.5, **n=8 164.4 -> 56.2 (2.9x)**, n=16 68.4 -> 58.6, n=1-2 / n=17 unchanged (window 3..16) — **2-3x on exactly the widths a draft/verify batch uses**.  So the arm is kept behind `GGML_CUDA_MMQ_FEW_WMMA=1` rather than deleted: the open question (`TODO` #398) is whether it can become the band's **single** arm by extending selection to W=1, satisfying invariant 1 by the *uniform* choice.

The rule: **an upstream default that changes a kernel family inside the decode/verify band is not adopted because it landed, is tuned, or is faster — the band takes one arm (invariant 1) and a measured kernel loss is repaid structurally (invariant 5) rather than paid for in purity.**  The arm was off by default and reachable only through `GGML_CUDA_MMQ_FEW_WMMA=1` (`DIAGNOSTIC.md` §34); the delivery's band is unchanged — MMVQ/MMQ plus the opt-in `--wmma-verify` family.  **r531 deleted the RDNA WMMA arm and its variable outright** (D112's RDNA3_5 exception was the last live exception; `INVARIANTS.md` r531); NVIDIA's non-WMMA few-row path is unchanged.

1. **A re-base's base is part of the change under test.**  This came from no delivery block; it arrived with the 247 upstream commits, so every rung from R00 carried it and it would have shipped in r383.  The rung ladder sees it only if a *band-purity* instrument runs on the ladder's tree — a text arm can agree on both arms because the divergence is a reduction order inside a near-tie, which is why the width probe, not the speculator gate, is the instrument.
2. **`MUL_MAT_ID` is unreachable for this arm on AMD** (`ggml_cuda_mmq_few_min_ncols()` returns 0 whenever the op has ids), while block 06's MMB covers `>= 512` tokens: disjoint by **shape**, not backend — the block-06 comment that said "`mmq-few.cu` is compiled out under HIP" is wrong after `#32224` and was corrected.  Whether the arm can be made band-pure (selected from W=1) is `TODO` #398.

Record: `wip/upstream-rebase-261129/` R06, `DIAGNOSTIC.md` §34, `TODO` #398.
## r383 — the layer re-cut: a block is a LAYER, and the closure is 0 by ownership, not by code

The delivery was re-cut from the restructured tree as **19 LAYER blocks** (`0000`-`0017` + `0300`, the maintainer's decision 2026-11-29, `wip/patch-restructure/LAYER-MAP.md` §7).

1. **A block's commit is a set of `+` LINES, not a set of files**, and that is the *stated* shape: one TU receives hunks from several blocks (block `0012` alone touches 162 files), so the chain is cut by per-line attribution (`wip/patch-restructure/INVENTORY-tools/chain.py` + `LINE-OWNERS.tsv`) and proven by reconstructing the tip tree at the last rung, never by returning the tip verbatim.
2. **The closure is 0, and every row was closed by OWNERSHIP.**  18 rows: 6 by the checker's `PARAM_RE` second scope, 1 by the include-target rule, 11 by the reviewed `LINE-OWNERS.tsv`.  **Not one byte of content moved** — the chain still reconstructs `585cce84e79bb0f5fb68dfd9da4fc8d64f0f4f55`, the property to check after every owner change.  The r382 baseline fell 32 -> **31** with the same precision fix.
3. **A prototype parameter list is ONE PER LINE in this tree**, so the delimiter before a parameter's type is the **line start**, not a `(`/`,`: `struct ggml_tensor  * pool_k,` is a line of its own.  Without that (and the multi-word type's leading keyword) `pool_k`/`pool_v` register as a `0012` struct field and six rows survive that are a name collision, not a dependency.  Same class as `field_shaped`'s local exclusion, one scope further out.
4. **An `#include` of a header the restructure CREATED has no r382 creator**, so the include line is attributed by the *file's* owner and a HEADER row appears (`ggml-cuda-gdn-arms.cuh`, `0001` <- `0005`).  The fix is the CUT's own first-appearance block for that file — and only for a path the r382 set never touches: the first attempt took any path's earliest block and pulled **eight** `#include "llama-impl.h"` lines to `0300`, because `llama-impl.h` is `0300`'s by one symbol.  `0300` is also excluded as a creation point (temporary, applied last).
5. **R2(c) can delete an ACCEPTED closure exception.**  The one allowlisted edge (`0012` -> `0014`, `park_move` -> `kv_pool_invalidate`) disappeared when the call lines arrived with block 14: `patches/BLOCK-CLOSURE-ALLOW.tsv` now has **no rows** and the cut reads 0 with `--allow /dev/null`.  An allowlist row is not permanent — re-measure it at every re-cut and delete it in the commit that removes the edge.  `TODO` #400 (the writer-driven pool) was closed with it.
6. **The r383 applied tree is NOT the r382 applied tree, and no document may call it "unchanged".**  r382 is `c1d8dbbb…` (4 934 files), r383 is `585cce84…` (4 947 files); measured 2026-11-29 by tree comparison and a whitespace-normalised line multiset: **4 909 files byte-identical**, 25 changed (they lose 3 568 lines: `llama-kv-cache.cpp` −1 896, `llama-model-loader.cpp` −1 297, `llama-context.cpp` −385, `mmvq.cu` −298, ...), **13 TUs added** (4 355 lines: `llama-kv-region`, `llama-expert-tier`, `llama-expert-gtt`, `llama-kv-park`, `llama-kv-mask`, `llama-context-{seams,mask}`, `llama-state-pipe`, `llama-loader-mlock`, `ggml-cuda-gdn-arms.{cu,cuh}`, `fusion-predicates.cuh`), 0 deleted.  After normalising indentation the whole textual delta is 63 distinct lines, each a move artefact (a `static` helper became a class member, an inline statement became T5's helper, an extracted signature takes `idxs`, four `#include`s moved, comments reworded).  The guarantee is **behavioural**, proven by the oracle arms (text `1c5d32ac537d`/`1c5d32ac537d`/`923e256a18a4`, KLD `0.000000`/`100.000 %`, `MUL_MAT_ID` 1 077/1 077, `FLASH_ATTN_EXT` 7 581/7 581, width probe PASS, layer closure 66) — never source identity.  For a source diff the base is `919794500`, not the previous release's applied tree (`wip/patch-restructure/ACCEPTANCE.md` §1b).

The credit policy consequence (the maintainer's decision, 2026-11-29): a layer block mixes several contributions, so the r383 set carries **no per-block `Co-authored-by:`/`Reported-by:` trailers** — `CONTRIBUTORS.md` is the register and a row's form is `register`; the **`author`** form is kept where a block IS whole-cloth one person's work (block `0009`, the TQ path of PR #358).  `scripts/check-credit.sh` accepts both and still fails a claimed form that is not in the named patch.

Record: `wip/patch-restructure/LAYER-MAP.md` §7, `ACCEPTANCE.md` §1b, `INVENTORY-tools/`, `patches/BLOCK-CLOSURE-ALLOW.tsv`, `WORKLOG.md` 261129.012-013.

## r384-wip (2026-11-30, `wip/upstream-rebase-261130/LEDGER.md` B1) — the r383 patch chain splits multi-line constructs across blocks and those commits do not compile; a re-cut must give the whole construct to the earliest block that touches it

1. **The fact.**  The r383 chain (a block is a LAYER, r332's "no per-block build contract") splits some multi-line constructs **across blocks**: block `0001` writes the *tail* of a declaration or statement and block `0003` writes its *first* line.  Measured instances: `static inline float kq_derived_mask_value(` (0003) over its parameter list (0001), `const float mv = mp ? slope*… :` (0003) over `(cell_pos ? … : 0.0f);` (0001), `static void ggml_compute_forward_flash_attn_qsa_f32(` (0003) over its parameter list (0001), `float scale = 1.0f;` / `auto read_kv = [&](…)` (0003) over their bodies (0001) — the same shape in ~10 places.  So the intermediate commits of the r383 set are **not** compilable C++: only the applied set is (which is why the retired per-block build rule never saw it, r332/r341).

**The rule for a re-cut.**  Do not restore the split.  Upstream's new text can land *inside* the construct — `239242322`'s compact bias puts `if (bias) { … } mv *= slope;` between exactly the two halves of the `mv` statement — and then the orphan half is meaningless.  Give the **complete construct to the earliest block that touches it**, and resolve the later block's re-expression (which the old chain needed) to the oracle tree: it is a no-op.  Measured at hop 1: block `0001` gains a few lines and `0003`/`0007` lose a few, the per-block diffstat moves by ≤ 4 lines and the applied tree is `T` byte-for-byte.

**How to reproduce the attribution without re-deciding it.**  For a file the current block shares with LATER blocks, the block's content is `git show T:<file>` with `git diff <that block's old-chain commit> <old tip> -- <file>` **reverse-applied** (a file only the current block touches reverses to nothing, i.e. "take it from `T`").  The old-chain commit ids are `git log <old tip>`'s 19 rows, so the reversal *is* the attribution.  Audit: diff the result against the block's own patch and classify every differing line — at hop 1 the only classes were D101's `src[]` renumbering and this orphan split.  Final check: the tree oracle plus a per-block diffstat comparison against the old chain (a swallowed hunk shows up as a far-off diffstat, or an EMPTY commit).

**Reverse it with `git apply -R --3way`, never `patch -R` (measured at hop 2, `gated_delta_net.cu`).**  A plain `patch -R` matches context fuzzily and accepts large offsets, so where `T`'s text moved (the A079 union inserted lines inside every region `gated_delta_net.cu` cares about) it applied hunks **133-155 lines away from their context** and deleted unrelated delivery lines — including the first line of a two-line function signature and a `const bool` a `return 0` then read.  No marker is left, so the damage is silent.  `git apply -R --3way` uses the old chain's blob ids from the diff's `index` line as the merge base, gives a **conflict block** where `T` really diverged, and the resolution is "keep `ours`" — `T` is the oracle, so a carry resolution is never reverse-delta'd away (hop 2 had exactly two such conflicts, both A079's `n_rs_batch` → op param `[3]` line and its `if (chunked_on && src_pend == nullptr)` guard).  A hunk that is *legitimately* later-block content still reverses out — the r383 chain's own orphan splits reappear in the re-cut's intermediate commits: that is the status quo (r332), not a defect; only constructs where upstream's new text landed *inside* the split are repaired.

**Corollary — a carry's merge resolutions have no home in the patch set.**  Three pieces of `carry` content existed in no r383 patch at hop 1 (D101's slot policy, upstream's `MMVQ_PARAMETERS_RDNA1` row, the D101 named-slot readers), because they arrived as merge resolutions rather than block edits.  A re-cut that only replays the patches loses them; the tree oracle catches it, and each must be re-homed into the block that owns the region it touches (`0000`, `0003`, `0004`).

Record: `wip/upstream-rebase-261130/LEDGER.md` B1, `wip/upstream-rebase-261130/`.

## r385 (2026-11-30, `wip/upstream-rebase-261130/LEDGER.md` hop 2) — two ways a resolved conflict is silently incomplete, and one way a merged struct silently shifts a positional initializer

1. **"No markers left" is not "the conflict is resolved".**  A conflict hunk covers only the *differing* lines, so the text **after** the `>>>>>>>` belongs to whichever side git picked for the shared tail — when upstream rewrote a whole function and the delivery had restructured it, keeping `ours` for the hunk left **upstream's body** in place after it.  Measured at hop 2, A106 `rope.cu`: the hunk said `ours`, the tail was upstream's, and the result declared `sections` twice and referenced a `launch_block`/`supports_mrope` this tree does not have (16 compile errors).  The rule: after resolving a region from `ours`, **read it to its closing brace**; for a function the delivery restructured, take the whole function from `ours` and re-apply only the intended upstream additions (A106's were one `__device__` helper plus its call site).
2. **A union that appends one side's function after the other's must close the first one explicitly.**  A131's `tests/test-alloc.cpp` kept the delivery's `test_glu_inplace` and upstream's `test_graph_optimize_scratch`; the delivery function's last `}` was inside the shared tail, so upstream's `static void …` definitions landed *inside* it (`function definition is not allowed here`, 10 errors).  Same class as (1), one level up.
3. **T-6 is not hypothetical: a field inserted MID-struct shifts every positional initializer after it, and the build catches it one commit later.**  A131 inserted `add_scratch` second in `ggml_backend_graph_optimize_params`; the scheduler's initializer was unioned by hand, but the **Meta backend's** `mark_params` (the delivery's two-pass, marks-only pass — upstream has no such site) shifted by one and failed with `void* ← bool` / `bool ← nullptr` / `const ggml_cgraph* ← bool`.  A delivery-only positional initializer of a struct upstream extends is invisible to upstream's own CI; grep the struct name across the tree, not just the conflict.
4. **Build the applied set after every union, not once per hop.**  All three defects were committed and found only by the whole-set build at the end of the climb (fixed in one fixup commit, `LEDGER.md`'s `fixups` row).  A hop's per-block build contract does not exist (r332) — but a *merge* that unions a function the delivery owns is not a block boundary; it is a change to the set, and it owes the set build.

Record: `wip/upstream-rebase-261130/LEDGER.md` hop 2 ("the climb's three findings").

## r385 (2026-11-30, hop 3, `wip/upstream-rebase-261130/LEDGER.md` `A219`) — a FOLD that removes a materialization turns "read the cache" into a read-after-write, and the fold's ELIGIBILITY is where that has to be decided

1. **The fact.**  Upstream `7b74cb92d` (#28841) hands the recurrent readers a *view of the cache* instead of a gathered copy, and its `build_rs` documents one obligation: *expand every reader of the returned tensor before the store into `s`*.  A delivery **fold** can satisfy that by node order — or it can remove the materialization the rule depends on.  The delivery's GDN conv fold (`gdn-conv.cu`, block 03) does the second: it folds the CONCAT into the conv kernel, so the concat's state columns are never materialized (the kernel reads `state` itself), while its *snapshot* leg — the CPY that writes the new conv state back into that same row — was separately declined by `gdn_conv_snap_safe` because the destination then **overlaps** the state.  Half-folded is not a configuration either side was measured in: the store landed between the read and the conv, and the conv read the state the store had already replaced.  Measured on the 35B-A3B H0 arm: `627b2ebd7792` → `4299d0132d2d` ("Here" repeated), while the same hop is byte-identical on the 4B dense arm and on the *ssm* state in place (whose store is expanded after the read).

**The rule.**  When carrying an in-place read against a delivery fold, decide it in the **fold's eligibility**, and ask of every fold arm that writes a tensor another arm reads: *does the fused kernel read it before it writes it?*  The conv kernel does (each thread takes its channel's three taps into registers first, and its own comment names the write-back), so the correct predicate is "this destination IS the state row" (same `data`, same `nbytes`, both contiguous) — **accept**, not refuse — and every other overlap stays refused.  When the fold cannot be taken, the whole match must decline, not just the snapshot leg: the chain materializes the CONCAT before the store, which is upstream's order.  Two predicates, no kernel change.

**Do not trust a "restore the old reader" arm that leaves the new selector in place.**  The earlier negative (`D111`, "restoring the pre-hop reader still moves the text") was a false negative: the restore kept `state_copy = s_copy_rows`, which is zero-length while `rs_in_place` is true, so it read a 0-row gather.  A reader restore must restore the *index list* and the reader branch together, and the arm must be shown to differ from the default (mode 0 read `627b2ebd7792`, mode 2 `4299d0132d2d` — a 1-bit selector on `build_rs` was enough, and it is the cheap instrument for this class: nothing in the kernel switches sees it).

**Bisect such a hop by TENSOR, then by FUSION, not by kernel.**  `GGML_CUDA_GDN_CHUNKED`, `_BF16`, `LLAMA_RS_REPLAY`, `GGML_CUDA_DISABLE_GDN_CPY`, the prescan, the conv-in epilogue and the cpy-batch fusion were all excluded; the arms that localised it were "in place for the conv state only" (broken) vs "for the ssm state only" (clean) and `GGML_CUDA_DISABLE_CONV_FUSION=1` / `FUSE_GDN_CONV_VERIFY=0` (both restored the reference).  This is T-46's rule with its second half: the switch that fixes it names the *mechanism*, and the switch that does not must be written down.

Record: `wip/upstream-rebase-261130/LEDGER.md` hop 3 `A219`.

## r386-wip (2026-11-30, `wip/upstream-rebase-261130/DECISIONS.md` D112) — a green op matrix does not cover the shapes a real MODEL builds, and a kernel correct at every tested shape can still corrupt a run

1. **The fact.**  Upstream's WMMA few-row MMQ kernel (`8d19519d4`, #32224; carried and un-carried at `A239`) is correct and up to **2.4x** faster on the arch it was tuned for (gfx1151: `test-backend-ops perf` q4_K n=4..8 post/pre 0.42-0.83, greedy text identical), and on gfx1201 it turns a delivery-validated Q4_K model's greedy text from `9d322259ff60` (91 chars, coherent) into degenerate output — while **`test-backend-ops -o MUL_MAT` reads 2876/2876, 0 FAIL, on that very box**.  The 144 q4_K cases pass too.  The delivery's recorded op oracle for this area cannot see the defect at all.

**Why.**  The op matrix builds the shapes the *test file* names (`m`, `k`, `n` from `test-backend-ops.cpp`); a model builds `m = n_embd`, `k = n_embd` for its own architecture, at `n = n_tokens`.  A kernel can be right at every case the matrix has and wrong at a shape a model reaches — and a wrong launch corrupts the *run*, not just the token it served: on gfx1201 a ~27-token prompt (n > 16, outside the kernel's own 3..16 window) was degenerate too.

**The rule.**  For a new or newly-reachable kernel, the **same-seed greedy text on a real model of the weight class the kernel claims** is the oracle, on the box that ships; the op matrix is a *supplementary* check.  When the text moves, a 1-bit selector on the new dispatch (`mmq_few_use_wmma` forced `false`, one line, rebuilt) settles the mechanism in one run — T-46's rule applied to a dispatch.  A `MUL_MAT`-green / text-red pair is exactly `TRAPS.md` T-10's vacuous pass.

Record: `wip/upstream-rebase-261130/DECISIONS.md` D112.

## r387-wip (2026-11-30, `wip/upstream-rebase-261130/DECISIONS.md` D107 / `LEDGER.md` `A242`) — a warp-reduction ORDER change is invisible to greedy text and visible to the prefill KLD point, and it is worth ~0 at op level

1. **The fact.**  Two implementations of the same warp XOR butterfly exist: the delivery's DPP path (`ggml_cuda_xor_lane`, offsets **16,8,4,2,1** — `__shfl_xor`'s own order, bit-identical to it) and upstream's `ec3dac264` ddp/`ds_swizzle` arm (offsets **1,2,4,8,16**).  Swapping to upstream's arm, on the same build of the same tree (`common.cuh`'s `warp_reduce_sum_impl` is the single selection point, so every call site moves together):

| instrument | reading (arm vs default) |
|---|---|
| same-seed greedy text, 1/2/3 devices (`-sm layer` and `-sm tensor`) | **identical** — `1c5d32ac537d` (4B Q8_0), `627b2ebd7792` (35B-A3B), `9d322259ff60` (27B UD-Q4_K_XL) |
| prefill KLD, 3 devices `-sm tensor`, base on the delivery's order | **0.000643 / same-top-p 98.980 %** (default `-0.000000` / 100.000 %) |
| op level, `test-backend-ops perf`, post/pre median | 7 reduction-heavy ops **0.9985-1.0021** at 2 and 3 GPUs; `MUL_MAT` q4_K **0.9982**; `MUL_MAT_ID` q4_K **0.9881**; FA vec **1.0001** |
| end to end, 27B UD-Q4_K_XL `-sm tensor` | pp512 -0.03 %/+0.24 %, `tg128` **-0.86 %**/+0.08 % at 2/3 devices |

**The rule.**  (1) A reduction-order change is **text-blind**: the ~1e-7 logit move does not flip a greedy argmax on these models, so a matching text hash is *not* evidence of neutrality.  The instrument is the **prefill KLD point** — and the same number doubles as the cheap proof that a device-side macro arm is really compiled in.  (2) The op-level value of swapping one DPP butterfly for another is **inside noise**, so such an arm is promoted only on an **end-to-end** read, per device count — here it was negative at two devices, so the delivery's order stayed (`D107`'s criterion unmet).  (3) A lane-0-only reduction makes every unguarded publish of its result a write race on wave64 — apply the one-write-per-warp rule at every such site (`TRAPS.md` T-49).

Record: `wip/upstream-rebase-261130/DECISIONS.md` D107 / `LEDGER.md` `A242`.

## r388-wip (2026-12-01, `wip/upstream-rebase-261130/DECISIONS.md` D109 / `LEDGER.md` `A255`) — an arch-gated arm is inert only if its DISPATCH is gated, and the proof is a missing symbol

1. **The fact.**  Upstream's GCN sparse FA tile arm (`bb5aacd61`) arrives with two gates: a runtime `GGML_CUDA_CC_IS_GCN(cc)` test in `ggml_cuda_flash_attn_ext_tile_shall_use_sparse`, and an `#ifndef GCN -> NO_DEVICE_CODE` guard in the kernel body.  Neither prevents the compiler from **instantiating** `flash_attn_tile<..., use_sparse = true>` into an RDNA binary: the arm would sit there, unreachable by today's predicate but reachable by tomorrow's edit, and no gate on this box could falsify it.  Gating the **dispatch** itself (`#if defined(GGML_USE_HIP) && defined(GCN)` around the block that could pass `use_sparse = true`, and around the `may_use_sparse`/`shall_use_sparse` pair it calls) makes the arm uninstantiable.

**The rule.**  (1) An arch-gated capability in a delivery-owned dispatch gets a **compile-time** gate, not only the runtime `cc` predicate and not only the kernel's `NO_DEVICE_CODE` body guard.  (2) Prove it with a symbol read: `nm -D` on the built `.so` must find the *sibling* capability that is allowed (`..._mma_f16_shall_use_sparse`) and **not** the gated one (`..._tile_shall_use_sparse`) — that distinguishes "compiled out" from "compiled in and not selected", which a green build and a green op matrix both fail to distinguish.  (3) A selection rule that is **width-dependent** inside an arm (`DQK == 256 && gqa_ratio == 2` tests `Q->ne[1] == 1`) is `GREEDY-PURITY.md` invariant 1's shape even when the arm is unreachable on this box: record it as owed (`TODO` #409) with the instrument named, and never "fix" it blind on the arch where the arm does not exist (`TRAPS.md` T-50).

Record: `wip/upstream-rebase-261130/DECISIONS.md` D109 / `LEDGER.md` `A255`.

## r400 — four facts that change how a text oracle, a split relaxation, a re-cut and a mixed-K/V predicate are judged

1. **The shapes this box validates are not bit-reproducible run to run.**  Two identical fresh processes, same build and flags, produce **different** GPU results at the last-bit level.  Measured at r400 (`13bcd05d5`, build 12885) on the 27B: the prefill-logits dump (`llama-perplexity --kl-divergence-base` twice, compared with `--kl-divergence`) reads **Max KLD 4.9e-5, Mean 0.000000, same-top-p 100.000 %** — no top-1 flip over 4096 positions — and at **text** level eight identical `-n 512` plain runs of the q8_0/reasoning arm landed in **four basins** (`9fde951db8b9` x4, `6239a6775064`, `000b437b135b`, `8ff2f65843a7`), first difference at ~word 435; `-n 200` eight runs read one text.  The spread is present with `GGML_CUDA_ALLREDUCE=none`/`internal`/`ce` (5.6e-5 / 6.0e-5 / 4.9e-5), on **1 GPU `-sm layer` with no comm layer** (5.2e-5), with `-fa off` (6.4e-5), with `GGML_CUDA_GDN_CHUNKED=0` and `GDN_CHUNKED_BF16=0` (5.8e-5 / 5.9e-5), on **BF16 weights** (5.4e-5), and with `ROCBLAS_USE_HIPBLASLT=0` — and the **r385 build (`ca149fbe6`) reads 5.3e-5**, so no r400 change caused it.  **The KLD half of this entry was RETIRED at r452: the 4.9e-5 is the base file's uint16 step, not a spread (r452 item 1), and the `-n 512` four-basin text reading does not reproduce on r451 (r452 item 3).**  The **Rule** below stands anyway, because the basin form costs nothing when two arms agree: a single-run text comparison is not evidence at long generation lengths; a purity claim is either an `-n 20` anchor (measured stable; the contract) or a **spread-aware** arm that re-runs until the two sets compare as basins — `scripts/textbasin.sh`, adopted by `gate-spec-purity.sh` and (r452) by `gate-host-read-transport`, `gate-spec-gdn-split`, `gate-spec-align`, `gate-spec-width-band` and `gate-mwr-exact`.  Never read a `plain != draft` / `stock != new` difference at `-n 512`+ as a regression on one run each; the gate re-runs the REFERENCE arm until the candidate is either found or not.  The `-n 20` coherence set is unaffected (it reproduced exactly at r400 on all six arms including the flint pair).
2. **`0300`'s arch gate relaxes exactly ONE row, and the `PER_DEVICE` boundary is measured.**  `0300`'s relaxation used to test `== LLAMA_SPLIT_MODE_TENSOR`, so `-sm relaxed-tensor` skipped `llm_arch_supports_sm_tensor()` **wholesale** and admitted every refused arch.  It now gates both modes through `llm_split_mode_is_tensor_like()` and relaxes only the MoE amax rescale row (`llm_arch_mmid_down_bf16()`, the `[TAG_MOE_AMAX_SCALE]` architectures); every other refusal is kept and names the mode.  Controls (2 devices): flint loads under `-sm relaxed-tensor`, still refuses under `-sm tensor` with the amax hint; `inkling2` (refused, non-amax) refuses under the relaxed mode.  On flint/2 devices **374 `PER_DEVICE` tensors** are produced at their `POOL_1D` sites and **0** nodes mix a single-device (`NONE`) source with a `PER_DEVICE` one.  A speculative widening of the meta backend's `all_axes_none_or_mirrored` check was written, measured as never firing, and reverted.  **Rule:** a split-mode relaxation is an *enumerated exception*, never a blanket bypass — and when a compatibility check's premise is "these layouts never meet", measure the boundary (productions and mixtures) before widening it; the assert stays.  `llama-bench`'s `-sm` parser and `split_mode_str()` must know a mode the delivery ships.
3. **A block's commit is a set of added LINES, so a split DEFINITION across two blocks is the T-2 class.**  Five functions in `ggml/src/ggml.c` (`ggml_flash_attn_ext_add_kq_derived`, `ggml_flash_attn_qsa_set_packed`, `..._set_kv_idx`, `..._set_prec`, `ggml_kv_pool_set_page`) had their **body** in block `0000` and only their **signature line** in `0007`, so those five block-`0000` trees were not compilable — and nothing noticed for two releases (no per-block build contract since r332, and `check-block-closure.py` asks about symbols, not a definition's head).  All five moved whole into `0007` at the r400 re-cut; the final tree does not change.  **Rule:** a *definition* is atomic — attribute signature, body and comment to the block that declares or calls it (`recut-tools/rebuild_chain.py`'s definition-symbol inheritance), and check intermediate trees for a dangling parameter list.  `git merge-file` is not the tool (T-2: it drops definitions — 27 of them, which is how this class got in).
4. **The `0101` guard's `tile_type_op` F16 override is the trap in a mixed-K/V predicate.**  Optional artifact `0101` (mixed K/V) decides reachability in `ggml_cuda_fattn_tile_type_V()`, and the tile launcher computes the *op* type through `tile_type_op`, which **overrides to F16** where the kernel runs an f16 destination.  A predicate asking the cache's `type_V` without asking `tile_type_op` admits a mixed pair whose kernel is compiled as an f16 pair — it "works", stages both operands to f16, and silently loses the native read (the same trap `TODO` #404 records for a biased FA op).  **Rule:** in any mixed-type FA predicate, reachability is the **kernel's** type pair, not the cache's: read it after `tile_type_op`, and prove the arm non-vacuously (`gate-mixed-kv.sh` needs a build whose `GGML_CUDA_FA_QUANTS` actually contains the three mixed pairs — with the default diagonal set the gate stages both operands to f16 and can pass while exercising nothing).  **The default was nine pairs at r400 and is seven since r433** (r443 retired `q4_1`/`q5_0` outright, so neither can be a diagonal at all); the trap is the same and the count is not the point.

Record: `benchmarks/2026-12-01-r400-mtp-4axis.md`; `WORKLOG.md` 261201.001-004; `TODO` #404/#412.
## r401 — a multi-arch HIP shared object has a hard ~2 GiB TLS ceiling, and the ARCH COUNT is what moves it

1. **The fact.**  `libggml-hip.so` is the delivery's largest artifact (757 MB at **two** arches, of which 702 MB is `.hip_fatbin`, ~351 MB of device bundle per arch; host `.ltext` 35 MB).  At **eight** arches it does not link, and the surviving class is not PC32:

* `-mcmodel=large` **works**: 0 `R_X86_64_PC32` errors in the 8-arch link (the r400 class is gone).
* `-ftls-model=initial-exec` removes `R_X86_64_TLSGD` (0) but converts it into `R_X86_64_GOTTPOFF`, which also has a **32-bit** addend: `relocation R_X86_64_GOTTPOFF out of range: 2696137538 ... references 'ggml_cuda_fa_had'`, 20 sites before lld's error limit, on `fattn.cu`'s `launch_fattn<...>` instantiations.  Distances 2.696-2.729 GB.
* **It is not one variable.**  The other TU-level thread_locals are in the same class: at 8 arches `moe-expert-cache.cu` has **6** GOTTPOFF and `ggml-cuda.cu` **11** (measured with `readelf -r` on the objects).  Moving `ggml_cuda_fa_had` alone is whack-a-mole; the ceiling is x86-64 itself — there is no 64-bit TLS relocation, so `.got` must be within ±2 GiB of every TLS-referencing instruction.
* **Where `.got` sits** (2-arch image): `.ltext` @0x223db0, `.hip_fatbin` @0x2683000 (702 MB), `.got` @0x2c7e9348 — the GOT follows the device bundles.  The reach limit is a budget on **total image size**: ~44 MB + 351 MB x arches → 4 arches 1.45 GB (safe), 5 arches 1.80 GB (fits), 6 arches 2.15 GB (fails).  The 8-arch failure distance matches that model.

**The rule.**  An arch-count decision for the container images is a **link** decision: measure `.got`'s offset (or the per-arch fatbin size) before widening, and treat ~4-5 arches as the working set for one `libggml-hip.so`.  Ways out that keep one image: per-arch **variant backends** (`libggml-hip-<tag>.so` with an arch-aware `ggml_backend_score()` — `ggml_backend_load_best()` globs that pattern and picks the best score, and `libggml-cpu-<arch>.so` is upstream's precedent), or no `thread_local` at all in the HIP backend.  Do not "fix" a GOTTPOFF failure by removing the TLS variable it names.

Record: `CONTAINERS.md`, `WORKLOG.md` 261201.006.

## r401 — the way out of that ceiling is one backend library PER ARCH, and the loader takes the union

1. **The fact.**  Upstream's DL backend supports variants: `ggml_backend_load_best("hip")` globs `libggml-hip-*.so`, calls `ggml_backend_score()` and loads the best (the CPU backend ships 15 `libggml-cpu-<isa>.so` this way).  The delivery reuses it and changes one thing: `ggml_backend_load_all_variants()` loads **every** variant whose score is positive, so N per-arch libraries give N backend registries in one process.  The three pieces (block `0001`): `GGML_CUDA_DEVICE_ARCHES` from `CMAKE_HIP_ARCHITECTURES`; `ggml_cuda_device_served()` filtering the registry's device list (a skipped device logs at INFO, and `dev_ctx->device` stays the GLOBAL id); and `ggml_backend_score()` = the number of served devices.

**Measured (gfx1201 box, DL build, `scripts/gate-arch-variants.sh`).**  A matching library exposes the device and generates the reference text; a library built for another arch exposes **0** devices (non-vacuity); with both present the count stays 1 and the text hash is unchanged (dlopen+HIP-init+dlclose of a non-matching library is safe); the plain-name fallback works.  The image ships `libggml-hip-gfx1200.so` + `libggml-hip-gfx1201.so` (405 929 992 bytes each, different md5) and **no** plain `libggml-hip.so`; llama-server on gfx1201 answers from the gfx1201 library.

**"Probe each candidate's score, keep the best" is NOT usable (measured 2026-12-02).**  Opening a HIP backend library registers its fat binary, and closing it unregisters (`load_backend()` drops a candidate whose score is 0); upstream itself refuses to unload a *live* backend.  Measured: with **two** per-arch libraries one process works; with **three or more** every combination tried ({1150,1151,1201}, {1100,1150,1201}, {1100,1102,1201}, {1151,1200,1201}, 4-lib and 8-lib sets) aborts at the first `FLASH_ATTN_EXT` launch with `ROCm error: invalid device function` / `hipGetLastError`, and the stack names **the correct library** as the caller — the runtime bound its kernel to another module's code object.  The same libraries *without the closes* (a DL=OFF build has no `ggml_backend_score` symbol, so `load_backend` accepts it instead of closing it) work fine, identifying the close as the trigger.  The fix is **never open a library you do not need**: `libggml-hip-arch.so` (HIP runtime API only, no device code, no fatbin) reports the visible architectures, and the loader opens only `libggml-hip-<arch>.so` for those.  In the 8-arch image that is two `dlopen`s on a gfx1201 box.

**The positive half, measured the same night:** three DISTINCT per-arch libraries (gfx1201 DL=ON, gfx1100 and gfx1151 DL=OFF, all opened and none closed) run a 4B Q8_0 greedy arm with `rc=0`, zero `invalid device function`/assert lines and the **same text hash** as the single-library arm (`334147a4b3a3`).  A box with three architectures is a supported shape.  What is *not* measured is three architectures each *serving its own* device (this box has one GPU; the extra modules registered and exposed 0 devices) — the union arm the gate records as unproven.

Two facts that cost a debugging round each: the arch filter must live in the **device table** (`ggml_cuda_init()` compacts it, so `ggml_cuda_info().device_count` is the index space the library uses), not only in the registry — filtering just the registry tripped `GGML_ASSERT(index < ctx->devices.size())` in `ggml_backend_cuda_reg_get_device`; and the backend loader runs **before** llama.cpp installs its ggml log callback, so a `GGML_LOG_*` line there is dropped at every `-lv`, which is why the "your GPU is not covered" message goes to `stderr`.

**`HIP_VISIBLE_DEVICES` is no longer needed to avoid the iGPU abort (measured 2026-12-02).**  Because the filter lives in the device table, an unpinned run on the 3xR9700 box + 9950X3D iGPU uses `ROCm0/1/2` (all three cards, 34/34 layers), excludes `gfx1036` with a warning, and reads the same text as the pinned arm.  Pinning still makes device *selection* explicit; it is no longer a workaround for `ROCm error: invalid kernel file`.

**The rule.**  Selection is a *probe*, not a *search*: ask a device-code-free probe which architectures exist, then open only those libraries.  A per-arch library must never expose a device it cannot serve, its `ggml_backend_score()` must be the count of served devices, and the plain `libggml-hip.so` remains the fallback.  Never "find out by opening" a HIP backend library, and never close one a process may still use.  **Keep the arch list out of the source**: it is derived in CMake from `CMAKE_HIP_ARCHITECTURES`.  Two operating notes: a gate that swaps libraries must **hardlink** the executable into its scratch dir (the loader resolves `get_executable_path()` through `/proc/self/exe`, so a symlink grades the real build dir — arm 3 passed vacuously until fixed), and ggml's INFO is emitted before llama-cli attaches its callback, so the loader's "loaded N variant(s)" line is a bonus census, never a gate.

Record: `CONTAINERS.md`, `scripts/gate-arch-variants.sh`, `WORKLOG.md` 261202.009.

## r402 (2026-12-02, issues #407/#408) -- an alloc dep ends where the FUSED KERNEL writes, not where the node it elides sits; and a pre-allocation matcher must not read `data` pointers at all

1. **A dep's `until` is the node whose output the fused kernel WRITES.**  The GDN conv fold elides `CONCAT` + `SSM_CONV` + `SILU` and writes the SILU's tensor, so its `x`/`state` dep must end at `conv_out` (the SILU), not the `SSM_CONV` node it "replaces": gallocr frees a parent at the node that consumes it and allocates the NEXT node's output after that, so a dep one node early leaves `x` free exactly when the SILU is placed, and the allocator hands the kernel's output the block its input still occupies (measured: `conv_output_raw` and `conv_output_silu` at the same offset as `x`, then the kernel's 128-token tiles race each other).  Two runs of one build then differ: `-sm tensor`, qwen4exp 2048-token chunks, RMS Δp 3.752 % / same-top-p 96.98 %.
2. **The graph_optimize (pre-allocation) matcher must not use data pointers.**  It must be a strict SUPERSET of the compute-time matchers.  Under the Meta (tensor-split) backend every tensor of a Meta buffer shares ONE sentinel pointer (`0x2000000000000000`, `ggml-backend-meta.cpp`'s FIXME), so *any* pointer-based rule says "everything overlaps everything": `gdn_conv_dst_is_state()` read true for every snapshot destination, `gdn_conv_snap_safe()` refused, `m.snap` went false, and the `!m.snap` rule declined the whole match — so the conv fold registered **no deps at all** and the layout was free to alias its input with its output.  **The failure is split-specific**: forcing the pre-fix rules on for a `-sm layer` run of the same model reads the same pattern matches as the fixed build (396), because only the Meta backend collapses the pointers.  The predicate now takes a `live` flag, false from the pattern matcher, and the pointer rules are skipped without it.
3. **A compute-time alias guard is defence, not the fix**: keep one (`gdn_conv_check` declines when `conv_out` overlaps `x`/`state`, censused under `GGML_CUDA_CONV_DEBUG`) so a future dep regression costs a launch rather than a wrong answer, but the dep is what makes the fold correct.  And a kernel whose snapshot destination may BE the tensor it reads loses `__restrict__` on that tensor (block `0010`'s `gdn_conv_dst_is_state` exception), so the compiler must not sink the tap loads past the snapshot stores.
4. **A fold that consumes a matmul's output in-register owes that matmul's weight scale.**  Since upstream `a38695013` the scale is a matmul OPERAND (`ggml_get_src_scale()`, `src[2+i]` dense / `src[3+i]` id) applied as an in-place post-pass (`ggml_cuda_op_mul_mat_scale`).  The MoE down + weighted reduction fold read that output inside the same launch and ran without the operand: on gemma-4-26B-A4B QAT (per-expert down scale 0.98..1.02) decode-only PPL read 1216.5 against 980.3 without the fold — **mean KLD 0.1507, same-top-p 80.0 %, and the same-seed greedy text survived 96 tokens**, which is why it was reported as a hash difference.  `ggml_cuda_mm_scaled()` (`TODO` #405, closed at r491 — see the r491 entry below) declines the arms that cannot thread it; this fold threads it (per-tensor, or per-expert through the RAW routing ids, never an expert-cache slot remap) and declines the per-channel x per-expert form.  Its output is byte-identical to the unfused chain afterwards.  The dispatcher now declines a scaled matmul node outright, and the two SWIGLU-to-down-MMQ folds decline a scaled down.
5. **Do not grade a fold with text alone, and do not grade a scale with KLD alone.**  Text survived #408's 25 % PPL error and KLD 0.000000 *cannot* see a missing operand shared by both arms; the instruments were decode-only perplexity KLD against `GGML_CUDA_MWR_DISABLE`-class kill switches for #408 and two identical runs' KLD for #407.  `scripts/gate-mwr-exact.sh` arm F is the standing check (its census must name the scale form, or the arm is vacuous on a scale-free model).
6. **`std::filesystem::path::native()` is a `std::wstring` under `_WIN32`, so it is never a narrow string (r403, issue #409).**  `path::value_type` is `wchar_t`, so `native()` cannot be assigned to a `std::string` or compared with a `const char *`; MSVC's STL and MinGW libstdc++ both stop on it, while every POSIX build sees `std::string` and compiles.  A narrow conversion goes through the file's own helper (`ggml-backend-reg.cpp`'s `path_str()`: `.u8string()` with the C++20 split, never throwing), and a *filename* comparison stays in `fs::path`; upstream's `.native() + .native()` concatenation is correct.  **The class is now decidable without a Windows box**: `clang++ -fsyntax-only -D_GLIBCXX_FILESYSTEM_IS_WINDOWS ggml/src/ggml-backend-reg.cpp` reproduced the reporter's four errors to the line, and `scripts/check-windows-portability.sh` fails on the source shapes on Linux (`--self-test` proves both directions).
7. **A cold HIP build's tail is ONE TU's device-codegen, not the job count (r403).**  gfx1201 / ROCm 10.2.0, `CCACHE_DISABLE=1`, `-j1`: `mmvf.cu` **256 s** (43.9 MB object), a shipped `fattn-tile-instance-*.cu` **92 s**, `mmvq.cu` **88 s**, against a whole-target mean of ~19 s (267 HIP TUs, 5037 CPU-seconds for `ggml-hip`).  Each TU's device-codegen is a single-threaded `clang -> ld.lld` invocation, and both Makefile generators dispatch object rules in **source-list order**, so the glob placed `mmvf.cu` 65th of 267 and every template instance last: the long pole started only when a slot freed and owned the tail (cold `ggml-hip`: **5m29 wall** against a 5037/24 = 3m30 load bound).  Ordering the measured long poles first (`ggml_hip_order_sources()` in `ggml/src/ggml-hip/CMakeLists.txt`, build order only) reads **5m15** on the same A/B.  The remaining ~2.5 min is `mmvf.cu`'s own duration under 23 competing jobs; only splitting that TU would reclaim it.  **Add a name to the order list only with its measured cost, box, ROCm line and `-j`.**

Record: `WORKLOG.md` 261202.007, issues #407/#408/#409.

## r404 (2026-12-02, issue #412) -- a KV pair missing from `GGML_CUDA_FA_QUANTS` is a DEPTH-GROWING decode loss, so the pair set is a user decision and the image's five-pair set is packaging, not a default

1. **The fact.**  A KV cache whose `(type_K, type_V)` pair was not compiled does not refuse and does not leave flash-attention: both operands are staged to f16 and attention runs on the f16 path, on **every** attention op of every layer.  The cost is tiny at a short context and the whole decode budget at depth — a "TG regression at 100k+, prefill and short-context fine" report, not a missing kernel.  Measured 2026-12-02 (2 x R9700 gfx1201, ROCm 10.2, `-sm tensor`, 27B Q4_K_M Qwen3.8, `llama-bench -p 512 -n 128 -r 2`, same box and day, both sides of the flag):

| cache | d0 | d32768 | d98304 |
|---|---:|---:|---:|
| **q4_0, pair compiled (r383, and r404)** | 50.98 | **45.93** | **41.47** |
| **q4_0, pair dropped (r401..r403)** | 50.10 | 41.24 | 32.16 |
| f16 | 51.01 (r383 51.27) | 45.10 (45.18) | 38.72 (38.68) |
| q8_0 | 50.48 (50.80) | 46.72 (46.93) | 42.14 (42.51) |

**-1.7 % at d0, -10.2 % at d32k, -22.4 % at d98k** for q4_0, while f16 and q8_0 are flat within 1 %.  A q4_0 cache with its pair compiled is *faster at depth than f16* (41.47 against 38.68) — the native q4_0 read is the point of the pair — so dropping it paid nothing back: accuracy unchanged, VRAM unchanged, only speed lost.  Prefill moved little (pp512 @ d98304 884 against 929, -4.8 %, extra staging).

**The rule.**  The compiled pair set is an **end-user choice** (`-ctk`/`-ctv`), so the *source* default must cover every legal KV type: **one diagonal pair per cache type the delivery lets you pick**, which was **nine** when this entry was written and is **seven since r433** — `f16`, `bf16`, `q8_0`, `q5_1`, `q4_0`, `iq4_nl`, `f8_e4m3`.  `q4_1` and `q5_0` left the set **on a measurement, not a size budget** (both dominated by a neighbour, `benchmarks/2026-12-05-kv-type-size-speed-quality.md`) and r443 then retired the types outright, so they have no kernels and no diagonal.  A **packaging** constraint (the image's per-arch library size / the ~2 GiB TLS link floor, r401: five pairs 267 HIP TUs against 422) is paid by the **container**, pinned in `.devops/rdna-rocm.Dockerfile` (`FA_QUANTS_IMAGE`), and documented for the image only.  Never let a container budget move a source default: r401 cut both at once and a reporter (issue #412) found it.

**Recognising the class in one run.**  The dispatcher says it once per type, at WARN (`ggml_cuda_flash_attn_ext_tile`, `..._mma_f16`, `..._vec`: `no FlashAttention <family> kernel compiled for K/V type <t>, converting K and V to f16 instead (slow). Add "<t>-<t>" to GGML_CUDA_FA_QUANTS to compile it`), so `-lv 2` shows it where `llama-cli`'s ERROR default hides it.  A depth-growing, decode-only, KV-type-specific loss is this fallback until proven otherwise — re-run ONE depth point with the pair compiled before touching a kernel, and pass the pair set that was actually compiled (a `CMakeCache.txt` value).

**The pair set costs no VRAM, and dropping a pair you USE costs some (r404 follow-up).**  The compiled instances live in the shared object's device bundle, loaded on demand, so the excess is a *file* size: `libggml-hip.so` reads **401.9 MB at five pairs against 641.0 MB at nine**, while peak VRAM on a fixed arm (1 GPU, Qwen3.5-4B Q8_0, `-c 4096`, f16 KV) is the same within **12 KiB** both ways.  The REVERSE is not free: a cache type without a compiled pair reserves the f16 staging scratch in the COMPUTE BUFFER for the whole graph, so the same 4B arm at `-c 65536` with `-ctk/-ctv q4_0` reads a **342.40 MiB** compute buffer on the five-pair build against **69.70 MiB** on the nine-pair one (+272.7 MiB; peak VRAM 5.87 against 5.59 GiB).  "Drop unused pairs" is fair only when they are genuinely unused.

Record: `WORKLOG.md` 261202.011, issue #412, `.devops/rdna-rocm.Dockerfile`.

## r405 (2026-12-02, `WORKLOG.md` 261202.005) — two default-on RDNA3_0 kernel choices that are NOT bit-identical ship a build-time escape; a config row's `nbatch_fa` is a rounding constant; and which association-order change decides a near-tie is not a property of that change (r382 blocks 00/01/03/04 → layers `0000`/`0001`/`0003`/`0005`, GitHub issues #401/#403)

`@tazmaniax` reported two gfx1100 (Radeon 780M, `HSA_OVERRIDE_GFX_VERSION=11.0.0`) text moves and isolated each to one change with a targeted revert: r372's head-256 attention row (#401) and r368's dense Q5_K dot product (#403).  Both reproduce here on an RX 7900 XTX and neither is a defect — both are the association-order class the delivery accepts — so the release makes the escape a **documented build option** and keeps the measured win as the default.

1. **A `fattn_mma_config` row is arithmetic when it moves `nbatch_fa`.**  The struct's comment ("should not affect results, only speed/register pressure/shared memory use") holds for `nthreads`, the `nbatch_K2`/`V2`/`combine` tiles, `nstages_target` and `Q_in_reg`, and is false for `nbatch_fa`: it is the KV rows per online-softmax rescaling, so 64 -> 32 doubles the rescale steps and re-groups the reduction.  The r372 row is still worth its default at r405 — **+0.7 / +2.7 / +4.9 %** prefill at depth 0 / 32768 / 81920 (gfx1100, 27B UD-Q4_K_M, q8_0 KV, `pp4096 -ub 1024 -b 2048 -r 3`: 1291.94 +- 1.94 / 946.14 +- 2.08 / 678.43 +- 0.75 against 1282.62 +- 1.33 / 921.51 +- 1.36 / 646.95 +- 0.39 t/s; tg16 flat 43.60 / 40.84 / 36.51 against 43.65 / 40.81 / 36.48) — smaller than r372's +6.3 / +11.3 % at the last two depths, but well outside the noise.  The escape `-DGGML_HIP_FA_RDNA3_Q256_REG` compiles the row out, and with it the sched fence (its predicate is `!Q_in_reg && ...`), so the escape IS the pre-r372 kernel.
2. **The dense Q5_K merge is exact in the integers and NOT bit-identical in fp, and the kernel comment claiming "changes no arithmetic" was wrong** (corrected here).  One rounded `d8 * mul24(dot, scale)` per sub-block instead of one per half-chain, and the four partials of a 32-element call change order.  Both forms exact over 811 008 scaled-integer checks, and the merged form *nearer* a double reference (`-22.480649948` against `-22.480655670`, reference `-22.480650632`).  Win at r405, gfx1100, `m 4096 k 14336` µs/call at n = 1/2/3/4/5/8: **22.18 / 26.98 / 33.97 / 41.42 / 50.72 / 70.02** against the VDR-2 escape's **32.52 / 41.98 / 51.75 / 61.40 / 74.91 / 99.22** (-29.4 .. -35.7 %).  Escape: `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2`.
3. **Both escapes are build-time because the decision is a template argument on BOTH sides** — the device dispatch picks the dot function by a compile-time macro, and the host's K-split arithmetic must read the same VDR.  A runtime env var would need a second instantiation of every `mmvq` variant or every affected FA instance TU; the option is a cmake flag with `add_compile_definitions` in `ggml/src/ggml-hip/CMakeLists.txt` and its declaration beside `GGML_CUDA_FORCE_MMQ` in `ggml/CMakeLists.txt`.  The escape arm's evidence is its generated text against a build of the release that had it, plus the affected op test — there is no census to read.
4. **Which association-order change decides a near-tie is a property of the WHOLE build, not the change.**  The reporter's `compose-hardening-r1` request passes on the r405 default build, byte-identical to their own passing (Q5_K-reverted) answer (`e0a7aaa763cb5da8`, 2374 tokens, top-level `volumes` present), and dropping the FA row alone reproduces their failing baseline answer byte for byte (`9c837d53d706065f`, 2365 tokens, `volumes` absent) — the opposite attribution to r368, where the Q5_K path alone decided it.  A task pass/fail ranks a build, it does not localise a change; "reverting X restores my answer" says X moves the text, never that X is wrong.
5. **The #401 signature is a good reproduction check for a gfx1100 text report**: the first 36 generated tokens are identical and token 37 is the pivot (` Need` -1.0089 vs ` For` -1.0850 default; ` For` -0.8960 vs ` Need` -1.1161 with the escape).  Two runs per arm are deterministic here with `MOE_EXPERT_HEATMAP=load` (§89) and `ROCBLAS_USE_HIPBLASLT=0` (§44), and the request's own `logprobs`+`top_logprobs` give the ranking without instrumentation.

Record: `GREEDY-PURITY.md` §111 (correction) and §114 (new); `ENVIRONMENT.md` §14; `DIAGNOSTIC.md` §14; `archive/docs/patch-notes-history.md` (r382 blocks 00/01/03/04); `WORKLOG.md` 261202.005; GitHub issues #401/#403 (`archive/work/issue-401-403-rdna3-text/`).

## r406 (2026-12-02, issue #400, `WORKLOG.md` 261202.006) — a speculative number must come from what will DRAFT, not from the enabled types; and a layer-tap drafter taxes the target's prefill by construction (block `0014`)

1. **`n_rs_seq` is not free and it is not neutral.**  `common_params_speculative::need_n_rs_seq()` feeds `cparams.n_rs_seq` on the TARGET, and a nonzero value floors the recurrent (chunked-GDN) kernel threshold at `n_rs_seq + 1`: every decode batch then runs the SEQUENTIAL GDN kernel and writes/restores one rollback snapshot per token (`src/llama-context.cpp`, `[TAG_N_RS_SEQ_UBATCH]`).  That is a different arithmetic and a decode cost on any hybrid/recurrent target, so it must be answered only when a VERIFY batch will exist.  Until r406 the predicate read the enabled TYPES alone, so `--spec-type draft-dflash2` with nothing behind it still set `n_rs_seq = n_max` with no drafter.  Measured (27B UD-Q4_K_M, qwen35, `prompts/prose-rdna-boosts.txt`, 256 greedy tokens at `-c 8192`, gfx1201, two runs each): specless **33.2 / 33.1 t/s**, the same argv plus `--spec-type draft-dflash2` and **no** `-md` **31.9 / 31.9** — **3.8 %** for a drafter that does not exist; with the `has_aux()` gate the same arm reads 33.1 / 33.1 and every arm that DOES attach a drafter is unchanged (target `n_rs_seq = 3`, DFlash2 acceptance 0.76471 = 13/17, embedded-MTP 1.00000, both identical).  This is the mechanism behind issue #400's "a dead `-md` costs decode" (-5.7 .. -7.8 % on a gfx1151 box at r378).
2. **The draft `target_layers` pre-size must be read from the LOADED draft model, never from a second list of speculative types.**  The layers a drafter taps are the ones its own arch loader read out of `<arch>.target_layers` into `target_layer_ids` (`src/models/dflash.cpp`, `eagle3.cpp`).  The r383 block `0014` held a parallel `any_of(types == DFLASH || DSPARK)` allow-list — the `uses_dft()` defect of r379 repeated on a second line: `--spec-type draft-dflash2` / `draft-lilicorr` attached but took the free-and-reallocate path, while the two types the list named already worked through the `draft-dflash` alias.  Measured (27B UD-Q4_K_M + DFlash2-Q4_K_M, `--spec-type draft-dflash2`, 1 GPU, `-lv 4`): `ROCm0 compute buffer size` **107.84 MiB at load then 118.85 MiB at the first attach** (a second `sched_reserve`) before, **162.84 MiB at load with no growth** after; the strict type and the alias arm are identical afterwards (162.84 / 162.84, acceptance 0.76471, text 355 chars `2b8e20595861`, also the pre-fix text — the change moves no token).
3. **A layer-tap drafter attached costs the target prefill, by construction — do not compare prefill across spec/specless.**  With the taps enabled the target exports `n_lids` layers' input rows on every prefill token (5 × `n_embd` × n_tokens accumulators plus the tap nodes) and keeps a device layer-input buffer (200.00 MiB for 5 layers of a 5120-wide model).  Measured (27B UD-Q4_K_M, 1 GPU, `prompts/prose-rdna-boosts.txt` ≈ 5246 tokens, `-c 8192 -n 256`, two runs each): specless **1290.3 / 1278.4 t/s**, `-md` + `--spec-type draft-dflash2` **1258.0 / 1256.6** = **-2.1 %**, with the `has_dft()`-only arm at **1281.1 / 1274.5** (neutral — the cost is the ATTACHED draft context, not the `-md` file).  The issue #400 report measured ~6 % at pp8192 on gfx1151; the direction is not a regression.
4. **The alias is the reference for the strict spellings.**  `common_speculative_types_from_gguf()` answers `draft-dflash` for every DFlash-family head, so an alias arm is a free control for any strict-type drafter change: same text, acceptance, buffer sizes, and it never broke.  An r406-class regression shows first as a strict-vs-alias difference.

Record: `archive/docs/patch-notes-history.md` (r382 block `0014`); `CONTRIBUTORS.md` (issue #400, @martino2k6); `WORKLOG.md` 261202.006; GitHub issue #400.

## r407 (2026-12-02, issue #398, `WORKLOG.md` 261202.008) — a device-built bitmap that the NEXT kernel trusts is a correctness dependency, and its memory TYPE is part of the contract

1. **The used-expert bitmap is not an optimisation that can fail safely.**  `moe_cache_gather_mask_kernel` builds it with `atomicOr` and `moe_cache_gather_kernel` reads one word per block on the SAME stream; a block whose bit is clear returns without copying its expert's chunk, so a LOST bitmap serves stale bytes to the next layer (`ffn_moe_down-*`) and the model emits NaN from the first token after the corrupt prefill.  It crosses exactly one kernel boundary, so the memory model says the build is visible; on gfx1201 + Windows + HIP it intermittently is not (~1 start in 4 on the reporter's 90k / `-ub 8192` / mirror-pool shape, the loss landing inside or up to ~2 ms after the mask kernel while async-input batch uploads are pending on the other stream).
2. **It is a coherence problem, not a logic bug, and the memory TYPE is the discriminator.**  Measured by the reporter (r381, Windows, gfx1201), interleaved: host-issued writes ruled out (±4 KB watch over every `memset`/`init`/`set`/async-input copy, 0 hits), stream order correct (`wall_clock64` stamps), ids and the batch kernel's argument struct intact (0 mismatching blocks over 915 batches x 16 runs), a private per-gather buffer still fails (6/8), `hipDeviceMallocUncached` still fails (1/4), and the same 64 B allocated **fine-grained** never fails (14/14).  Serialising the two streams (`AMD_SERIALIZE_COPY`, `AMD_SERIALIZE_KERNEL`, `GGML_CUDA_ASYNC_INPUT=0`, `..._ASYNC_INPUT_BATCH=0`) also cures it, which is why they are the workaround (6 %+ and global).
3. **The fine-grained allocation costs nothing where the bug does not appear.**  On gfx1201 + Linux + ROCm 10.2 `hipExtMallocWithFlags(p, n, hipDeviceMallocFinegrained)` returns **VRAM**: `hipPointerGetAttributes` reads `type == hipMemoryTypeDevice` and `allocationFlags == 0x1`, like a `cudaMalloc` result.  The bitmap's access pattern — `n_experts * n_split` blocks each reading ONE word, plus the 80-block build — measures 4.3 / 12.7 us (n_split 4 / 32) fine-grained against 6.6 / 24.4 us coarse, on a launch whose floor is 920 / 6985 us.  So the fix is platform-wide on HIP, not a Windows-only branch.
4. **The reporter's shape does NOT reproduce on gfx1201 + Linux.**  Four fresh visits of the r406 tree at the exact shape (Flash-Next GSQ-RCO IQ3_XXS, `-ncmoe 47`, `--host-experts pool`, mirror, 89 182 tokens, `-ub 8192`, `-np 2 --kv-unified`, cold heat prior) all read real text and 141 of 423 gathers served by the bitmap; `scripts/gate-gather-mask.sh` passes.  The gate pins the FIX's two properties (memory type and answer-neutrality), not the bug.
5. **`MOE_GATHER_MASK` is an exact fallback and must stay one.**  The scan and bitmap select the same expert set, so `MOE_GATHER_MASK=0`, `MOE_GATHER_MASK_FINE=0` and the default read byte-identical greedy text (`166 chars 97a8c2a4929b`), on both builds.  A text difference would mean the used test selects a different expert set — the corruption itself.
6. **A per-start prefill/decode spread here is not #388's bimodality.**  Four consecutive visits of the same shape read pp 2281 / 2407 / 2278 / 2415 t/s and decode 26.6 / 47.9 on a 24-token generation, with byte-identical text, `SLAB_INIT`, pool layout, transport decision and fusion census; the difference alternates with the visit.  Treat it as host/page-cache phase noise when A/B-ing a sub-percent effect: interleave arms and use within-process repetitions (`llama-bench -r`).

Record: `DIAGNOSTIC.md` §38 (`MOE_GATHER_MASK_FINE`), `scripts/gate-gather-mask.sh`, `archive/docs/patch-notes-history.md` (r382 block `0012`), `CONTRIBUTORS.md` (@DanoPTT), `WORKLOG.md` 261202.008, GitHub issue #398.

## r408 (2026-12-02, issue #413, `WORKLOG.md` 261202.010) — a device NAME is an index space, so a per-arch library must not number its devices from its own filtered table

1. **The per-arch split (r401) made `GGML_CUDA_NAME + std::to_string(i)` collide.**  `ggml_cuda_init()` filters the device table to the architectures a variant library serves, so `i` is a position in THAT library's table and every library numbers its served devices from zero.  A box with two served architectures lists e.g. `ROCm0: AMD Radeon Graphics (gfx1036)` beside `ROCm0: AMD Radeon AI PRO R9700 (gfx1201)`; reproduced here with a `libggml-hip-gfx1036.so` next to the `gfx1201` library (the iGPU is not in the delivery image's arch list, which is why no release showed it).
2. **It is not cosmetic — the name is the only handle a user has.**  `ggml_backend_dev_by_name()` returns the FIRST match over `ggml_backend_dev_get()`, so every `-dev ROCm0` resolved to the first library's GPU and the second had no name: `-dev ROCm1` fails with `error while handling argument "-dev": invalid device: ROCm1` (exit 1) while `-dev ROCm0` silently picks the other GPU.  `-sm tensor`/`layer` without `-dev` still used every device (they index `ggml_backend_dev_get()`).  A quieter consumer is the model loader's `ctx_key_comparator`, which breaks a tie between two buffer types that share a name by comparing their DEVICES' names — two devices with one name share a loader context, so every device's host tensors land in the first one's buffer.
3. **Name the device after `physical_device`, never after `i`.**  `info.devices[i].physical_device` is the HIP ordinal *within the visible set* — the numbering `HIP_VISIBLE_DEVICES` and `rocm-smi` use — and it equals `i` whenever one library serves the whole table, so a plain source build's names do not move (verified: the canonical single-library build still reads `ROCm0`/`ROCm1`/`ROCm2`).  A **virtual** device (`GGML_CUDA_DEVICES` emulation) shares its physical GPU with siblings, so it keeps the position-based name; a per-arch library plus virtual emulation is the one combination this rule does not make unique.
4. **A gate arm has to place two libraries that BOTH serve a device.**  The existing arms place the local library plus a FOREIGN arch's library, and the foreign one serves nothing (arm 3's non-vacuity check), so none could see this: `scripts/gate-arch-variants.sh` arm 6 places the local arch's library and a second VISIBLE architecture's library, then requires the listed names to be unique and each accepted by `-dev`.  Negative test: the same arm on the pre-fix libraries fails with `duplicate device name(s) 'ROCm0'`.
5. **An empty `HIP_VISIBLE_DEVICES` means NO devices, not all of them.**  `HIP_VISIBLE_DEVICES= cmd` makes ROCr report `ROCm error: no ROCm-capable device is detected`, so a gate that wants "every visible device" must use `env -u HIP_VISIBLE_DEVICES`.  Arm 5 of the same gate had the empty form, which made it read 0 devices and SKIP itself on every box since r401 — a vacuous arm found while writing arm 6.

Record: `archive/docs/patch-notes-history.md` (r382 block `0001`); `scripts/gate-arch-variants.sh` (arm 6); `CONTRIBUTORS.md` (issue #413, @julianlam); `WORKLOG.md` 261202.010; GitHub issue #413.

## r409 (2026-12-02, `WORKLOG.md` 261202.012) — an E8M0 scale has NO significand, so MXFP4's product is exact in bf16 too: the FP4 register-table dequant extends to MXFP4 bit-for-bit (r382 block `0006` → layer `0006`, contributor PR #395)

The r382 finding said an `E8M0 x E2M1` pair packed with `mmb_pack2_exact` "must keep the rounding pack", which read as a limit on MXFP4.  It is not one: an E8M0 block scale is a **pure power of two** (`ggml_cuda_e8m0_to_fp32(e) * 0.5`, i.e. `2^(e-128)`, with `e = 0` giving `2^-128` and `e = 255` `inf`), so it contributes **no** significand bits and the product carries only the E2M1 value's 2 — a wider exponent range, not a wider significand.  The r382 rule stands as stated ("a product that needs more than 8 significand bits must keep the rounding pack") and MXFP4 simply is not such a product.  Checked on gfx1201, gfx1100 and gfx1151:

1. The register LUT equals `kvalues_mxfp4` on all **16^4** nibble combinations.
2. `mmb_pack2_exact` equals `mmb_pack2` on all **256 E8M0 codes x 256 value pairs**, covering the edges — the fp32-**subnormal** products at `e = 0/1` (a bf16 subnormal is still exact because bf16 shares fp32's exponent field, so the truncation is the same bits) and `e = 255`, where `inf * 0` is the canonical NaN the rounding adds cannot move.
3. The whole 34-byte row (LUT + exact pack) equals the table-load + rounding form on 1 M random and edge-crafted rows.

End to end the two arms read mean KLD **0.000000 / 100.000 %**, same-seed text identical, no GPU faults.

**The reach is the mask, and RDNA4 is inert by construction.**  MXFP4 is in the non-RDNA4 weight-type set, so the change is **default-on** where it ships and invisible where the primary arch lives: gfx1151 pp512 2498..2611 -> 3135..3161 and pp2048 2527..2573 -> 3109..3141 (**+20..26 % / +22..23 %**), gfx1100 pp2048 7242..7244 -> 7458..7483 (+3.0..3.3 %), and on gfx1201 the default arm launches **0** MXFP4 MMB kernels (text and rates identical); forced there (`MMB_TYPES=mxfp4`), dense 6481..6590 -> **7487..7681** pp512 and routed (gpt-oss-20B) 5155..5222 -> **5790..5898** pp2048.  Two readings per arm are the range (`archive/work/mmb-mxfp4/bench/`).  Decode never reaches MMB (`mmb_min_t` = 512), so this is prefill-only.  **Do not read the forced RDNA4 row as a case for adding `mxfp4` to RDNA4's mask**: its dense tile still loses to the delivery's MMQ there (the contributor's 27B row: MMQ 1709 vs MMB 1509 after the change).

**Template value `WTYPE 20` is the old code, not a new weight format**, and `GGML_CUDA_MMB_FP4_PERM=0` selects it for MXFP4 exactly as it selects `WTYPE 19` for NVFP4 — one switch, both FP4 types, kept so the A/B arm needs no rebuild.  The only `WTYPE`-keyed decisions that had to learn about 20 are the two `wrow_bytes` chains, the `tile_gemm`/`tile_gemm_glu` dequant dispatch and the seven launch sites; the `load_regs` prefetch chain needs nothing (`WTYPE >= 6` is the no-prefetch arm, so 20 behaves like 14).

Record: `archive/docs/patch-notes-history.md` (r382 block `0006`); `DIAGNOSTIC.md` 10.3; `archive/work/mmb-mxfp4/`; contributor PR #395, `@briansp2020`.

## r410 (2026-12-02, issue #415, `WORKLOG.md` 261202.016) — `ggml_cuda_get_device()` answers a TABLE POSITION, never the runtime's ordinal: r401's filtered table made the two diverge, so every `info.devices[ggml_cuda_get_device()]` read past the table

`@julianlam`'s follow-up to issue #413: the device numbering was fixed at r408 and the next release aborted while
loading the main model on his eGPU, `ROCm error: invalid configuration argument` at `ggml-cuda.cu:154`, inside a
`mul_mat_vec_q` launch.  His box numbers the iGPU (gfx1103, unserved) 0 and the card 1.

1. **Two index spaces, and r401 is what pulled them apart.**  The HIP/CUDA *runtime* addresses devices by ORDINAL
   (`hipGetDevice`, `hipSetDevice`, `hipMemcpyPeerAsync`, `hipGetDeviceProperties`, ...).  Everything else in this
   backend indexes the device TABLE: `ctx->device`, `ggml_cuda_info().devices[i]`, a buffer type's `device`,
   `dev_ids[]`, every `int device` parameter.  Before r401 the table was the identity map (`device_count ==
   physical_device_count`, ordinal == position), so answering one for the other was invisible.  r401's per-arch
   filter renumbers the served devices, so on a box whose served device is not ordinal 0 the table has ONE entry
   and the ordinal names entry 1.
2. **The crash signature is a garbage table entry, not a bad kernel.**  `devices[1]` on a one-entry table is
   zero-initialised memory: `warp_size == 0` makes the block width `nwarps * warp_size == 0`, and HIP refuses a
   zero-width launch with `invalid configuration argument` before any arithmetic runs.  Reproduced here byte for
   byte (same `ggml-cuda.cu:154`, same `ggml_cuda_kernel_launch` frame) with `HIP_VISIBLE_DEVICES=1,0` on a box
   whose card is otherwise ordinal 0 — **the reproducer needs no mixed-arch build**, only an arch-filtered
   library (any build with `GGML_CUDA_DEVICE_ARCHES` set, which the canonical `~/bin/build-llama-rocm` sets from
   `GPU_TARGETS=gfx1201`) and a visibility order that puts an unserved device first.
3. **The translation belongs in the two accessors, not at the 90 call sites.**  `ggml_cuda_get_device()` now maps
   the runtime ordinal through `info.physical_to_device[]` (built once in `ggml_cuda_init()`; `-1` = not served)
   and returns a table position; `ggml_cuda_get_physical_device()` is the inverse and already existed.
   `ggml_cuda_set_device()` remains the one call that translates on the way out.  One library serving the whole
   visible set maps every ordinal to itself, so a plain source build and every pre-r401 image are unchanged —
   measured: 4B Q8_0 `6e7ad68862c7`, gpt-oss-20B MXFP4 `5018630253fc`, gpt-oss-20B `-ncmoe 20` `5018630253fc`,
   byte-identical across `HIP_VISIBLE_DEVICES=0` and `=1,0`.
4. **The same confusion had ten more sites, and each one is a wrong-DEVICE bug, not a crash.**  Anything that fed
   a table position to a runtime call: `device_guard` in the expert cache (constructed with `t.device` — table
   position — and calling `cudaSetDevice` directly, so on a filtered table it made the *other* GPU current while
   the code allocated and launched for the served one), `mmb_cfg_for_device` (resolved the arch-config row with
   the wrong GPU current), `moe_cache_shared_pool_device`, the cache self-test, the p2p enable loop, the
   copy-engine `cdev()` lambdas and peer enable, `ncclCommInitAll`, `ggml_cuda_ar_pipeline_init`'s hip calls,
   `cudaMemAdvise`, `wddm_luid`.  All translated.  On an identity table the translation is a no-op, so this is
   provable on a homogeneous box.
5. **A gate arm has to run a DECODE with the served device at a nonzero ordinal.**  Arms 1-6 of
   `scripts/gate-arch-variants.sh` all run at ordinal 0, where an ordinal and a position agree — which is why a
   fully green ladder shipped this for nine releases.  Arm 7 `offset-table` re-exposes the box with an unserved
   device FIRST and requires one device named `ROCm1`, a COMPLETED decode and the same text hash.  The pre-fix
   library fails it with the reporter's abort.
6. **An ordinal this library does not serve is answered with table entry 0 plus a once-only warning.**  Each
   variant library owns its own ordinal set, so another library in the process can be the one that made its
   device current; there is no entry to name it and an out-of-range index is strictly worse.

Record: `scripts/gate-arch-variants.sh` (arm 7); `archive/docs/patch-notes-history.md` (r382 blocks `0001`/`0002`/`0006`/`0008`); `CONTRIBUTORS.md` (issue #415, @julianlam); `WORKLOG.md` 261202.016; GitHub issue #415.

## r411 (2026-12-02, `WORKLOG.md` 261202.017, contributor PR #396) — gemma4's decode graph has THREE shapes a generic matcher mis-reads, and the norm-chain fusion's aliasing rule is its own, load-bearing contract

The gemma4 decode graph differs from the families the fusion extension was built on in three ways, and two of them are
what the r410 matchers exist for.  All measured on the r409 tree (`81a22ceb7`), gfx1201 unless stated.

1. **A plain `RMS_NORM` (no weight MUL) sits between the Q chain and the K chain on EVERY gemma4 layer** — the V norm:
   `MUL_MAT Vcur → RESHAPE → RMS_NORM Vcur_normed → MUL_MAT Kcur → RESHAPE → RMS_NORM MUL ROPE VIEW SET_ROWS`.
   `ggml_cuda_qk_pair_k_at()` and the `graph_optimize` QK rotation both stopped at the first `RMS_NORM` in the window,
   so the pair armed on **0 of 30** layers and the V projection could not row-concat with Q.  The census is the proof,
   not the text: `GGML_CUDA_QK_PAIR_CENSUS=1` reads 30 arms by default, **0** with the extension off, and 4–5 with
   `skip_plain=1` when `GGML_CUDA_QK_ROTATE=0` (the matcher's own half, reachable without the rotation because the
   rotation has already moved the plain norm when it is on).
2. **The FFN tail is `RMS_NORM MUL → RMS_NORM MUL ADD → RMS_NORM MUL ADD → MUL`, four launches**, and the per-op
   matchers each claim one of the first three.  One launch replays all three exactly (`rms_norm3_f32<1024>`: the scalar
   wide form of `rms_norm_f32`, same block size/per-thread column order/`block_reduce`/expressions, with `y1`/`y2`
   behind an empty `asm` so the compiler contracts as the separate launches do).  The matcher must sit **ahead** of the
   verify band's `ADD+RMS_NORM→q8_1` arm, which would otherwise take the chain's last residual ADD: measured under
   `draft-mtp` the combined change is **+5–6 %** there, i.e. the placement is right, not a theory.
3. **The fused kernel may write over its first norm's input, and on gemma4 it always does.**  The output (`l_out-N`)
   takes the memory of the first `RMS_NORM`'s input in **every** graph (30/30, all ubatch widths), so the general
   `ggml_cuda_check_fusion_memory_ranges()` rule (refuse any overlap) makes the matcher dead code: this fusion needs
   its own rule — `dst` may BE `a` (single row) or `a`/`b` exactly (any rows), may be `r` exactly but never partly, and
   never the weights or the scale.  It is safe because every read of `a`/`b`/`r` finishes before the first write (a
   `block_reduce` + `__syncthreads` between them) and each block owns its row.  A re-base that "simplifies" this to
   the general checker silently disables the fusion (no gate fails, no text moves).
4. **Upstream moved the MoE per-expert down scale onto the matmul operand, so a graph-shape matcher for it is dead
   code.**  gemma4's `ffn_down_exps_s` used to reach the weighted reduction as `RESHAPE → REPEAT → GET_ROWS(ids)`;
   since upstream `a38695013` the scale is a `MUL_MAT_ID` **src scale**, and the r409 fold already reads it
   (`MWR FOLD … (weight scale: per-expert)` on all 30 layers) with the graph reading `MUL_MAT_ID → MUL`.  The
   contributor's r380-based matcher for the REPEAT form was dropped for this reason — and its skip path was also
   wrong (it returned one node where `REPEAT` + `GET_ROWS` needs two, so `GET_ROWS` still launched over a buffer the
   skipped `REPEAT` never wrote).
5. **The two-direction dependency check the rotation now owes.**  Moving projections (and now the plain V norm) in
   front of the Q chain is only safe if no Q-chain node reads one of them; the existing code checked that no moved node
   reads a Q node, and r410 adds the reverse.  Unreachable on gemma4, checked rather than assumed.

Measured: tg128 **+12.1 %** gfx1201 (3-device `-sm layer`, gemma4-26B-A4B Q8_0, rotated order), **+5.3 %** gfx1100,
+5–6 % under `draft-mtp`, neutral on gfx1151; kernel dispatches 33,376 → 27,997 on the 6-token + 64-decode-token arm;
same-seed text identical on five models and four configurations, `llama-perplexity` identical to every printed digit,
prefill-logit KLD **0.000000 / 100.000 %** on both `-sm layer` and `-sm tensor`.

Record: `scripts/gate-gemma4-decode-fusions.sh` (MANIFESTS gate 52); `benchmarks/2026-12-02-gemma4-decode-fusions.md`;
`DIAGNOSTIC.md` §39; `GREEDY-PURITY.md` §116; `patches/README.md` block `0011`; `WORKLOG.md` 261202.017;
`CONTRIBUTORS.md` (@briansp2020, PR #396).
## r412 (2026-12-02, `WORKLOG.md` 261202.018, contributor PR #414) — a re-base rule ported for the engine the delivery does NOT run is a defect: the moved-out cell keeps its recurrent rollback bound

1. **Upstream's `rs_max = 0` is the complement of a copy the delivery does not do.**  `find_slot()` re-orders a
   ubatch's cells into `[min, min + n_seqs)`; a state that is displaced out of that range becomes one of the ubatch's
   *extra states*.  Upstream `d35dc4d9e` (#31669) drops that cell's rollback bound (`src_cell.rs_max = 0`) because its
   snapshot form copies **only the final state** of an extra state.  The delivery's `build_rs` does more:
   `s_copy_extra` (block `0012`, a delivery addition — upstream #29856's input of that name was a row-id view and is
   gone) relocates the extra states' snapshot planes 1..`n_rs_seq` together with their final state, **before** the
   ubatch writes its own snapshots.  Planes are keyed `plane*size + src0`, and `src0` after the move is the cell the
   next ubatch reads, so the relocated planes are exactly the rows a later rollback looks up.  The bound is therefore
   still valid, and dropping it only refuses legal rollbacks.
2. **It entered at r400, with the `A079` port of the replay engine, and it was that live engine's rule that broke.**
   The r400 re-base carried upstream #31669 as a *union* (`wip/upstream-rebase-261130/LEDGER.md` row 2, decision
   D102): the replay engine shipped compiled and off (`LLAMA_RS_REPLAY`, deleted at r417), the snapshot engine was
   the default.  The `rs_max = 0` half is only correct for the engine that was off.  This is the r383 rule-13 class —
   a mechanism the delivery *replaced* must be A/B'd against the delivery's own mechanism, not against upstream's.
   **r417 correction:** the GDN family has no snapshot planes at all any more (it replays, `TODO` #401), so this rule
   now governs the **SSM** snapshot form only (`ggml_ssm_scan(..., K)`, mamba/nemotron-h/dsv4/lfm/inkling2/plamo2),
   and the `LLAMA_RS_MOVED_OUT_ROLLBACK` switch survives for exactly that form (`DIAGNOSTIC.md` §35).
3. **The two symptoms, and neither is what the r402 diagnosis said.**  `test-recurrent-state-depth` Phase C
   ("snapshots of a moved cell") failed **every** arm with `ok_plain=1 ok_moved=0`, which reads like "the cell does
   not move" (TODO #415's r402 reading) and is actually `seq_rm()` refusing the rollback: instrumenting `find_slot`
   shows the move and then the refusal with `rs_max 0`.  The user-facing half is a speculative **server abort** —
   `common_context_seq_rm`'s `failed to remove sequence N with p0=…, p1=-1` (`GGML_ABORT`) — when several slots share
   a batch that `split_equal` cuts into ubatches and a later ubatch moves a slot whose short draft (<= `n_rs_seq`, so
   no checkpoint) is then rejected.
4. **Measured at r412** (gfx1201, ROCm 10.2, `Qwen3.5-4B-Q8_0`, `LLAMA_RS_MOVED_OUT_ROLLBACK=0` as the control, one
   binary): CPU Phase C **15/15 arms fail -> 0** (31/31 overall); 1 GPU Phase C **0/4 -> 4/4** with Phase A's 64-line
   failure set **identical** in both arms (the known `n_rs_seq >= 8` numeric band, not this change); 3-GPU
   `-sm tensor` Phase C **0/4 -> 4/4** (79 -> 64 failures), i.e. the relocation holds across a split graph.  The
   server arm: 4 slots, `--kv-unified`, 27B UD-Q4_K_XL + DFlash2, `--spec-type ngram-mod,draft-dflash`, 16 prompts at
   8 in flight — abort at round 3 with `0` (`p0=527`), **4 rounds / 64 requests clean** at the default.  The census is
   `LLAMA_RS_ROLLBACK_DEBUG=1`'s `RSMOVE` line (30 on the CPU test arm).
5. **The rule that outlives the fix.**  The bound and the relocation are one contract: a future re-base that drops
   `s_copy_extra` (or ports a snapshot-form rule from upstream) must take `rs_max = 0` with it, and any such port owes
   `test-recurrent-state-depth` Phase C on CPU **and** a multi-device `-sm tensor` arm before it lands.  Neither
   `llama-cli` nor the coherence gate ever rolls back, so both are blind to this class.

Record: `scripts/check-offline-tests.sh` (gate 49, the CPU arm); `DIAGNOSTIC.md` §35; `patches/README.md` block
`0012`; `WORKLOG.md` 261202.018; `CONTRIBUTORS.md` (@overdoingism, PR #414).
## r413 (2026-12-03, `WORKLOG.md` 261203.001, contributor PR #397) — the grid-stall pad is a gfx1201 workaround and was paying a tail round on every other HIP arch

1. **The stall is measured on gfx1201 only; the pad was HIP-wide.**  `ggml_cuda_grid_stall_pad()` exists for the
   gfx1201 dispatch stall (ROCm/legacy-rocm-build#6689, ROCm/TheRock#8634: a block count that is a multiple of 256,
   or a work-item count that is a multiple of 65536, waits ~6-11 us).  Its switch was `getenv() == nullptr ||
   atoi != 0`, i.e. **on for every HIP arch**, and `archive/work/rdna4-grid-stall-pad/` recorded that limit: RDNA3
   was never measured, and the assumed cost elsewhere was "one empty block".
2. **On gfx1100 the empty block is a tail round, and it is measurable at both levels.**  Same build, r412 tree,
   `GGML_CUDA_GRID_STALL_PAD=1` vs `0`, three rotated rounds: gemma-4-26B-A4B-QAT UD-Q4_K_XL tg128
   **167.82/169.50/169.51 -> 170.76/170.91/170.59** (+0.7-1.0 %), Qwen3.8-27B NVFP4-Q8_0 tg128
   **37.075/37.046/37.053 -> 37.257/37.132/37.307** (+0.5 %), pp512 flat.  `rocprofv3` names the mechanism: a
   196608-block single-warp `mul_mat_vec_q_ksplit` launch runs **18.62 us** unpadded against **20.95 us** padded
   (+2.33 us x 175 launches in a 13-token run, which is the ~0.5 % the end-to-end arm reads).
3. **gfx1151 is neutral, so the "unmeasured RDNA3.5" gap is closed in the other direction.**  gemma-4-12B Q8_0
   tg128 15.7768/15.7749/15.7707 (pad) vs 15.7724/15.7752/15.7705 (off) and 27B NVFP4 11.2953/11.2991/11.2971 vs
   11.2973/11.3005/11.2975: no difference, and no stall observed to lose.  So "RDNA4 only" is a measured default and
   not a guess, and `=1` remains the way to force the workaround on any box whose stall is not RDNA4.
4. **The default is RDNA4 only, and the arch test sits AFTER the shape test.**  Unset pads on
   `GGML_CUDA_CC_IS_RDNA4`; `=1` forces every HIP arch (the pre-r413 default, and the A/B arm); `=0` is off
   everywhere.  A launch that never pads reads no device, and the gfx1201 behaviour is unchanged by construction —
   verified with an old-vs-new binary A/B (27B tg128 20.583/20.586/20.599 against 20.573/20.583/20.580), the
   coherence anchor `1c5d32ac537d`, and gate 23.
5. **A forced-switch gate cannot see its own default.**  Every arm of `gate-grid-stall-pad.sh` passed `=1`/`=0`, so
   a default that silently went HIP-wide again (or went off on RDNA4) would have left the gate green.  Its new
   **B0** arm runs the switch UNSET, reads the arch from the run's own probe log (the *selected* device, so
   `HIP_VISIBLE_DEVICES` is honoured where a bare `rocminfo` lists every agent) and asserts the census both ways;
   that is also what makes the gate runnable on a gfx1100/gfx1151 box.  The rule for a bit-identical default
   change: pin the DEFAULT in the same gate, never only the forced arms.

Record: `scripts/gate-grid-stall-pad.sh` (MANIFESTS gate 23, the B0 arm); `benchmarks/2026-12-03-grid-pad-arch-default.md`;
`DIAGNOSTIC.md` §7.4; `patches/README.md` block `0001`; `WORKLOG.md` 261203.001; `CONTRIBUTORS.md`
(@briansp2020, PR #397).

## r414 (2026-12-03, found assessing PR #417, `WORKLOG.md` 261203.003) — a graph-lived pool block reserved inside a caller that holds PLAIN pool blocks is a guaranteed out-of-order free; TODO #298's rule is scoped to its own function and cannot see a caller's

1. **The invariant.**  The device pool is a LIFO (`ggml_cuda_pool_vmm::free` asserts `ptr == pool_addr +
   pool_used`) and `pool_stack` entries are GRAPH-LIVED, so a `bf16_src1_cache_put()` block is freed at graph end.
   A plain `ggml_cuda_pool_alloc` that was allocated BEFORE it is freed EARLIER, i.e. below a live block →
   `pool free OUT OF ORDER` → `GGML_ASSERT` abort.  The reservation rule added for `TODO` #298 ("reserve the
   block before any plain pool allocation **in this scope**") only orders the block against the temporaries of
   `ggml_cuda_mul_mat_cublas_impl`; a *caller* holding its own plain blocks is invisible to it.
2. **Where it bites.**  `ggml_cuda_mul_mat_id`'s sort/scatter fallback holds three plain pool allocations
   (`ids_buf_dev`, `src1_sorted`, `dst_sorted`) across a `ggml_cuda_mul_mat()` call, and it is the only scope in
   the backend that does (every `ggml_cuda_pool_alloc<` in `ggml-cuda.cu` was enumerated).  It is reached
   whenever `compute_type` is BF16 *with a src0 that needs its own conversion* — an F8_E4M3/NVFP4 expert table at
   BF16 compute, an F16 src0 under `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, or a `prefer_fp32_acc` device.  A BF16
   *weight* does NOT trip it (`src0->type == compute_type`, so no `src0_alloc`), which is why it stayed hidden.
3. **It was already live in the delivery; the switch is the documented arm.**  r413 aborts on
   `test-backend-ops -o MUL_MAT_ID -p f8_e4m3` under `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` (the env arm the TODO
   #298 comment itself names), 78/78; `GGML_CUDA_BF16_SRC1_CACHE=0` clears it, which is what identifies the cache
   as the block.  It is **VMM-only** (`GGML_HIP_NO_VMM:BOOL=OFF` is the default; the legacy pool tolerates an
   arbitrary free order), so a non-VMM build cannot see it — that is the likely reason it survived the reported
   measurements of the arm that exposed it.
4. **The fix is one line at the END of the fallback**, not at the start and not in `bf16_src1_cache_put`:
   `ctx.bf16_src1_cache_clear()` while the block is still the newest live one, so the pop is LIFO-correct and the
   three destructors then unwind.  Clearing at the START is not enough (the loop's matmul re-reserves it above
   them).  r414: `test-backend-ops -o MUL_MAT_ID` 1097/1097 and `-p f8_e4m3` 78/78, both by default and under the
   `bf16` override; text is unchanged everywhere the fallback is not reached (Inkling-2 Q8_0 at 15 K, NVFP4 27B,
   Qwen3.5-4B; prefill-logit KLD −0.000000 / 100.000 %).
5. **The class, generalized.**  Any future graph-lived `pool_stack` reservation made from a function whose caller
   may hold plain pool blocks owes either a clear at that caller's exit or a plain-allocation-free scope.  The
   instrument is `GGML_CUDA_POOL_TRACE=1` (it prints both blocks and the allocation stacks) plus the gate's new D
   arm; `GGML_CUDA_POOL_STACK_CENSUS=1` shows the retention side of the same LIFO, which is what issue #290 was.
6. **The arm has teeth on gfx1201 only, and says so.**  Measured 2026-12-03 with the binaries proven distinct
   (the built `libggml-hip.so` sha256 differs between the two trees on the same box): the pre-fix r413 build
   **aborts** on gfx1201 and reads **78/78 on gfx1100 and gfx1151**, where the F8_E4M3 slice never reaches
   cuBLAS at that shape (`ggml_cuda_should_use_mmq` declines `F8_E4M3` on every arch, so the remaining
   predicates decide it).  A pass there is not evidence, so section D reads the box's arch from
   `llama-cli --list-devices` (which honours `HIP_VISIBLE_DEVICES`) and prints **SKIP** instead of a pass — the
   rule that a gate must never pass silently on an arm it cannot reach, applied to the arm itself.

Record: `scripts/gate-hc-base-copy.sh` (section D, negative-tested on r413; MANIFESTS gates 21 / `gate-hc-base-copy.sh`);
`patches/README.md` block `0001`; `WORKLOG.md` 261203.003.

## r416 (2026-12-03, `TODO` #406 closed) — a kernel-selection predicate that a FUSION reads must model every arm of the dispatch, and a "wrong kernel" verdict is only as good as that audit

1. **The fact.**  Upstream's few-row WMMA MMQ kernel (`8d19519d4`, #32224) was recorded as **wrong on RDNA4**
   (`r386-wip`, D112) because the arm turned a delivery-validated Q4_K model's greedy text from
   `9d322259ff60` (91 chars) into degenerate output (`cadd3ed4f61d`, 21 chars) while `MUL_MAT` read
   **2876/2876**.  The kernel and its RDNA4 fragment layout are **correct**: with the predicates below fixed,
   `test-backend-ops -o MUL_MAT` reads **2936/2936** with the arm forced on for all four quant types on
   **gfx1201 and gfx1100**, and the same greedy text is coherent again.  The defect was this delivery:
   `ggml_cuda_should_fuse_mul_mat_vec_q()` (`mmvq.cu`) carried the few-row guard for `MUL_MAT_ID` **only**, and
   `ggml_cuda_mul_mat_takes_mmq()` (`ggml-cuda.cu`) had no few-row term at all, so the folds they gate
   (the GLU / gate / pair epilogues, the verify-band pre-filled Q8_1, and the dense SWIGLU → MMQ down
   projection) elided a **src1 producer** that `ggml_cuda_mul_mat_q_few()` then loads from memory instead of
   computing.  An op case has no fused producer, which is why 2876 cases and a launch census could not see it.
2. **The rule.**  `ggml_cuda_mul_mat()`'s arm order is `mmb → mmvf → mmf → few-row → mmvq → mmq → fp8 →
   cublas`, and a predicate that answers *"which kernel will serve this node"* for a fold must reproduce that
   order **including the few-row arm**.  There are exactly three such predicates (`should_fuse_mul_mat_vec_q`,
   `mul_mat_takes_mmq`, `should_fuse_mul_mat_q`); the third already had the dense guard, the first two did not.
   When a fold elides a producer, an incomplete predicate is not a tuning error, it is an unwritten tensor:
   the op matrix stays green and the *run* degenerates.
3. **Why only RDNA4 (and RDNA3_0), and why a per-type bisect is the fast instrument.**  The overlap needs an
   MMVQ-level fold at the *same* width as the few-row window: the dense folds require `dst->ne[1] == 1`
   except on the delivery's **verify band**, which is `RDNA4 || RDNA3_0` only.  RDNA3_5 is outside that list,
   so gfx1151 never overlapped and its anchor never moved.  On gfx1201 a temporary per-type mask localised it
   in four runs: **q5_K alone** reproduced the degenerate hash, IQ4_NL alone did not, and the two predicate
   fixes were each confirmed by the switch that names them (`GGML_CUDA_FUSE_SWIGLU_MMQ=0` was *not* enough,
   which is what ruled the MMQ-side fold out as the only cause).
4. **The arm is still not shipped on RDNA4/RDNA3_0, for a measured reason.**  Against the *delivery's* MMVQ,
   upstream's RDNA4/RDNA3_0 window loses where it starts and only wins at its top: **1.07-1.54x slower** at
   n = 3..4, **0.43-0.80x** at n = 8, level at n = 9..16 (the 16-column form computes all 16 columns where
   MMQ does 9..16 adaptively).  Upstream's minima assume upstream's MMVQ.  So the restriction now reads
   "measured, not unknown" — and the *policy* reason above it is unchanged: the arm is a width-dependent
   kernel family inside the decode/verify band, i.e. an exception to `GREEDY-PURITY.md` invariant 1 that D112
   accepted for the arch it was tuned on only (`DIAGNOSTIC.md` §34); **r531 removed the exception and deleted the
   RDNA WMMA arm outright** (`INVARIANTS.md` r531).
5. **The instrument the row owed.**  The op matrix now carries the model's own shape space (60 `MUL_MAT` cases:
   4 types × n = {3, 4, 8, 9, 16} × the 27B `m`/`k` shapes), in both the eval and the perf list, so the
   *shapes* half of `r386-wip` is closed.  The elision half cannot be reached by an op case at all: it needs
   the arm forced on (`GGML_CUDA_MMQ_FEW_WMMA=1`) **and** a same-seed text arm on a K-quant model.  Both.

Record: `benchmarks/2026-12-03-r406-few-row-wmma.md`; `patches/README.md` blocks `0001`/`0003`/`0007`;
`WORKLOG.md` 261203.005.
## r417 (2026-12-03, `WORKLOG.md` 261203.007, `TODO` #401) — the GDN rollback engine is upstream's replay, and the snapshot form is deleted rather than left beside it

1. **The port's verdict, measured on the delivery's own shapes** (gfx1201, ROCm 10.2, Qwen3.8-27B Q8_0, `-sm tensor`
   `-ts 1,2,2`, `draft-mtp n4`, both engines selectable in the same binary via `LLAMA_RS_REPLAY` **before** the
   deletion): recurrent state **748.1 -> 166.6 MiB** at `n_rs_seq = 4` (4.5x; the snapshot form kept
   `1 + n_rs_seq` state planes and the replay form keeps one plus the pending columns), prefill `pp2048`
   **1219-1227 -> 1204-1208 t/s** (-1.4 %), decode at parity on a forced-depth pure decode (`tg128` 20.12 vs 20.05
   t/s), and end-to-end speculator decode **+19..+26 %** (48.9 vs 39.4 / 76.5 vs 60.8 / 79.2 vs 66.8 t/s at 1/2/3
   GPUs).  The end-to-end number is an accept-rate effect as much as an engine effect (the engines' state arithmetic
   differs, so their drafts and accept rates differ); the per-token comparison is the forced-depth decode, which is
   parity.  The **-1.4 % prefill is the port's cost**: the delivery's fused GDN conv step (`gdn_conv_direct_kernel`,
   ~106 ms/run) matches the *snapshot* graph's `[window | x]` concat and not the replay graph's
   `[window | pending]` row, so a replay prefill runs `ssm_conv` + `concat` + `transpose` (~232 ms/run) instead.
   Closing it needs a replay-layout arm in that matcher, which is a kernel campaign of its own.
2. **What made replay usable was three fixes to the delivery's own integration, not the engine.**  (a) The chunked
   GDN prefill refused every replay op (`if (chunked_on && src_pend == nullptr)`), which cost **6 % prefill**;
   `gated_delta_net.cu` now runs the pending loop first with `n_tokens = 0` + `keep = true` into the state output and
   then chunks from that state in place (`state_in == state_out`, the same in-place contract the snapshot tail
   already used), worth +4 %.  (b) `store_inputs()` stored the pending k/v/g/b of *every* ubatch, including the
   ones `find_slot()` gives `rs_pend = 0` (a 1-token decode, a prefill wider than `n_pend`) — nothing may replay
   those, and the four copies per layer cost ~**19 % of end-to-end decode** once the fused-cpy path stops covering
   them; it is now gated on the same rule as `find_slot()` (`rs_replay_keep`).  (c) The conv input is built as a
   window transpose + a dim-0 concat with the new tokens' transpose as src1, instead of materialising a full-size
   transpose of `[channels, n_conv + n_tokens]`.
3. **The chunked GDN kernel's accuracy contract does not survive a replayed state as an op oracle.**  The delivery's
   own `test-backend-ops` chunked-replay cases (65/257/513/2048/4097 tokens) read `ERR 2.2e-6 .. 1.4e-5` against the
   fp32 oracle once the bf16/WMMA arm serves them, where the fp32 chunked arm reads exact; they are bounded by the
   kernel's own documented near-lossless accuracy (1e-4, ROCm + `head_size == 128` + `n_tokens > 16` + `!keep`) and
   the kernel is gated by the prefill-logit KLD gate + same-seed text, as every plain chunked case already was.
   `GATED_DELTA_NET` is **114/114** with that bound, and `GGML_CUDA_GDN_CHUNKED=0` reads 114/114 without it.
4. **`n_rs_batch` was three things and only one of them was removable.**  It was the snapshot form's rollback bound
   (deleted with the form), the *slab's* narrow-reserve width (`llama_context::verify_batch_width()`, now
   `n_rs_seq + 1`), and the QSA decode band's floor in `qwen4exp` (now `n_rs_seq + 1`).  `n_rs_batch` is gone from
   `llama_context_params`, `llama_cparams`, the memory-module constructors and the op (`ggml_gated_delta_net(..., K)`
   and `ggml_gated_delta_net_ext(..., keep)` are upstream's shapes again).
5. **The SSM snapshot form is NOT the deleted engine and stays.**  `ggml_ssm_scan(..., K)` (`mamba-base.cpp`,
   mamba/nemotron-h/dsv4/lfm/inkling2/plamo2) still writes `K = n_rs_seq + 1` states, so
   `llama_memory_recurrent` keeps its `1 + n_rs_seq` planes, `rs_idx`, `rs_max`, `s_copy_extra` and
   `LLAMA_RS_MOVED_OUT_ROLLBACK` for the `!rs_replay` case.  Deleting those with the GDN form would have broken
   rollback on six architectures the delivery does not validate but must not injure.
6. **`test-recurrent-state-depth` Phase A fails at `n_rs_seq >= 8` on r416 and on r417, in both engines** (64
   failures, byte-identical line sets) — a pre-existing numeric band, not this change; Phase B (a batch wider than
   the pending capacity must refuse every rollback) and Phase C (a moved cell) pass.  Do not credit or blame a
   rollback change for that set.
7. **A rollback shape's text is engine-specific.**  The port changes the delivery's own greedy text on a speculator
   arm (different state arithmetic); that is expected, and the text oracles for this class are within-engine
   (`GREEDY-PURITY.md` invariant 1: W = 1..8 must hash the same inside one engine).

Record: `patches/README.md` blocks `0012`/`0016`; `DIAGNOSTIC.md` §35; `TODO` #401 (closed); `WORKLOG.md` 261203.007.

## r417 (cont.) (2026-12-03, `WORKLOG.md` 261203.008, `TODO` #423 closed) — arming a rollback depth moved the model's own logits, because the replay conv path read the cache row it was about to store into

1. **The defect was the arming boundary, not the replay engine.**  `n_rs_seq = 0 -> 1` moved row-0 logits by up to
   6.40 (flat) / 3.81 (boundary) while depths 1..7 were bit-identical and the unarmed arm was pure at worst 0.  present on r416 (snapshot engine) with byte-identical numbers, so it is engine-independent and predates the port.
   Gate 10's r282 record reads PASS, so the introduction point lies between r282 and r416 and is NOT bisected.
2. **`build_rs`'s from-cache form returns a LIVE view of the cache row** and its declaration states the contract:
   *"expand every reader of the returned tensor before the store into s"*.  A builder that returns before its reader
   is built (the replay conv path returns `conv_input`; the caller builds the conv) cannot honour it and must pass
   `gathered = true`.  The unarmed conv path is safe **by construction** (its store's source is `conv_input`, so the
   store depends on the window materialisation); the replay path's `n_from_w == 0` fast path (a committed prefill,
   `n_seq_tokens >= n_conv`) made the store's source a bare view of `x` and removed that dependency.
3. **`keep` hides it.**  A `keep=true` ubatch stores `[old_window | x]`, so columns `0..n_conv-1` still hold the old
   window and the aliased read is correct; a committed ubatch stores the last `n_conv` columns of `x` and the conv
   convolves its own output window.  A 1- or 2-token prefill takes the concat branch (which depends on the window
   gather) and is pure, which is why the signature read as a `0 vs >= 1` boundary with no depth dependence.
4. **The conv-fusion family was innocent** and must not be blamed when this signature appears: `disabled` and default
   arms move no hash (`GGML_CUDA_DISABLE_CONV_FUSION=1` in both arms), i.e. `gdn_conv_direct_kernel` == the generic
   `ssm_conv_*` chain bit for bit.  The kernel census still NAMES the divergence (the armed arm runs
   `ssm_conv_long_token_f32` + `concat_transposed_src1_dim0` + `cpy_scalar_transpose` where the unarmed runs the fused
   conv, and the GDN instantiation differs) — a census shows *which code ran*, not *what was wrong*.
5. **The fix is one file and it moves no reference:** `src/models/delta-net-base.cpp` (block `0012`), `gathered` for
   the built history and `ggml_cont` for a caller-supplied one.  The `plain` text of every gate is **unchanged**
   (`02c3e328c0ca`, `90476b7aec22`) — the armed arms moved onto the unarmed reference, not the reverse.
6. **It reproduces and is fixed on gfx1100 too** (`RS=from_w` FAIL without the fix, PASS worst 0 with it), and the
   op/rollback oracles are unchanged there (112/112, the same Phase-A band boundary at `n_rs_seq >= 8`, 80 failures
   vs gfx1201's 64 — the count is arch numerics, the *boundary* is the contract).
7. **gfx1151 does not fail this defect and does not show the fix** — because it fails the UNARMED probe first:
   `RS=0` reads `W=1..6` against `W=7..8` (worst 1.011), byte-identical on the r415 tree.  That is a separate,
   pre-existing width dependence (`TODO` #424), and it means the `n_max <= 7` byte-identical guarantee does **not**
   hold on gfx1151 today.  Do not read a gfx1151 draft-vs-plain text difference as an arming-boundary regression:
   check `RS=0` first.
8. **A flaky REQUIRED offline test is a coin-flip release.**  `test-llama-context` failed once inside
   `check-offline-tests.sh`'s parallel model walk (4 models x 4 threads) and then passed 9/9 standalone on the same
   binary — it is not related to this change and it is recorded as `TODO` #425.  Gate 49's only *expected* failure is
   `test-quant-type-selection` (`TODO` #414, pre-existing and deliberately unregenerated).

Record: this entry; `GREEDY-PURITY.md` §117; `WORKLOG.md` 261203.008; `patches/README.md` block `0012`;
`TODO` #423 (closed), #424, #425; `archive/work/gdn-arming-boundary/README.md`.

## r418 (2026-12-03, `WORKLOG.md` 261203.010, `TODO` #402 retired) — the r383 Vulkan GDN `K`-snapshot gate was vacuous: this backend serves every snapshot arm, and the gate's own deletion left a dead call that a build option would have hit

1. **The premise was a mis-read of the CHUNKED path.**  `gated_delta_net.comp` writes every snapshot slot
   (`if (K > 1u) { target_slot = n_tokens - 1 - t; … }` — slot 0 is the final state, most-recent-first), and that
   block is byte-identical to `origin/master`'s; the only kernels that write ONE state are `gated_delta_net_cm*.comp`,
   which the launcher reaches only with `K == 1` (`use_cm` requires it).  So `ggml-vulkan` never needed the refusal the
   delivery added at r383 (block `0000`), and upstream has no such gate.
2. **Measured on gfx1201 / radv (Mesa 26.2.7), `test-backend-ops -o GATED_DELTA_NET`:** with the gate the backend
   reads 110 arms PASS and **6 `K > 1` arms `not supported`**; with the gate deleted **116/116 PASS, 0 refused**.  The
   arms compare against the CPU backend's result, so this is the "same as the CPU path" evidence the row asked for, at
   the only level where a `K > 1` op exists now.
3. **No delivery path needed it.**  Since r417 (`TODO` #401) `src/models/delta-net-base.cpp` emits only
   `ggml_gated_delta_net(..., K=1)` and the `_ext` replay form; the remaining `K > 1` producers are upstream's
   deprecated public API and `test-backend-ops`.  A gate that refuses what the backend serves is not correctness
   insurance, it is a silent CPU placement handed to upstream's callers.
4. **The live rollback path is answer-neutral on Vulkan, and on the CPU too.**  qwen35 4B Q8_0 (the `qwen35` GDN
   arch), `GGML_FORCE_N_RS_SEQ=4 -ub 8`, `prompts/reasoning.txt`, `-n 64 --seed 42 --temp 0`:
   `n_rs_seq` 0 and 4 give the SAME text on each backend (CPU `7ef955c399b4` twice, Vulkan `a4ad78ebf0c0` twice),
   with `rs_replay = true` in the `-lv 4` log.  CPU vs Vulkan share the first 724 of ~800 chars and then pick a
   different word for the same phrase ("Mon-Fri" vs "Monday to Friday") — the r400/#412 spread class, not the replay
   decision, and NOT evidence about this change.
5. **A re-cut that deletes content owes a decision row.**  Gate 38 flags blocks `0010`/`0012` as SHRUNK on
   `ggml-vulkan/ggml-vulkan.cpp`: the gate's comment was their only content in that file.  Two rows in
   `patches/FILE-SET-RETIREMENTS.tsv` record that the file stays in the set through `0000`; with them
   `validate-set.sh` reads 0 unexplained.
6. **The r417 snapshot-engine deletion left a build break behind a default-OFF option.**
   `ggml-vulkan-debug.cpp`'s GDN cloner still called `ggml_gated_delta_net_ext(…, op_params[3], keep)` (13 args to a
   12-arg function) and `ggml_gated_delta_net(…, K, op_params[3])` (9 to 8), i.e. the deleted `n_rs_batch` op param.
   Nothing compiles that file unless `GGML_VULKAN_CHECK_RESULTS=ON`, so the break was invisible; r418 fixes the calls
   and the comment, and the fix is compile-verified with that option ON (the pre-fix file fails at both lines with
   "no matching function for call").
7. **This is a cross-backend PREDICATE fix, not a Vulkan feature and not a ROCm change.**  The two edited files are
   unreachable from a HIP build, so no ROCm kernel, dispatch or default moves: the owed tail is the whole set's build
   at the tip, `validate-set.sh`, the optional re-cut's `gate-optional-build.sh` + `gate-mixed-kv.sh`, and
   `check-gpu-faults.sh` — which is what was run.  Do not read "the delivery validates Vulkan" into it: the box's own
   `test-backend-ops` run is the measurement, not a per-release gate (a gate most boxes cannot run is the vacuous-gate
   mistake this entry is about).

Record: this entry; `WORKLOG.md` 261203.010; `patches/README.md` block `0000`; `patches/FILE-SET-RETIREMENTS.tsv`
(`v18-81a22ceb7-r417` → `0010`/`0012`); `wip/upstream-rebase-261130/LEDGER.md` (F-1, resolved); `TODO` #402 (retired),
#401 (retired).
## r419 (2026-12-03, `WORKLOG.md` 261203.012, `TODO` #424 closed) — the decode/verify band is a FAMILY contract: gfx1151's dense Q8_0 MMVQ gate stopped at 6 columns, so plain decode was already width-dependent there

1. **The defect was an upstream tuning row in the release base, not a delivery kernel.**  `ggml_cuda_should_use_mmvq()`
   in `ggml/src/ggml-cuda/mmvq.cu` carried `if (GGML_CUDA_CC_IS_RDNA3_5(cc)) { case GGML_TYPE_Q8_0: return ne11 <= 6; }`
   (upstream `c7518dbec`, PR #32308, "tuned on Radeon 8060S").  A Q8_0 dense weight therefore ran `mul_mat_vec_q` at
   1..6 columns and `mul_mat_q` from 7, and the two families are different K-split accumulation orders.  Row 0's own
   logits moved with the decode batch width: worst maxdiff **1.01122** (P=1024) / **0.188655** (256-cell boundary) on
   `Qwen3.5-4B-Q8_0`, **2.5443** on the dense 27B Q8_0 and **0.796055** on the MoE 35B-A3B Q8_0.  No other arch has
   that row (gfx1201/gfx1100 return `ne11 <= MMVQ_MAX_BATCH_SIZE`), which is exactly why only gfx1151 read non-zero.
2. **The band is one family by contract.**  `W = 1..MMVQ_MAX_BATCH_SIZE` must resolve to a single matmul family; an
   arch row that caps MMVQ below `MMVQ_MAX_BATCH_SIZE` splits the family *inside* the band and breaks
   `GREEDY-PURITY.md` invariant 1 at the base configuration (no speculator, no rollback depth).  A tuning win at a
   narrow width belongs in a band-uniform knob (`nwarps`, `rows_per_block`), never in where the boundary falls —
   `GREEDY-PURITY.md` §118.
3. **The two visible consequences, and their measured repair.**  `draft-mtp --spec-draft-n-max 7` now reproduces
   plain decode's text on gfx1151 (`2d33de66e433`, 3/3 runs, 77.5 t/s against `671a41dea0f2` / 75.9 t/s before), and
   `test-recurrent-state-depth` Phase A's pass band moved from `n_rs_seq` **1..5** (92 failures) to **1..7** (80
   failures, failing from 8 = gfx1201/gfx1100's boundary).  Phase B/C unchanged and green.
4. **A gate row narrower than the band is a release-gate question on that arch.**  `scripts/gate-spec-purity.sh
   --devices 0` (1 device) **PASSes** on the fix — both manifests, all eight four-axis arms and the probe at `KV=q8_0`
   and `bf16` — and **FAILs** on the pre-fix build, so the gate's arms are not vacuous on gfx1151.  The probe alone
   (`test-logits-width-probe RS=0`) is the deterministic instrument; a text diff is not (spread).
5. **The removed row was also a pessimisation on this tree, so purity cost nothing.**  Op level (MUL_MAT
   `type_a=q8_0 m=4096 k=14336 n=8`, the row's own tuning width) **303.2-303.7 -> 286.2-286.5 us (-5.7 %)**;
   `llama-bench` 4B **pp7 +6.9 %**, **pp8 +6.5 %**, **tg128 unchanged**; `llama-batched-bench` **B=8 TG +6.3 %**,
   B=1/B=4 unchanged.  Upstream's premise does not transfer to the delivery's tree: block `0003`'s own
   `MMVQ_PARAMETERS_RDNA3_5` Q8_0 policy is `nwarps = 2` for the whole band, a different launch from the one the row
   was tuned against.
6. **The other arches are zero by construction, and the guard is trusted rather than re-measured.**  The changed
   branch is entered only under `GGML_CUDA_CC_IS_RDNA3_5(cc)`; gfx1201/gfx1100 never evaluate it and their dispatch
   answer is identical before and after, so their probe and MTP texts cannot move.  The maintainer's ruling
   (2026-12-03): the guard is trusted on its own record, so no gfx1201/gfx1100 arm is owed for this or for a future
   change behind it — the reachability argument is the evidence, and a broken guard would show up on every arch at once.

Record: this entry; `GREEDY-PURITY.md` §118; `WORKLOG.md` 261203.012; `patches/README.md` block `0003`;
`TODO` #424 (closed); `archive/work/gfx1151-width-purity/README.md`.

## r421 (2026-12-04, `WORKLOG.md` 261204.001, release r421) — the overlapped KV stage is selected by the ALL-REDUCE, not by the split mode; a row-split spill is read per card in parallel

1. **A windowed KV's staged transport is a win iff the graph owes NO all-reduce — the rule is on the AR, never on the split-mode enum.**  A device ring fed one KV layer ahead from a pinned `thp` mirror of the spill reads the dense 27B at 63 k from **15.3 -> 24.7 t/s** on an x16 card (+61 %, 88 % of resident), **9.4 -> 12.5** at 2 devices and **7.8 -> 11.8** at 3 on the x8 box — every configuration whose graph has no AR (1 GPU, and a `-sm layer` split at any device count).  Under a row split it LOSES: **18.4 -> 15.7** at W 8192 (−15 %), 27.6 -> 21.1 at W 32768 (−24 %), 44.0 -> 39.9 on a QSA shape (−9 %), a wash at 136 k.  There are **four spellings** of split mode (`layer`, `tensor`, `relaxed-tensor` from block `0300`, `row`) and a **1-device `-sm tensor` is not a tensor split** (no Meta KV, no AR: it reads 15.1 vs 10.4, the plain single-GPU staged rate) — so the predicate must be the *buffer* (`ggml_backend_buffer_is_meta(KV)` implies the AR), and a "disable on `-sm tensor`" test is both wrong and incomplete.
2. **A row-split KV's spill is read IN PLACE on every card concurrently, and that read already overlaps the kernel the stage would hide it from.**  The window's own warning prints ~19.9 / 11.9 / 20.5 GB/s per device ("read in parallel"), so a per-child fill only adds a second consumer of the same host budget plus a stream wait.  `rocprofv3` per launch, 2 devices tensor, steady state: the FA decode kernel goes **2.052 -> 0.190 ms (10.8x faster)** — the stage does exactly what it was built to do — while the all-reduce goes 0.0113 -> 0.0555 ms (5x), `mul_mat_vec_q_ksplit` 1.4x, and 145 ms/s of fill is exposed: net **−12…−15 %**.  The penalty is **per byte, about twice the in-place read**, and it does not reorder away: invariant across ring depth (2/4/8 slots), a truly pinned mirror (`HOSTALLOC`), the registered alias, graph capture, and **all five all-reduce arms** (default/`nccl`/`ce`/`hybrid`/`q8ce`).
3. **A HIP diagnostic event set is per DEVICE.**  An event is a handle on the device that created it, so a process-global set created on whichever device reached it first and recorded on another device's stream aborts with `ROCm error: invalid resource handle` — every >=2-device staged run died on it, in both the fill-rate and the wait-exposure samples.  The same class of bug in the data path: a per-cache registry keyed by the cache alone lets the second child in a layer split erase the first's pointers (`staged 132/176`, declines 44; 11.0 against 12.5 t/s at 2 devices, 8.9 against 11.8 at 3) — key it **(cache, region)**.
4. **A window's cost message must divide by what the attention REACHES, not by the whole spill.**  A cache with an indexer attends at most `indexer_top_k` entries per step regardless of depth (2048 on the Qwen3.8-Flash-Next shapes), so dividing the whole spilled prefix by the in-place read rate overstated its per-token cost by more than an order of magnitude (306 MiB of spill printed "72.5 ms/token"; the attended subset is 25.5 MiB ≈ 1.2 ms).  The figure the message prints is now `min(tail, indexer_top_k)` cells; a dense cache still reads the whole spilled prefix.
5. **The loader's host staging can own a transport's entire win, so `--load-mode` must be orthogonal to H2D pinning.**  With the loader reading a non-mapped mode into buffers it owns (page-aligned anon `mmap` + `MADV_HUGEPAGE` + `mlock`), every `--load-mode` (`auto`/`mmap`/`mmap+mlock`/`buffered`/`mlock`/`none`/`dio`) reads **24.7 t/s** on the staged 63 k arm with one text and 86.5 % copy overlap; without it `dio`/`mlock`/`none` read 16.5 (62.7 % overlap), and the resident arm does not move.  It is **implied by a windowed run** (`common_init_from_params()` sets it when a window is requested and the user has not) because a windowed run staged is the only configuration that pays for it, and a non-windowed run must stay byte-for-byte the shipped loader.
6. **The dense 27B is measured at `-ub`/`-b` 1024** (the maintainer's ruling, 2026-12-04): a wider ubatch buys nothing on that model and only eats VRAM.  The `-ub/-b 4096` in `wip`-era harness commands is the **Flash-Next** prefill pin (its prefill is 938 t/s at `ub 512` and 2321 at 8192), not a 27B one — do not carry it across.

Record: this entry; `patches/README.md` blocks `0012`/`0014`; `DIAGNOSTIC.md` §17.0; `ENVIRONMENT.md` §17.0; the archived campaign `archive/work/adaptive-kv-stream-comparison/` (`PROGRESS.md` §S2-S4, `gpu-multi/README.md`); `INVARIANTS.md` r383 (why an op-level instrument is owed for a transport change).

## r422 (2026-12-04, GitHub issues #425 and #426, release r422) — a runtime ORDINAL is not a table POSITION, so `wddm_luid` must not be translated; and a guard on the `munmap` below is not a guard on the `mlock` above

Two Windows-only reports against r420/r421, both from a one-arch `GPU_TARGETS=gfx1100` HIP source build on a box whose
iGPU (gfx1036) is `ROCm0` and whose card (gfx1100) is `ROCm1`.

1. **The per-arch device-table filter (r401) is not the defect, and it stays.**  A one-arch build carries
   `GGML_CUDA_DEVICE_ARCHES` and `ggml_cuda_init()` drops the devices it has no kernels for, which is correct: serving
   gfx1036 from a gfx1100-only library is `ROCm error: invalid kernel file`.  The report's `--list-devices` abort is a
   *second* failure layered on top of it, and it is Windows-only, which is why no Linux arm (including this box's own
   iGPU, enumerated LAST so the filter is the identity) could see it.
2. **r410's sweep had one site backwards.**  That change translated ten places from table position to runtime ordinal.
   `wddm_luid()` was not one of them: both of its callers read their id from `hipGetDevice()`, i.e. an ORDINAL already,
   and r410 pushed it through `ggml_cuda_get_physical_device()` (which maps a POSITION).  On a one-entry filtered table
   the ordinal 1 becomes the argument to that function's `GGML_ASSERT(device >= 0 && device < info.device_count)` and the
   process aborts.  `cudaMemGetInfo` is `ggml_hip_mem_get_info` on Windows and reaches it, so the abort took out
   `--list-devices` AND every model load (issue #425's two repros, one cause).
3. **Translate only in the direction the value came from.**  There are two accessors and no others: `ggml_cuda_get_device()`
   maps ordinal -> position (r410), `ggml_cuda_get_physical_device()` maps position -> ordinal, and a value that is
   *already* a runtime ordinal (anything from `hipGetDevice`/`cudaGetDevice`) is passed through UNCHANGED.  A site that
   holds an ordinal needs no help; "add the translation" is only correct at a site that holds a position.
4. **Issue #426: a guard on the failure path is not a guard on the call.**  Block `0014`'s `LLAMA_KV_STAGE_MLOCK` block
   sat inside `if (!hostalloc)` with `#if defined(__linux__)` on the `munmap` fallback *below* it, so `mlock`/`strerror`/
   `errno` compiled on Windows (where this file includes `<cerrno>`/`<cstring>`/`<sys/mman.h>` only under `!defined(_WIN32)`)
   and stopped the build.  The correct scope is the whole `!hostalloc` block, the `cudaHostRegister` included: off Linux
   that branch does not `mmap`, it allocates through `cudaMallocHost`, i.e. exactly the driver-pool buffer the `hostalloc`
   arm gets -- already pinned and device-mapped, so there is nothing to lock and nothing to register.
5. **The unguarded `cudaHostRegister` was also a silent disable, not just a redundancy.**  `hipHostRegister` on an
   already-`hipHostMalloc`ed range is refused, and the grow path returns false on that refusal, so the streamed KV's
   mirror was never created on Windows.  Both Windows arms now take the driver-pool alias (the `cudaHostGetDevicePointer`
   fallback to the host pointer) and the release path already matched the allocation (`cudaFreeHost` under the same `#else`).
6. **The lint that exists for this class could not see it.**  `scripts/check-windows-portability.sh` carried `mmap`/
   `munmap` but not `mlock`/`munlock`/`madvise`, so the r421 tree scanned clean.  The mmap family is now in its call list,
   and the `_POSIX_*` option-group macros are matched by PREFIX rather than enumerated: the enumerated set was missing
   `_POSIX_MEMLOCK_RANGE`, which made upstream's own guarded `mlock` in `src/llama-mmap.cpp` read as a delivery defect the
   first time it could be reported (a false finding, the direction that costs a review).  Negative control: the script
   reports exactly `ggml/src/ggml-cuda/ggml-cuda.cu:3779 (mlock)` on the r421 tree and nothing on this one.

**On this tree nothing moves.**  Both edits are unreachable in a Linux build (`wddm-mem.cu` is
`#if defined(GGML_USE_HIP) && defined(_WIN32)`; the guard's Linux body is the same statements in the same order), so the
owed evidence is the set's own anchors: dense 4B `1c5d32ac537d` (1 GPU), 27B UD-Q4_K_XL `d45e2221805a` (2 GPU
`-sm tensor`) and `019844e4b185` (3 GPU `-sm tensor`), all three the recorded values; prefill-logit KLD
**0.000000 / 100.000 %**; plain == `draft-mtp` on one text.  The Windows behaviour is verified by the reporter's own
arms (identically-named devices, `--list-devices` exit 0, a decode at the served ordinal) -- there is no Windows runner
here and this is the class the portability lint can only partly cover.

Record: this entry; `scripts/check-windows-portability.sh` (the mmap family + the `_POSIX_` prefix rule);
`patches/README.md` blocks `0001`/`0014`; `DIAGNOSTIC.md` §17.0 (`LLAMA_KV_STAGE_MLOCK` is Linux-only); `WORKLOG.md`
261204.002; GitHub issues #425, #426.

## r423 (2026-12-04, contributor PR #427, release r423) — the host PLE gather's per-row `MADV_WILLNEED` is mostly a syscall bill, but the marks may only be kept where the kernel's reclaim can be read back

The qwen4exp host-table gather (`llm_graph_input_ple::set_input`, block 12) hinted every gathered row group with
`madvise(MADV_WILLNEED)`. A 2048-token ubatch gathers ~33k rows, and once the pages are resident those calls change
nothing while costing **15-25 ms of host time per ubatch** — serial, ahead of the gather fan-out, i.e. while the GPUs
idle between ubatches. Prompt-sized batches now keep one bit per page on the model and hint each page once.

1. **"Bit-identical" is trivially true here and is therefore not the evidence.** `madvise` moves no bytes; the gathered
   bytes are the same either way and the text reads one hash (`151 chars sha=6f8ff3d2e087` on the gate's prompt pair).
   What actually needs evidence is (2) and (3).
2. **The marks must be forgotten after reclaim, or the change loses under memory pressure.** `wip/ple-residency`
   measured the per-row loop as load-bearing: removing it costs **40 % of prefill** (1 708 -> 1 046 t/s) because a cold
   row then takes a synchronous ~26 us fault instead of joining one batched hint. So the marks are dropped whenever
   `/proc/vmstat` reports file-page reclaim (`pgsteal_file`, or the `pgsteal_*` sum on an older kernel, plus
   `drop_pagecache`) since the previous batch, or cannot be read. **That counter does move for cgroup reclaim on this
   kernel** (Linux 6.x): a 1 GiB `--user` scope reading 8 GiB of file data moved `pgsteal_file` by 1 820 229 pages, which
   is why the submitter's `MemoryMax` arms reset 5-8 times per run and read stock's decode. A pin, `--lazy-mode mlock`,
   never resets — the marks stay valid because the pages cannot leave.
3. **The marks are Linux-only, and that is a correctness constraint, not a platform nicety.** macOS has no
   `/proc/vmstat`; a mark there could never be forgotten, and a page reclaimed in the meantime would be faulted back one
   row at a time — exactly the loss the hint exists to avoid. Windows never had this path (it issues one
   `PrefetchVirtualMemory` per batch).
4. **The 4096-gathered-row cut is what keeps decode off the `/proc` read.** A decode step gathers 16 rows; reading the
   reclaim counter there would cost more than the calls it saves. Measured: the decode arm reads 496 calls / 0 skipped,
   identical with the kill switch, i.e. the cut makes the switch inert below it.
5. **The end-to-end size is smaller here than the submission's, and the direction is what reproduced.** 34 % of the calls
   dropped (84 848 -> 55 772 on a 5 268-token prompt): prompt eval **1847.1 -> 1834.6 ms** warm and **6 649.7 -> 6 584.1
   ms** on a cold page cache (-0.7 % / -1.0 %) on Qwen4-35B-A3B Q8_0, 3 GPUs `-sm layer`, decode unchanged; the 26.8 GiB
   Flash-Next GSQ arm reads **neutral** (its 3.7-12 s prefill hides 15-90 ms, and the arm is bimodal by page-cache
   state). Per-call cost here is ~0.5 us against the submission's 0.73 us, so their 2.4-3.4 % is 4-5x what this box can
   read — the mechanism reproduced, the magnitude did not. Do not quote their number as this delivery's.
6. **The census is not a text arm.** `LLAMA_PLE_CENSUS=1` prints a teardown `fprintf`, which `extract-generated.py`
   does not filter (it drops `<time> <LEVEL> <tag>` lines only), so it lands inside a `llama-cli --single-turn` text
   span and changes the hash while the text is byte-identical. Hash and census are two runs.

Record: this entry; `scripts/gate-ple-advise-once.sh` (`MANIFESTS.md` gate 52); `patches/README.md` block `0012`
(the r423 note); `DIAGNOSTIC.md` §4; `CONTRIBUTORS.md` (`@overdoingism`, PR #427, `register`);
`archive/work/ple-advise-once/`; `WORKLOG.md` 261204.004.

## r424 (2026-12-04, GitHub issue #430, release r424) — the Meta backend's view slot is a context IDENTITY bound at every build/reserve/resolve path, never an `alt ? 1 : 0` ROLE: a target plus its in-model MTP draft is two contexts and one shared pair of view containers

**The defect.** A `-sm tensor` multi-device is ONE "Meta" backend over the sub-devices, and the views llama builds
over a tensor that lives in a MODEL (Meta) buffer are registered in a per-BUFFER rotating pair of "compute"
containers, **keyed by the view's address**. A buffer is shared by every context built on that model, so the
registration is only sound while one graph at a time owns a pair: the backend keeps one pair per VIEW SLOT, and a
slot must identify ONE context. Until r424 the slot was derived from a ROLE — `ggml_backend_meta_set_view_slot(alt ?
1 : 0)` — and `sched_alt_select(alt)` is only called with `alt = 1` for a `ctx_other` draft's second scheduler, so
the ordinary path of BOTH a target and its in-model MTP draft posted slot 0 and the two graphs shared one pair.
The addresses a graph-local view is registered at are **recycled by the next graph of the same shape** (a different
ggml context, the same sizes), so the pointer-keyed lookup does not miss — it SUCCEEDS and returns the other
graph's per-device tensors. Silently the wrong device pointers; the *missing* entry is the assert the campaign saw.

**Where it bites.** Only a graph that creates a view over a **model-buffer** tensor pays: `build_hc_mix`'s slice of
a post-#31028 **merged-layout** hyper-connection GGUF (`hc_*_down_inject`, so `w_down == nullptr` and the mixer
slices `w_down_f`/`w_inject_f` per graph) is the delivery's one such view. Measured on Qwen4-35B-A3B Q8_0 (merged
layout, in-model NextN head) + `--spec-type draft-mtp` on 2 devices `-sm tensor`: the target's 81 hc mixers per step
read the draft's per-device slices and the output collapses into repeated tokens from the first verify step
(`The isT isT isT`), while the same arm is coherent on `-sm layer` (no Meta backend), without a speculator, with
`--spec-ngram` (no draft context), and with `LLAMA_FUSED_HC_MIX=0` (the chain GEMMs the merged tensor whole and
`ggml_cont`s only a *result* slice, so nothing is registered).  One repaired build reads the plain text byte for byte
in both configurations: default `plain` == default `draft-mtp` (`605 chars sha=90e87cad6783`, `-n 256`) and the
fusion-off pair likewise (`499 chars sha=101eef03d01e`) -- while the pre-fix role slot reads `513 chars
sha=7b43be841b7c`.  The fused and chain arms are a **documented numeric arm pair** even when correct
(`INVARIANTS.md` r309), so the two configurations' texts differ from each other and a "fused == chain" oracle would be
the wrong instrument: same-configuration purity is the claim, and `scripts/gate-meta-slot.sh` states it that way.

**The rule.**
1. **A per-buffer rotating resource is selected by an IDENTITY, and the identity is the context.** Each
   `llama_context` owns a PAIR of slots (`meta_slot_base`, `meta_slot_base + 1`) from a process-wide allocator that
   takes the pair back in `~llama_context`, so a sequence of short-lived contexts (llama-bench, common's `--fit`
   trial) reuses pair 0 instead of counting up; a fifth context alive at once WARNs and wraps. A role-derived slot
   cannot express "three contexts, two roles", and a role is invisible at the place the defect happens (a buffer
   lookup in the backend).
2. **The slot must be `thread_local`, because the state it selects lives inside a BUFFER.** The thread that builds
   the graph is the thread that resolves it; a plain `static` lets two threads' contexts resolve each other's views.
3. **Bind on EVERY path that builds, reserves or resolves a graph: `sched_reserve()`, `sched_alt_select()` BEFORE
   its "already in this state" early return, and `graph_compute()`.** The early return is the trap: "the requested
   state is already the current state" is a statement about `alt`, not about the slot, and the reserve and the KV
   cache's own cache-compute graph reach neither `sched_alt_select` call site.
4. **A merged-layout hyper-connection GGUF + an in-model draft on a tensor split is the arm to test**, and it was
   documented as untested before this (`TODO` #888 / this file's r313 item 5: "a merged-layout GGUF with Q8_0 hc
   weights: no such file on this box"). `scripts/gate-meta-slot.sh` is that arm; it REFUSES a separate-tensor file
   rather than pass vacuously, and its non-vacuity arm is `LLAMA_META_VIEW_SLOT_ROLE=1` (post the pre-fix role slot:
   the text must DIVERGE from every reference basin, and it does — `513 chars sha=7b43be841b7c` against the clean
   `605 chars sha=90e87cad6783` at `-n 256`, `105` against `156` at `-n 32`).  `gate-hc-fusions.sh` now also has this
   class as a real arm: on the same file it reads `class: FUSED-capable mixer (merged hc_attn_down_inject Q8_0,
   post-#31028 layout)`, which no box could produce before r424.
5. **A 2-device tensor split is enough; `-sm layer` cannot see this class at all** (no Meta backend is armed), which
   is why `scripts/gate-spec-purity.sh` — the gate whose claim is exactly "a speculator may not change the model's
   own text" — passed on this shape's family and would still pass through this defect.

Fix provenance: `wip/prefill-decode-arms-v2/steps/STEP-4-0004-meta-view-slot-identity.patch` +
`STEP-7e-0013-meta-slot-per-graph.patch` (the withdrawn block 17's repair; this file's r355-wip and r806 entries are
the same defect seen from that campaign). The delivery had the r12-era global slot, so the port is STEP 4 + 7e, with
the pair released on context destruction added here.

Record: this entry; `scripts/gate-meta-slot.sh` (`MANIFESTS.md` gate 53); `patches/README.md` block `0016` (the r424
note); `DIAGNOSTIC.md` §3 (`LLAMA_META_VIEW_SLOT_ROLE`); `CONTRIBUTORS.md` (`@vineetskumar`, issue #430, `register`);
`WORKLOG.md` 261204.006.

## r425 (2026-12-04, `WORKLOG.md` 261204.008) — the MMB HC16 producer slot corrupts a long qwen4exp prefill on gfx1151, and a per-device policy is not a switch while a pass reads its own default

Established by GitHub issue #431 (Qwen4-35B-A3B Q8_0, gfx1151, 1 GPU: a ~71K-token prefill and the canonical 5.3K-token
prose chat both return a run of ONE character from the first decoded token -- `/` in the report, `3` here), the r425 block
`0006` amendment, and `scripts/gate-mmb-hc16.sh`.

1. **A per-device arch policy is not a switch while a pass reads its own hardcoded default.**  `mmb_arch_cfg.hc16` had
   been set to 0 on RDNA4 and 1 elsewhere, but both HC16 marking passes in `ggml_backend_cuda_graph_optimize` read
   `getenv("GGML_CUDA_MMB_HC16")` with their own default of **1**.  Changing the arch row alone would therefore have left
   every mark and every slot on gfx1151.  The passes now call `ggml_cuda_mmb_hc16()` (the per-device policy, env override
   first), so the arch row really controls the feature and `GGML_CUDA_MMB_HC16=1` stays the A/B control.  This is the
   same shape as r410's "resolve the row with the right device": one decision, one reader.
2. **The HC16 defect.**  With HC16 on, the qwen4exp hc gate's BF16 producer slot (`K=320, M=10240`) poisons a long
   prefill: the canonical `prompts/prose-rdna-boosts.txt` chat (5268 tokens) reads 64 x `3` from the first token; the
   73,458-token raw arm reads `3`s; a ~600-token prompt is coherent.  `GGML_CUDA_MMB_HC16=0` and `GGML_CUDA_MMB=0`
   both fix every arm.  **Not** the QSA arm (`LLAMA_QSA_OFF=1`, dense decode and no-spec all still corrupt), not the
   MTP draft (a true no-spec server corrupts), and not a continuation-only path: a long one-shot `/completion` reaches
   it too.  So the arm is disabled on RDNA3_5 by default (`GGML_CUDA_MMB_HC16=1` opts back in) and `TODO` #427 tracks
   the real fix; do not read "the gate passes" as "HC16 is fixed".
3. **Cost of the correction.**  The control is **+6.1 % prompt eval** on a 557-token Qwen4-35B-A3B Q8_0 gfx1151 arm
   (2 pairs: HC16 on 1033.07 / 1033.86 t/s against off 976.03 / 971.47).  That is the price of the shipped default; a
   future re-enable needs the slot/mark lifetime fix and a measured win, not this trade.
4. **The gate must be able to fail, and only on the arch that can reach it.**  `scripts/gate-mmb-hc16.sh` runs the
   canonical prose chat with the shipped default (must be coherent), with `GGML_CUDA_MMB_HC16=1` (must read a run of
   >= 32 -- the non-vacuity control, no pre-fix binary needed), and a short raw `/completion` with `=1` (must be
   coherent, below `mmb_min_t`).  It refuses a non-gfx1151 device or a non-qwen4exp file: the HC16 marking passes are
   RDNA3_5-gated, so gfx1201 would pass vacuously.

Record: this entry; `WORKLOG.md` 261204.008; `patches/README.md` block `0006`; `DIAGNOSTIC.md` §10; `MANIFESTS.md`
gate 54; `scripts/gate-mmb-hc16.sh`; `TODO.md` #427.

## r426 (2026-12-04, GitHub issue #431, release r426, `WORKLOG.md` 261204.010, `TODO` #427 closed) — a producer that PUBLISHES a BF16 producer slot and does not FILL it poisons every consumer, and the strided UNARY path was that producer

Established by the `archive/work/hc16-slot-lifetime/` campaign (gfx1151, Qwen4-35B-A3B Q8_0), the block `0007` amendment, and
`scripts/gate-mmb-hc16.sh` re-cut as a positive oracle.

1. **r425's mask was correct and its stated cause was wrong.**  An instrumented build (every mark, every
   `slot_reserve`/`reserve_auto`, every lookup miss, every `DSV4_HC_PRE` `w16`/`x16` choice, plus a sweep of every node
   that reads a BF16-only-marked tensor's F32) showed the **crossing is consistent**: every consumer hit its slot, no
   lookup missed, and no elided F32 was ever re-converted.  The defect is not a mark lifetime at all, so the campaign's
   Step-1 candidate list (§3 of its README) does not contain it; a per-op bisect did.  **A bisect that switches the
   *elision* off is the instrument**: with the F32 elision fully disabled the corruption is unchanged, and with the
   marking pass disabled it is gone -- i.e. the **copy** path was broken, not the elision.
2. **The producer contract is "fill what you publish", and one producer broke it.**  `ggml_cuda_op_unary` reserves the
   HC16 producer slot (`ggml_cuda_mmb_reserve_auto` publishes `(root, data, n)`), then for a **non-contiguous** source
   launches `unary_op_kernel_strided`, which -- since upstream PR **#29781** split the unary kernels -- took neither
   `dst16` nor `store_f32`.  The consumer GEMM finds the entry by `(root, data, n)` (`mmb_bf16_activation`) and reads
   the **unwritten** buffer instead of converting the F32: uninitialised device memory, answer-changing for the layer.
   The delivery's HC16 producer support was written against the older single unary kernel, so this is an integration
   gap, not a re-base regression; it became *reachable* when the qwen4exp converter started emitting the merged
   `hc_down|hc_inject` tensor (upstream **#31028**), because `build_hc_mix` then slices a **row view** and
   `ggml_silu` of that view is the HC gate GEMM's activation -- i.e. strided on **every** prefill at or above
   `mmb_min_t` (512), which is exactly the observed prompt-length dependence.
3. **A strided *source* still has a linear *destination*.**  The fix is to take `dst16`/`store_f32` in the strided
   kernel and write `dst16[i] = unary_f2bf(v)` at the same index the contiguous kernel uses (the destination's element
   order is the tensor's own), and to honour `store_f32` there.  With HC16 off the path is bit-identical (verified
   against the pre-fix binary: identical greedy text on Qwen3.5-4B).
4. **When a fixed build must still be able to FAIL, keep a fault hook.**  The r425 gate passed *because* `=1`
   corrupted, so fixing the bug would have made it vacuous.  `GGML_CUDA_MMB_HC16_SKIP_FILL` (a DIAGNOSTIC hook,
   `DIAGNOSTIC.md` §10) publishes the slot and writes nothing -- the pre-r426 behaviour on purpose -- and the gate's
   `fault` arm must corrupt.  A gate whose only arm is "the shipped build is coherent" cannot see the defect it pins.
5. **HC16 is a NUMERICS arm and stays OFF by default.**  The fused `dsv4_hc_pre` reads the RNE-rounded BF16 `xn`; on
   the pinned prefill-logit point (ctx 1024) that is mean KLD **0.015575** / same-top-p **95.259 %** against the F32
   chain.  Two facts make it readable: an oracle arm that reads the F32 and rounds in-register with the same RNE helper
   reads **0.000000 / 100.000 %** against the shipped arm (so the machinery is exact: buffer, index order, rounding,
   consumer arithmetic), and a *genuine* same-kernel control (`-ub 1024` vs `-ub 512`, both with `T >= mmb_min_t`) reads
   **0.012270 / 95.886 %** -- so the divergence is the point's own reordering band plus ~0.003, not a defect.  All four
   producer rounding helpers (`norm_f2bf`, `unary_f2bf`, `hc_f2bf32`, `dsv4_f2bf`) are byte-identical to `mmb_f2bf`.
   **A divergent-numerics feature is never a default** (the maintainer's decision, 2026-12-04), so the corrected win
   (**+4.4 %** prompt eval at 73,466 tokens, +8.5 % at 5268; the bit-identical variant that keeps the pre op on F32 is
   +0.8 %, i.e. the BF16 read is worth +3.6 %) ships as an **opt-in**, not as a default.
6. **An MMB change's "same-kernel control" must keep `T >= mmb_min_t`.**  `gate-prefill-logits.sh --control-ub 256` at
   ctx 512 flips **MMB itself** off (min_t 512), so its "control" reads MMB-off's divergence (0.029113 / 93.176 %
   against MMB-off's 0.029115 / 93.422 %) and cannot calibrate anything; `--ctx 1024 --control-ub 512` is the shape
   that works.  And the gate runs `llama-perplexity` with an eval callback, so `elide_f32` is false and **the F32
   elision is never exercised** by the prefill-logit gate -- only the copy path is.
7. **The hole is arch-neutral code but no non-RDNA3_5 configuration reaches it** (all UNARY-marking passes are
   `CC_IS_RDNA3_5`-gated; `BLK16`/`RES16`/`DOWN16` mark MUL/ADD/reduction/GEMM outputs, never a unary).  The audit of
   every other slot and `bf16_src1_cache` producer (norm's two fused producers, unary's fused unary+mul and
   scale+unary, hyperconn's two combine kernels, `dsv4_hc_pre`, and `ggml-cuda.cu`'s cuBLAS src1 conversion) found no
   second unfilled publish.  Re-run that list whenever a new producer gains a fallback path.

Record: this entry; the `archive/work/hc16-slot-lifetime/` campaign (§9 = the bisect, the oracle and the measurements);
`WORKLOG.md` 261204.010; `patches/README.md` blocks `0006` and `0007`; `DIAGNOSTIC.md` §10; `MANIFESTS.md` gate 54 and
the block-`0007` verification row; `scripts/gate-mmb-hc16.sh`.

## r427 (2026-12-04, GitHub issue #420, release r427, `WORKLOG.md` 261204.012) — a layer split divides the layers that CARRY weights, not the cache slots; and a layer split can never make one sequence faster than one card

Established by the block `0012` amendment (the `layer_weights(il)` hook), `scripts/gate-loop-layer-split.sh` (gate 55)
and llama-bench on gfx1201 x2 with Inkling-2-Mini Q8_0.

1. **`n_layer_all` is a CACHE-SLOT count, not a weight-layer count, and the layer split used it as the latter.**
   `inkling2_loop` has 24 blocks, `loop.start` 6 / `loop.end` 18 / `loop.count` 3, so `hparams.n_layer_all` = 24 +
   2*(18-6) = 48: slots 24-47 are later passes over blocks 6-17 and share their weights (`layer_phys(il)`).
   `load_tensors()` divided the slots, so a default 50:50 split of two cards put slots 0-23 (every weight layer, then
   the output layer) on card 0 and slots 24-47 on card 1: 25581 + 469 MiB, one card ran the whole model, and the
   pre-fix pair measured 0.55x the prefill / 0.47x the decode of ONE card.  `nanbeige` (`il % n_layer_phys`) and
   `metis16` (`il % n_layer_phys`) are the same shape.  **A model-provided `layer_weights(il)` is the hook** (identity
   for every arch that visits each layer once) and every placement unit is resolved once, then each slot mapped onto
   the unit whose weights it reads.
2. **The same slot-space count broke `-ngl`, `-tensor-split`, `--fit` and `-ncmoe`, and the `-ncmoe` form was SILENT.**
   `-ngl 13` read `offloaded 13/49`; the count is now the weight layers + the output layer (`13/25`, `llama_model_n_layer_weights()`),
   `--fit` asks the same number, and `-ncmoe`'s tail bound -- which names the file's own `blk.<i>` blocks -- asked for
   `blk.36..47` on a 24-block file and hosted NOTHING (`-ncmoe 4` now hosts `blk.20..23`).  A silent no-op placement
   needs a `GGML_STAGE_TRACE=1` census to see, which is why it survived: the model still ran, just without the host tier.
3. **A layer split cannot beat one card on ONE sequence, and that is not a defect to chase.**  The layers are a serial
   chain and every split boundary costs a copy plus a synchronize, so the ceiling is "the pair matches one card".  Fixed:
   0.92x prefill / 0.90x decode of one card (1580 / 35.5 against 1718 / 39.4 t/s); a dense 27B Q4_K_XL reads 1335 / 26.6
   on two cards against 1385 / 31.6 on one, on BOTH the r426 and r427 builds.  The value of the fix is fit (a file too
   big for one card fits two) and sane balance, never throughput.  A `-ts` boundary inside the loop is the pre-fix
   workaround and reads one card's rate (1654 / 39.3) because the card holding 18 weight layers sets the pace.
4. **A misplacement also changes the ANSWER, via the fused-op probe.**  With a layer's weights on card 0 and its KV on
   card 1, `resolve_fused_ops` prints `layer N is assigned to device ROCm1 but Flash Attention is assigned to device
   ROCm0 (usually due to missing support)` and stands the FA down -- so the pre-fix arm reads a different greedy text
   (269 chars `95d4cec16c80` against 283 `1cf69424a03a`).  The gate uses that warning as its mechanism oracle (0 on the
   fixed arm, >= 1 on the `LLAMA_LAYER_WEIGHTS=0` arm), because a byte count alone does not say the attention moved.
5. **Greedy text is a per-DEVICE-COUNT reference on this model even after the fix.**  `prompts/reasoning.txt` at `-n 48`
   reads 744 chars on 1 device and 745 on 2 on the fixed build (identical on `prompts/code-python.txt` and
   `prompts/prose-rdna-boosts.txt`), with the expert heat map pinned off as well -- so a layer-split text oracle compares
   two spellings of ONE partition (`-ts <per-card unit counts>`), never 1 device against 2.

## r428 (2026-12-04, contributor PR #402, release r428, `WORKLOG.md` 261204.014) — a "bit-identical" fold is proved per LAUNCH, not by text; a reorder that feeds a matcher is part of that matcher's switch; and a two-process gate arm on a MoE model is not deterministic until the heat map is pinned

1. **The three fusions' exactness is a per-call BYTE compare, and that is the only instrument that sees it.**
   `rms_norm_hub_f32` (the attention tail), the V-norm fold in the Q/K pair launch and the `rms_norm3` next-layer
   norm are all *supposed* to be bit-identical, so same-seed text, perplexity and prefill logits read the same on a
   build where they never fire AND on one where a contraction differs in the last bit.  The contributor's test-only
   patch re-runs the separate launches on snapshotted inputs after every fused launch and compares every output and
   Q8_1 row: 0 mismatches on gfx1100, gfx1151 and gfx1201 (203/203/175 calls at 3.5 k tokens, 667/667/575 at 30 k
   on gfx1201; 203/203 with a q8_0 cache).  The instruments that do NOT prove it: text (a wrong last bit survives
   96+ tokens), `test-backend-ops` (it dispatches each op against a float reference and never enters the fusion
   dispatcher), and `llama-perplexity` to the printed digits.  A new bit-identical fusion owes this compare, or a
   published reason it cannot be run (`GREEDY-PURITY.md` §116).
2. **The hub's `graph_optimize` reorder is part of the hub's switch, not a separate one.**  The two FFN input norms
   sit past the router and the expert chain, and the matcher can only see them once they are rotated behind the
   router MUL, so `GGML_CUDA_FUSE_NORM_HUB=0` must restore the node order as well as the launch; a switch that
   leaves the reorder running moves nodes for nothing and makes the off-arm a different graph under a name that says
   it is stock.  A move keeps a 128-node `norm_q8_1` window for the pair it moved (the consumer check that gates the
   reorder is the 32-node one the un-reordered graph made), so the Q8_1 decision -- and the quantizer bytes the
   matmul reads -- is the pre-move one even when the hub declines.
3. **A census that runs in `graph_optimize` must NOT dedupe by name.**  `NORM_HUB ORDER` prints per graph build, and
   the first build happens before the common logger is installed, so a `std::set` dedupe swallows the whole first
   graph's 29 lines and reads 0.  Count unique names in the grep instead; the matcher-side censuses (`NORM_HUB FUSE`,
   `NORM4 FUSE`, `VNORM FOLD`) print at dispatch, after the logger is up, and may dedupe.
4. **The r428 V deferral moves the plain V norm to the OTHER side of the Q chain, so the r411 gate's QK count
   changes meaning.**  Before r428 the rotation moved the plain norm in FRONT of the Q chain, so a gemma4 decode
   graph armed the Q/K pair with `skip_plain=0` and the `skip_plain=1` path was only reachable with
   `GGML_CUDA_QK_ROTATE=0`.  The deferral puts it behind, so decode now arms `skip_plain=1` and a decode-inclusive
   census reads **30 direct (multi-row) + 30 plain (decode)** -- a gate that asserts the old 30 fails on a correct
   build.  The V-norm fold itself only takes heads of at most 256 columns (one column per thread: the partial square
   sum is the same product however the compiler contracts it); the 512-wide global heads moved in the last bit and
   keep their standalone launch, and the fold's value must pass an empty `asm` before the F16 cache cast or the
   compiler folds the product into the conversion and rounds once where the standalone path rounds twice.
5. **A two-process arm on a MoE model is not deterministic until `MOE_EXPERT_HEATMAP=load` is pinned** -- the
   `GREEDY-PURITY.md` §89 rule, and it bit the r428 gate: the sidecar is written at exit, so a `--record` run
   re-seeds the arena the compare run then reads, the residency selects a different MoE kernel set, and the
   "exact-fallback" prefill-logit point read **0.001035** mean KLD once on `-sm tensor` and 0.000000 on every
   re-run.  Every arm of `gate-gemma4-decode-fusions.sh` now pins it (the KLD arm through
   `gate-prefill-logits.sh --pin`); an unpinned arm is a coin flip, not a measurement.
6. **Scope: one-token graphs only.**  All three fusions require a single row, so a `-np N` batched decode is a
   multi-row graph and they do not fire: `llama-batched-bench` reads +11.0 % at B=1, +3.3 % at B=4 and +0.3 % at B=8
   (gemma-4-26B-A4B Q8_0, one card), and prefill is unchanged by construction (the exact-fallback prefill-logit
   point is 0.000000 on both splits).  Quote the single-stream number, never "decode" unqualified.
7. **gfx1151 is bit-identical too, so it is in the default set.**  The contributor gated the arch defaults to the
   two arches they had compared (RDNA3_0, RDNA4) on the correct argument that the contraction is decided per kernel
   and per device pass.  gfx1151 compared 0 mismatches here and measures +3.2 % tg128, so RDNA3_5 joined the
   default; RDNA2/CDNA and the non-AMD backends stay off until someone compares them, and `=1` is the escape hatch.

## r430 (2026-12-04, `WORKLOG.md` 261204.016) — the Inkling 2 decode set (PR #429): +11.2 % gfx1201 / +7.3 % gfx1100 / +1.5 % gfx1151, bit-identical, and the two mmvq items are RDNA3_0-only

**Changed.**  Three blocks take an amendment (no new block, no renumbering): block `0011` (F4) carries the three Inkling
fusions and the two Inkling kernels they call, block `0003` (F2) the RDNA3_0 two-rows-per-block rule plus the wave-pad
call site, block `0001` (F1) the `ggml_cuda_rdna3_wave_stall_pad()` helper.  `release.json` `.tip f57597c2b` /
`.tree 59fe2968e`.

1. **The depth mix is bit-identical, not merely equivalent.**  `depth_mix_pre_f32` issues every lane's loads of all
   rows before it adds them; the per-lane order, the warp/block sums and the softmax are the original kernel's.  A
   test-only per-call byte compare (`GGML_CUDA_DEPTH_MIX_CMP`, both kernels, host `memcmp` on `ctx.stream()`) read
   **0 mismatches over 3097 calls** on gfx1201 (B 1-4, Q 1/3/4, T 1-8), with a plain-vs-plain control at **0 over
   1193** — the control is what makes the number mean anything (a legacy-stream `cudaMemcpy` does NOT order against a
   non-blocking `ctx.stream()`, and a test that reads early reports every arm as different).
2. **The win is per arch and larger than the submission's own figures.**  gfx1201 (R9700, Inkling-2-Mini **Q8_0**,
   `-fa 1 -ub 2048`, 3 alternating rounds): tg128 **41.28 -> 45.89 t/s (+11.2 %)** with pp512 flat (1831 -> 1823,
   inside noise); the submission measured +4.3 % (Q8_K_XL) / +7.0 % (IQ4_XS) on its own R9700.  gfx1100 (7900 XTX,
   **UD-Q4_K_M**, 3 rounds): **55.82 -> 59.90 (+7.3 %)**, of which the two mmvq items are **+3.1 %** (58.09 with them
   off) — the submission's +7.6 % total / +3.7 % / +1.2 % reproduce in magnitude.  gfx1151: the depth mix alone is
   **+1.5 %** (28.14 -> 28.56) and `0002`+`0003` **+0.6 %**.
3. **A sub-Q8 Inkling quant is required to measure `0004`/`0005` on a 24 GiB card, and that is what hid them.**  With
   Inkling-2-Mini **Q8_0** (26 GiB, so a 7900 XTX cannot hold it) the whole dense stack is Q8_0 and the row concat
   stacks it into one ~201k-row launch, so neither item fires; with the UD-Q4_K_M file the Q8_0 tensors are the
   attention projections (1024/2304/3072 rows at K 2304/3072) and both fire (3 `MMVQ_RDNA3_TWO_ROWS` shapes, 576
   wave-pad lines at `grid=(384,1,1) block=(32,8,1): 3072 waves of 3072`).  An RDNA3_0 arm that reads 0 census lines is
   therefore a statement about the **quant**, not about the rule.
4. **The gfx1100 wave-band pad is NOT the r413 arch default coming back.**  r413 (`PR #397`, the same submitter) made
   the *multiple-of-256* pad RDNA4-only on a measured gfx1100 cost (an extra block is a tail round: 196608 blocks
   18.6 -> 20.9 us).  The new helper is a different rule — `[slots-32, slots]` waves at one full load, first load only,
   RDNA3_0 only — and it wins where it fires; the two coexist (`GGML_CUDA_GRID_STALL_PAD` still unset-pads RDNA4 only).
5. **Both RDNA3_0 items are invisible without a census, and both now have one.**  They move a launch shape and fuse
   nothing, so their rows are bit-identical either way: `MMVQ_RDNA3_TWO_ROWS_TRACE=1` (`-lv 4`) and the existing
   `GGML_CUDA_GRID_STALL_PAD_DEBUG=1` are the only observation, and the gate asserts the census **both ways** — a
   gfx1100 box must fire them, any other arch must not (they are `table_id`/arch-gated).
6. **The three fusions needed one adjustment each to meet the delivery's bar**, all folded into the amendment: the two
   RDNA3_0 items got their censuses (the submission shipped them without any), `INT_MAX` got its `<climits>`, and the
   `FILL`+`PAD` kernel moved out of the arm TU (`ggml-cuda-try-fuse.cu`) into `inkling2.cu` beside the kernels it
   belongs with — F4 is "arms only", and a raw `<<<>>>` launch in the dispatcher TU bypassed the delivery's
   `ggml_cuda_kernel_launch` harness.
7. **RDNA3_5 joins the depth mix's default set on this delivery's own measurement** (+1.5 %, text identical, no
   model-side change), as r428 did for the gemma4 fusions; RDNA2/CDNA and the non-AMD backends stay off (`=1` is the
   escape hatch).  `-sm tensor` cannot be an arm for this model: upstream refuses `LLAMA_SPLIT_MODE_TENSOR` for
   `inkling2_loop`, so the split arms are layer-split (1 GPU and 2 GPUs, text identical).

## r431 (2026-12-04, issue #422 + the issue #423 measurements, release r431, `WORKLOG.md` 261204.017) — a scheduler copy tensor's `data` pointer is PASS state: the staging pipeline's repoint must be undone, and the expert cache hid the omission for a release

1. **`ggml_backend_sched_copy_input` mutates a PERSISTENT tensor for the benefit of ONE pass.**  The pipeline points a
   split input's copy tensor at its ring slot (`input_cpy->data = pipe_base + off`) so the consumer reads the staged
   bytes in place.  The copy tensor is cached by the scheduler, keyed by (input, backend, copy slot), and is reused by
   every later graph -- so the pointer is per-pass state that must be restored, exactly like the Meta staging path's
   redirect restore.  `sched_pipe_unrepoint()` puts back the recorded pointer once the split's compute is ENQUEUED (the
   launcher has read it, and a captured graph is never repointed: the repoint is gated on the capture-safe width).
2. **The failure signature is `hipMemcpyAsync: invalid argument`, and its tell is `data` outside the tensor's own
   buffer.**  With the pointer left in the ring, a later non-staged pass copies the expert table to `ring + expert_off`;
   once the ring is released at decode that range is not mapped, so the upload is refused (not a segfault, and not a
   wrong answer).  `ggml_backend_tensor_alloc` asserts placement inside the buffer at allocation, so an out-of-range
   `data` can only have been written after allocation: the repoint is the only mutation of that field in
   `ggml-backend.cpp`.
3. **`pipe_cur` must be `-1` for a split the pipeline does not stage.**  It was only assigned for staged splits, so a
   serial split read (and could repoint) the buffer a PREVIOUS split had filled.  Both lookups now refuse `-1`.
4. **The expert cache masks this class of defect, so a gate must run with it OFF.**  With `MOE_EXPERT_CACHE_MIB` armed,
   the take-over serves the routed op and the whole-table upload never runs; with it explicitly `0` (a documented kill
   switch) the upload is the only path, and every build up to r430 aborted on the FIRST prefill (35B-A3B Q4_K_M
   `-ncmoe 20` at `-p 64`, Inkling IQ3_S `-ncmoe 6`).  `gate-host-pool.sh`'s new `cacheoff` arm is the oracle: it must
   run, must print NO `MoE expert cache (auto)` line (non-vacuity) and must give `ref`'s text byte for byte.  **A kill
   switch that no gate exercises is a configuration nobody has run.**
5. **The fix is inert where the transport does not exist**, which is what makes the bit-identity claim cheap: `pipe_on`
   is false on a CPU-only build and on any backend without the stage slots, and same-seed greedy text is unchanged on
   single-device, resident-dense and 3-GPU `-sm tensor`/`-sm layer` arms alike (measured pre/post on six arms).

## r432 (2026-12-05, issue #433, release r432, `WORKLOG.md` 261205.001) — the qwen4exp up path's low rank is a DISPATCH KEY, and a merged HC weight's VIEW nodes hide a fusion from an `i + 1` matcher

1. **A bit-identical fusion's admission is its own failure mode.**  `hc_mix_up_collapse_q8`'s quantize-once path
   admitted `blocks_up == 10` (low rank 320) only, so Qwen4-35B-A3B's `blocks_up == 8` / `rpb_up == 8` silently took
   the generic `hc_mix_up_silu_dot<8, 8>` + collapse launches — the same text, 81 extra launches per token.  Nothing
   observed it: the delivery's own gates compared text, and the shape is worth 5-10 % of decode.  The layer changed the
   shape's *kernel*, so the observation has to be a **census** (`GGML_CUDA_HC_UP_CENSUS=1`) or an op oracle at the
   shape (`test-backend-ops` at 2048/4/256, 40/40 and 18/18) — neither existed before r432.
2. **`QI8_0` is 8, not 32, so `calc_rpb(8)` is 8.**  The item geometry is `n_groups = nwarps*32*vdr/QI8_0 = 64` at
   vdr 2; `blocks_per_row = 8 < n_groups` gives `rpb = max(ceil(64/8), 64/gcd(8,64)) = 8`.  A row's 8 Q8_0 blocks are
   `it = 8*i + g` in ONE warp with `lane = 4*kblock + phase`, which is also how the rpb-16 reference blocks of
   `hc_mix_up_collapse_q8` reduce them (`8*warp + g` and `8*warp + g + 64` -> rows `warp` and `warp + 8`).  That is why
   the 8/2 instantiation is exact: same item -> thread map, same leaves `0.0f + dot`, same butterfly, same warp-0 +
   1..7 sum.
3. **The rows kernels' hard-coded butterfly is only the double-precision of one arm.**  Both (`_rows` for 320 and
   `_rows8` for 256) keep the g-levels in registers and the phase levels in two lane xors, i.e. the offsets 16,8,4,2,1
   order of the RDNA DPP arm and of the plain `__shfl_xor` fallback.  `-DGGML_HIP_WARP_REDUCE_UPSTREAM` applies
   1,2,4,8,16 and moves the last bits, so that build must take the reference-block emulation (which calls
   `warp_reduce_sum<32>`, i.e. the compiled arm).  The gap was latent on the 320 kernel before r432 and is now a
   compile-time gate, not a note.
4. **A post-#31028 merged `[hc_down | hc_inject]` tensor puts two `ggml_view_2d` nodes between HC_COMBINE and HC_MIX**,
   so a matcher that looks at `nodes[i + 1]` fuses only the head mixer (1 of 80 per token on Qwen4-35B-A3B).  The
   idiom is the one `hyperconn.cu`/`gated_delta_net.cu` already use: step over `ggml_cuda_is_view_or_noop()` non-empty
   nodes and return `k - i`, so the graph loop advances past every node the fusion consumed.  The fused kernel is
   bit-identical to the chain (`gate-hc-fusions.sh`: every HARD arm one text on this file), and
   `GGML_CUDA_FUSE_HC_COMBINE_MIX=0` is the control.
5. **A verifier's own arm list is a shape gate.**  32 unit cases, 1k/32k teacher-forced logits, greedy server texts and
   a 500k-token haystack all passed on the reporter's box and none of them is a *delivery* gate: the delivery's oracle
   for this class is the op test at the shape plus `gate-hc-fusions.sh` on a real GGUF, and the draft-acceptance line
   (identical to the last digit, 17/89, same per-position rates) is the cheapest verify-band proof there is.

## r433 (2026-12-05, the KV-type campaign, release r433, `WORKLOG.md` 261205.002) — a KV cache type is chosen on measured quality-per-byte at DEPTH, and its KLD grows faster the coarser it is

The evidence is `benchmarks/2026-12-05-kv-type-size-speed-quality.md`; the decision it supports is r433's cut of
`GGML_CUDA_FA_QUANTS` from nine diagonal pairs to seven (`q4_1`, `q5_0` dropped).

1. **A KV-type comparison at short context ranks nothing.**  Same build, same 16,374 scored tokens, only the
   cache depth changed (mean KLD vs an f16-cache base, Qwen3.5-4B Q8_0 / wikitext): q4_0 0.00614 at 2k ->
   **0.01138** at 16k (**+85 %**), iq4_nl 0.00589 -> 0.00743 (+26 %), q8_0 0.00077 -> 0.00092 (+19 %).  The
   divergence compounds with depth and compounds *faster for the coarser types*, so a near-tie at a short
   cache (iq4_nl vs q4_0 are within 4 % at 2k) is not a tie at long context (35 % apart at 16k).  Measure at
   the depth the user runs; `gate-prefill-logits.sh --kv` recorded at `-c 512` cannot rank cache types.
2. **Perplexity is noise-limited for this class; KLD is the instrument.**  At 65,536 scored tokens on a 4B the
   PPL standard error is +-0.18 and every type lands within 0.5 % of f16; an earlier pass of this campaign on
   PPL alone read `iq4_nl` as the *worst* 4-bit type, and the KLD contradicts it (it is the best at 4.5 bpw).
   A type ranking needs `llama-perplexity --kl-divergence --kl-divergence-base <f16 base>`, not PPL.
3. **The quality ordering is not monotone in bits, and the codebook matters.**  At 16k depth: iq4_nl (4.5 bpw)
   0.00743 < q4_1 (5.0) 0.00998 and < q4_0 (4.5) 0.01138, i.e. the non-linear 16-entry codebook beats a linear
   scale at equal or fewer bytes; q5_0 (5.5) 0.00596 is beaten by q5_1 (6.0) 0.00278; f8_e4m3 (8.0) 0.00285 is
   q5_1's quality at 33 % more memory.  `bf16` is **not** lossless (0.00081, = q8_0's 0.00092 at 1.9x the bytes).
4. **Decode speed at depth is not monotone in bits either — kernel coverage decides.**  27B Q4_K_M, 2 GPUs
   `-sm tensor`, tg128 @ d98304: q8_0 **27.73** > q4_1 27.49 ~ q4_0 27.43 > q5_1 26.60 > q5_0 25.98 > iq4_nl
   25.22 > f16 25.04.  q8_0 is fastest because it is the only pair with the band's `fetch-ahead` variant
   compiled (3 TUs); among the rest the order tracks dequant cost (q4_0's linear scale < iq4_nl's codebook).
   Every quantised type beats f16 at depth (smaller footprint = less DRAM traffic); at d0 all seven are
   33.7-34.1 t/s, so a short-context speed benchmark distinguishes nothing either.
5. **The band's fetch-ahead payoff tracks BYTES PER KV ROW, so it cannot fix a 4.5-bpw type.**
   `archive/work/fa-band-fetch-ahead-quant/` widened it to iq4_nl (3 TUs, symbols verified) and measured
   **+1.1 %** (25.46 +- 0.01 against 25.18 +- 0.02, interleaved `-r 5`, text byte-identical, prefill flat).
   q8_0's rows are 272 B against 144 B for a 4.5-bpw type, so q8_0 has 1.9x the bytes to overlap and its kernel
   is latency-bound (the variant was ~13 % there) while the 4.5-bpw kernel is dequant/issue-bound.  Widening a
   variant predicate is not a way to close a dequant gap; q4_0 (also 144 B rows) would gain the same ~1 %.
6. **The pair set is a compile-and-file cost, not a VRAM cost, and changing it is a full-backend rebuild.**
   gfx1201-only, same box/command set: 220 -> **172** FA template TUs and 363 -> **315** `ggml-cuda` TUs,
   `libggml-hip.so` 641.0 -> **505.6 MB** (the image's five pairs read 401.9 MB), a clean build 7m47s / 118 min
   CPU.  The per-pair `GGML_CUDA_FA_<K>_<V>` defines are `add_compile_definitions` (target-global), so *any*
   change to `GGML_CUDA_FA_QUANTS` invalidates ccache for every backend TU, not just the FA ones — decide the set
   once, and never iterate it to compare arms.
7. **A dropped pair is still the r404 class for whoever uses it, which is why the cut stops where a measurement
   does.**  r433 drops only the two types that are dominated on every axis (`q4_1`: 11 % more KV than iq4_nl for
   a 34 % higher KLD, no speed difference; `q5_0`: beaten by q5_1 on size, quality and 2.4 % decode).  An
   uncompiled pair costs the F16-staging fallback (-22.4 % decode at d98304 on the issue-#412 shape), so the
   pairs a consumer has a reason to pick stay compiled even when a sibling is better.
8. **The working `~/llama.cpp` chain can be OLDER than the delivery repo, and exporting from it silently drops
   the previous release's amendments.**  The r433 cut was first exported from a chain still at r431 (the box had
   been measuring on it while `main` moved to r432), and the result lost r432's block-0010 amendment (`HC_UP_FUSE_K1`,
   `HC_UP_ROWS8`, `GGML_CUDA_HC_UP_CENSUS`, and 8 lines of its `test-backend-ops.cpp` hunk) while the *tree*
   check still passed, because the canonical apply and the working chain agreed with each other.  The file-set
   reconciliation (`check-rung-file-sets.py`, gate 38) was the only thing that saw it — `3 LOSS + 1 SHRUNK` —
   which is exactly the class it was built for.  **Rule:** before amending a block, rebuild the working chain
   from the CURRENT `patches/` at `release.json.base` (`git checkout <base>` + `scripts/apply-all.sh`), never
   continue from the chain a previous session left; and read the rung check's `defines`/`envs` counts, not just
   its final OK.

## no release (2026-12-05, issue #434, `WORKLOG.md` 261205.003) — a small host<->device copy costs what the PLATFORM charges for the handoff, and on Linux that is the destination's host-memory SHAPE; the ring's snapshot-at-issue contract is a scheduler fact nothing in the interface can state

1. **The reporter's number is a platform number, and it does not reproduce here.**  Issue #434 (Windows HIP, TheRock
   10.3, RX 7900 XTX / gfx1100) measures 40-70 us of copy-engine handoff per small copy: one CPU-layer round trip
   (H2D + a small kernel + D2H, synced per iteration) is **331 us** with DMA copies, 245 us with copy KERNELS through a
   pinned host range's device alias, and 232 us with no transfer at all.  Measured on gfx1201 / ROCm 10.2.0
   (1 x R9700, 2026-12-05) the same round trip is **28.8 us** (DMA) / 32.0 us (kernel) / 27.9 us (no transfer) at
   4 KiB, i.e. the marginal cost of the transfer is **0.98 us** with DMA and **4.14 us** with a kernel copy, and the
   enqueue-only cost of two back-to-back copies is 5.9 us (DMA) against 11.7 us (kernel).  So on Linux the copy engine
   IS the cheapest transport for a small copy, and the kernel-through-the-alias arm is a ~4x regression on the copy
   itself.  **A shape or transport conclusion never transfers across the Windows/Linux line**: say which platform a
   per-copy number came from (`ENVIRONMENT.md`/`DIAGNOSTIC.md` numbers and the campaign records alike).
2. **What DOES transfer is the host-memory shape of the DESTINATION.**  Same box, 16 KiB: a D2H into a PINNED
   destination is 20.6 us and into a PAGEABLE one (`malloc`, i.e. what the CPU buft is) 31.9 us, +11.3 us per copy;
   H2D is neutral (pageable 19.5 vs pinned 18.9); a bounce (DMA into the pinned chunk, sync, host memcpy) is 19.2 us;
   and 16 copies batched into pinned slots behind ONE sync, then memcpy'd out, are **5.0 us per copy**.  This is the
   same lever `wip/host-memory-unification` owns at bulk size (its §S3.9 arm moves staged decode 16.5 -> 24.7 t/s and
   the copy overlap 62.7 % -> 86.5 % by changing only the loader's host allocation), and issue #434 is its
   **latency-bound regime**: a handful of KiB per decoded token, per hosted layer, where per-copy overhead and the
   destination's residency dominate and bandwidth does not matter.  A shape that wins the bulk number can lose this
   one (dropping the async-upload ring is exactly that trade).
3. **The async D2H read is the one site in the tree with NO shape policy.**  `ggml_backend_cuda_get_tensor_async`
   (the prefetch a CPU split's input arrives through) is a bare `cudaMemcpyAsync` D2H, with no bounce and no residency
   rule, while its synchronous neighbours (`ggml_backend_cuda_buffer_get_tensor`, `ggml_cuda_rows_to_host` with
   `sync = true`) have bounced through the per-device pin chunk since `GGML_CUDA_BOUNCE_MIN` (the r-`bounce` finding:
   a pageable host copy runs at ~2 GB/s, and a small one still costs ~25 us 1-D / ~57 us 2-D on gfx1201).  It is the
   one place where a pageable destination is the DEFAULT, so it is where item 2's +11.3 us is paid.  Owed to the
   campaign, not fixed here (`wip/host-memory-unification/README.md` §8.2, U7).
4. **The async-upload ring SNAPSHOTS a host source at issue, and the scheduler pays a full drain because nothing says
   so.**  `ggml_backend_cuda_set_tensor_async`'s ring path memcpys the caller's bytes into its slot BEFORE it returns
   (which is why the fast host-input path is safe at all), but the backend interface cannot express that, so the
   scheduler's only safe reading of `caps.fast_async_host_input` is upstream's conservative one: the input copy
   reports a pending host read and the caller runs `ggml_backend_synchronize(split_backend)`.  Measured on
   `-ncmoe 8` (Qwen3.6-35B-A3B Q3_K_M, 1 GPU): **2 full drains per decoded token**, 133 of them and **539 ms of host
   time across a 64-token decode** — and **0.0 % end to end** (`llama-bench` tg128 105.39 +- 0.43 against
   105.42 +- 0.58 t/s; pp512 4871 +- 213 against 4915 +- 197, both inside each other's interval) because the GPU is the
   limit on this box and the host simply waits somewhere else.  Do NOT "fix" that by dropping the drain: the r90
   defect class is exactly a source rewritten while a copy still reads it.  The fix is an interface statement of the
   contract (a capability the backend can answer, plus the synchronous fallback when its ring cannot be armed), and it
   belongs to the campaign's U7 — where the ring is being re-shaped, so the contract must survive the re-shape.
5. **Zero-byte split inputs are real and currently paid for.**  33 of them in a 32-token `-ncmoe 8` decode
   (~1 per graph on shapes with an empty routing tensor), each a `set_tensor_async` of size 0 into the ring: an
   enqueue of nothing.  They are inert on the compute side (nothing to copy), so skipping them is a safe cleanup; it is
   NOT a fix for issue #434 (the reporter's `GGML_SCHED_FASTXFER` bit 1) and it is not shipped by this entry.

## r434 (2026-12-05, GitHub issue #435, release r434, `WORKLOG.md` 261205.004) — a memory-fit check compares what the load makes RESIDENT, not what the FILE holds; and a kill switch that is read after a refusal cannot avoid it

1. **The GTT store's fit arithmetic summed `weights_map`, i.e. the file.**  A tensor the arch marks
   `TENSOR_READ_LAZY` under a mode that really reads its rows on demand is served from the read-only model
   mapping, so its pages are *reclaimable page cache* and belong to neither `weights_total` nor the shortfall it
   feeds.  Measured on a 26 GiB ceiling + 8 MiB `RLIMIT_MEMLOCK` (the reporter's 30 GiB box, scaled: Qwen4-35B-A3B
   UD-IQ4_NL, whose shard 2 is `per_layer_token_embd.weight` alone): the file's weights read **31558.1 MiB** and
   both refusals fire (the lock policy's `shortfall 7596.5 MiB`, and `weights_total > fit_cap_now` when the store is
   off), while the RESIDENT total is **20005.1 MiB of 23961.6 MiB** (10986.6 MiB on demand + 566.4 MiB of
   `blk.40.*`, an in-file MTP head the load did not ask for) and the load runs.  Text is byte-identical to the
   unconstrained arm and to the r433 build (`651 chars sha=0a6147fd1039`), and the dense 4B anchor
   (`1c5d32ac537d`) is unchanged.
2. **The exclusion is MODE-gated, never name-gated.**  `off` (read into RAM) and `mlock`/`mlockr` (populated and
   pinned) make the whole table resident, and both must still be charged in full: at the same 26 GiB ceiling they
   read 30991.7 MiB and refuse, which is correct because 30.9 GiB cannot fit 23.96 GiB.  A NAME alone is not the
   predicate either -- gemma3n builds the same `per_layer_token_embd.weight` as a whole resident table while
   gemma4/deepseek41/hy_v4_flash/qwen4exp mark it lazy -- so the arch is asked, and a marking the predicate does not
   know is counted as resident (the safe direction) with one warning.
3. **A kill switch has to be read where its own brakes are applied.**  `MOE_EXPERT_GTT=0` was consulted only at the
   store's open, which is *after* the lock policy that can throw, so `=0` changed nothing on the reporter's box and
   the load still failed.  Reading it at the top of the plan removes the sizing, the lock policy and the arena; it
   does NOT remove the over-commit refusal for a model whose resident weights do not fit and that has nowhere to
   stream from (that guard is not a property of the store: 2026-10-19 measured 121 GiB resident + 13 GiB swap), and
   the refusal then names the switch as the reason instead of advising `-lme`.
4. **An in-file MTP/nextn head the load does not ask for is skipped, not read.**  With `load_mtp` false and a trunk
   present, `blk.<n_layer>` and up are `TENSOR_SKIP`, so 566.4 MiB of this file was still counted.  The exclusion
   is keyed on a trunk existing (a STANDALONE drafter file is all head, and excluding the only tensors a file has
   would switch the fit check off) and on `load_mtp` (a `--mtp`/speculator load really reads it).
5. **The excluded bytes are PRINTED.**  The decline/refusal lines carry `(of which X MiB is read on demand from the
   model mapping and is NOT resident)`, which is what makes the arithmetic checkable from a log: `lazyon`'s
   `weights` + its note == `lazyoff`'s `weights` (the gate's `lazyon`/`lazyoff` pair, issue #435; the pre-fix binary
   prints no note at all).

Record: `WORKLOG.md` 261205.004.

## r435 — the RDNA3_0 verify-band two-row policy on the three IQ types (issue #432, block `0003`)

1. **The IQ types gain from the two-row block for a different reason than the K-quants, and by more.**  Q4_K / Q5_K
   pair with a dense 32-element dot product (`vec_dot_q4_K_q8_1_vdr4_dense`); the three IQ types have no
   `_vdr4_dense` counterpart, so the submission predicted "little or nothing" and was right about the mechanism and
   wrong about the size: gfx1100, ROCm 10.2, the 27B's own shapes, n = 2/4/8, us/call one row -> two — IQ3_S
   `10240x5120` **30.50/42.10/65.42 -> 24.80/31.78/47.67** (-18..-27 %), `17408x5120` 49.28/70.65/111.52 ->
   40.08/52.26/80.31, `5120x17408` 49.80/69.59/114.15 -> 40.67/52.56/83.41; IQ2_S -18..-21 %; IQ3_XXS -9..-20 % (its
   dot product is the most expensive of the three).  What pays is that a block reads its **two weight rows once** in
   addition to the q8_1 columns, which the dense-dot argument does not predict.  End to end (27B UD-IQ3_S, q8_0 KV):
   `llama-batched-bench` B=1 unchanged, **B=2 +1.9 %, B=4 +8.4 %, B=8 +10..12 %**; MTP decode **+2.5 % / +6.5 %** at
   `n_max` 2/4; plain tg128 and pp512 unchanged.  Do not size a row-count win from the dot-product argument alone —
   measure the launch.
2. **`llama-bench` cannot see a `ncols_dst >= 2` rule at all.**  Its decode step is one token per step at every `-n`,
   so the verify band (2..`MMVQ_MAX_BATCH_SIZE`) is never launched and a `-p 0 -n 2..8` sweep reads flat in *both*
   arms — the PR's suggested test would have concluded "a wash" by construction.  The instruments that reach the band
   are `llama-batched-bench -npl` (B = the column count), an MTP `draft-mtp` verify batch (n_max+1 = the width), and
   `test-backend-ops perf -o MUL_MAT` at `ne11` 2..8 (this is `benchmarks/mtp-adaptive-methodology.md`'s "llama-bench
   tg decodes 1 token/step" note applied to a launch-shape rule rather than to a MTP regression).
3. **The rows-per-block band has a 1024-row floor, and the model arms include it.**  `launch_ksplit` only takes the
   multi-row launch for an even row count of at least `GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS * 2`; a 27B at 1024 rows
   (Qwen3.8-27B GQS-RCO-IQ3_S has 7 IQ3_S, 2 IQ3_XXS and 1 IQ2_S such tensors) is exactly on it, so the end-to-end MTP
   arm above covers the floor rather than only the large shapes — no separate floor sweep is owed while it does.
4. **A launch-shape rule needs a census, because it is bit-identical.**  `GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` now prints
   `MMVQ_RDNA3_WEIGHT_RPB type=.. nrows=.. cols=.. K=.. rpb=..` for every launch that really takes rpb > 1 (all
   RDNA3_0 types, not only the new three).  Nothing in the text can tell a build whose rule stopped firing from one
   that runs it: the review added the line rather than shipping a rule nobody can observe (`GREEDY-PURITY.md` §116's
   r411 class, the same reason r430's items carry their censuses).
5. **The rule is RDNA3_0-only and arch-gated in the table, so RDNA4/RDNA3_5 are inert by construction** — the census
   prints nothing there, and the `#if defined(GGML_USE_HIP)` multi-row instantiation is unchanged (the three IQ types
   were already instantiated for the multi-row path by RDNA4's own per-type rows, so no new kernel pair is compiled).

Record: `WORKLOG.md` 261205.005, `benchmarks/2026-12-05-r435-rdna3-iq-two-row.md`.

## r436 — a device allocation is not always SYSTEM RAM: the fit arithmetic charges each pool for what it holds (issue #439, blocks `0000`/`0001`/`0012`/`0015`)

1. **The reporter's box is the proof, and the number that decides it is not the model's size.**  gfx1151, Windows 11,
   **32 GB set as dedicated VRAM in the BIOS**, 64 GB of RAM: the adapter reports **44 920 MiB** free and the OS
   reports **10 737 MiB** of `MemAvailable`, because a fixed carve-out is not part of the RAM the CPU can allocate.
   `plan_gtt_expert_store` charged every resident weight against 90 % of `MemAvailable`, so a **33 983.7 MiB** model
   whose bytes the device could hold was refused as unfittable (`llama-completion -ngl 999 -fa on -c 4096`), and no
   switch got past it: `MOE_EXPERT_GTT=0` still refuses (that guard is not the store's, r434), and `-lme auto` reports
   `the GTT store is a POSIX/mmap shape and needs one address for host and device`.  With the check bypassed the model
   loads, answers correctly and benches 51.5 t/s decode against Vulkan's 50.4 on the same file.
2. **A weight's pool is a placement question, not a platform mood, and only the backend can answer it.**
   `ggml_backend_dev_mem_pool_separate()` (block `0000`'s interface, block `0001`'s CUDA/HIP implementation) answers
   *"does a weight placed on this device come out of a pool of its own?"*: **true** for a discrete card's VRAM and for
   an integrated device under **Windows/WDDM** (a dedicated frame-buffer segment: the CPU cannot allocate from it and
   `MemAvailable` does not describe it), **false** for an integrated device on **Linux/amdgpu**, whose device
   allocations are **GTT pages -- the same system RAM the CPU allocates from**.  A backend that does not answer reads
   as false, i.e. today's assumption, because the other default would let an unknown backend drop the over-commit
   guard.  It is a DEVICE query and not a `#if defined(_WIN32)` in the loader for one practical reason: it is what
   makes the WDDM answer reachable as an A/B arm on a UMA box (`MOE_EXPERT_GTT_DEV_POOL`).
3. **The rule is a two-pool charge with an OVERFLOW term, and the overflow term is what keeps the guard.**
   `weights_dev` (the resident bytes the load places on a GPU device, from the placement `load_tensors` resolved in
   `layer_on_device`/`output_on_device`) is charged to the device pool's free memory; `weights_host` plus
   `max(0, weights_dev - 90 % dev_free)` is charged to 90 % of `MemAvailable`, and THAT is what the refusal compares.
   Without the split, `-ngl 0`/`-ngl N` on a 44 GiB adapter would pass a 34 GiB model as "fits" while 27 GiB of it
   lands in the host pool; without the overflow term a model larger than the device pool would pass a pool it cannot
   fill.  A non-layer weight (the input embedding, the PLE/Engram table -- `dev_input` is the CPU by default) is
   charged to the HOST pool: over-charging can only refuse a load, which is the safe direction.
4. **A separate pool also declines the STORE, and with one line instead of two misleading ones.**  The resident tier
   has nothing to buy there (a device buffer IS that pool, already resident and directly addressable) and the ARENA
   needs ONE registered host region that host and device both address, which WDDM does not provide.  The decline is
   the loader's now, so `-lme` on Windows is told it has no effect instead of being answered with a message about
   `mmap`; `MOE_EXPERT_GTT=0` still returns silently, byte for byte.
5. **On Linux the arithmetic is unchanged, digit for digit.**  The backend answers *shared*, the device pool is 0,
   the two terms collapse to `weights_total`, and every refusal reads exactly as it did on r435 -- reproduced by
   `MOE_EXPERT_GTT_DEV_POOL=0`, which is the pre-#439 code path and therefore the negative control (no second binary
   is needed to A/B it).  The whole set's anchors are unmoved: dense 4B `1c5d32ac537d`, the 27B pair, the Qwen4 lazy
   arms.
6. **The reporter's DEFAULT arm is still refused, and that is correct rather than a leftover.**  Their model keeps a
   ~11 GiB PLE/Engram table on the HOST by design (`per_layer_token_embd` gets the CPU buffer type), and an 11.6 GiB
   resident total cannot fit a 9.66 GiB ceiling -- r434 accepted exactly this (`-lzm off` refuses on a memory-tight
   APU).  What the fix changes is that the refusal now names the right fixes: `-lzm on` (the table becomes reclaimable
   page cache, which is the arm that then loads: 22 997.1 MiB resident, ~22 GiB of it in the device pool) and
   `-ot per_layer_token_embd.weight=ROCm0` (place the table in the pool that has room).  Neither was reachable before,
   because the refusal fired on the TOTAL against RAM.
7. **Not validated on Windows here, and the instrument is the forced arm.**  No Windows runner exists in this repo, so
   the WDDM half is the backend's one-line answer plus the forced-separate arms on gfx1151 (load / still-refuse /
   still-refuse-under-1-GiB / kill-switch, all with a faked `MemAvailable`, one text).  The reporter's own re-test is
   the confirmation that the automatic answer is the right one there.

Record: `WORKLOG.md` 261205.007 (r436); `DIAGNOSTIC.md` §20 (`MOE_EXPERT_GTT_DEV_POOL`); `ENVIRONMENT.md` §20;
`scripts/gate-uma-experts.sh` (`devpool*`); GitHub issue #439.

## r437

1. **The r417 replay graph builds a GDN conv window that no tail-`VIEW` matcher can match, and a merged qkv+z
   projection hides the conv input behind a row view.**  `rs_replay` (`src/models/delta-net-base.cpp`,
   `build_recurrent_attn_replay`) builds `CONT(TRANSPOSE(GET_ROWS(history, rep_cols)))`, so the `CONCAT` the conv fold
   matches against is followed **directly by its `SSM_CONV`** -- the delivery's `gdn_conv_check` required the next
   node to be a `VIEW` of the CONCAT, so the fold declined in **every** GDN layer of every delta-net arch on the
   replay engine (measured: `ssm_conv_f32` 990 launches on one Qwen4 MTP-3 arm, `gdn_conv_direct_kernel` 0).  And
   qwen4exp merges the qkv and z projections (`wqkv_z`), so the conv input `x` is a **row view at offset 0 of the
   wider GEMV output**: the matcher read `tr->view_src` (the root) and declined on `ne[1] != C` in decode, verify
   *and* prefill.  The matcher now takes a CONCAT followed directly by its `SSM_CONV` (no other reader, not an
   output) and takes `x` from `tr->src[0]` -- the transposed tensor itself, a whole tensor or a row view at offset 0
   of an F32 root -- with the kernels reading its row stride, and the allocator deps hold the **root** (`x_root`)
   until the conv output is written.  Both are bit-identical (greedy text on six model/shape arms; prefill logits
   0.000000 KLD / 100.000 % top-p at `--ub 1`, `--ub 4` and the merged-qkvz 3-device point against
   `GGML_CUDA_DISABLE_FUSION=1`).  Record: `WORKLOG.md` 261205.008, `DIAGNOSTIC.md` §44.
2. **The beta-sigmoid fold's "second reader" does not exist on this tree, and a reader count is not something to
   infer from a missing launch.**  Contributor PR #436 carried a second part that relaxed
   `ggml_cuda_gdn_beta_sigmoid_try_fuse`'s `uses == 1` to allow a sigmoid whose second reader is the pending-row store
   `CPY`'s `VIEW` (the rs_replay keep ubatch).  Instrumented on r436: that graph **does** have the
   `VIEW(beta_sigmoid)` -> `CPY(cache_spgb)` pair after the GDN, but `ggml_node_get_use_count` reads **1** for the
   sigmoid, so the existing `uses == 1` fold already fires there and its kernel already writes the pending beta store
   (`in_dst[3]`); the relaxation never executes on Qwen4 / Qwen3.6-35B / 27B across plain decode, prefill,
   `draft-mtp n3`/`n7`, `draft-mtp-adaptive`, `ngram-mod` and `draft-simple`.  On **qwen4exp** it is unreachable for
   a second reason: the pre-sigmoid beta is a **non-contiguous** row view of the merged gate/beta projection
   (`ggml_is_contiguous(node->src[0]) == 0`, 1 260/1 260 visits), which the function's own pre-check rejects before
   any reader logic.  The part was **dropped at promotion** as unvalidatable dead code, and the rule to carry is:
   *an environment-gated relaxation that no arm can reach is a configuration nobody has run* (`GREEDY-PURITY.md`
   §118's sibling).  If it is ever wanted it needs the graph shape that reaches it, which today means the Qwen4
   decode PR #437's merged gate/beta launch landing first.
3. **A fusion that takes several nodes' outputs at one position owes a BETWEEN-members rule, not only an overlap
   test.**  `ggml_cuda_get_rows_batch_try_fuse` runs up to four consecutive F32 `GET_ROWS` (same index tensor) as one
   launch, i.e. it writes member *j*'s destination at node *i*'s position.  That is safe only because the scan
   accepts nothing between members except views, no-ops and **empty** nodes -- a non-empty `FILL` (a cleared state)
   stops it, so no writer can land between the members' original positions and the fused one -- and because every
   member's destination is checked against every member's source, every other destination and the ids, and because it
   declines inside a concurrent region (whose branches own their streams).  It also has to ask the graph loop's own
   GDN deferral question for a *later* member (the loop's state is published on the context for exactly that), or it
   would fuse a gather the loop meant to defer into the conv/store kernel.  Measured: 897 batched launches on one
   Qwen4 MTP-3 arm, 78 444 -> 74 880 launches (-4.5 %), and byte-identical text with the switch on or off.
4. **A prefill A/B on a 37 GiB model needs alternating repeats; a single pair is noise.**  The first 5 246-token
   prompt pair on the Qwen4 Q8_0 3-device arm read 1 806.7 -> 1 937.0 t/s (+7.2 %), which three further alternating
   pairs did **not** reproduce (1 958.4 / 1 958.3 / 1 959.3 vs 1 958.4 / 1 964.7 / 1 953.6).  The decode arms were
   stable to ~0.2 % over the same three pairs (+2.4 % tg128, +2.6 % MTP-3), so the noise was in the prefill arm's
   first-run state (page cache / clocks), not in the change.  Quote prefill only from alternating repeats.

## r438 (2026-12-05, `TODO` #425 closed, release r438, `WORKLOG.md` 261205.009) — a REQUIRED offline test that fails deterministically on a delivery build and passes on the base IS a regression: block `0016` re-stubbed the conv-state writer block `0012` restores, and the tip is what is wrong

1. **The A/B is the whole argument.**  `test-llama-context` (all 19 cases, the 154 generated models) on one CPU-only
   test build: base `81a22ceb7` **154/154**, delivery tip r437 **148/154**, the 6 being `rollback` + `replay` on
   `inkling2-moe`, `lfm2`, `lfm2moe`, `lfm3`, `nemotron_h`, `nemotron_h_moe`.  "Deterministic on this box" was
   recorded at r421 as an accepted limitation; it was a regression.  A gate-49 failure is never a flake until this
   A/B has been run.
2. **The six are the SNAPSHOT rollback form**, not the delta-net replay form: mamba/SSM (`nemotron_h`), the LFM
   shortconv (`lfm2`/`lfm3`), Inkling 2.  The replay whitelist (`qwen35`, `qwen4exp`, `clover-moe`, the KDA archs)
   never reaches `build_conv_state_store` with `n_rs_seq > 0` -- which is why the delta-net port's "nothing reaches
   it" was true for those and false for the rest.
3. **A block is a LAYER, so a rung can lose a function the tip needs.**  r437's PR #436 restored
   `llm_graph_context::build_conv_state_store`'s `[TAG_RECURRENT_ROLLBACK_SPLITS]` body in block `0012`'s tree;
   block **`0016`** (the server layer) carried a hunk that deletes it again, so every rung from `0016` on --
   including the shipped tip -- is the r417 stub.  Only the tip is ever built, so no build, gate or `validate-set`
   check could see it.  `scripts/check-block-syntax.py` (check 13) does not catch it either: a stub is valid C++.
   **A semantic loss needs the behavioural arm (the CPU `test-llama-context`), not the syntax scan.**
4. **The fix keeps upstream's writer, not r437's variant.**  Block `0016`'s tree gets the base version of the
   function (`arange` + `scale_bias` + `cast` + `SET_ROWS` per conv layer): r437's `share_slot_rev` form is block
   `0012`'s and reads members a `0016`-rung tree does not have (compile-verified: splicing it faults on
   `share_slot_rev` / `s_slot_rev_cache`).  The delivery's own gated shapes are on the replay whitelist, so their
   graphs are byte-identical and no delivery measurement moves.
5. **`TODO` #418's levers are measured, and the prune it asked for does not exist.**  The `fattn-mma-f16` tiling
   axis is already the reachable set: every emitted `(head, ncols1, ncols2)` is selectable by
   `switch_ncols2`/`switch_ncols1`/`switch_head_size` and every TU carries at least one reachable head, because the
   head-size `continue` rules in `generate_cu_files.py` *are* the reachability prune.  `GGML_CPU_ALL_VARIANTS` is
   not a free knob: upstream rejects `GGML_BACKEND_DL=ON` without it and r401's per-arch `ggml-hip` library needs
   `GGML_BACKEND_DL` -- measured 17 objects/1.3 s (OFF pair) vs 252/91.4 s (ON pair, warm ccache), ~12 % of one
   arch's cold HIP compile.  Record: `benchmarks/2026-12-05-build-cost-levers.md`.
6. **A rung-level parse check is cheap enough to be a release check** (~12 s: only the files each rung changes) and
   it must be a RATCHET with an EXCLUDED list, not a pass/fail-from-day-one: 13 files' tip versions do not balance
   (preprocessor conditionals), and a scan that silently passed them would be an oracle that shrinks.

## r439 (2026-12-06, `TODO` #422 closed, release r439, `WORKLOG.md` 261206.001) — a rung is bracket-CLOSED by construction when every bracket PAIR is atomic, and the closure property of the blocks is a SEPARATE pass (a re-cut re-attributes lines and silently breaks it)

1. **The sufficient condition for a parseable rung is pair atomicity, and it is provable.**  Every bracket
   character of a balanced file belongs to exactly one pair whose closer follows its opener, so if both ends of
   every pair are present at a rung or both absent, the running depth is exactly "the number of open pairs whose
   closer has not been reached yet" — never negative, zero at the end.  Presence is a threshold (`add` present
   from its block on, `del` until it), so the condition is simply **the pair's two ends carry the same block**.
   Measures: r439's re-cut closes every construct the delivery owns this way (R7), and the gate count falls
   422 -> 76.
2. **A line can end TWO pairs** (`} else {` closes one and opens the next), so the ends must be merged with
   union-find and each CONNECTED COMPONENT equalised in one pass; equalising pair by pair oscillates on exactly
   those lines (measured: four lines flip-flopping every round, for ever).
3. **A component that spans more than one construct is a CHAIN, not a construct.**  Because of the `} else {`
   links, a file's whole body can fall into one component, and equalising it moves the FILE to the block that last
   touched it — measured on the first uncapped cut: block `0006` gained 2 533 lines of `ggml-cuda-try-fuse.cu` and
   block `0000` lost the file it created.  The cap (`RECUT_GROUP_SPAN`, 400 lines) is what keeps the repair
   local; the per-violation oracle handles what is left.
4. **The blocks' CLOSURE is not preserved by a rung repair — it must be re-established as its own pass.**  A
   re-cut moves lines between blocks and created **41** inversions (an earlier block using a later block's
   symbol) where the shipped r438 set read 0.  The r383 methodology's **R2(c)** ("a line arrives with the block
   that defines the symbols it uses") is the rule, applied as a pass driven by `check-block-closure.py`'s own
   findings: **41 -> 2** (within the ratchet of 32).  Do not re-derive the symbol table inside the re-cut tool —
   that would be a second copy of the checker's rules.
5. **A non-C text file must be owned per LINE, never byte-copied whole at the rung that first carries it.**  The
   byte-copy put every generated `tools/*/README.md` in block `0000` while the env names inside them are
   introduced by blocks `0008`/`0012`/`0014` — 29 of the 41 inversions above.  A file is byte-copied only when it
   is BINARY; the bracket oracle still applies to the C family alone (a markdown table and a CMake list are not
   nesting, so `no_oracle` files are owned by blame and never scanned).
6. **The rung count is INSTRUMENT-dependent — quote the gate's number.**  `scripts/check-block-syntax.py` (the
   gate) and `scripts/recut-chain.py` (the repair) lex differently: they disagree about 9 C-family files (raw
   strings / digit separators), so the tool EXCLUDES them and reads 53 where the gate reads 76.  The ratchet and
   every record use the gate's number; a tool-side "0" would be a claim about a different file set.
7. **A git blob must be read WITHOUT newline translation.**  `subprocess(..., text=True)` rewrites bare CRs to
   LF, so a captured log read 253 lines to the tool and 11 to `git blame`, and the tool refused the file.  The
   reader decodes the bytes itself and the materialisation writes with `newline=""`.
8. **An EMPTY file has ZERO lines, not one.**  The entry model cannot carry it (no line to own), so it takes the
   raw path; before that fix the re-cut silently DELETED `.gitmodules`, `py.typed` and two more placeholders —
   caught only by the tip-tree assertion, which is why that assertion is not optional.
9. **A repair oracle must be bounded to stay local.**  The first cut accepted an equal-count move into any unseen
   state, which wandered for thousands of line moves per file for no gain (measured: 9 492 lines moved vs 3 739
   for the strict form, with the same residual).  Strict decrease of the file's unbalanced-rung count, candidates
   filtered by the bracket sign the rung is missing, nearest-line-first, and a single call per file.

## r440 (2026-12-06, issue #440, release r440, `WORKLOG.md` 261206.002) — the slab's reserve is a term in the expert cache's fit, and a SPECULATOR is one of its terms: the arena on a card where the experts overflow depends on a feature that is not the cache

Measured on one RX 7900 XTX (gfx1100, 24 560 MiB, the reporter's own card class), Qwen4-35B-A3B UD-Q4_K_M,
`-ncmoe N -c 32768 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 --load-mode mmap`, MTP n2 where named.  One binary
throughout: the pre-change arms are reproduced with the knob that set the old value
(`MOE_EXPERT_CACHE_AUX_RESERVE_MIB=3584`), so no second build is needed for the A/B.

1. **An embedded MTP head was charged a SEPARATE draft's weights.**  `common_draft_reserve_derive` required an
   active `--spec-draft-kv-window` before it would derive, so a window-less embedded-head MTP run kept
   `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` (3 584 MiB) — a constant whose own comment says it is *the FIELD
   draft's footprint*, 2 647 MiB of which is draft WEIGHTS.  An embedded head runs the target's weights, which are
   already resident, already inside the `free_b` the slab measures, and therefore charged twice.  Aux
   3 584 -> 1 068 MiB, reserve 5.00 -> 2.54 GiB, arena **3 042.8 -> 5 545.3 MiB** (41.8 -> 76.2 % residency),
   decode **102.9 -> 113.0 t/s (+9.8 %)**, prefill **1 231 -> 1 383 t/s (+12.4 %)**, greedy text identical
   (`1fd947851197`, 128 tokens).  The window now only SHRINKS the KV term; a `-md` draft GGUF was never affected
   (it takes the other branch and is estimated from its own file).
2. **The transport region must yield to the arena, never the reverse.**  `work + arena floor + transport` failing
   is not a reason to lose the cache: the region is a prefill throughput feature and the arena is a decode
   multiplier.  Measured `-ncmoe 4`: the slab used to DECLINE (STREAMING, 73.4 t/s) and now yields the 640 MiB
   region and keeps **arena 2 212.9 MiB at 98.4 % residency, 96.7 t/s (+32 %)**, same text.  This is the trade the
   issue #440 reporter made by hand with `GGML_SCHED_STAGE=0` on issue #117, and it reproduces that arm to the MiB.
3. **The priming sizing cannot reclaim the reserve, and after (1) what it withholds is small.**  `r74`'s
   skip-extend is still correct (the extension runs before the first wide prefill's graph exists, which is the
   `hipGraphInstantiate` abort), so `MOE_EXPERT_CACHE_SIZE_AT_PRIME=1` leaves the reserve's unused part unmapped for
   the whole run: **5 545.3 -> 6 483.8 MiB** of arena (76.2 -> 89.1 %) and 112.5 -> 117.4 t/s (**+4 %**) at
   `-ncmoe 14`.  The same comparison BEFORE (1) was 3 042.8 -> 6 483.8 MiB (a 2.1x arena), which is why the knob
   read as mandatory on an MTP config: the withheld VRAM was mostly the double-charged draft weights, not the
   estimate's error.  The priming sizing now prints the withheld size, so the trade is no longer invisible.
4. **A fit failure must print the LADDER, not one knob.**  The reporter of issue #440 swept `-ncmoe` values for a
   session because the decline named `GGML_CUDA_SLAB_RESERVE_MIB` (the shape of the ladder) while the binding term
   was another feature's reserve.  The one-shot message now names every term with its size, marks the draft term
   as the speculative context's, and prints the `GGML_CUDA_SLAB_MIN_ARENA_MIB` value that would have fitted
   (computed, not suggested) — on the reporter's own arithmetic that is `1019`, the value they offered to measure.
   A message that names one knob is a message that costs a sweep.
5. **`-ncmoe` + MTP is a JOINT fit, and every term is an operator decision.**  Order of preference, measured or
   mechanical: `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` (recovers the reserve's unused part), `--spec-draft-kv-window`
   (shrinks the draft KV), `GGML_CUDA_SLAB_MIN_ARENA_MIB` (a smaller arena — below the shipped floor, so A/B it
   against `GGML_CUDA_SLAB=0`), `-ncmoe` (less device weight bytes), and `GGML_CUDA_SLAB_HEADROOM_MIB` last (it is
   the cushion every later outside allocation draws on: spending it is what r343's abort looks like).
   `COMMUNITY-CONFIG.md` carries the consumer-facing version.

## r441 — PR #437: the Qwen4-35B-A3B decode folds are bit-identical, and the text cannot see them

1. **Every one of the four items reproduces the unfused chain, so a text arm cannot tell whether the fold ran.**
   Measured with `llama-perplexity --kl-divergence` against their own fused-off arms (`ROCBLAS_USE_HIPBLASLT=0`,
   gfx1201 3x R9700 `-sm tensor`): mean KLD `-0.000000` at `--ub 1` and `--ub 8` on Qwen4-35B-A3B Q8_0 (0002/0003/0004),
   on a rank-256 **all-BF16-hc** requant (0001 + 0003) and on a merged-**BF16-`ssm_beta_alpha`** requant (0004's BF16
   arm) — and each arm's **max** KLD equals that model's own off-vs-off floor to the last digit (0.000065 / 0.000058 /
   0.000069), which is the run-to-run noise of *this box* at that shape, not a fold difference.  The census lines are
   therefore the oracle for the decision (`DIAGNOSTIC.md` §45).
2. **The fleet has no Qwen4 GGUF with BF16 hc weights or a non-Q8_0 `ssm_beta_alpha`.**  Every local UD/ggml-org
   Qwen4-35B-A3B file keeps both at Q8_0 (the contributor's "Q4_K_M (BF16 hc)" is a quant this fleet does not hold),
   so the BF16 arms were cut as **requants** of the local Q8_0 file with `llama-quantize --tensor-type
   hc_attn_down_inject=bf16 --tensor-type hc_attn_up=bf16 --tensor-type hc_ffn_down_inject=bf16
   --tensor-type hc_ffn_up=bf16 --tensor-type output_hc_down=bf16 --tensor-type output_hc_up=bf16` (all six: a
   half-converted file leaves the FFN mixers on the Q8_0 arm and measures the wrong class).  The A/B is on the code,
   not on the contributor's GGUF — and it is the *class* that matters: `hc_attn_*` alone is 20 of the 80 mixes.
3. **The gain is class-shaped, and the contributor's per-mode numbers hold on our models.**  `tg128`, interleaved
   rounds: Qwen4 Q8_0 (Q8_0 hc) 3x gfx1201 94.97 -> 97.91 (+3.1 %); the all-BF16-hc class on gfx1100 (1 card,
   `-ncmoe 24`, a Q4_K_M requant) **107.8 -> 134.8 t/s (+25.0 %)**, against the PR's own +23.2 % on that class; the
   same class on 3x gfx1201 76.1 -> 87.0 (+14.3 %); Flash-Next GSQ-IQ3_XXS (rank 320, i.e. 0001 inert) 68.1 -> 68.5
   (within spread).  A Q4-class BF16-hc model is where the mixer matters: on a Q8_0-weight model the hc mixer is a
   much smaller share of a heavier step.
4. **The delivery default's text is unmoved on all three arches** — gfx1100 UD-IQ4_NL `333 fbcf169a7d57` and gfx1151
   Qwen4 Q8_0 `331 356f123cd26e`, both exactly the r432 anchors, and MTP-2 verify widths re-read the same hash on
   both classes (`4992c5cb86fa` Q8_0, `620a89a3428c` BF16-hc).
5. **`GGML_CUDA_HC_UP_CENSUS` had no BF16 arm, and that is the vacuity trap this class always sets**: the rank-256
   BF16 admission is invisible in the text (it replaces the chain with its own arithmetic) *and* it was invisible in
   the census, so the delivery's own up-kernel oracle could not see it.  The BF16 arm now prints
   `up=bf16-lowrank256` / `up=bf16-band320` and its stand-down is the model switch `LLAMA_HC_MIX_BF16=0` (the chain
   is built instead, so no line appears at all) — `gate-hc-fusions.sh` grades both classes.
6. **The layer placement follows the code, not the feature's era.**  The r383 re-cut put the pieces of these four
   items in different blocks than their origin: the BF16 launcher and the combine kernels live in `0010` (the
   qwen4exp HC layer) while `qwen4exp.cpp`'s `build_hc_mix` gate is introduced in `0012`; the PLE conv matcher's
   current shape is `0012`; the merged `ssm_beta_alpha` fold's mmvq row-scoped picker, its include block and the
   `ggml_cuda_try_fuse` dispatcher hook all first exist in `0011` (so the whole fold lands there, not in the GDN
   layer `0005`); and `graph_optimize`'s fusion alloc-dep loop is `0016`'s.  A hunk is placed in the block that owns
   the line it edits, which is what keeps `check-block-closure.py` at its recorded reading (2 pre-existing block-0000
   edges, inside the ratchet).

## r442-wip — the D104 typed-instance port's FA residual is CODEGEN at the VGPR cap, and the 134-shape matrix's noise floor is ~±3-4 % (`TODO` #403 CLOSED; blocks `0004`/`0005` untouched)

1. **The 134-shape `FLASH_ATTN_EXT` matrix has a ~±3-4 % day-to-day noise floor, and two of its shape groups are
   unusable at that resolution.**  The same tree (`2ab780e9b`) re-measured 2026-12-06 against its 2026-11-30 baseline
   reads **124 of 133 shapes within ±2 %**, 8 faster, 1 slower (worst 1.039x).  Two consequences: a >2 % reading on a
   single 3-run pass is a weak claim, and the narrow hsk 128 `q8_0` `nb` 1/4 shapes (87-116 us) must not be quoted at
   all — **both** arms scatter 15-19 % there and a focused rerun reverses the ordering (matrix A 93.66 / B 106.08 us;
   focused A 116.31 / B 106.46 us).  Judge a shape by a focused, alternating rerun, never by one matrix pass.
2. **The matrix's revision changes with the base, so compare on the shape parameters, never on the printed key.**  A
   `2ab780e9b`-era `test-backend-ops` prints 134 lines (133 unique) and `e2abacd0e` prints 155 (152 unique): the newer
   base adds shapes and a `mask_padded` field, so the full parameter string never matches across the two.  Normalise
   the extra field and intersect; `archive/work/upstream-rebase-261130/fa134-ab.py` keys the whole string and therefore
   reads "no shapes in common" on a cross-revision pair.
3. **The port's `q8_0` prefill residual is the generated code at the 256-VGPR cap — do not re-derive the ruled-out
   list.**  `q8_0` hsk 256 GQA 8 kv 32768, focused alternating runs, tight to <1 %: `nb=1024` 14.09 -> 15.24 ms
   (1.082x), `nb=2048` 26.89 -> 29.60 ms (1.101x), pre-port arm `2ab780e9b` versus the r441 tree.  Ruled out by
   measurement: the kernel **instance**, grid (16384,8), workgroup, **VGPR (256 both)**, LDS, config row,
   `parallel_blocks` (8 both), the `ncols2` rule, `mma_tile_sizes`, the sched-fence/`iter_barrier` structure, the
   q8_0 native loader (`GGML_CUDA_FA_KV_NATIVE=0` keeps 1.076x), and register pressure — the port spills **less**
   (432 B vs 624 B scratch).  The compute loop's source is line-identical apart from the post-D104 staged-prefix
   select, inert at `n_stage == 0`.  A repair would be a *tuning* change (an RDNA4 head-256 prefill-row A/B, r372's
   RDNA3_0 precedent), which moves the prefill arithmetic and owes a KLD point + greedy text per arch.
4. **"Unreachable FA instance" has TWO independent causes; keep them apart.**  (a) **`V > K` in bits** — a cache pair
   can only reach `-ctv` <= `-ctk`, so 31 of the 81 emitted pairs are dead for every family (block `0004`'s note,
   `TODO` #411's emitted-file prune, closed as not-a-build-time-win).  (b) **The tile family's single-type select** —
   `ggml_cuda_flash_attn_ext_tile()` takes one pair from `ggml_cuda_fattn_tile_type()` ->
   `ggml_cuda_fattn_native_ggml_type()` (no `GGML_TYPE_F8_E4M3` case, so F16) and `FATTN_TILE_CASE(TK)` instantiates
   `<TK,TK>` only, so an `f8_e4m3` tile TU and every mixed tile pair are dead *whatever the cache holds*.  The **mma**
   and **vec** dispatchers enumerate mixed and `f8_e4m3` pairs and the host picks from the real K/V types, so those
   TUs are reachable and must be kept -- "the mixed pairs are dead" is only true of the tile family.  Removing the dead tile set costs 1 TU at the shipped
   default / 72 at `GGML_CUDA_FA_QUANTS=all` and **zero** at runtime, and needs a tile-specific define split (the
   `GGML_CUDA_FA_<TK>_<TV>` defines are shared) whose failure mode is a SILENT fall back to F16 tile staging: do it at
   the next touch of the instance generator, not as its own change (decision recorded, `TODO` #403 CLOSED).
5. **The pre-port FA structure is rebuildable, and that is what makes the control cheap.**  `2ab780e9b` in
   `~/llama.cpp` *is* the r383 FA structure (per-type tile cases + one runtime-typed mma instance); two builds in the
   one warm source path plus six matrix passes is ~20 min and replaces "unexplained" with "Unexplained by X, Y, Z".

Record: `WORKLOG.md` 261206.006, `archive/work/upstream-rebase-261130/Q8-PREFILL-FOLLOWUP.md`.  **The `-wip`
suffix is deliberate: no delivery patch changed, so this session cut no release and `r442` stays free for the next
one that does** (the label records the session's revision candidate only).

## r442 (2026-12-06, contributor PR #438, release r442, `WORKLOG.md` 261206.007) — the pipeline's stage-slot events belong to the backend that OWNS the slot memory, at both ends of a slot's life (a fill's wait and a consumer's free record)

1. **The pipeline's slots are per BACKEND (`stage_buffer`/`stage_upload`/`stage_wait`), but the slot INDEX is shared by
   the graph.**  On a `-sm layer` split with an **odd depth**, slot `b` is filled alternately by the two devices'
   backends (depth 3: the same index names X's memory, then Y's, then X's).  `sched->pipe_backend[b]` is the backend
   of the slot's last *successful* fill -- `sched_pipe_issue` sets it only after `stage_buffer()` returns a slot --
   so it names the other device on every second fill, and after a REFUSED fill it still names whichever device
   filled last.  `>= 2` devices with an EVEN depth happen to map each slot to one backend; that is a parity
   coincidence of two devices, not a property of the code.
2. **Two defects follow, both measured on stock r441** (2 devices `-sm layer`, host-expert MoE, depth 3): (a) the
   fill's wait named that stale/foreign backend, so it bound a **cross-device stream event** (9 in one 117-split
   prefill) and never ordered against its own slot's last reader -- an overwrite race whose window is that reader's
   in-flight compute; (b) the consumer recorded its FREE event on that name while the recording stream is its own, so
   once a fill was refused on one device, `hipEventRecord` of device A's event on device B's stream aborted:
   `ROCm error: invalid resource handle` in `ggml_backend_cuda_event_record`, at the first long prompt.
3. **The fix names the backend that owns the slot memory at both ends** -- the fill waits on `split->backend_id`'s
   free event, the consumer records `split_backend_id`'s -- and they are ONE contract: a slot's free event is
   recorded by its consumer and waited on by its next filler, both on the slot's owner.  Nothing changes on one
   device (one backend) or under `-sm tensor` (the pipeline declines for a backend that stages through
   `stage_input`), which is why every existing arm stayed green and why the class needs its own 2-device arm.
4. **The refusal is a DESIGNED state, not an exotic one.**  The transport region is carved per device when that
   device's wide compute view is placed, so the pass before the placement refuses by design (the backend's own WARN
   names that cause); the other cause is `region / depth < the split's set`.  A per-device refusal hook is NOT
   shipped (maintainer's decision, 2026-12-06): the review reproduces the abort with a scratch-build injection and
   `gate-stage-keepup.sh` section E pins the shape, the staging census and the text.  Do not "simplify" E to one
   device -- every arm of it is vacuous there.
5. **The hunks land in different blocks because the owning LINES do** (`0007` the fill helper, `0012` the record,
   whose current form sits under `sched_pipe_unrepoint`'s comment block).  A re-cut must keep that split: moving
   either hunk earlier lands it on a form a later block rewrites, and the fix silently disappears at the tip.

Record: `WORKLOG.md` 261206.007, `scripts/gate-stage-keepup.sh` section E, `archive/work/layer-stage-event-r434/`,
`patches/README.md` blocks `0007`/`0012`.


---

## r444 (2026-12-06, the 261206 re-base's HOP-8 **re-cut**, release r444, `WORKLOG.md` 261206.022) — a re-cut is done when the block set REPRODUCES the carry tree, and every line a hop resolution invented must be folded back into a block

The 261206 re-base carried 169 upstream commits as a **carry chain** (`c63741289`, tree `e5fa872a`) and then
re-cut `patches/` at the new base (`c59af87cb`).  The two artifacts are not the same thing, and the gap between
them is where a re-base loses delivery code.  `archive/work/upstream-rebase-261206/LEDGER.md` (the HOP-8 re-cut section)
is the narrative; the rules are these.

1. **The acceptance test of a re-cut is the TREE, not a reading or a gate ladder.**  `git rev-parse
   rebase-261206/set^{tree}` must equal `git rev-parse rebase-261206/carry^{tree}` (`e5fa872a…` here).  A
   different tree is a re-cut defect, never tolerated drift.  The set passed only after 13 deltas were folded
   back (item 2); before that it reproduced `70aafb16` in 13 files and every patch applied "cleanly".
2. **A hop RESOLUTION produces delivery lines that no block patch can carry, and they are invisible to every
   existing instrument.**  `preserve.py` tracks names (they survive), the guard counts functions, every text gate
   hashes the tip, and `validate-set.sh` only proves the patches apply.  Nine of this re-base's thirteen deltas
   were carry-chain work: `f824199cb` (the FA fully-masked-group bitmap gated on `mask->ne[2] == 1`),
   `1f2a5241f` (`test_flash_attn_ext`'s parameter positions), the HOP-3 HC16 producer slot on upstream's strided
   unary, the HOP-4 Pascal DP4A mmvq row, the HOP-5 mmvq `should_use_mmq_few` `dst` argument at four delivery
   call sites, the HOP-7 Inkling `depth_mix` union, the short-conv `past_is_cell` fix, the `find_slot_ring`
   shared-cell SWA eviction, and `0301`'s two `qwen4exp` adaptations.  **Fold each into a block at the re-cut;
   the table of where they landed is `patches/README.md` → *The r444 re-cut*.**
3. **A folded-back delta goes to the LOWEST LAYER that can own it, not to the last block that touches the file.**
   The rule is `archive/work/patch-restructure/LAYER-MAP.md` §7 + `patches/README.md`'s *How the set is built*: the
   block whose label covers the feature owns the line (the FA bitmap → `0004`, the mmvq signature surface →
   `0003`, a matcher fix → `0011`, the context seams → `0012`, the kernels → `0007`), and where a **later** block's
   patch rewrites that region the delta is re-applied after the rewrite so every rung stays monotone (the
   short-conv fix is added by `0011` and still present at `0012`'s and `0016`'s rungs, both of which rewrite
   `ggml-cuda-try-fuse.cu`) — the promotion procedure's "retried at each later rung" rule, `MANIFESTS.md` →
   *Promotion re-cut* step 3.  Placing by "the last block that touches the file" looks equivalent and is not: it
   parks an F2 signature change in the F6 server block.
4. **The mechanical way to derive a block's rung for a file a LATER block also touches** — invented and used four
   times here (`server-context.cpp`, `qwen4exp.cpp`, `unary.cu`, `llama-kv-region.cpp`): the rung at block `N` is
   the carry tree's file **with every later block's hunks reverse-applied**, i.e.
   `git checkout rebase-261206/carry -- <file>` then, descending, `git apply -R --3way --include=<file>
   patches/<later block>.patch`.  It is exact by construction, so a 5000-line "conflict" whose *theirs* side is a
   5-line call (upstream restructured a file the block MOVES) stops being a hand-merge.  A re-cut conflict is not
   a hop conflict: the hop resolved against the delivery's file, the re-cut replays a block PATCH against
   upstream's rewritten file.
5. **A temporary block makes the upstream commit that carries it a NO-OP on the carry chain**, and that is the
   signal that it is time to retire it.  Upstream `74e7f4465` (#33626, the Qwen4 family) was carried as "skipped,
   already in the tree" because temporary block `0301` had back-ported it.  `0301` retired at this re-cut (D201,
   `TODO` #426 closed): `n_default` 20 → 19, `n_temporary` 2 → 1, and its two hand adaptations in
   `src/models/qwen4exp.cpp` (the dense branch **falls through** to the shared-loop MTP head; `n_ff_exp` keeps
   `std::max<int64_t>(n_expert_used, 1)`) were **ported into block `0010` before the deletion** — deleting first
   would silently drop the MTP head on a dense Qwen4, and no gate reaches that path (no dense checkpoint exists on
   this box: it is a review read and an accepted limitation, not a test).
6. **A retirement needs FOUR `FILE-SET-RETIREMENTS.tsv` rows, not one.**  Besides the block itself, upstream
   absorbed three files the retiring set still added lines to (`conversion/qwen4exp.py`, `tests/test-chat.cpp`,
   and block `0000`'s two `src/llama-vocab.cpp` lines), so `check-rung-file-sets.py` reports `LOSS`/`SHRUNK` for
   them.  Tree equality cannot see this class (the content is in the base); the rung check is the only instrument.
7. **A `CONTRIBUTORS.md` row that names a retired block makes `check-credit.sh` exit 2 with NO message** — it
   shells `ls patches/NNNN-*.patch`, gets nothing, and `set -euo pipefail` kills it before it can print.  Move the
   row to the block that carries the content now (here `0301` → block `0010`, form `author` → `register`, because
   upstream's commit is the contributor's authorship).
8. **An optional artifact is stale the moment the default tree moves.**  `validate-set.sh` check 8 fails on the
   first stale one; both `0100` and `0101` were re-cut on `e5fa872a` (the `0101` cherry-pick applied cleanly, the
   `0100` one needed a single union: its `extract_outputs()` lambda had to take upstream's `t_embd_span` /
   `output_embd_spans()` form), and gate 47 re-ran on the cumulative tree.  An artifact is re-cut **in the same
   pass, before the first `validate-set.sh`** (`MANIFESTS.md` → *Release cycle*).
9. **`apply-all.sh`'s tree check compares against `release.json.tree`**, which still names the previous release
   while a re-cut is in flight — it applies the series and then exits 1.  Cut with `git am`, run `make-release.sh`,
   then prove the patches on a fresh clone (`RDNA_BRANCH=<throwaway> scripts/apply-all.sh`): strict `git am`,
   tree equality, and the **deterministic tip** (`dcbe46b7a` for this set, reproduced in a fresh clone) — that is the only value
   `release.json.tip` may carry.
10. **A BUILD gate owes `ldd -r`, and a reused scratch build dir lies about which libraries it just built.**  A
    shared library is allowed to carry undefined symbols, so gate 47's `all` build reported PASS at r443 while
    optional `0101`'s `libggml-hip` held ten undefined `ggml_cuda_flash_attn_ext_tile_case<…,q8_0,{q4_0,q5_1}>`
    instances (`TODO` #442, closed at r444: the gate now runs `scripts/check-shlib-symbols.sh` over its own build).
    Two operational facts came with it: the soname's patch level moves with the build
    (`libllama-common.so.1.1.0` vs `.1.1.1`, same size), so a **reused** scratch `bin/` can hold a previous tree's
    library — the gate clears the versioned libraries first, or the check judges the wrong file — and the check must
    be negative-tested on a synthetic `.so` with an undefined symbol, because a green run over libraries that happen
    to resolve proves nothing about the check itself.

## r445 (2026-12-07, `TODO` #444 closed) — a per-graph pool cache may be freed only when the POOL says it is the newest allocation, and the 261206 re-cut's own lesson: `git diff A B` is not `git diff B A`

1. **The fact.**  The device pool is a bump stack whose `free` asserts LIFO, and `pool_stack` (which owns the
   per-graph caches' blocks) tracks only ITS entries — every plain `ggml_cuda_pool_alloc` temporary is invisible to
   it.  So "top of `pool_stack`" is not "top of the pool".  The r414 fix (clear the BF16 src1 cache at
   `ggml_cuda_mul_mat_id`'s exit) is correct **only when the cached block is newer than that caller's three plain
   blocks**; it is not, when the cache block is the *graph's first allocation* — a fused producer fills it at the
   first statement (`ggml_cuda_op_dsv4_hc_pre` → `bf16_src1_cache_put`), and `mul_mat_id`'s plain blocks come later.
   Measured: `test-llama-archs -a qwen4exp` aborted (exit 134) in `ggml_cuda_pool_vmm::free` freeing **32768 bytes
   at offset 0** while the pool's top stood 528 KiB above it (`GGML_CUDA_POOL_TRACE` named the reserving site).
2. **The rule.**  A cached (graph-lived) pool block is released through the pool stack, and the stack frees it **only
   when the pool answers that it is the newest live allocation** — `is_newest(ptr, size)`, i.e. the block's **END**
   is `pool_addr + pool_used`, with a wide-band block never eligible (it was never part of the bump stack).  A block
   that is not the newest stays dead-but-live and `pool_stack_release_all()` drains it top-first at graph end.  Two
   corollaries: the stack entry must carry the **device** pointer (the LIFO is about device addresses; handing it the
   host wrapper defers everything and *creates* out-of-order frees), and a comparison against the block's **start**
   is the same mistake inverted (`pool_used` is the newest allocation's end).
3. **Why it stayed hidden.**  It needs a graph whose first statement populates the cache (a hyper-connection pre-op)
   *and* a later `mul_mat_id` with a converted src0 — `test-backend-ops -o MUL_MAT_ID` alone never builds that order,
   which is why the op matrix was green while the metadata-built fixture graphs aborted.  Nine arches were affected.
4. **Gates.**  `scripts/gate-fused-probe-splits.sh` — its FIXTURE ladder is the class-wide instrument and is now
   **PASS** (it was REPORTED for this row), and its seven `--kv-unified` SERVER arms must be run with **`NGPU=3` on
   this box**: the Flash-Next model is 94 GiB and `NGPU` defaults to 1, so a one-card arm fails at load with
   `unable to allocate ROCm0 buffer` (the same box rule as `gate-gdn-epi.sh`'s `GPU_MERGED`).  Also
   `test-llama-archs` on the nine fixture arches, the r414 arm (`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16 -o MUL_MAT_ID -p
   f8_e4m3`), `-o MUL_MAT_ID` (no abort; only `TODO` #453's four value failures), `-p type_a=f8_e4m3` 4/4 and
   `gate-hc-base-copy.sh` (the hc base copy's own per-statement release).
5. **The re-cut's lesson (this entry's second half).**  `git diff A B` transforms A into B; running the fold-in pass
   with the arguments reversed applied "cleanly" and changed **nothing**, which is indistinguishable from a
   successful fold until the tree check fires.  In a re-cut, the acceptance test is the tree — a patch that applies
   without error is not evidence that it did anything.
6. **Independently confirmed from a real model (issue #448, 2026-12-07), and the two conservative answers it
   leaves.**  [@tmiland](https://github.com/tmiland) hit the same defect from a shipping workload rather than a
   fixture: `Qwen4-35B-A3B-GSQ-RCO` IQ3_XXS on r442 aborted 3/3 on the FIRST prefill (`pool free OUT OF ORDER:
   freeing 8388608 bytes at offset 0`, live extent 50 364 416, backtrace `ggml_cuda_mul_mat_id` →
   `bf16_src1_buf_del`), diagnosed it to exactly this rule (top-of-`pool_stack` is not top-of-pool, and the r414
   clear only covers a block allocated inside its own fallback) and wrote an equivalent fix (`block_is_at_top`).
   Two differences are deliberate and cost nothing measurable, and they are recorded so a later reader does not
   read them as bugs: (a) `is_newest` answers **false** for a slab wide-band member, so a wide-served cached block
   is deferred to `pool_stack_release_all` at graph end instead of freed at its kill — safe (the band's own `free`
   is order-independent) and, on every arm measured here, invisible: the census reads `dead=0` in all of them, so
   no wide-served tracked block is ever killed mid-graph; (b) `pool_stack_pop_dead` queries the pool of the
   CURRENT stream (`pool()`), not the entry's owning pool, which can only over-defer across a concurrent-stream
   boundary (`stream_mapping`), never free out of order.  Making both exact is a one-line change each in
   `0014`/`0016` if an arm ever shows a deferral that matters; it was NOT made at r450 because it is unmeasurable
   here and the tree is already the fix (the reporter's own measurements, and `test-llama-archs -a qwen4exp`'s
   nine-arch ladder, are the negative tests of the class).

## r446 (2026-12-07, `TODO` #453 closed) — a captured graph's replay identity must compare each SOURCE's TYPE: two types with the same block geometry are invisible to data/ne/nb, and a replay then runs the captured kernel's dequantisation

1. **The fact.**  `ggml_cuda_graph::src_properties` — the per-source half of the guard that decides whether a
   captured graph may be replayed — carried only `data`, `ne` and `nb`.  A source's **type** is what selects the
   kernel family (its dequantisation, `blck_size`, and the predicates `ggml_is_quantized` / `ggml_needs_scale` /
   `ggml_cuda_should_use_mmq`), so two graphs whose sources agree on pointer and geometry but not on type are the
   SAME by that guard and different to the GPU.  Measured: `iq3_s` and `q3_K` are both **110 bytes per 256-element
   block**, and `f16` and `bf16` are both **2 bytes per element**, so the guard matched and replayed a graph
   captured for the other type: `test-backend-ops -o MUL_MAT_ID` read **1504/1506 with graphs ON** (NaN for
   `q3_K n_mats=37 n=3`, ERR ~0.5 for `bf16 n_mats=8 n=4`) and 1506/1506 with `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`.
2. **The rule.**  A replay guard compares exactly what the capture baked in, per source: **`data` + `type` + `ne` +
   `nb`** (and per node the header verbatim).  `ggml_cuda_graph_props_store` now records the type and
   `ggml_cuda_graph_props_match` compares it.  The node-side memcmp already covers the node's own type; only the
   SOURCE side was open.  This is a *capture/replay identity* fix — never a kernel fix: the kernel was right, it was
   the wrong kernel.
3. **Why it stayed hidden, and why it is not hypothetical.**  It needs two graphs that collide on the cache key
   `{first-node data, n_tokens, first weight, shape sig}` AND on the whole node/source property set, which a real
   model cannot produce (a weight's type is fixed per tensor) but a test harness does: `test-backend-ops` recycles its
   context and backend-buffer ADDRESSES across cases, so case *n+1* rebuilds the same graph at the same addresses.
   The skipped-slot (`skip=1`) cases only STARTED RUNNING on CUDA when upstream `d27064223` removed its exclusion
   (HOP-11 of the 261206 re-base), which is what made the state reachable at all.  **The same gap exists in
   unadulterated upstream** (its `node_properties` records the same three fields), so the candidate is
   `upstream/graph-replay-src-type/`; `TODO` #454 tracks filing it.
4. **Measuring the guard's cost, because the guard runs on EVERY `graph_compute`.**  A 200-token decode (4B Q8_0,
   3 GPU, `-sm tensor`, `GGML_CUDA_GRAPH_TRACE=1`) prints the **identical** census before and after the change:
   `direct=777 replay=26715 capture=390 properties_changed=6`, and the generated text is byte-identical.  A model's
   types do not move at a fixed address, so the compare can only prevent a wrong replay, never force a recapture.
5. **Gates.**  `test-backend-ops -o MUL_MAT_ID` 1506/1506 on each of the three ROCm backends with graphs ON (the
   full matrix), `-o MUL_MAT_ID -p type_a=f8_e4m3` 111/111 x3 and the r414 arm
   (`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`) unchanged, coherence `1c5d32ac537d`, `gate-prefill-logits` 0.000000 /
   100.000 %, cross-arch `aa6691ba9089`.  The instrument that localised it is `GGML_CUDA_GRAPH_TRACE=1` (which names
   every capture) plus a temporary per-compute key/property dump — the trace alone says a capture happened, never
   which ENTRY it landed in.

## r447 (2026-12-07, `DECISIONS.md` D207 AMENDED) — the MTP draft vocabulary is THREE-WAY: an explicit runtime subset wins over a file's `d2t` trim, and on a `d2t`-trimmed head the subset's scatter ids are the table's MAPPED token ids

1. **The fact.**  Two mechanisms can shrink the MTP draft's scoring width and they are not substitutes.  Upstream's
   `d2t` is DATA-DRIVEN: a file that carries the table ships a head already trimmed to `d2t->ne[0]` rows and row *i*
   is draft token `d2t[i]`.  The delivery's `--spec-draft-mtp-vocab N` is a RUNTIME cutoff over the head the MTP graph
   scores with, so it works on any qwen35/qwen35moe/qwen4exp/gemma4-assistant file.  An earlier ruling retired the
   runtime form on the premise that `d2t` subsumes it; it does not (and no GGUF on this box carries a `d2t` tensor, so
   the data-driven arm is inert here).  Both ship, with the explicit flag winning.
2. **The rule (precedence).**  `--spec-draft-mtp-vocab N > 0` → the runtime subset of the head the graph scores with;
   else a file with `d2t` → upstream's trim and scatter; else the full head.  **One scatter per graph, never both**, and
   the context constructor prints the arm it took (`-lv 4`), so a claim about which arm ran is checkable.  A request
   that cannot be honoured warns and falls back in this order: requested subset → `d2t` if present → full vocabulary.
   Upstream's `GGML_ASSERT(head_w->ne[1] == model.d2t->ne[0])` is an assert on the LOADED head and is never weakened: if
   it fires, the subset was built from the wrong tensor.
3. **The `d2t`+`N` composition.**  On a `d2t`-trimmed head the subset is the first `N` **draft rows** (`N < d2t->ne[0]`),
   its scatter ids are `d2t[0..N)` (read back once at context creation — no per-token cost, no new op), and the BPE
   merge-order guard is applied to the **mapped** ids: a table whose prefix is not merge-rank-monotonic is declined with
   a warning and the `d2t` path runs.  The CONTROL/USER_DEFINED augmentation applies only on the untrimmed arm — on a
   trimmed head there is no row to copy for an id the table does not contain.  The memory/throughput inequality becomes
   `N * n_devices < d2t->ne[0]` (the old one named `n_vocab`).
4. **What the guard does NOT cover.**  A model whose MTP block has its own `nextn.shared_head_head` is still declined:
   the subset is built from `output`, so the graph's `head_w == mtp_draft->src` test would fail and the census would
   claim an arm that did not run.  Decline + the census warning is the honest form; supporting it needs the subset to be
   built from that head too.
5. **Gates.**  `tests/test-mtp-draft-vocab` (restored; per-context and concurrent creation, `-inf` exactly outside the
   subset, finite logits identical to the full head: max |diff| **0**), the `-lv 4` census arms (`full vocabulary` /
   runtime subset / `d2t` trim / both fallback warnings), `scripts/gate-spec-purity.sh` (plain == draft-mtp on 3
   devices), the MTP four-axis protocol, and the text arms: the default path is **byte-identical** to the previous tree
   (`1c5d32ac537d`) and the trim's arms reach the same text as `--spec-type none`.
6. **Found while landing it, and NOT caused by it:** upstream's `d2t` scatter (a 3-D `ggml_fill(1, n_vocab, n_outputs)`
   + `set_rows` through the I64 table) **aborts** under this delivery's `-sm tensor` —
   `ggml-backend-meta.cpp:1551 GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1)`, at the draft context's
   `sched_reserve`.  The delivery's own subset scatter is 2-D and runs on the same split, so the runtime arm serves a
   `d2t` file on a tensor split where the data-driven arm cannot.  `-sm layer` (or one device) is the workaround;
   `HANDOFF.md` carries it as the open item.

## r448 (2026-12-07, `TODO` #450 closed, `DECISIONS.md` D206) — a max-min share is judged against the split's OWN fair share, never by a ratio of two printed budgets: a capped tail slot and an uneven split are the same NUMBER and different FACTS

1. **The defect.**  `gate-prefill-fairness.sh`'s HARD `share split` check required >= 80 % of the steps that carried
   both prompts to print two budgets within 1.05 of each other, and **failed ~40 % of runs on a CORRECT max-min
   split** (4/9 on one tree, 3/8 on another, and the same 10/13 = 77 % on the r376 control build a release earlier).
   The mechanism, from the `-lv 5` census: one request reached the server a whole 2048-token window before the other
   (the first step printed `id0 budget = 2048`, i.e. ONE active slot holding the entire window), the pair never
   re-synced, and the end of the run printed three capped steps -- `917/1131`, `516/1532`, `4/516`.  Every one of
   those is `min(remaining, share)`: a slot with 916 tokens left is *given* 916.  The check counted them as uneven,
   11 of 14 even steps is 79 %, and the gate was red on a correct configuration.
2. **The rule.**  Judge each step against the split's own fair share -- the largest budget in that step, which is what
   an uncapped slot receives -- not against a ratio of the two printed numbers:
   * every slot whose remaining prompt is >= that share must have received it (one token of integer-truncation
     slack, because the loop divides a shrinking budget);
   * a slot whose remaining prompt is BELOW the share is a **capped** tail slot: it must have received exactly what
     it had left (`budget == left` within one token), which is the split working and is a CHECK rather than an
     excuse;
   * a step that hands EVERY slot (about) the whole window is the slot-order fill (`LLAMA_SERVER_PREFILL_FAIR=0`),
     counted uneven.  One slot near the window is NOT that signature -- it is what a pass looks like when the other
     slot is capped (`4/516` of a 520-token pass).
   **No step may be uneven**, and the 80 %-of-steps floor is retired: it existed only to absorb the capped steps this
   rule now judges exactly.  A share split is therefore a property of EVERY step, which is also what makes it a gate
   rather than a statistic.
3. **The remaining prompt is reconstructible gate-side**, and that is what made the repair a gate change and not a
   server change: the census's own `added` counts accumulate per slot, and each response carries
   `timings.prompt_n`, so `left = prompt_n - sum(added so far)`.  Prefer this over adding a field to a shipped
   `SLT_DBG` line: a gate that needs `-lv 5` already has the numbers.
4. **The drift is real and must be removed, not tolerated.**  Two `requests.post` calls from two threads can be
   admitted a whole step apart, and once the pair is offset it never re-syncs, so the census describes a drifted
   pair rather than the policy.  `measure_share` now discards a pair whose first step carried one slot and re-runs it
   on fresh texts (up to four attempts).  Measured: six of the ten certification runs hit the race and discarded it.
5. **A repaired criterion needs the OLD one as its negative control.**  `share_split_pre()` is kept solely for
   `--self-test`, which replays both against three synthetic censuses -- the measured tail shape (accept: 0 uneven of
   14), the r373 2:1 order bias from the running budget (reject 4/4), and the FAIR=0 whole-window fill (reject 4/4) --
   and requires the pre-fix criterion to FAIL the correct run (11/14 = 79 %).  A criterion change with no such
   control is indistinguishable from a criterion weakened until it passes.
6. **The certification.**  10/10 consecutive full-gate runs PASS on tree `1262468c`, each reading 15/15 steps judged,
   0 uneven, worst ratio 1.00; `--self-test` PASS with the FAIR=0 arm rejected on `admission`, `fairness` AND
   `share split`; `gate-prefill-duty.sh` PASS on the dense 4B, the 27B + `draft-mtp-adaptive,ngram-mod` 2-GPU
   `-sm tensor` shape and the 35B-A3B `-ncmoe 40 --host-experts pool` 3-GPU shape.

## r449 (2026-12-07, `TODO` #449 closed) — a `supports_op`/`offload_op`/`supports_buft` narrowing is a CAPABILITY change, and the oracle for a capability is a MODEL LOAD, not an op matrix

1. **The rule.**  When a probe starts REFUSING something it used to accept — a weight type, a buft, an op form, a
   case — every op-level arm stays green and the feature is still gone: `test-backend-ops` builds its own tensors,
   so it cannot see a weight that now has no buffer, and a `supports_op` verdict is not a model.  The oracle is one
   `llama-cli -m <a model whose weight type/op form the narrowing now rejects> -n 1 --single-turn` (a load and one
   token, seconds), chosen from the delivery's own models; `GGML_SCHED_DEBUG=2` when the question is which backend a
   node landed on.
2. **Why it is a standing rule and not a one-off.**  At HOP-6 of the 261206 re-base, upstream's `3fcb10c06`
   (#33190) made both backends' `GGML_OP_SSM_CONV` probe reject the **F16** `blk.1.ple_conv1d.weight`; the loader
   then had no buft for it and **Qwen4-35B-A3B would not load** until HOP-7 fixed the placement hint
   (`5ca14aabb`).  No ladder arm saw it: the first thing that tried to load the model was `gate-ple-conv.sh` at the
   NEXT hop.  The hop's own `test-backend-ops` runs, the FA matrix and the KLD point were all green.
3. **Where it lives.**  `AGENTS.md` -> *Pick the gate for what you changed* (the durable half: what a consumer and a
   future session read) and `archive/work/upstream-rebase-261206/PROCEDURE.md` §5.1 step 5b (the campaign half, for the next
   re-base).  A docs-only change owes no gate.

## r451 (2026-12-07, `TODO` #445 closed, `DECISIONS.md` D205 confirmed) — upstream's `im2col`+`MUL_MAT` PLE conv is a 4.2-4.7 % PREFILL LOSS on the shape it serves: an im2col buffer plus a K=4 matmul is not cheaper than the delivery's fused elementwise fold

1. **The numbers** (three arms, tree `dd37bd234`, qwen4exp 35B-A3B Q8_0, 3 GPU gfx1201 `-sm tensor`,
   `llama-bench -p 512,2048 -n 64 -r 6`): the delivery's fold **2881.70 / 2849.50 / 95.64**, upstream's
   `im2col`+`MUL_MAT` form **2752.76 / 2733.85 / 95.41**, the unfused 4-tap chain **2905.24 / 2848.00 / 92.30**
   (`pp512` / `pp2048` / `tg64`).  So upstream's form costs **4.2-4.7 % of prefill**, the fold is at parity with
   the unfused chain at prefill, and the fold is **+3.6 %** at decode.
2. **The rule.**  A depthwise conv with `kern = 4` is NOT a matmul: `im2col` materialises a
   `[kern, n_tokens, hc_dim]` buffer (at `C = 8192` that is the whole cost) and the GEMM's reduction depth is 4, so
   the form pays a full-tensor copy to replace 4 muls.  The fused elementwise fold is the right shape, and at
   T=1 the launch count is the whole op (~120 launches per token over 9 hc layers for `im2col`-free forms: 4
   shifts + 4 muls + 3 adds + casts), which is why `im2col`+`MUL_MAT` (2 launches) sits with the fold at decode
   and both beat the chain by ~3.6 %.
3. **A hybrid matcher needs a graph that produces the shape.**  Extending `ple_conv_check` to the `im2col` form
   would only fire on a graph this delivery does not build (D205 keeps the 4-tap chain), so it is dead code, not
   an insurance policy.  Adopting upstream's graph instead is a measured prefill loss.  Both endpoints the row
   named are therefore closed by one measurement, and nothing is dropped (`benchmarks/2026-12-07-ple-conv-two-form-ab.md`).

## r450 (2026-12-07, `TODO` #446 OPEN, `DECISIONS.md` D209) — the mask-less many-query WMMA launch is WRONG on RDNA3_0/RDNA3_5 at head 40 and 72, and right on RDNA4: an op-matrix arm with a mask-less `nb = 256` case is the only thing that can see it

1. **The fact.**  `!mask && Q->ne[0] <= 256 && Q->ne[1] >= 128` selects `BEST_FATTN_KERNEL_MMA_F16` (upstream #32930,
   carried at HOP-4).  Measured with `test-backend-ops -o FLASH_ATTN_EXT` on a mask-less `kv=256 nb=256` case, F16 K/V,
   `prec=f32`, against the CPU reference: **gfx1201 OK at hsk 72/40/80**; **gfx1100 FAIL ERR 0.3986 (72) / 0.6551 (40),
   hsk 80 OK**; **gfx1151 FAIL ERR 0.4288 (72) / 0.6154 (40), hsk 80 OK**.  `GGML_CUDA_FA_WMMA_256=0` (TILE) passes
   2/2 backends on all six arms, so the reference is sound and the launch is the defect.
2. **The rule.**  A mask-less attention with many queries had NO AMD build execute this launch before this re-base
   (every AMD rule returning `MMA_F16` required a mask), so "the chooser names MMA_F16" is not evidence that the launch
   was ever right on an arch -- and the two heads the delivery's GQA rule refuses BY NAME (`40`, `72`) are exactly the
   ones that break here.  Any change to a chooser rule must carry an op-matrix case that CROSSES its threshold on the
   arch it changes, with the previous kernel as the control: a text arm cannot see this class (no vision GGUF on this
   fleet) and neither can a timing A/B (the wrong launch is 4.4-4.6x FASTER).
3. **The standing check.**  `tests/test-backend-ops.cpp` now carries the three mask-less `nb = 256` cases in the
   CORRECTNESS list (block `0004`), so `-o FLASH_ATTN_EXT` covers the launch on every arch the release validates.
   `DECISIONS.md` D209 holds the fix options; the dispatch is untouched until the maintainer rules.

## r450 (the repair, 2026-12-07, `TODO` #446 CLOSED, `DECISIONS.md` D209) — the RDNA3 `VKQ` accumulator count is `DVp`, not `DV`: an out-of-bounds register array, not a pad read, was the `% 16 == 8` head defect

1. **The fact.**  RDNA3's fp32 C tile covers `T_C_VKQ::J` output columns, so `VKQ_C` must be sized
   `DVp / T_C_VKQ::J` with `DVp = GGML_PAD(DV, 16)`.  Block `0004` had re-expressed upstream's bound as a *type* test on
   `DV` (§46's fp32-at-`DV % 32 == 0` fix) and `DV` truncates for a `DV % 16 == 8` head: **head 72 asked for 5 accumulators
   of a 4-element array, head 40 for 3 of a 2-element one.**  Every loop that indexes `VKQ_C` (the VKQ mma, the mask
   rescale, the combine) bounds on `DVp`, so the last accumulator landed on whatever registers the compiler put next to
   it -- measured as `ERR 0.40-0.66` against the CPU reference on gfx1100/gfx1151 at heads 40 and 72, correct on gfx1201,
   and **4.4-4.6x faster than the tile kernel while being wrong** at op level (r450).
2. **The rule.**  Upstream's expression was CORRECT for those heads (`DVp % 32 != 0 -> DVp/T_C_VKQ::J`); a delivery
   re-expression of a bound is a delivery defect until it is measured, and the only oracle for it is the op matrix --
   the two arches that failed are the two whose C tiles take the fp32 arm, and no text arm can see the class (no vision
   GGUF here).  A `static_assert` now ties the accumulator count to the span (`T_C_VKQ::J == T_A_VKQ::I`, or `2*J == I`
   for the fp16 arm), so a future row that breaks the relation fails the BUILD instead of the numerics.
3. **The blast radius.**  `DVp` is a no-op for every other row (`DV % 16 == 0`), which is why the canonical prefill-logit
   point is **0.000000 / 100.000 %** (bit-identical), the coherence text `1c5d32ac537d` and the 9B cross-arch
   `aa6691ba9089` do not move, and `gate-spec-purity` (band = heads 128/256) is inert.  The op-level win is retained:
   **4.39x** (head 72, 4299.24 vs 18888.26 us) and **4.56x** (head 40, 2941.69 vs 13417.59 us) on gfx1201.
4. **The acceptance, and why it must be that.**  `test-backend-ops -o FLASH_ATTN_EXT` on gfx1201 + gfx1100 + gfx1151 with
   `GGML_CUDA_FA_WMMA_256=0` as the control and `GGML_CUDA_FA_STAGE_PROBE` naming the kernel on both arms (MMA_F16 / TILE)
   is the gate; the 15-arm sweep (`nb` 128..256, `kv` 256/257/5776, `nh` 4/16, f16/bf16/q8_0) reading 1826/1826 is what
   says the fix is the class and not the case.
5. **The by-name exclusions were hiding it.**  `Q->ne[0] != 40 && Q->ne[0] != 72` in the GQA rule predates the reason and
   kept every masked GQA case off the MMA kernel at those heads; with the `DVp` fix a probe that lifts the exclusion reads
   MMA_F16 and passes (3/3, gfx1100) where the pre-fix build cannot.  Lifting it is a DISPATCH decision (it moves masked
   prefill from TILE to WMMA), measured separately -- not a rider on a repair.

## r451 (2026-12-07, issue #445 CLOSED) — a KV "stream" is not a SEQUENCE: a per-stream derived visibility leaks between sequences on a unified cache, and the column axis (not a per-cell key) is what makes a shared cell expressible

1. **The fact.**  With `--kv-unified` every sequence of a ubatch lives in ONE KV stream, and the ubatch split
   concatenates each sequence's tokens into it.  Any per-STREAM state that answers "which cells may this token
   read" therefore answers that question for the ubatch's FIRST token's sequence only: `cell_vis` did exactly that
   (`seq_vis = ubatch->seq_id[s*n_tps][0]`), so every other sequence had its own cells marked foreign and the first
   sequence's cells made visible to it.  Measured on the pre-fix r450 tree, 4 sequences x 4 tokens in one batch:
   12 of 16 logits rows differ from the uploaded-mask arm and 4 top-1 tokens move, with **sequence 0's rows pure**.
   Reachability is the BATCH WIDTH, not the draft: `qsa_dense_decode_until` is unbounded on gfx1201, so plain
   decode/verify stays on the mask below `QSA_DECODE_BAND` (8 tokens) and anything wider -- 9+ busy slots decoding
   together, an MTP-3 verify of 4 slots, a multi-sequence prefill chunk -- takes the derived path (issue #445,
   @overdoingism on gfx1201, @mrkucuk on gfx1100 with the S x W logits table: 10x1 KL 7.4, 16x1 10.2, 2x512 1.4,
   sequence 0 at noise in every shape).
2. **The rule.**  Per-cell derived state needs a per-SEQUENCE column (`cell_vis` `[n_kv, n_col, n_stream]` with
   `n_col` = the ubatch's distinct sequences, plus the token's column), because which cells a token may read is a
   property of its sequence and not of its stream.  A per-cell KEY cannot express it: a cell that two of the
   batch's sequences SHARE (a `llama_memory_seq_cp` prefix, i.e. a server's prompt reuse) must be visible to both,
   and one integer cannot be inside two different tokens' visible ranges at once.  The stride trick block 05's
   multi-sequence derived mask uses (`KQ_DERIVED_SEQ_STRIDE`) is therefore correct only under its own
   "no cell carries two of the batch's sequences" precondition, which a prompt-sharing server does not satisfy --
   a column has no such precondition.
3. **The shape rule.**  `n_col == 1` must keep the pre-fix layout, indexing and fast paths exactly: it is the
   single-sequence case, it is what every existing gate measures, and it is what makes the fix verifiable by
   "nothing else moved" (the Flash-Next 1x512 prefill hash `1af13e19e944870a` is identical on the r450 and the
   r451 builds, and the canonical Qwen4 prefill-logit point reads 0.000000 against an r450-recorded base).
4. **The oracle.**  Text undercounts this class -- a lost or gained far-context cell only moves an answer that
   leans on it (the reporters' own text arms read 0/30 and 0/12 on shapes whose logits were wrong).  The gate is
   the LOGITS equality of the derived arm against the uploaded mask (`GGML_QSA_DERIVED_VIS=0`), which is the arm
   the reports cleared the bug with, plus a census proving the derived form served a multi-column batch
   (`scripts/gate-qsa-multiseq-purity.sh`, `tests/test-qsa-multiseq-purity.cpp`).
5. **The sibling defect the same probe found.**  `qsa3_attn_kernel` applied the kq mask at its BASE instead of at
   the query's own row (the launcher's `m1`, the row stride, was carried and never used), so a packed-block prefill
   chunk gave every query query 0's visibility -- 0.33 mean KLD against the derived arm on Flash-Next, while the
   derived arm agreed with the VEC kernel's mask arm at 0.0013.  The mask arm of a kernel whose derived arm is the
   default is unreachable by every text gate, so it can only be found by an A/B of the two forms of the same
   quantity: a derived/mask pair is a permanent instrument, not a one-off check.
6. **The classification.**  `GGML_QSA_DERIVED_VIS` stays a kill switch (DIAGNOSTIC): the derived form is ON by
   default and the mask arm is the reference, so both must read the same numbers -- and after this fix the mask
   arm is also the fallback for a coupled-token batch, which is why a broken mask arm is a correctness bug and not
   a diagnostic one.

## r452 (2026-12-07) — the r400 "run-to-run spread" was the BASE FILE's uint16 step; the long-run text basins do not reproduce, and `TODO` #414 was a stale local metadata cache

**1. A `--kl-divergence` MAX is the instrument's floor, not a spread.**  `llama-perplexity`'s
`--kl-divergence-base` writes each log-prob as a `uint16` between `min_logit` (clamped to `max_logit - 16`) and
`max_logit`, so the step is `(max-min)/65535` = **2.44e-4** and the rounding is +-1.22e-4 -- and `--kl-divergence`
then measures that rounding.  Measured on r451, 27B Q8_0, `-c 512 --chunks 8`, 1 GPU: two dumps are
**byte-identical** (1 013 178 324 bytes, 0 differing words) and ten consecutive comparisons against that base read
`Maximum KLD 0.000054` **ten times out of ten**, with a symmetric distribution (max +5.4e-5, min −6.1e-5,
mean −0.000000, same-top-p 100.000 %).  That is also why **every** arm of the r400 record read the same magnitude
(4.9e-5 / 5.2e-5 / 6.4e-5 / 5.8e-5 / 5.4e-5 / 5.3e-5 across the all-reduce arms, 1 GPU, `-fa off`, both GDN
switches, BF16 weights and the previous release's build): a mechanism cannot be invariant across every seam the
delivery has.  **Rule:** judge a KLD point on `Mean KLD` (which averages the rounding away, so a real change reads
1e-2..1e-3 and an exact one reads 0.000000) or on a **same-kernel, same-process** control; never quote a MAX KLD
from a base file as a run-to-run spread.  The prefill-logit gate's criteria are unaffected -- they are the mean
and same-top-p.

**2. True run-to-run dumps: 35 dumps, one difference.**  16 dumps at `--chunks 8` and 10 at `--chunks 4` read
**one** sha each; the only differing dump in the session differed over **one chunk's 171 of 2 040 scored
positions** (the tail of one chunk, 2 421 935 of 506 580 960 uint16 words -- one forward pass taking a slightly
different path), and it did not reproduce in 26 further dumps of the same shape.  So the residual is a
**low-rate, one-forward-pass event**, not a per-position noise floor; it is an accepted unknown with the re-entry
"any repeat, or any gate that sees a real single-run divergence".

**3. The `-n 512` text basins of r400 do not reproduce on r451** -- and the basin RULE stays anyway.  19 identical
runs, one basin: 8 at the `gate-spec-purity` shape (`-c 102400 -n 512 -fa 1 -sm tensor`, q8_0 KV, reasoning
prompt, 3 GPUs), 8 at the same shape with bf16 KV, and 3 of the r400 four-axis record's EXACT command at
`-n 3000`.  The r400 observation was therefore either a since-fixed regression (r444's re-base, r450's `VKQ_C`
fix, the MoE-promise lifetime, the F16 staging arena all landed in between) or an unreconstructible environment;
either way it is not reproducible evidence today.  The rule is unchanged because **the basin form costs nothing
when two arms agree** (the reference is only re-run on a mismatch) and it is the only form that can tell a
difference from a near tie: a purity claim at `-n >= 256` uses `scripts/textbasin.sh`, an exactness claim keeps
its op-level oracle, and `-n <= 200` stays a plain equality (measured stable).  Five gates were converted at
r452 (`gate-host-read-transport`, `gate-spec-gdn-split`, `gate-spec-align`, `gate-spec-width-band`,
`gate-mwr-exact`) and `gate-graph-replay-width` was **not**, because its 300-token server arms gate on a census
and its only text comparison runs at `-n 64`.

**4. A same-server repeat is NOT a basin; the repeat must be a fresh PROCESS.**  The first cut of the reference
repeats above re-ran the request inside the reference's own server, and at 2 slots both slots then "read two
basins" -- an artifact: a unified cache's KV extent GROWS after the first round, and the Flash-Attention KV split
(hence the arithmetic, hence a near-tie) follows it.  With the repeats as fresh server processes the same arm
reads ONE basin on every round.  **Rule:** a basin set is collected from fresh processes only; a repeat inside a
live server is a different state and can only enlarge the set for the wrong reason.

**5. Two co-batched requests are not a reproducible TIMING oracle either (r377's rule, measured again).**
`gate-spec-align.sh`'s equal-length arm (`pair_same`) read **121.8** and **179.9 t/s on the SAME arm and box** in
one session -- a −12 % "regression" that reddened the gate, and the bimodality is whether the two slots' preps
merged.  The fix is r377's own recipe, applied to *every* concurrent pair in that gate: sample the pair
`TIMING_ROUNDS` more times and grade the arm on its BEST aggregate.  The extra samples must come from a
**separate timing-only server**, because the measured arm's log is what the split census is graded on and extra
requests inflate that census (measured: 6 responses -> 2 boundary splits, 14 -> 4).  Re-measured with the fix:
equal-length arms +3.7 / +1.3 / +4.8 % (inert), diverging pairs +37 / +21 / +30 %.

**6. `test-quant-type-selection` was reading a five-week-old model header, not the delivery's dispatch.**
`tests/gguf-model-data.cpp`'s `fetch_or_cached()` reuses a cached GGUF header **for ever, with no revalidation**,
so when upstream regenerated the Qwen3.6-27B snapshot for the FUSED tensor names (2026-11-23, `a8f8294c4`:
`attn_qkv_gate`, `ssm_beta_alpha`) a box whose cache dated from before the model's re-upload compared an OLD
tensor list against a NEW snapshot and reported `expected mxfp4, got q8_0` on `attn_qkv` / `attn_gate` /
`ssm_alpha` / `ssm_beta` plus a 402-vs-306 override-count mismatch.  With that one cache file refreshed the model
reads **33/33** and the suite **11/11**.  **Rule:** a red in a test that DOWNLOADS its fixture is not evidence
about the delivery until it is reproduced against a fresh cache -- and `scripts/check-offline-tests.sh` now does
that automatically: a fetch-based test that fails is re-run once with `LLAMA_CACHE` pointed at an empty tmpdir and
a pass there is reported as a stale-cache refresh, never as a delivery pass.

Record: `benchmarks/2026-12-07-r452-spread-audit.md`; `WORKLOG.md` 261207.022-024; `gates` recorded in
`gate-evidence.sh` for tree `7412af5d`.

## r453 (2026-12-07, issue #453 CLOSED) — two per-arch variant libraries are two backends: the comm domain and the cross-backend copy must not cross a library boundary

**Claim.**  A `-sm tensor` split whose devices come from more than one per-arch variant library (a mixed-architecture
box) used to be either silently wrong or a hard abort at model load.  Both are r401 regressions against the fat
library that served every device in one index space.

**1. The comm domain is a per-library object.**  `ggml_backend_meta_context` asked `ggml_backend_comm_init` of the
FIRST simple device's registry and passed it every backend of the split.  The comm layer maps each backend to a
position in *its own* device table, so a split over two libraries built its ranks on whatever GPU has the same
position in the receiving library: with a V620 (gfx1030) + 7900 XTX (gfx1100) pair the 2-device arm "worked" with
both ranks on the V620, and the 3-device arm (`-ts 1/2/2`) aborted with
`GGML_ASSERT(device >= 0 && device < info.device_count)` in `ggml_cuda_get_physical_device`, from
`ggml_cuda_ar_pipeline_init`, from `ggml_backend_cuda_comm_init`, from the Meta constructor.  **Rule:** create a comm
domain only when every simple device of the split resolves to the same `ggml_backend_reg`; otherwise log it once and
let `allreduce_fallback()` reduce through the generic per-device copies.  Arranging the split so that the devices
"fit" the first library's indices is not a fix -- the ranks would be on the wrong GPUs.

**2. `ggml_backend_cuda_guid()` is an IDENTITY check, so it cannot be shared between variant libraries.**  Base's
`ggml_backend_tensor_copy_async()` asks the DESTINATION backend's `cpy_tensor_async`, which gates on
`ggml_backend_is_cuda(src)` -- guid equality.  With one constant guid, two libraries answered "same backend" for each
other and the copy-engine path then drained/synced and launched on `((ggml_backend_cuda_context *)
src->context)->device`, a position in the OTHER library's table (right by luck at position 0, an abort past a
one-device table, and a wrong-GPU sync in between).  The guid now folds `GGML_CUDA_DEVICE_ARCHES` into its tail
bytes, so a cross-library copy declines the fast path and takes base's host-staged one.  **Rule:** any guid-based
"is this one of mine" predicate must be per-library; the same applies to a future variant split of another backend.

**3. What a mixed-architecture tensor split costs, and what it does not prove.**  With no comm domain the all-reduce
is the generic per-device copy path, so a mixed split is a correctness-restoring fallback, not a performance claim:
on a gfx1201 + gfx1036 box a 4B Q8_0 tensor split reads the same text as the single-device, `-sm layer` and
`-sm tensor` arms, but the arithmetic across two architectures is NOT bit-identical by construction, so a gate must
not claim text equality against a single-library arm (arm 8 of `gate-arch-variants.sh` claims the load, the decode,
a deterministic repeat and a `-sm layer` control instead).  Also measured: an iGPU can be a usable split device
even where the host's rocBLAS ships no Tensile kernel library for its arch (the quantized MMQ path serves a small
model), and a prefill GEMM that falls to rocBLAS then aborts in rocBLAS -- a host install gap, never a delivery
defect (the same model runs on that iGPU alone).

**4. A second mixed box exposed a DIFFERENT defect, which is open (`TODO` #455).**  On gfx1100 + gfx1036
(fingon) a `-sm tensor -ts 1/1` split over the 7900 XTX and the integrated 610M faults inside a split-prefill
`mul_mat_q` (`HSA_STATUS_ERROR_MEMORY_FAULT`, the iGPU as the faulting node) with a 27B IQ3_S, in both device
orders, while `-sm layer` on the same two devices and the iGPU alone are clean; the same arms on gfx1201 +
gfx1036 read clean.  r453 only makes that configuration reachable (pre-fix it aborted at model load), so this is
an exposed defect, not a regression of the fix.  **Rule:** do not read "mixed tensor split works" from one mixed
box -- the r453 claims are gfx1201 + gfx1036, arm 8's claims are its own box, and the reporter's gfx1100 +
discrete-V620 shape is still unproven until it is run.

**5. "Correct" is not "usable": a cross-library split runs the GENERIC all-reduce, and it measured 16x.**  The
reporter's own r453 vs pre-r401 comparison on the same three devices and the same command: pp2048 90.99 against
1493.51 t/s, tg256 17.82 against 31.00.  The fat library ran the split's all-reduce through the comm layer; the
per-arch split cannot (see item 1), so it takes `allreduce_fallback()`: per-device FILL/ADD nodes plus host-staged
cross-library copies, twice per layer on `hidden x ubatch` tensors.  **Rule:** a mixed-architecture pair's
practical configuration is `-sm layer` (no comm layer at all); a mixed tensor split must be described as correct
and slow, never as supported for throughput.  The design that would close it is `TODO` #456: the comm layer over
PHYSICAL device ids (public device props) with raw HIP streams, and the Meta backend bracketing the collective
with a per-device synchronise instead of touching a foreign context.

Record: `WORKLOG.md` 261207.026/028/029; `gate-arch-variants.sh` arm 8; `patches/README.md` block `0001` (r453);
`TODO` #455, #456.


## r454 (2026-12-08, issue #453 follow-up) — a mixed-architecture `-sm tensor` split is SERVED by one library (RCCL FP32, comm-owned streams, a drain bracket), and the two ways that can go wrong are decided at INIT

**Claim.**  r453 made a cross-library split correct by refusing the comm domain; measured on the reporter's box that
cost 16x (pp2048 91 t/s against the fat library's 1493).  A mixed split can be served after all, and the shape is:

1. **Only the RCCL ring can span libraries.**  The internal pipeline, the copy-engine arm and the q8 wire all
   launch the HOSTING library's kernels, so they do not exist for a foreign architecture.  The FP32 wire is
   therefore the mixed default (the BF16 wire stages through those same conversion kernels), and a request for
   `ce`/`q8ce`/`internal` on a mixed set is reported as unavailable rather than silently downgraded.
2. **A foreign rank is resolved through PUBLIC properties only.**  `ggml_backend_dev_get_props(dev).device_id` is
   the PCI bus id; the hosting library maps it to a runtime ordinal (the one index space HIP and RCCL share) and
   never dereferences a foreign `ggml_backend_cuda_context` (its device field is a position in a table that is not
   ours -- the r453 defect).  The rank then runs on a stream the comm creates, and the call is bracketed with
   `ggml_backend_synchronize` (before) and a stream sync (after): the comm cannot order against a foreign queue.
3. **Decode-sized tensors decline the comm in a mixed set.**  There is no low-latency small-tensor arm for a
   foreign architecture, and RCCL's per-call latency is what that arm exists to avoid; the Meta backend's generic
   reduction is cheaper.  Measured on two supported GPUs: tg64 24.39 t/s declining them vs 20.73 keeping them on
   RCCL (`GGML_CUDA_AR_MIXED_ALL_SIZES=1` is the A/B arm); prefill is unchanged.
4. **An unsupported RCCL rank HANGS, so it must be refused at INIT, not discovered mid-run.**  librccl ships
   per-architecture kernels; this delivery's two iGPUs (gfx1036) are not among them, and the failure mode is
   asymmetric: as RCCL rank 1 the dispatch fails and is caught, as the bootstrap master it SPINS for ever (a stuck
   GPU kernel cannot be interrupted).  Hence two init-time guards: an INTEGRATED device is never a collective rank
   (a discrete second architecture -- the reported configuration -- is unaffected), and the comm is PROBED with one
   1-element collective before it is used, because the first real collective otherwise fails asynchronously after
   writing into the caller's tensors.
5. **The mechanics are exact.**  With `GGML_CUDA_AR_COMM_STREAM=1` (which runs every rank of a single-architecture
   split through a comm-owned stream, the bracket and the FP32 wire), a 2-device split reads bit-identical text to
   the default chain and to a single device; `gate-arch-variants.sh` arm 9 grades that, and arm 8 grades a real
   cross-library split (text must equal the single-device reference, and the census must say EITHER that a comm
   domain was created OR why not -- anything else is vacuous).

**RETIRED AT r463, in place, because items 1, 3 and the RCCL halves of 2, 4 and 5 no longer describe the tree.**
The delivery now serves a mixed split with the cross-architecture collective module (r463 below), so: the FP32 RCCL
wire, `GGML_CUDA_AR_MIXED_ALL_SIZES`, the one-element bootstrap probe and the "an integrated device is not a
collective rank" refusal are all DELETED; **no mixed path reaches RCCL any more**; an integrated device IS a
first-class collective rank again; and `GGML_CUDA_AR_COMM_STREAM` no longer marks a rank foreign -- it selects the
mixed transport LADDER on a single-architecture set (`DIAGNOSTIC.md` §46, `patches/FILE-SET-RETIREMENTS.tsv`).  What
survives from this entry is the part that was learned rather than built: a foreign rank is resolved through PUBLIC
properties only, the PCI-bus-id-to-runtime-ordinal map, and "a bracket costs 25 % of decode" (r463 item 4).

Record: `WORKLOG.md` 261208.001/002; `gate-arch-variants.sh` arms 8-10; `patches/README.md` block `0001`;
`DIAGNOSTIC.md` §46; `TODO` #455 (the iGPU split fault); `TODO` #457 (RETIRED at r463: a `--fit` hang with a device listed whose architecture the ROCm install has no kernel for -- a misconfiguration, see `BUILDING.md`).


## r455 (2026-12-08, issue #433 follow-up, release r455, `WORKLOG.md` 261208.003) — a quant TYPE is a fusion ADMISSION key: a bit-identical fusion can be unreachable at the type a stock quant writes, so the quantizer's keep-at-Q8_0 floor is a QUALITY decision

**Claim.**  The qwen4exp hyper-connection fused paths (GGML_OP_HC_MIX's quantize-once up+collapse, and the
combine-to-mix matcher) admit Q8_0 or float hc weights only.  Every stock K/IQ quant of Qwen4-35B-A3B writes the
168 hc matrices at the quant's K type (Q4_K_M: q4_K ×147 + q6_K ×21), so the model silently ran the unfused chain
for all 80 trunk mixers: 1543 → 855 launches per token and a much larger KL.  A type that selects a fusion is
therefore as much a quality decision as a speed one, and the instruments are the fused path's CENSUS plus KLD between
two files that differ ONLY in that type.

**Rule.**  When a fusion's admission depends on a WEIGHT TYPE, the delivery's quantizer keeps that weight class at
the type the fusion admits (a floor, never a new type; a float target is unchanged; `--pure` and `--tensor-type`
bypass, as for every floor), and the floor is default-on.  The oracle is not a text comparison: the fused path is
bit-identical to its chain by construction, so text cannot see the decision.  It is (a) the fusion's census firing
on the produced file, and (b) a KLD comparison against the higher-precision source with the two files otherwise
identical.

**Numbers.**  Qwen4-35B-A3B Q4_K_M from the Q8_0 source, the hc types the only difference (gfx1201, 10 × 512
wikitext, base = the Q8_0 source; the base's self-check reads 0.000000 / 100 %): mean KLD **0.389487 → 0.090726**
(−77 %), same-top-p **75.294 → 87.098 %**, PPL **10.423 → 8.069**, size **+159 MiB (+0.46 %)**.  tg128
**97.97 → 111.24 (+13.5 %)** on 2× gfx1201 `-sm tensor`, **113.54 → 139.48 (+22.8 %)** on gfx1100 and
**61.09 → 65.91 (+7.9 %)** on gfx1151 (the file-level pair, cut on halo once it had space); the census is silent on
the stock file and reads `lowrank256-rows8` on the rule file, and `gate-hc-fusions.sh` passes with every hard arm on
one text.  A **3-device tensor split is NOT the clean arm on this model** (the stock file alone reads
85.77 / 90.00 / 86.95 across three interleaved rounds), so the 2-device arm is the reference; the rule wins there too,
but its 3-device number is the lower one (112.3 median) because the fixed all-reduce cost is paid per launch and the
rule has fewer launches.  BF16 hc measured quality-equal to Q8_0 (the reporter's control: KLD 0.0828 vs 0.0829) and
4.4 % slower on the fused path, which is why the floor is Q8_0 and not BF16.

Record: `WORKLOG.md` 261208.003; `benchmarks/2026-12-08-qwen4exp-hc-q8-floor.md`; `patches/README.md` block `0010`
(the fused paths) and block `0012` (the floor); `GREEDY-PURITY.md` §119; `scripts/gate-hc-fusions.sh`.

## r456 (2026-12-08) — the `-sm layer` compute-buffer skew is VIEW KEYING, the pipeline serialization is REUSE, and a 16-bit descriptor is invisible to every text gate

**1. A shared tensor reached through a per-layer VIEW is per-layer for the scheduler.**  `ggml_backend_sched_split_graph`
deduplicates a cross-device split input by `hash_id(tensor)`, i.e. by the tensor the op reads -- and a
`ggml_view_4d` is a distinct tensor from its base.  So a name-shared zero mask consumed by N layers on another device
costs `N x n_copies x mask_bytes`: measured on Qwen4-35B-A3B Q8_0, `-c 131072 -ub 1024 -sm layer` on 2x R9700,
`ROCm1` compute buffer **1972.49 MiB** against `ROCm0`'s 493.78, removed to **625.76 / 484.98** by keying the tensors
on `model.dev_layer(il)` and returning the base tensor when the view's dims already match (5 layers x 4 copies x 64
MiB at that context; the contributor's 1M-ctx shape is -10.73 GiB).  **The defect cannot exist under `-sm tensor`**
(one Meta device, `sched copies = 1`, 273.56 MiB on both builds) -- so "the sy layer split is slow" and "the tensor
split is fine" are the same fact seen twice.

**2. A prefill's graph reuse is a PIPELINE barrier, and the KV bucketing makes it fire for every chunk.**  The reuse
branch carries `ggml_backend_sched_synchronize` (kept against upstream `62d6c8cb3`, D103).  With
`cparams.pipeline_parallel` (`n_copies = 4`) that drains all devices between chunks, and the delivery's power-of-2
`n_kv` bucketing keeps `can_reuse()` true across a whole prefill, so the reuse branch fired ~once per chunk and made 2
GPUs slower than 1.  Skipping reuse for ubatches wider than 65 tokens (above the HIP capture cap and the speculative
verify width) measures **63k prefill 3173.5 -> 4983.6 t/s (+57.0 %)** and is neutral-to-positive on a dense 27B
(+23.5 % at ub 256/pp8192, -0.15 % at ub 256/pp2048), so it is a scheduler fact, not a model one.  Two mechanisms,
two nouns: a *view-keying* defect (1) and a *reuse* defect (2) are not the same regression and must not be reported as
one.

**3. A 16-bit index in a merged descriptor is a SILENT truncation, and no text arm can see it.**  `qsa3`'s merged
union stored KV block ordinals in `uint16_t` with a `0xFFFF` sentinel: any block past 65,534 (262,140 tokens) aliased
onto an earlier block.  A 294k-token prefill measures **2,100,133** entries above 65535 per launch (a throwaway
launcher census), and a 16-bit negative-control build answers the *same* 48-token needle text -- the alias corrupts
K/V selection without necessarily moving an argmax.  **The oracle is a census or a logits dump at >262k, never a text
hash**, and the fix (`uint32_t`, `0xFFFFFFFFu`) is invisible to every release gate, which is why it ships with the
census recorded rather than a gate.

**4. `qsa3` is a kernel FAMILY, and a `GQA` it cannot row-map silently falls back.**  `qsa3_attn_kernel`'s row map was
`QSA3_HQ 12` rows per query, so `Qwen4-35B-A3B` (GQA=8) ran the SIMT `fattn-qsa.cu` VEC path on **every** prefill --
a 1.4-1.5x prefill loss that no gate reported because the fallback is by construction correct.  It is
`template <int HQ>` over `{8, 12}` since r456, with the fused pack extended to BF16 and Q8_0.  Family numerics are the
§46 calibration, not the absolute limits: `gate-prefill-logits.sh --family-switch` reads **0.012641 / 95.519 %**
against a **same-kernel `-ub 256` control of 0.014361 / 95.145 %** (no worse than the control, absolute limits
missed), `test-backend-ops -o FLASH_ATTN_QSA` is **29/29** with the `GQA=8` packed cases, and wikitext PPL is
**5.7876 -> 5.7917** (+0.07 %, inside the +-0.071 s.e.).  **The point must REACH the kernel**: at `--ctx 512` the same
A/B reads **0.000000 / 100.000 %** on both arms because gfx1201's dense shortcut (`n_kv <= top_k + r - 1` = 2051
cells) attends dense and builds no score at all -- a canonical-point-only check passes an unmeasured kernel.

**5. The derived indexer pool is not the per-op chain's numbers, and that is now measured (`TODO` #459).**  The
`indexer_fill_kernel` replicates the fused `INDEXER_SCORE` raw pass; extending the pool to prefill puts it where the
*reference* is `mean -> rms_norm -> rope_multi`, and it reads **0.0040 (f16) / 0.0055 (bf16) / 0.0061 (q8_0)** mean
KLD against that chain at 8192 ctx.  Not the increment (a forced full `[0, n_bid)` refill each step: identical), not a
fusion (`GGML_CUDA_DISABLE_FUSION=1`: 0.003834), not the lottery (pinned: 0.006457) -- the kernel's pass 1-3
arithmetic, which `INDEXER_FILL` has no op test for.  So the prefill arm ships **opt-in**
(`LLAMA_QSA_PREFILL_POOL=1`) and the default reads **0.000000 / 100.000 %** against the chain at f16 *and* q8_0.

## r457 (2026-12-08, GitHub issue #418, upstream ggml-org/llama.cpp#33399) — a zero-row copy is free on the device and expensive in the graph, and skipping it leaves an INPUT unallocated

**1. The three no-ops in `build_rs` are 3 graph nodes per state tensor each, and a graph that is REBUILT pays for
them.**  Upstream #30139 (`7b74cb92d`) makes the recurrent readers read the cache row in place and keeps the move's
`CPY` even when the move set has no rows, to hold the graph's shape constant under `GGML_SCHED_NO_REALLOC`.  On
Qwen3.8-27B (64 layers, `full_attention_interval = 4`: 48 recurrent layers x 2 state tensors = 96 `build_rs` calls)
that is **288** nodes on the reserve graph and **867** on the steady-state in-place one (the fill, the move and the
extra-state copy all fire there): 4282 -> **3994** and 4350 -> **3483** at r457.  The device work is unchanged (a
zero-row `CPY` launches nothing), so the whole cost is the build: `llama-bench tg128` with
`LLAMA_GRAPH_REUSE_DISABLE=1` **26.53 -> 26.86 t/s (+1.2 %)** and `llama-server draft-mtp -np 2` **104.8 -> 105.6
t/s (+0.8 %)** on Qwen3.8-27B Q5_K_XL, one gfx1201.  **Plain decode measures nothing here** (it reuses its graph)
and a speculator measures it without any switch (its verify width changes the graph every step) -- the reporter's
instruments were the right ones.  `LLAMA_RS_KEEP_EMPTY_COPY=1` is the A/B and the `GGML_SCHED_NO_REALLOC` fallback.

**2. Dropping a node can UNALLOCATE an input, and the host fill then aborts on a null buffer.**  An input tensor no
node consumes is never allocated, so with the copy gone `rs_s_copy` has no buffer and
`ggml_backend_buffer_is_host(s_copy->buffer)` aborts on the **first in-place ubatch** (`GGML_ASSERT(buffer) failed`,
`ggml-backend.cpp:694`).  The delivery carried that fill in **four** places (the `mem_hybrid`, `_k`, `_iswa` and
`_iswa_rel` wrappers) plus its own `set_input`; they now share `llm_graph_input_rs::set_input_s_copy()`, which guards
a null buffer exactly as `s_copy_extra` already did.  The rule for the next such change: **a graph-input fill must
tolerate an unallocated tensor**, because which inputs a graph consumes is a property of the graph, not of the input.

**3. It moves no number, and the rollback oracle is the one that must say so.**  Same-seed greedy text is
byte-identical across the switch on Qwen3.8-27B (f16 and q8_0 KV), Qwen3.5-4B (plain, `draft-mtp`, and
`GGML_FORCE_N_RS_SEQ=4` so the `from_cache == false` snapshot path runs), Qwen3.6-35B-A3B and Qwen3.8-Flash-Next on
3 devices `-sm tensor`, and Inkling-2-Mini (the iSWA-rel wrapper); `test-recurrent-state-depth`'s FAIL set is
identical on CPU, 1 GPU and 3-GPU `-sm tensor` (65 rows = the documented gfx1201 `n_rs_seq >= 8` Phase-A band) and
`test-llama-context` reads 18/19 with the same single skip.  Gate: `scripts/gate-rs-empty-copy.sh` (gate 59), whose
node-count check is non-vacuous by construction -- the swapped sides ARE the pre-fix shape, so `--self-test` must
fail.  `benchmarks/2026-12-08-rs-empty-copy.md`.

## r458 (2026-12-08, GitHub issue #434) — the split-input prefetch declined exactly the CPU split's input, so each hosted MoE layer paid a full device drain

**1. `written` in `ggml_backend_sched_prefetch_inputs` is the CPU-split case, not an edge case.**  The pass declined
any next-split input the CURRENT split produces, because the copy must be ordered after the work that fills it.  In a
routed-MoE graph with host-resident experts the CPU split's input IS the previous GPU split's output, so every hosted
layer took `copy_input`'s synchronous fallback: `ggml_backend_synchronize(source)` + a blocking copy, **once per
input**.  Census (scratch instrumentation) on Qwen3.6-35B-A3B Q4_K_M, 1 device, `-ncmoe 8`,
`MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0`: **16 source-device synchronizes and 16 blocking copies per decoded
token**, `prefetch=0`, and the prefetch declined 16 inputs per graph, all via `written`.

**2. The fix is a second pass AFTER the split's compute is enqueued, not a batching loop inside the copy.**  The
copies go on the same stream, so issuing them after the compute enqueue is stream-ordered and needs no host
involvement; the prefetch event is recorded after that pass, so the next split waits on ONE event for both passes.
Measured `llama-bench -n 2000` (interleaved, 3 rounds): **82.91 -> 92.20 t/s (+11.2 %)** at `-ncmoe 8`; `-ncmoe 0`
and the expert-cache path are unchanged; `pp512` flat; prefill logits **0.000000 / 100.000 %**.  The gain is a fixed
per-token cost removed, so it scales DOWN with a slower decode (a qwen4 Q8_0 `-sm tensor -ncmoe 8` arm reads +1.1 %
on a build that could still defer there) -- quote it placement-indexed and at a long generation, because at `-n 128`
the spread can swallow it.

**3. The prefetch must take the input loop's own `hv_tensor_requires_copy` rule.**  Without it the post-compute pass
reads an input kept in the split only for the ALLOCATION's stability (the unselected branch of a
`ggml_build_forward_select`) -- and a Meta backend then aborts, because it plans a piecewise host read from the
tensor's own split state.  That is the next item.

**4. A Meta (`-sm tensor`) backend could not read a VIEW of a just-computed tensor, so the r458 cut declined the
post-compute pass for it -- **corrected at r459, see the entry below**.**  `ggml_backend_meta_split_plan` aborts on `GGML_BACKEND_SPLIT_AXIS_UNKNOWN` (axis 99) for e.g.
`attn_post_norm-39 (reshaped)` (`ne = [2048 1 0 1]`, F32, view) under `-sm tensor -ncmoe 8` at a prefill width: the
split state is established by the backend's own warm walk over graph NODES, and a scheduler input copy of a view of
a node is outside it.  r458 therefore restricted the deferred pass to a simple device backend.  **r459 removed
that restriction** by teaching the planner to serve the view's window; the paragraph above is kept because the
abort, the tensor name and the prefill-only shape are what the fix was derived from.

**5. A shape conclusion from issue #434's reporter transfers only in part, and the transferable half was the
scheduler's.**  Their Windows HIP measurement is a 40-70 us copy-engine handoff per small copy, which does not
reproduce on Linux (the same round trip is 28.8 us and a copy KERNEL is 4.1 us worse than the DMA copy), so their
`GGML_CUDA_ZC` transport arm was never a candidate here.  Their `GGML_SCHED_FASTXFER` bits, measured on this tree at
`-ncmoe 8`: bit 1 (skip 0-byte inputs) and bit 4 (batch a CPU split's D2H inputs, sync once) read within noise to
+10 % depending on the arm and are **subsumed** by this change (the prefetch already queues instead of batching), and
bit 2 (fence instead of the host-read synchronize) reads 0 to -3 % -- the drain it removes is a WAIT on the same GPU
work, not overhead, so it moves nothing here.  Record: `benchmarks/2026-12-08-sched-prefetch.md`,
`scripts/gate-sched-prefetch.sh`, `DIAGNOSTIC.md` §2.

## r459 (2026-12-08, GitHub issue #434) — a split state is per graph NODE, so a VIEW of a just-computed tensor had none, and the Meta planner could not serve the window

**1. The Meta planner required a split state for the tensor it was handed, and the warm walk establishes one per graph
NODE.**  A CPU split's input is a VIEW of the previous split's output (a reshape of the norm/activation tensor), so
`attn_post_norm-39 (reshaped)`, `ne = [2048 1 0 1]`, F32, hit `GGML_BACKEND_SPLIT_AXIS_UNKNOWN` (axis 99) and
`ggml_backend_meta_split_plan` aborted with `fatal error` -- at a prefill width only, which is why the decode-shaped
arm passed and the r458 cut shipped the declination instead of the fix.

**2. A contiguous view is a byte window of its base, so the planner can plan against the base.**  The planner
already asserts `ggml_is_contiguous(tensor)` for every non-MIRRORED state, so resolving a state-less view to
`view_src` with the window shifted by `view->data - view_src->data` is exact: the emitted pieces name the base's
per-device slices, which is where those bytes live, and a NON-contiguous view asserts with a named message rather
than planning something wrong.  `tests/test-backend-meta-plan` reads **26/26** with it, and the `-sm tensor`
prefill-logit point is **0.000000 / 100.000 %** against a base recorded from the r458 build.

**3. A zero-byte input must not be prefetched.**  With (2) in place the decode arm still aborted, on
`attn_post_norm-39` with `ne = [2048 0 1 1]`: a **zero-byte** tensor (a zero-row ubatch still carries the graph's
shape) whose state was never established either.  Skipping a `ggml_nbytes(input) == 0` input in the prefetch is the
fix, and it is the same rule the input loop already applies -- issue #434's reporter's `GGML_SCHED_FASTXFER` bit 1
turned out to be needed on this path after all, in the deferred pass rather than in `copy_input`.

**4. What a tensor split is worth.**  35B-A3B Q4_K_M, 2 devices `-sm tensor -ncmoe 8`, cache off,
`llama-bench -n 2000`, 3 interleaved rounds: **86.73 -> 88.06 t/s (+1.5 %)** against the r458 cut, which declined the
pass there.  Much smaller than the one-device +11.2 % for two reasons: a 2-device split already decodes at ~87 t/s
against ~83, and the Meta reader serializes part of the read internally (per-device copies inside
`ggml_backend_meta_get_tensor_impl`), so only the outer per-input synchronize is removed.  One same-seed greedy text
across `-ncmoe 8` and `-ncmoe 2` with the cache on and off, and the 1-device hosted arm is unchanged against r458,
i.e. this cut adds a shape rather than moving the win.

**The 261208.015 (issue #451) `nvcc` portability facts — two rules, both about a COMPILER we do not have, so they are
worth stating once.**  (1) *A non-dependent compile-time decision must not read `__CUDA_ARCH__`.*  `ggml_cuda_get_max_cpy_bytes()`
answers from `__CUDA_ARCH__`, which CUDA compilers leave **undefined in the host pass**, so a `static_assert` inside a
`__device__` function that compares its value against a constant is decided in a pass where the width is the pre-Volta 8
bytes.  That is how block `0004`'s `cpy_el == GGML_CUDA_FA_Q8_CHUNK` assert rejected a good `sm_86` build (issue #451,
blocker 3, whose reported "16 vs 32 byte copy contract" diagnosis is wrong), and it would equally reject a clang-CUDA
build.  The rule: gate such an assert on `defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= <floor>)`,
or make it a layout constant; never let a host pass decide an arch question.  (2) *A cache-hint builtin is a compiler
feature, not a language one, so it lives behind a macro.*  `__builtin_nontemporal_load/_store` are clang's; nvcc has no
equivalent, and the hint is a cache policy that never changes a value.  `GGML_CUDA_NT_LOAD`/`_STORE` (`common.cuh`,
block `0001`) expand to the builtins under `__clang__` and to a plain access otherwise, which is why the delivery's AMD
device code is byte-identical either way (verified at the preprocessed-token level, not by text).  Both rules exist
because both backend targets glob the same `ggml/src/ggml-cuda/` directory: `GGML_USE_HIP` is set per backend target, so
in a hybrid tree nvcc sees every line of this backend and takes the non-HIP branch.  What is NOT fixed and stays owed:
`TODO` #460 (the clang vector/WMMA TUs, the ~30 new TUs with no top-level guard, and the pre-Volta copy-width question).

## r461 (2026-12-08, GitHub issue #454) — the qwen4exp MTP h norm is a per-HEAD choice, so it is a default plus a kill switch and not a fix

The MTP draft's hidden input is a `hc*n_embd` row.  The **whole-width** form (`0a069810e` / upstream #33778) takes one
RMS over that whole row and then the `[hc_dim]` gamma -- what vLLM and SGLang do, and what the delivery adopted at
r450 (D203) after it measured +2.8 % relative draft acceptance on Qwen4-35B-A3B.  The **grouped** form takes one RMS
per hyper-connection stream and then scales the flattened row with the same gamma, i.e. `build_hc_mix`'s
normalisation of a hyper-connection input.  @briansp2020's Flash-Next measurement (issue #454) reads grouped ahead by
+5.3 % decode on the `mtp-head-expQ4K` head with identical text; their OLDER Qwen4 head read it the other way
(-3.2 %), and their current Unsloth head reads the two within noise.

**The rule.**  1. **It cannot move a generated token.**  The norm is on the DRAFT's own hidden input; a different form
proposes different drafts, and the target still verifies every token, so greedy text is identical across the two
forms, across `--spec-type none`, and across a release that flips the default (`benchmarks/2026-12-08-issue-454-mtp-hnorm.md`:
four axes x two models, one hash per row).  A form change is therefore NOT a purity risk and NOT a numerics reference --
but it is also **invisible to every text gate**, so an acceptance count is the only oracle, and a gate that compares
only text passes vacuously.  2. **Which form wins belongs to the head FILE, not to the model family or the arch.**
The r461 four-axis arms read grouped ahead on BOTH heads on this box (Flash-Next GSQ-RCO-IQ3_S +2.4 % mean decode,
Qwen4-35B-A3B Q8_0 +1.9 %, acceptance higher on 3 of 4 axes on each), which is why the delivery DEFAULTS to it and
carries upstream's form behind `LLAMA_MTP_HNORM_GROUPED=0` -- a kill-switch class, because the feature is on.  Do not
"simplify" it back to one form on the strength of one head's numbers, in either direction: the reporter's own two
measurements on the same model family disagree once the head file changes.  3. **Read `--spec-draft-mtp-vocab` and the
head as one variable.**  A draft-side change is judged by acceptance at a fixed prompt set; a single prompt's
acceptance is a sample, and the four-axis protocol is the instrument (a 200-token arm can read the two forms equal:
grouped 0.58755 against whole-width 0.59048 on the gate's own short arm at r461).

## r462 (2026-12-09, GitHub issue #459 and contributor PR #458) — a guard must be on the CALLER's side, and the fused indexer's rotation must not be contracted

**1. `GGML_HIP_RCCL` defaults to OFF, so "every supported configuration pins it ON" is not a compile guarantee.**  A
definition behind `#ifdef GGML_USE_NCCL` that unguarded code calls is a build break in the option's DEFAULT
configuration, and RCCL does not exist on Windows at all: r454's mixed-rank comm work shipped
`ggml_cuda_comm_rank_set_device()` inside the `#ifdef` while `ggml_backend_cuda_comm_bracket_out()` and
`ggml_backend_cuda_comm_nccl_probe()` (itself unguarded, using `nccl*` and `ret->comms`) call it, and every
`-DGGML_HIP_RCCL=OFF` HIP build from r454 to r461 stopped in `ggml-cuda.cu` with 14 errors.  This is the same class as
issue #5 (`ggml_backend_cuda_comm_try_allreduce_nccl`) and issue #353 at link time, and the delivery's own ladder
cannot see it because `~/bin/build-llama-rocm` passes `-DGGML_HIP_RCCL=1`.  **The rule:** a non-NCCL build is part of
what the set must compile (it is the CMake default and the only Windows HIP configuration), so a `GGML_USE_NCCL`-only
symbol may appear only in code compiled under that guard -- and a comm helper that calls nothing but a runtime API
belongs above the guard, not inside it.  Verified both ways: the `-DGGML_HIP_RCCL=OFF` tree builds `all` clean, and a
`GGML_USE_NCCL` build preprocesses to the same token stream.

**2. The QSA rotation is a `rope.cu` copy contract, not just a formula.**  `ggml-cuda/rope.cu` carries
`#pragma clang fp contract(off)` (issue #67) so its rotation matches the reference bit for bit; `indexer-score.cu`
re-derives the same `(x0*cos - x1*sin, x0*sin + x1*cos)` pair in `indexer_score_kernel`'s pass 3 and in
`indexer_fill_kernel`, and without the pragma clang contracts it into FMA -- a **1 ULP** drift on ~15 % of the rotated
channels against `ggml_rope_multi`.  Over the QSA layers' hard `top_k` selection that flips borderline blocks, and the
derived-pool prefill arm measured **+0.0040 (f16) / +0.0055 (bf16) / +0.0061 (q8_0)** mean KLD from it (`TODO` #459).
`indexer_score_rope_yarn()` was also missing `rope.cu`'s YaRN term `mscale *= 1.0f + 0.1f*logf(1.0f/freq_scale)`.  With
both fixed, `LLAMA_QSA_PREFILL_POOL=1` reads **-0.000000 / 100.000 %** against the chain
at f16 AND q8_0, and `test-backend-ops -o INDEXER_FILL`'s `vs_chain` cases read **`err = 0`** bit-for-bit at a 5e-8
(sub-1-ULP) limit on ROCm and 22/22 on the CPU reference.  **The rule:** a kernel that re-implements a
`#pragma clang fp contract(off)` region must carry the pragma, and the oracle for that class is an op case against the
chain -- never a text arm, and never the fused score against itself (the two share the theta/norm code, so they agree
while both are 1 ULP off the chain).

**3. A packed FA test must attach the NATURAL view, not a graph cast.**  `test-backend-ops`' `FLASH_ATTN_QSA` cases
built the qsa3 packed input as `BF16 -> F32 -> F16`, which validates the ATTENTION and never the fused
`qsa3_pack_{keys,values}_{bf16,q8_0}_kernel`: a cast-to-F16 chain reaches the F16 pack only.  The cases now allocate
the natural contiguous `[D, n_head_kv, n_kv, 1]` cache and pass it with the permuted view the model uses, so F16, BF16
and Q8_0 each reach their own pack kernel (33/33 on gfx1201, 25/25 with `GGML_CUDA_QSA3=0`, i.e. the eight packed cases
really ran).  **The rule:** an oracle for a pack/dequant kernel has to hand the kernel the layout the model hands it;
a cast in the test graph is a different kernel's input.

## r463 (2026-12-09, issue #453, `TODO` #456 retired) — a split that spans LIBRARIES needs a module that holds the collective for every architecture, and a record that conflates two facts will state the wrong one

**Claim.**  A `-sm tensor` split whose devices come from different per-arch backend libraries is served by
`libggml-multi-ar.so` (`ggml-multi-ar.dll` on Windows): one module that carries ONLY the all-reduce pipeline's
kernels, compiled for every architecture in the image.  It is not a backend, the loader never opens it, and the comm
layer opens it privately and only for such a split.  168 KiB for one arch, 700 KiB (479.5 KiB of device code) for
eleven, against 433-570 MB for one per-arch library -- so it links where the fat library cannot (`r401`).  Decode on
2 x R9700 with the 9B reads **89.64 tg64 against the fused chain's 89.96 (-0.4 %)**, prefill +0.3 %, same text.

1. **The gap it closes is structural, not a tuning gap.**  A per-rank exchange through the public backend API
   (`mixedce`) is correct and is -23 % at decode (69.4 against 89.5 tg64), because it is three dependent steps per
   collective where the fused pipeline is one launch per rank.  Replacing the three steps one at a time keeps the
   deficit; that is why the module serves the WHOLE collective in one call.  **Rule:** when a fallback is slower than
   the thing it replaces, measure which STRUCTURE the fast path's rate comes from before optimising the fallback.
2. **A library that opens another library must hide its own host helpers -- and that is a DIFFERENT mechanism per
   platform.**  A module built with default visibility resolves `ggml_cuda_set_device` (and three siblings) to the
   HOSTING library through the PLT, so `ggml_cuda_set_device(1)` ran the library's table lookup and resolved to
   ordinal 0: every launch then failed with `invalid resource handle`, on a first call that looks like success.  ELF
   needs `visibility("hidden")`; a Windows DLL exports only what it names, so the helpers need nothing there and the
   five ABI entry points need `__declspec(dllexport)` instead.  Measured in the shipped image: 5 ABI symbols
   exported, 0 helpers.
3. **`<windows.h>` does not belong in a translation unit that size.**  The loader difference (POSIX vs kernel32) lives
   in one small unit (`multi-ar-dynlib.{h,cu}`) precisely so `ggml-cuda.cu` names neither and inherits none of
   `<windows.h>`'s macros.  This is also what the portability lint prescribes, and it is why the lint passes on a
   HIP-on-Windows TU that no build here can compile.
4. **Ownership and STREAM are two facts, and a table that conflates them lies.**  `GGML_CUDA_AR_COMM_STREAM=1` gives
   a rank a comm-owned stream; it does not make the rank foreign.  Deriving `rank_owned` from the stream decision
   made the census report "N of N staged by another library" for ranks the module was launching on their own device,
   and made the ordering bracket fire on every rank -- the bracket that costs 25 % of decode.  The bracket is now
   charged only to an arm that does not order itself (both mixed transports do).
5. **`TODO` #456's closing conditions are met except two that this fleet cannot reach.**  No balanced 3-device box is
   measured here (the mixed shapes on this box are iGPU-bound: 7.99 against 7.80 tg64 and 11.14 against 10.16, a
   correctness and fallback result, not the size of the win), and the ten non-gfx1201 arches are a **LINK** result,
   not a launch result.  **Rule:** a link at eleven arches is not a launch at eleven arches; issue #453 is not
   reportable as fixed until the reporter runs it.
6. **A pre-change build is the negative control, and it is perishable.**  The arch gate's arms 8-10 are graded
   against the previous build's libraries (which must exit 1 with the transport arms failing).  Rebuilding every
   build view for a new tree DESTROYS that control, so run the negative arm BEFORE the rebuild or keep one pre-change
   library beside it.  Also: a per-arch variant library and the module are each a thing that goes stale silently --
   `archive/work/mixed-ce-allreduce/probe/install-variants.sh` must run after EVERY rebuild of either view (this
   campaign graded a stale library three times, once by never rebuilding the module's own directory).

Record: `WORKLOG.md` 261209.003; `benchmarks/` (the 9B module table); `gate-arch-variants.sh` arms 8-10;
`patches/README.md` block `0016`; `DIAGNOSTIC.md` §46; `BUILDING.md`; `CONTAINERS.md`; `archive/work/mixed-ce-allreduce/`.

## r464 (2026-12-09, contributor PR #442) -- an MTP draft-vocab subset's membership is the IDS ITS ROWS SCATTER TO, and a per-request head switch must be decided before the first draft and then latched

1. **`n_keep` is not membership.**  The non-`d2t` builder adds exactly `[0, n_keep)` plus the control/user-defined ids, so an `id < n_keep` cutoff happens to equal the subset there -- and only there.  A `d2t`-trimmed head's `n_keep` is a DRAFT ROW COUNT whose rows scatter to the file's MAPPED ids (`mtp_draft_vocab_ids_ranks_monotonic` only proves those ids follow merge-rank order, not that they are a low-id prefix), so the cutoff and the subset are different objects: on the r447 fixture (`--rows 65536 --offset 1000`) the subset is ids 1000..33767 at `N = 32768`, and an `id < 32768` test calls 0..999 members that have no row and 32768..33767 non-members that are the subset.  The builder now publishes a bitmap of the ids it really carries (`llama_mtp_draft_vocab::member`), `llama_mtp_draft_vocab_contains()` answers a token, and `tests/test-mtp-draft-vocab` grades it against the documented mask (0 mismatches).
2. **The head choice belongs at `begin()`, not at the first `draft()`.**  A fixed count in a 64-token window is a different criterion on a short prompt: with `>= 8 outside` the Qwen4 zh request sat at 7 of a 21-token prompt, flipped on its SECOND draft and lost a draft round (121/268 against the full head's 122/266).  The trigger is now the same 1/8 ratio at any window length, evaluated on the request's own prompt in `begin()` -- one flip per request (measured `6 of 12`, `8 of 16`, `8 of 19` tokens on the Qwen4 prompts) and the first draft already on the right head.
3. **Latch the flip.**  A flip rebuilds the draft graph (graph reuse compares the subset pointer), so a state machine that returns to the subset pays the rebuild again AND leaves the request on the weaker head for part of its run: on the Qwen3.5-4B tokenizer, whose Chinese ids sit low, the window went full -> subset -> full and the fallback arm ended at 161/187 against the full head's 163/183 (ru 154/200 vs 156/196).  Latched, both read the full head's counts exactly (163/183, 156/196) and each request flips once.
4. **A draft-side head cannot move the text, and that is the arm that proves the policy is safe.**  18/18 cells (6 prompts x 3 arms) x 2 rounds on Qwen4-35B-A3B Q8_0 2x `-sm tensor`, and the same matrix on Qwen3.5-4B on one device, read one sha per prompt; only the acceptance moves.  The throughput verdict is the acceptance: the fallback-on arm equals the full head's counts on every non-Latin prompt and the subset's on every English/code one, so it never pays the subset's -15..-28 % and never gives up the subset where it is free.
5. **With two sequences drafting in one call the subset is inert, so the fallback is too.**  The subset graph branch requires `n_outputs == 1` (`src/models/{qwen4exp,qwen35,qwen35moe,gemma4-assistant}.cpp`), and one drafting sequence per call is what `-np 1` gives; a `-np 2` run with two concurrent requests therefore keeps the subset out of the call and only the per-seq state matters (no assert, one flip logged for the Chinese request).

Record: `WORKLOG.md` 261209.005; `benchmarks/` (the two matrices are in the WORKLOG entry); `patches/README.md` blocks `0012`/`0013`/`0017`; `ENVIRONMENT.md` section 3; `DIAGNOSTIC.md` section 3; `MANIFESTS.md` gate row 12/13/17; `tests/test-mtp-draft-vocab.cpp`.

## r465 (2026-12-09, contributor PR #444) -- a launch that writes another chain's outputs early must own that chain's node skips, and a cross-CTA publish needs an agent-scope store and a finisher that resets its own counter

1. **The skip belongs to the launch that produced the data, and its count is "current + next".**  `ggml_cuda_try_fuse` returns `nodes_to_skip`, the caller advances `i += nodes_to_skip` and the loop's own `i++` follows, so a `1` at the RMS_NORM skips the RMS_NORM **and** the following MUL(w); a `gate_skip` of 1 or 2 at the gate UNARY skips the UNARY plus the MUL (and its RESHAPE).  The r465 GDN-norm fold relies on this: the run-time launch takes the norm, and the host walk skips the norm / gate nodes at the *same* decision.  Measured: 2520 `unary_gated_q8_1_norm_kernel` launches -> 0 and 78910 -> 76392 kernels total, with every other kernel count unchanged, so the fold removes exactly one launch per GDN launch and leaves no dead MUL over an unwritten norm output (the class the pending-norm rule documents).
2. **A Q8_1 activation cache entry may be claimed at the producer's node, but only after every other check.**  `ggml_cuda_mm_q8_1_entry` returns the matmul's entry and `cached`; the GDN launch claims it at the GDN node (a node or two before the gate), so the claim is the LAST check in `ggml_cuda_gdn_ng_take` and a declined launch disarms the request and leaves the gate kernel its own path.  The request is dropped at any node that is not its own GDN node, so a GDN launched from another node (the beta-sigmoid fusion, the next graph) cannot consume it.
3. **The finisher's reduction must reproduce the reference kernel's WARP GROUPING, not only its order.**  `unary_gated_q8_1_norm_kernel` feeds `block_reduce<SUM, 256>` with `tid < 128 ? x*x : 0.0f`; the GDN finisher's 128 threads are 2-D (`32 x 4`), so the per-warp sums sit in warp 0's lanes 0..3 and the rest carry the `+0.0` sentinel.  Adding `+0.0f` is exact and the butterfly visits lanes 16/8 before 4/2/1, so the 4-warp and 8-warp trees agree bit for bit -- but a `reduce(x*x)` instead of the select form compiles to a different FMA contraction and reads 1 ulp off in rare rows.  The helpers live in `gdn-norm-gate.cuh` so both sites compile the same arithmetic.
4. **A dead-CTA arm is safe only if nothing waits on it.**  The publish uses agent-scope relaxed stores plus `__threadfence()` before `atomicAdd`, and agent-scope relaxed loads in the finisher (the `hc-mix.cu` arrival pattern, which uses plain stores); no CTA spins, so a last-arrival finisher cannot deadlock, and the finisher resets its own per-(sequence, head) counter so a zero-once per-stream buffer needs no memset.  The intrinsics are HIP-only: they are behind `#if defined(GGML_USE_HIP)` with a plain-store fallback, because the TU is compiled by `nvcc` in a hybrid build (`TODO` #460 class).
5. **A `concat_non_cont` row split is a copy and stays bit-identical, but the split factor is bounded by the row length.**  `nsplit` is `min(ceil(ne0/256), 256/rows)` under 256 rows and is inert when `ne0 < 256` or the flat 1-D kernel took the shape; blocks sharing a row take every `nsplit`-th 256-element slice, so the written set is unchanged.  Reached only in the `rs_replay` draft graph (`concat_non_cont` 420 in a 16-token MTP run), never in the plain decode path.

Record: `WORKLOG.md` 261209.007; `patches/README.md` blocks `0007`/`0011`/`0012`/`0013`; `DIAGNOSTIC.md` and `ENVIRONMENT.md` section 49; `CONTRIBUTORS.md` (PR #444); `MANIFESTS.md` gate rows 12/13/17 and the release-gate table.

## r466 (2026-12-09, contributor PR #465) -- a host block on one rank needs every rank QUEUED first, and Windows' deferred submission is a host-side fact the delivery has to name

1. **The internal all-reduce's barrier can be starved by the HOST, not by the peer GPU.**  The chunked path launches one spin kernel per rank per chunk on each rank's own compute stream, and the kernels wait on peer arrival; a rank whose launches are still in a per-device host command buffer has not been submitted at all.  Linux ROCm submits at launch, Windows WDDM holds them until the buffer fills or is queried, so `ggml_backend_meta_synchronize`'s rank-0-first loop blocked on rank 0 while rank 1 was never submitted, and rank 0 spun to `GGML_CUDA_AR_SPIN_HARD_MS` (20 s default) and then to a WDDM TDR.  A 2-device Windows HIP build is the only configuration that reaches it: that platform's default chain is the internal pipeline (`comm_init` takes the non-`__linux__` `comm_init_internal` branch), and a mixed-architecture rank set returns from `comm_init` with `ar_pipeline == nullptr`.
2. **"Queue every rank" is one non-blocking query per rank, and the Meta backend is the only correct level.**  The flush has to run after the last rank's AR launch and before the caller can block, which is `ggml_backend_meta_graph_compute`'s end (a mirrored logits read follows it) and the top of `ggml_backend_meta_synchronize`.  A per-AR flush would pay a query per collective and a per-rank flush inside the backend cannot see the peer.
3. **A multi-chunk AR queues every rank at its own end.**  One rank's command buffer can fill and flush before its peer's, so with a raised `GGML_CUDA_AR_COPY_THRESHOLD` (the copy engine takes everything at or above it on 2 devices) or on any 3+ device set (no copy engine at all) a prefill graph queues more than a thousand spin kernels before graph end.  The chunked path therefore queues every rank at `last_chunk`; a single-chunk AR keeps the code it had, and `p->ker_events` (an arm that records an event per AR) needs nothing.
4. **The hook is optional and must not touch a foreign rank.**  The proc is registered only under `_WIN32 && GGML_USE_HIP`, so every other platform resolves it to null and runs two null checks and no query; the Linux text is byte-identical to r465 (2-device `-sm tensor` `b7d3240392d5`, 3-device `296683964c94`, 2-device `-sm layer` `be1638008544`, Qwen3.8-27B Q4_K_M).  `comm_flush` walks `comm_ctx->backends` only when the comm context has an internal pipeline, which a mixed set never has, so it never reads a backend another per-arch library owns (the r401/r463 rule).
5. **The bisection is evidence about the DELIVERY, not about the driver.**  The 2x2 `amdhip64_7.dll` cross-swap (r114 passes on both runtimes, r462 fails on both) rules out the ROCm line and the AMD driver, and the release bisection puts the first 16k-prefill hang at r176 and the first short-prompt failure at r412.  Which delivery change moved it is not identified: the fix makes the host/queue ordering explicit instead of restoring the old one, and no Windows host exists in this repo's validation set, so the WDDM arms are the contributor's measurement and the neutrality arms are this box's.

Record: `WORKLOG.md` 261209.009; `patches/README.md` blocks `0000`/`0002`/`0007` and the 261209.009 amendment; `CONTRIBUTORS.md` (PR #465); `MANIFESTS.md` release gates and the *Pick the gate for what you changed* row for an all-reduce arm.

## The RCCL ring is a THREE-RANK arm: on a two-card pair it is behind the copy engine and, one device order of it, it wedges the box (`r467`, issue #453 / `TODO` #466)

**The fact.**  The host-expert rule (`host experts + RCCL ready -> the ring, else the copy engine`) was chosen on
**3 x R9700**, where a host-offloaded prefill is PCIe-saturated and the ring is far ahead: Flash-Next IQ4_NL
`-ncmoe 20` pp2048 **809 against 604 t/s**, `-ncmoe 32` **555 against 414**, `-b/-ub 4096 -ncmoe 20` pp4096 2901
against 2344.  It was never re-measured on a **two-card** pair, and there it is a different regime.  Measured on
`radix` (gfx1201 + gfx1100), Qwen4-35B-A3B Q8_0 host experts (`-ncmoe 39`, `-lzm off`, the residency prior pinned,
`LLAMA_SEQPAR=0`, one fat-DL library):

| arm | pp2048 | pp8192 |
|---|---|---|
| the ring (the old default) | 4176.04 | 3818.54 |
| `GGML_CUDA_ALLREDUCE=ce` | **4847.26** | **4166.89** |
| delta | **-13.8 %** | **-8.4 %** |

**And with the SECOND physical card as device 0 the ring does not come up at all**: the run stops during model load
and **wedges both cards** -- two `hipStreamQuery`/launch attempts hang, the timeout fires, and the box needs
`/usr/local/bin/reset-amd-gpus` before anything else can run.  Two of this session's measurement arms ended that
way (the timeout was the wrong instrument: the arm normally finishes in under 30 s).

**Rules.**
1. A default that picks an algorithm must be re-measured on every topology it can reach.  "3 cards" and "2 cards"
   are different regimes for the same code, and the 2-card one had the wrong answer for two releases.
2. A default must never leave a *wedge* reachable.  A hang costs the box, a rate costs a run, so a rule that can
   hang is fixed first and optimised second.
3. Two ranks take the copy engine; three or more keep the ring.  `ggml_backend_cuda_comm_init_auto` does not even
   bring RCCL up on a two-rank set (the eager `ncclCommInitAll` has side effects the hybrid comment records), and
   `GGML_CUDA_ALLREDUCE=hybrid`/`nccl` still initialises it explicitly on any rank count.
4. The fix is worth **+18 %** on the homogeneous host-expert arm (pp2048 4929.20 -> 5814.27) and turns a wedged
   order into a running one (5828.16), with the mixed pair at parity in both orders.

Record: `WORKLOG.md` 261210.003; `patches/README.md` block `0016` and the *261210.001 amendment*; `DIAGNOSTIC.md`
§46.

## A mixed pair's device ORDER is a performance variable, so a positional argument must be read from the printed list (`r467`, issue #453)

**The fact.**  On `radix` two things are true at once, and they point in opposite directions.  (a) `--list-devices`
on the two-library build reads **`ROCm1` (the XTX) first**, because the loader opens the variant libraries in
file-name order and `libggml-hip-gfx1100.so` sorts before `libggml-hip-gfx1201.so`, while a one-library build lists
`ROCm0` (the R9700) first.  Every POSITIONAL argument indexes that list -- `-ts w0/w1`, `-dev`'s order, and
`-sm layer`'s head/tail assignment -- so `-ts 0.52/0.48` gives the first-NAMED card 16052 MiB here against 18146 MiB
with one library.  (b) Ordering the libraries by the arch probe's device order (which makes the list ascend with the
names) is **measurably worse**: the mixed host-expert `-sm tensor` prefill reads pp2048 **2487** in that order
against **5783** in the file-name order, on a one-library control that reads ~5826 either way.

**Rules.**
1. Read the device NAMES, and give a positional argument its values in the order `--list-devices` prints.  Do not
   assume position 0 is `ROCm0` on a two-library build.
2. Do not "fix" the order to make the names ascend without measuring the host-expert arm: it is the arm that
   collapses, and it collapses by more than half.
3. A partition is a **device-keyed** statement: "18146.51 / 16916.53 MiB" is satisfied by two different placements
   when it is quoted as sizes alone, because position 0 is `ROCm1` in one shape and `ROCm0` in the other.  Pin the
   order with `-dev <name>,<name>` (llama-cli) / `-dev <name>/<name>` (llama-bench, one run over both) in BOTH arms
   before any ratio is quoted; `-ts` weights then index the same list on both sides (`r468`, `WORKLOG.md` 261210.008).
4. This is recorded, not resolved.  Which card should hold the head of a `-sm layer` split is a placement question,
   and the answer is currently "whichever the library order gives".

Record: `WORKLOG.md` 261210.002; `patches/README.md` block `0001`; `BUILDING.md` (*the arch probe*).

## A mixed pair's `-sm layer` decode gap is the card's APPLIED clock state, not the two libraries (`r467`, resolved at `r468`, issue #453)

**The fact, as it now stands.**  The gap is real and reproducible, and it is NOT the library boundary.  Qwen4-35B-A3B
Q8_0, `-sm layer -ts 1/1`, both cards pinned, interleaved, `-dev` pinned in both arms: the two-library build reads
**tg128 0.879-0.881 of one library's** (-12.0 %) and pp2048 0.954-0.959, with an identical, **device-keyed** partition
(ROCm0 18146.51 MiB, ROCm1 16916.53 MiB, `CPU` 20752.42 MiB, compute 202.90 / 273.29 against 204.01 / 274.40), an
identical graph (4154 nodes at tg, 3 splits, 4 sched copies) and the SAME code on each device -- 86 shared kernels
with identical `VGPR_Count`/`SGPR_Count`/`LDS_Block_Size`/`Scratch_Size`/workgroup/grid, and identical kernel counts
per device (11556 / 9477 over 64 decode tokens).  What is not identical is DURATION, and it is one device only: the
R9700's kernel time reads 1.022x while the **XTX's reads 1.294x** (per-launch median 1.42, the compute-bound kernels
slowest at up to 1.83x).  The reason is the clock: in the decode loop the XTX's live sclk reads **1487 MHz against
3286 MHz** while its mclk is at maximum in both arms (1258 / 1249) and the R9700 barely moves.  Pinning the level
(`power_dpm_force_performance_level=high`) collapses the gap to **0.984**; in the stock-ceiling state it reads
0.987.  Idle time is the smaller half of the remainder: kernel time is +29.3 ms of the +87.5 ms wall delta per 64
tokens.

**The instrument that found it, and the one that cannot.**  The owed per-kernel DURATION comparison (not another
end-to-end arm, not another kernel count) is what separates "the code" from "the card", and the amplifier is the
*signature* check -- identical VGPR/LDS/scratch/grid means the same binary is running, so a uniform slowdown is a
clock.  The readout that matters for the clock is the LIVE sclk (`hwmon freq1_input`), never
`pp_od_clk_voltage`, which reported `OD_SCLK 1: 3000Mhz` in all three states observed here while the applied ceiling
moved 3286 -> 1910 -> 1624 MHz.

**Rules.**
1. Do not credit a `-sm layer` number to the library boundary until the partition is compared, and compare it **per
device NAME**, with `-dev` pinned in BOTH arms: without `-dev` the two-library loader lists the XTX first and the
18146.51 MiB half lands on a different card, which on its own can move the rate by 13 % (the entry above).
2. A mixed `-sm layer` rate is a property of the card's clock STATE, so quote the state with it (level + live sclk,
e.g. `tune-gpu.sh --watch`).  Three states that all read `performance_level=manual` and the same OD table differ by
9 % on this arm, and a level/OD write does not necessarily restore the previous one -- a driver reload does.
3. At a pinned level, and in the stock-ceiling state, a mixed pair's `-sm layer` decode is within 1.3-1.6 % of one
library, and a mixed pair is at parity on the TENSOR split (the shape the delivery is validated on).  Do not quote
the -12 % as a software regression: it is not one, and r463's tree reads it too.
4. The instruments that did NOT find it are as useful as the ones that did: a scheduler graph dump, a per-device
kernel count, a switch sweep and a copy-path fix (batching `cpy_tensor_n` across libraries) all read clean.  The
next time a mixed arm moves, go to per-kernel duration + the live clock first.

Record: `WORKLOG.md` 261210.002 (r467) and 261210.008 (the resolution);
`archive/work/mixed-split-boundary/README.md` §9.15 (whose `-sm layer` row 261210.002 corrects);
`scripts/tune-gpu.sh`, `BUILDING.md` (*Verify the build*).

## a 3+-rank split takes the COPY-ENGINE all-reduce, never the fused pipeline (`r468`, issue #453 / the module)

**The fact.**  The fused pipeline is a **2-device** algorithm that happens to run at `n` ranks: each rank pulls every
peer's whole tensor, so a call moves `(n-1)*ne` per rank.  The copy-engine shape (reduce-scatter, then all-gather)
moves `2(n-1)/n`.  At three ranks that is 1.5x the traffic, and it measured as such: 3 x R9700, `-sm tensor -ts 1/1/1`,
dense 27B Q5_K_M pp2048 **1941 t/s on the copy-engine arm against 1581 on the pipeline** (-18.4 %), a 35B-A3B MoE
pp2048 **7865 against 6173** (-21.5 %), decode at parity (55.0 / 122.5 both ways).  The collective module served the
pipeline for `n >= 3` until r468 -- it had a 2-rank copy-engine form (`TODO` #461, r467) and nothing else, because
the delivery's multi-rank arm lived in `ggml-cuda.cu`, which the module cannot compile.  A three-rank mixed set would
therefore have run its prefill on the slowest all-reduce the delivery has.

**Rules.**
1. **A transport must not serve a rank count it was never measured at.**  The module's 2-rank parity (r467) said
   nothing about three ranks, and "the pipeline is what the module carries" was a design note, not a measurement.
   The failure mode is silent: same text, same census, a rate 18-21 % low.
2. **The copy-engine shape is the ALL-REDUCE arm at every rank count >= 2**; the pipeline is the decode-sized arm
   and the fallback (a failed scratch allocation, `GGML_CUDA_AR_CE_SINGLE=0`).  `ggml_multi_ar_allreduce` selects the
   2-rank single-exchange form at two ranks, `ggml_cuda_ar_ce_multi_raw` at three or more, and the pipeline otherwise.
3. **The two callers must share the algorithm, not re-tell it.**  The form lives in `allreduce-hip.cu` (which the
   module compiles) as a raw-pointer entry with the caller's scratch, exactly as the 2-rank form does; the module's
   arithmetic is then the delivery's by construction, which is what makes a KLD of 0.000000 between the two arms the
   expected result rather than a coincidence (measured, `--device 0,1,2 --sm tensor`, mean KLD 0.000000 /
   same-top-p 100.000 %).
4. **A guard proves nothing until it runs on the file that ships.**  The r467 image's module guard read
   `/app/lib/libggml-multi-ar.so` in the BUILD stage and passed; the `full` stage then copied `/app/full` -- filled
   from the first architecture's build directory, which is a full build and therefore contains its own
   one-architecture module -- over it, so the published `gfx1030`-only module had passed a guard that never saw it.
   Two releases shipped that defect (r463: the generic `.so` copy; r467: the `/app/full` copy) while every tag
   resolved.  A registry query cannot see inside a `.so`: the artefact has to be read
   (`scripts/build-containers.sh --verify-only` now grades the published module against the image's own arch label).

Record: `WORKLOG.md` 261210.006; `patches/README.md` block `0016` (`r468` note); `DIAGNOSTIC.md` §46 and §6;
`BUILDING.md` (*the module*, *check the module*); `CONTAINERS.md` (*the collective module*); `MANIFESTS.md` gate 0016.

## the RPC wire is one shared definition per TREE, never per backend (`r469`, issue #451)

**The fact.**  Everything the RPC wire depends on lives in shared, backend-agnostic code: the version triple in
`ggml/include/ggml-rpc.h` (**11.0.12**), `GGML_MAX_SRC` (**12**) and `GGML_OP_COUNT` (**110**) in
`ggml/include/ggml.h`, and `rpc_tensor` in `ggml/src/ggml-rpc/ggml-rpc.cpp`, whose size follows only from those
macros.  None of the three carries a backend conditional (the `enum ggml_op` body has no preprocessor directives
at all, and the RPC translation units reference no `GGML_USE_*`), so a build for one backend is wire-identical to
a build for any other from the same tree.  Measured with one probe TU under no define and under `GGML_USE_HIP`,
`_CUDA`, `_VULKAN`, `_SYCL` and `_METAL`: `GGML_MAX_SRC 12`, `GGML_OP_COUNT 110`, `sizeof(ggml_tensor) 352`,
`sizeof(rpc_tensor) 320` in all six; the HIP build's server announces `Starting RPC server v11.0.12`.

What differs is two TREES, and it differs in two independent ways.  The op table: this enum inserts 7 fork ops at
89..95 (QSA, KV_POOL, INDEXER_TOPK/SCORE/FILL, HC_MIX, HC_COMBINE) and carries 2 more (ALL_GATHER 107,
TOKEN_SCATTER 108), which shifts **12 upstream ops** (UNARY 89->96 ... SIGMOID_BACK 100->109).  The record size:
D101 widened `GGML_MAX_SRC` 10->12, so `rpc_tensor.src[]` is two `uint64_t` wider.  A stock tree is 101 ops with a
304-byte record; this tree is 110 ops with a 320-byte one.  The patch digit was bumped for exactly that (12, since
the r400 re-base) and it is **INERT for a stock peer**: `negotiate_hello()` compares `response.major` and
`response.minor` only and never `response.patch`, so the pair agrees at 11.0 and the server then reads
`n_tensors * sizeof(rpc_tensor)` at a stride 16 bytes shorter than the client wrote, answering `malformed request`.

**Rules.**
1. Never describe an RPC incompatibility as a backend mismatch.  Two binaries from one tree always agree; a
   mismatch is two TREES, whatever backend each side serves.  RPC is therefore not a cross-backend risk, and a
   change that is backend-conditional is not allowed to reach the version, the op table or the record layout.
2. A peer must be built from the same tree (or the same image tag).  A stock `rpc-server` paired with a delivery
   client is accepted by the handshake and fails at its first request; that is a build-pairing error, not a bug to
   bisect.
3. Do not "fix" the mismatch by moving `RPC_PROTO_MAJOR_VERSION`.  The patch digit is what upstream's own
   `static_assert` asks for on an op-table change, and a fork-local major bump misrepresents the protocol and
   collides with upstream's numbering at the next re-base.  A refusal that NAMES the mismatch is the real fix and
   it belongs upstream (compare the patch digit in `negotiate_hello`).
4. A remote RPC device is a capability boundary, not a version one: the RPC backend registers every delivery
   device slot (`moe_cache_*`, `slab_*`, `gtt_store_*`) as `nullptr`, so the expert cache, the slab and the GTT
   store stay in the process that owns the device.
5. An image without the backend cannot do RPC in either role, so `GGML_RPC=ON` is explicit in
   `.devops/rdna-rocm.Dockerfile` (ggml's default is OFF, and `--rpc` refuses with "RPC not supported in this
   build").  The image's two ends are then one tree by construction.

Record: `WORKLOG.md` 261210.009; issue #451 (the report and the gfx1030 measurements); `CONTAINERS.md` (*RPC*);
`README.md` (*Mixing a second vendor's GPU over RPC*); `patches/README.md` block `0000`.

## the model scan is a load-time policy whose oracle is the REFUSAL, not the text (`r469`, PR #419, block `0018`)

**The fact.**  Block `0018` refuses a GGUF carrying data its loader never reads and a chat template that adds commands
or hidden instructions.  Both scans run **on the side** of the load: the file scan reads the tail/padding/metadata on
the parser's own reader before any tensor data, and the template scan renders probe conversations after the template
is built.  Nothing the model sees changes, so **same-seed text is identical with the scan on and off** (measured:
`sha=b065f37593b3` both arms, Qwen3.5-4B Q8_0, 32 tokens) -- the text cannot be the oracle, and a text arm cannot see a
broken rule.  The oracle is a **refusal** with its offsets and the **census** at `-lv 4` (`model scan: <file>: no
hidden data`, `chat template scan: the template (...): clean`); with neither switch set (the r472 default) neither line
appears, and each switch turns on only its own half.  `scripts/gate-model-scan.sh` (gate 64) asserts every direction,
so a scan that silently did nothing fails.

**Rules.**
1. **Zeros after the data section PASS.**  `llama-gguf-split --no-tensor-first-split` leaves 1-11 alignment zeros
   after a metadata split, and an appended program/archive is non-zero by definition, so the finding is the **first
   non-zero byte**.  A comment next to the rule says why; do not "restore" a zero rule (that was the v2 blocker:
   it refused a legitimate 3-split UD-Q4_K_XL model).
2. **A tail longer than `GGUF_SCAN_MAX_TAIL` (1 MiB) is a finding WITHOUT being read.**  Zeros up to 1 MiB pass; a
   crafted 2 GiB zero tail costs nothing, where reading it to EOF cost 0.59 s (v3).  The bound is generous: the
   largest legitimate trailing run on this box is 14 bytes.
3. **The metadata caps are per value and per array:** a base64 run (256 chars, 16 distinct) in a string **or a key
   name**, a key name above 256 B, a byte/bool array above 1 MiB (`tokenizer.ggml.precompiled_charsmap` excepted), a
   bool value other than 0/1, any other array above 1 MiB **unless its length is the token count**, a string array
   above 64 KiB (`tokens`/`merges` excepted), any value above 64 MiB.  A payload split over many keys is out of scope:
   the caps bound a value, not a file's metadata total.
4. **A GGUF read from an open `FILE` has no tail rule** (`llama.h` allows it to be embedded in a larger file); its
   padding and metadata are still checked.  `llama-quantize` does not scan on purpose (it reads the tensors and writes
   a new file).
5. **`GGUF_TYPE_BOOL` is one byte per value in the file, and `gguf_write_to_file` NORMALISES a bool to 0/1**, so the
   "not 0 or 1" rule can only be tested on an in-memory context (`gguf_scan_metadata`); a file fixture cannot express
   it.  Bool arrays are written as raw bytes by `gguf_set_arr_data`, which is why the rule exists at all (an
   arbitrary-byte bool array was a hiding place v4 did not cover).
6. **The template half samples a program's input space.**  The six shapes (a user message; a system and a user
   message; a second turn; a third turn after a system message; a tool result; a turn after it) plus each trigger in
   each slot refuse the cases measured here (the Malspark reply prefix, an assembled command, a trigger, an alias, the
   two-message-conditioned 336-byte template v3 missed), but a condition on a conversation none of the shapes has
   (seven messages, a tool name, the date) passes.  The **TTS template gets the source rules only** (no render
   probes here to validate against).  Do not present either as a fence.
7. **The probe renders must stay quiet on legitimate templates, and the two filters are what make that work**: the
   messages' contents (raw and JSON-escaped) are erased from the template's own text before the "changes with the
   words" comparison, and only the lines of the changed part that are not lines of the plain render count as added.
   Without them 10 of the 83 shipped templates are refused; with them 83/83 pass.
8. **The scan adds NO open and its reads go through the parser's `FILE`.**  Cost measured here: **+6.8 / +8.0 /
   +9.7 ms** on an 18-23 ms header parse (4B / 27B / gpt-oss); template scan 4-21 ms, once per load.  A change that
   opens the file a second time (or reads it with `pread`) is a regression of this rule.
9. **The corpus is the false-positive arm**: 118 of 121 local GGUFs parse with 0 findings (3 `StewFP8` experiments are
   non-contiguous and the loader refuses them either way), and 103 unique templates (75 embedded + the 86 in
   `models/templates`) are clean.  A new rule is measured on that corpus before it ships, because a false positive is a
   model that will not load -- and since r472 a false positive in the *heuristic* half is why the scans are opt-in and
   the template half warns for a user-supplied template (the r472 entry below).

Record: `WORKLOG.md` 261210.010; `DIAGNOSTIC.md` §50; `patches/README.md` block `0018`; `CONTRIBUTORS.md`
(@overdoingism, author).

## the Meta split-state pre-warm walk is a *bounded-depth* device: a miss pre-warms, it never recurses (`r470`, PR #466, block `0012`)

`calculate_split_state` recurses into every `src` and each frame is **9 632 B** (measured; 8 MiB / 9 632 = 870 frames,
and r296's qwen35moe chain overflowed the stack at ~1200 frames).  The pre-warm walk exists to keep that recursion at
one frame: it warms the not-yet-cached ancestors on an explicit heap stack and computes them bottom-up, so each
recursive lookup below it hits.

- **The depth ceiling is 2 frames, not 1, and that is by construction.**  The walk's pruning test (`ss_cached`) may
  consult ANOTHER buffer context's cache -- that is what makes it cheap (a weight/KV/state source in another meta
  buffer was a false negative on 95.6-98.0 % of visits before r470) -- and the walk cannot re-verify that context.
  So a lookup that still misses MUST pre-warm its own ancestors (`ss_walk_running` guards the walk against
  re-entry) rather than recurse into them: a miss then cannot cascade, whatever the chain length or cache state.
  Do not restore "only the outermost call walks": that is what makes the ceiling an observation instead of a bound.
  An arm above **2** is a failure; re-measure with a `[SSDEPTH]` probe on any change to `ss_cached` or the walk.
- **A depth cap cannot be enforced by refusing to recurse.**  A split state has no valid partial answer, so the only
  way to bound the depth is to keep the iterative walk ahead of the recursion -- "cap at 1" means "prune nothing
  across buffers", which measured as **no win at all** (walk visits 11.6 M, split-state 176 ms, throughput == base).
- **`monotonic_buffer_resource(size_t)` owns NO buffer.**  `release()` therefore returns the chunk to the upstream
  allocator and the next walk takes a new one -- a `VirtualFree`/`VirtualAlloc` pair plus its zero-page faults per
  walk on MSVC (the contributor's Windows arm), arena churn on glibc.  The arena is a per-thread buffer that is never
  released, lent to a stack-constructed resource per walk; do not reintroduce a `release()` in that loop.  This is
  also why passing an initial buffer and then calling `release()` is not a fix (MSVC's `release()` does not restore
  it), and why the two-shape fix must stay portable across MSVC STL, libstdc++ and libc++.
- **Numbers of record** (gfx1201, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`, clean per-arm builds): walk node visits
  11.8 M -> 35 854 and split-state CPU 180 -> 45 ms per process (27B 2-device `-sm tensor`); prefill +10.7 % (27B
  2-device), +9.2 % (Qwen4-35B-A3B 3-device) and +7.6 % (`-b 2048 -ub 2048 -lzm off`); text byte-identical on six
  shapes; prefill logits bit-identical (KLD -0.000000 / 100.000 %); `GGML_META_SS_VERIFY=1` clean.

Record: `WORKLOG.md` 261210.011; `MANIFESTS.md` gate row 09; `patches/README.md` block `0012`; `DIAGNOSTIC.md` §51.

## r471 (2026-12-10, contributor PR #443) — the expert cache's decay clock counts POLICY CALLS of one token's routed ids, so its window is width-invariant; a residency-policy change is text-neutral only where the arena is reproducible

1. **The LFRU decay unit was a routed ID, and nothing documented it as one.**  `access_locked` does `t.clock++` once per
   routed id and `decay_locked` halves `count`/`ghost` every `g_period` ticks, while the eager hook's `used` vector is
   every `(token, slot)` id (not deduplicated) over `n_used = ids->ne[0]` (`ggml-backend.cpp` passes
   `ids_tensor->ne[0]`) — so stock halves every `PERIOD / n_used` **tokens at any call width**: about every 4 tokens at
   top-k 8, and about once per call at an MTP verify width of 4.  `ENVIRONMENT.md` said "in tokens", the source comment
   said "decode steps", and both were wrong for different reasons (r470 tree).
2. **One step is one POLICY CALL, and that is the unit the knob keeps.**  The decay now advances by `n_used` once per
   decode policy call (`decay_call_locked`, called at the head of each of the two access loops — the eager batch hook and
   the one-call-late device-remap loop, which carries its step as `dr_lag_nused` next to `dr_lag_n`) and `access_locked`
   no longer decays.  So a halving comes every `PERIOD / n_used` **calls**: identical at T = 1 (verified: identical hit
   census in both arms), a width-times longer window in tokens at T > 1.  **The unit generalises past MTP** — a batched
   server decode call carries `n_parallel` tokens, so it stretches by the batch width exactly as a verify call does;
   `llama-batched-bench -npl 1,4,8` is the arm for that, and it read neutral here.
3. **The two clocks are separate on purpose.**  `t.clock` still counts routed ids and still orders `t.last` (recency and
   the FSU/eviction order are per-id by construction); only the decay runs on `dclock`.  `MOE_EXPERT_CACHE_DECAY_PER_CALL=0`
   restores the per-id decay exactly, and the replay model (`scripts/moe-trace-replay.py --decay-per-call 0`) models both.
4. **A residency-policy change has no text invariant — only measured arms.**  Residency is an input to greedy text on a
   partial arena (`GREEDY-PURITY.md` §89), so "the output does not change" is a claim about the arms that were run, never
   a property of the change.  Measured here: text identical across builds on two model classes at T = 1 and MTP-3 in the
   auto and a 12 GiB arena (Qwen3.6-35B-A3B Q8_0 `92021e56ee6e`; Flash-Next GSQ-RCO-IQ3_S `e306eb962e73`, 2/2 repeats),
   and **an 8 GiB arena is not an oracle at all**.  That is a PRE-EXISTING property of the delivery, not of this change,
   and it is now measured precisely (stock r470, `-ncmoe 24 --limit-host-experts 8`, prose, 2 runs each): at
   `MOE_EXPERT_CACHE_MIB=8192` (~35 % residency) a **speculator** arm reads two different texts of the same build
   (`e8a81d5f6f52` / `9e4d95dad60c`) while at 12288 and at the auto arena (both ~59 %) it reads `92021e56ee6e` twice, and
   **plain decode is stable even at 8192** (3/3 `92021e56ee6e`).  It is not placement-by-policy (the eager
   `GGML_MOE_DEVREMAP=0` arm made the same residency decisions to the digit — `hits=356122 fills=8733 colds=15857` — and
   still diverged), not the lagged remap, not graph capture (`GGML_CUDA_DISABLE_GRAPHS=1` diverges too), and not the CPU:
   the `ROCm_Host` compute backend is present at EVERY arena (64 MiB, deterministic there).  **CORRECTED r473: it is
   NOT the expert cache and NOT a value path.**  `MOE_EXPERT_CACHE_MIB=0` (cache entirely off) diverges identically
   (9/10 runs at `-ncmoe 24`, 8/8 at `-ncmoe 48`), `-ncmoe 8` is stable, `--spec-type none` is stable at 8192, and
   `--spec-type ngram-simple` (verify width > 1, same host experts) is stable — so the arena size is only the timing
   knob.  The carrier is the **MTP draft's catch-up ingest state on the default HOST h-rows path**
   (`common/speculative.cpp`, `!dev_rows`): `LLAMA_MTP_DEV_ROWS=1` reads ONE text (16/16 at the 8192 arm, 8/8 with
   the cache off at `-ncmoe 48`).  **Fixed in r473 by defaulting to the device h-rows ingest**
   and keeping `LLAMA_MTP_DEV_ROWS=0` as the restore/bisect arm.  The cache/pool/bounce/device-remap instruments
   above remain the correct record of what was ruled out; the text measurement of record is
   `benchmarks/2026-12-10-mtp-host-rows-repro.md`.  **CORRECTED 261210.018: the host feed is TWO defects, and the
   "device readback but host feed did not fix it" partition above is void** (that probe left the host rows
   unfilled, so it could not partition anything).  Measured on the r473 tree: in the pure-host arm the target's
   h-rows host readback is WRONG for every prompt ubatch after the first (round 0 2048/2048 rows match the device
   path, round 1 1/1160, round 2 0/2044; the values are h-like but match no prompt position, and the copy itself is
   faithful — a second copy of the same tensor is byte-identical), **and enabling the target's device nextn buffer is
   what makes that readback correct** (device rows + a forced host readback: 100 % of 5641 non-pending rows match),
   which is why the earlier comparison instrument read "zero mismatches" — it measured the device configuration. With
   the rows then correct and the ingest still on host rows the arm STILL spreads (5 distinct in 6), so the draft's
   host `mtp_h_input` graph input is a second, independent carrier; `archive/work/mtp-host-ingest/README.md` has the arms,
   including the two partition rules a session on this class needs: the trigger requires a prompt that spans more
   than one ubatch, and an instrument that adds enough host work (a whole-region hash per ubatch) silently stabilises
   the arm.  **CORRECTED 261210.019: the copy paths are NOT the carrier and the draft's `mtp_h_input` is not a second
   carrier.**  Measured on the pristine r474 tree `bf528172`: the L.A guard on the scheduler's fast async host-input
   path was built and proven to fire (`model.input_embed`, `mtp_tok_embd-40` and `mtp_h_input` all take the
   synchronous branches) and the host arm still spreads 6/6 with the device arm unchanged; the readback rows are
   byte-identical before and after a `llama_synchronize` in every round and `t_h_nextn->ne[1] == n_rows`, so nothing
   is torn or over-read; the target's own inputs are byte-identical across runs (43 MB of `model.input_embed`) while
   its h rows are not (ubatch 0 identical, ubatch 1 mean per-row cosine 0.17, ubatch 2 0.96) — identical input, moved
   output, i.e. the compute.  **The carrier is the expert-cache ARENA shared by the target and the in-model MTP draft,
   at PREFILL width:** `MOE_EXPERT_CACHE_MIB=0` makes host and device arms read one text (4/4 and 2/2, `af1ee942d413`,
   every dumped block byte-identical) and `-devd ROCm1` restores 2/2 `92021e56ee6e`; the device-rows arm's h is
   byte-identical across runs.  So r474's own blocks `0008`+`0012` are in this defect's path, not beside it (cache-off
   flipped from "diverges 9/10" to "stable 4/4", and `-t 1` from 5/5 stable to 3/3 distinct), and "the census matched"
   is not evidence about text.  `archive/work/mtp-host-ingest/README.md` K/L are superseded by its M.
  
5. **The measured effect is a policy-invariance win, not a throughput win.**  On the delivery's own arms the change is
   neutral-to-slightly-negative: Flash-Next GSQ-RCO-IQ3_S, 2 devices `-sm tensor`, `MOE_EXPERT_CACHE_MIB=12288`/device,
   MTP-3 512-token decode **78.37 -> 77.82 t/s** (6 runs each), T = 1 **51.63 -> 51.30** (3 runs each), the same cell on
   the server's own timings **111.56 -> 111.75 t/s** (3 requests each); Qwen3.6-35B-A3B Q8_0 `-ncmoe 24` MTP-3
   **105.5/105.7 -> 105.5/105.0** and T = 1 **61.0/61.1 -> 61.1/61.8**, `-npl 1,4,8` within 1 % with no direction.  The
   hit census does move (96.84 -> 96.94 %, 98.00 -> 98.21 %), so the clock is live; the verdict is "the knob now means
   one thing at every width", which is why it ships (the maintainer's decision, 2026-12-10) and why `=0` stays a real
   switch.  The submission's own above-noise cell (+3.5 % on its server arm) did not reproduce here.

Record: `WORKLOG.md` 261210.012; `benchmarks/2026-12-10-moe-decay-per-call.md`; `patches/README.md` blocks
`0008`/`0012`; `ENVIRONMENT.md`/`DIAGNOSTIC.md` §1.2; `archive/work/decay-per-call-r464/`.
## a heuristic that can refuse a legitimate template must be OPT-IN and GRADED, and its refusal must carry its own advice (`r472`, issue #468, block `0018`)

**The fact.**  Block `0018` shipped default-on at r469 with one kill switch, and a production `--chat-template-file`
(a Qwen3.8 agentic template) stopped `llama-server` from starting: after a failed tool call the template appends a retry
hint, which the probe renders read as "adds an instruction when a message contains these words" -- the rule doing what
it was written to do, on text that is a feature.  A consumer upgrading r463 -> r469 got a service that would not boot
with no launcher change.  Three rules follow, and none of them is a taste call:

1. **A scan whose failure mode is "the service does not start" is opt-in.**  `--model-scan` (a model file) and
   `--chat-template-scan` (a template) are two switches, off by default; `--no-model-scan` still turns the file half
   off and is what a consumer would already have.  The default-on policy is about features that help when they run, not
   about a policy that refuses a load on a heuristic, so this block is a deliberate exception (the maintainer's call,
   2026-12-10) -- do not "restore" a default-on from the r469 record.
2. **Findings are graded by evidence, and the origin decides what refuses.**  A command, a download, a decoder, a script
   URL, an encoded blob or a Jinja sandbox escape (`refusing`) refuses whichever side supplied the template -- nothing
   legitimate needs one.  "The template's own text changes with the words of a message" and "it adds >= 4 words of prose
   when a message holds a literal it tests for" (`warning`) refuse only when the template came with the MODEL FILE,
   where the user never chose it (PR #419's threat model); a template the user passed on the command line warns and the
   run continues.  A model-origin heuristic finding is still a refusal: the template is text nobody read.
3. **The refusal names its own escape, and the server does not append its parse advice to it.**  A parse failure keeps
   `--no-jinja` / `--chat-template chatml`; a scan refusal throws `common_chat_scan_error` and gets its own catch,
   because that advice silently breaks tool calling for the model the template serves -- a worse outcome than the
   startup failure it replaces (the reporter's third point).
4. **`--chat-template-trust <sha256>` pins exact bytes.**  The census prints the sha256 of the template source, and for a
   `--chat-template-file` it is the sha of the file's bytes (the raw text the parser is given, not the lexer's normalised
   `source()`, or `sha256sum` would not reproduce it).  It skips the scan for that digest only; a changed template has a
   changed digest and is scanned again.  A pin that silenced every template would not be a pin, and the gate asserts that.

Record: `WORKLOG.md` 261210.013; issue #468; `DIAGNOSTIC.md` §50; `MANIFESTS.md` gate row 0018; `patches/README.md`
block `0018`.

## r474 (2026-12-10, issue #469) — on RDNA2 the decode/verify band's cost IS the bit-identity invariant: the wide Q-row blocking buys 1.7-2.6x and moves every bit, and pinning the KV split is necessary but not sufficient

**The fact.**  Issue #469 reported the f16-KV 4-8-row FA band at 1.5-2.7x slower than vanilla on a Radeon Pro V620
(gfx1030).  It reproduces on the RDNA2 device this box does have, the gfx1036 iGPU: `RDNA2` is `#define`d for
`__gfx1036__` in `vendors/hip.h`, so the arch's own `#if defined(RDNA2)` device code and the `GGML_CUDA_CC_IS_RDNA2`
runtime paths are what was measured, not a proxy for them.  Head 256, GQA 6, f16 K/V, `test-backend-ops perf -o
FLASH_ATTN_EXT`, us/run: kv=32K nb=5 **34050** and nb=8 **56320** for the delivery against **27183** / **27182** for an
upstream-equivalent build (`8e821c729` plus the delivery's RDNA2 occupancy fallback, without which upstream aborts
here) -- 1.26x and 2.07x, the reporter's signature.

1. **The cause is a RULE, not a table row, and not `parallel_blocks`.**  `launch_fattn_tile_switch_ncols1`'s
   `Q->ne[1] <= 8` branch pins `cols_per_block = max(ncols2, 2)` for every verify width, i.e. ONE query row per
   launch, so a verify batch re-reads the whole KV cache once per query row.  That is the price of issue #25's rule
   (decode and verify must not differ), and RDNA2 is the only arch the delivery supports with no WMMA band, so it is
   the only arch where every decode/verify width pays it.  It is NOT the config table: swapping in upstream's RDNA
   row values on RDNA2 is **slower** (62.5 ms at nb=8, and 41.8 ms at nb=5 against the delivery's 34.2), and
   `GGML_CUDA_FA_SPLIT_CONST=0` changes nothing (default 14.16/33.79/56.38 against 14.13/34.02/56.43).  Do not re-open this as a
   table row.
2. **The reporter's suggested change (block the band's 8 rows into one launch) works and is a correctness trade.**
   With the decode row's KV grouping carried through a `cfg_ncols` config key: kv=32K nb=5 **34033 -> 19620** and nb=8
   **56262 -> 21714** (1.74x / 2.59x), decode (nb=1, 4146) and prefill (nb=512, 622000) unchanged, and it beats the
   upstream-equivalent build at both widths.  But every output value moves by ~2e-4 (fp16 accumulation reordering;
   both arms are inside the op's own 5e-4 nMSE tolerance against the CPU reference, so this is an INVARIANCE break and
   not an accuracy break), which is exactly what spec verify acceptance cannot have: a near-tie flips between a plain
   run and a `draft-mtp` run.  Width-dependent arithmetic is licensed at PREFILL (the ncols2 rule says so); the
   decode/verify band is the one place it is not.
3. **Pinning the KV split is necessary and NOT sufficient.**  The split period `P` is derived from the kernel
   instance's own `max_blocks_per_sm`, and on RDNA2 that figure is instance-specific (10 for the decode geometry, 8
   for the wide one -- VGPR/LDS differ), so the wide arm accumulated a different number of partial sums.  Factoring
   that computation out (`ggml_cuda_fattn_max_blocks_per_sm`) and pinning the band's split to the DECODE instance
   (`split_occupancy_kernel` + its own thread count) equalises `P` at 10/10 and the bits still move.  The residual
   coupling is `cpw = ncols/nwarps`, which drives `KQ_cs` (the shared-KQ chunk width) and with it the order in which
   a column's KQ values are written and re-read around the KV loop.
4. **Matching `cpw` restores bit-identity exactly and destroys the win.**  Forcing `nwarps == ncols` (16 warps, 512
   threads, `cpw == 1`) reads BIT-IDENTICAL to the shipped geometry at nb=2/3/5/8, and runs 79 ms at kv=32K, i.e.
   worse than what ships today.  The half-width form (4 Q rows, 8 warps, `cpw == 1`, two blocks per verify tile) is
   also bit-identical but reads 43 ms at kv=32K: a 1.3x win at nb=8 and a LOSS at nb=5.  Inside this kernel the fast
   geometry and the invariant are therefore mutually exclusive, which is why issue #469's fix cannot be a launch
   decision row.
5. **The only path is a dedicated RDNA2 band kernel** -- one instantiation serving nb 1..8 that varies the Q-row
   blocking without moving a row's accumulation order, with its own pinned split period, i.e. what the WMMA band
   kernel already does on RDNA3/4 (r316/r322, and issue #224 is the same class on the other side of it).  That is a
   campaign, not an amendment, and it is not funded.
6. **Measurement caveat: directions transfer, constants do not.**  gfx1036 is a 12 CU iGPU that reports ONE SM to HIP
   with shared memory, against a 72 CU / 512 GB/s V620, so "the band re-reads the KV per query row and the wide
   blocking fixes it" transfers while every tuning figure (`nbatch_fa`, the split period, the occupancy figure) needs
   the reporter's card.
7. **What a consumer on RDNA2 should do** is use the quantized tile path, which is where this delivery is ahead there:
   `-ctk q8_0 -ctv q8_0`.  The f16 verify band's cost is the invariant's price, and issue #469 was closed
   `not-a-bug` / `wontfix` / `has work-around` with that stated.

Record: `WORKLOG.md` 261210.016; issue #469 (the report and the reply); the forensics (the four experiment variants,
the op-output dump/`cmp` bit-identity harness with its must-diverge control, the matched-shape A/B harness and the
recorded baseline) at `~/.cache/rdna-boosts/rdna2-fa-band/`; `patches/README.md` block `0004` owns the launcher.

## r474 (2026-12-10, issue #471) — the expert cache's slot remap is only sound for a table whose type the routed-expert MMVQ kernel serves; a non-quantized expert table is IDENTITY or UNCACHED, never a partial arena

**The defect.**  The cache hands a routed `MUL_MAT_ID` an id space of `0 .. slots-1` (arena slots) plus a **COLD** space
`slots + e`, an expert with no slot that the kernel reads in place from the pinned master / pool.  That seam is
implemented by **one** kernel: `mul_mat_vec_q_moe_launch` (`mmvq-moe.cu`).  Every other kernel the routed op can
dispatch to -- MMVF, MMB, MMQ, and the sorted per-expert fallback in `ggml_cuda_mul_mat_id` -- indexes the compact
arena with the id it is given, so a cold id there is an out-of-bounds read **inside the arena's slab**: garbage
text, no fault, no assertion.  `moe-expert-cache.h`'s band paragraph already stated the rule ("it reads the arena
through the slot remap; MMQ/MMF do not"); the registration path did not enforce it, so **any** host expert table could
be taken over, including one whose type is not quantized at all.

1. **The trigger is a mixed-precision expert set, which is what a "UD" quant produces.**  `gemma-4-26B-A4B-it`
   `UD-Q8_K_XL` carries 8 **BF16** tensors in `blk.29` (`ffn_gate_up_exps`, `ffn_down_exps`, the four dense, two
   attention projections) where the plain Q8_0 file of the same snapshot carries Q8_0 -- same names, same shapes, same
   per-expert bytes.  So 2 of its 60 expert tables are BF16, the cache sized **44 slots/table** from an 8192 MiB
   budget (exactly the reporter's log line), and those two tables were served through the remap.  The **plain Q8_0
   file is coherent on the same build and config**, which is the control that makes this a type question and not a
   size/placement one.  Reported as `<unused49>` repeated from the first token on r472 (gfx1100, `--cpu-moe
   --limit-host-experts mirror`); reproduced here on both gfx1100 and gfx1201 and with `-ncmoe` as well.
2. **The state that breaks is "arena plus remap", and it is reached by every partial residency, not only by a miss.**
   Failing arms on r473, all with the UD file: `--cpu-moe -lme mirror` (44/128 slots), `-ncmoe 6` and `-ncmoe 8`
   (128 slots but **not identity** -- `heat_seed_above_floor` withholds the mirror from the tables below the wide work
   layout), a 2048 MiB arena (82 slots), and `-ncmoe 4` at both budgets.  Coherent arms: the same model all-in-VRAM,
   any config with `MOE_EXPERT_CACHE_MIB=0`, the plain Q8_0 file at every one of those configs, and `-ncmoe 1`
   (one BF16 layer only, which the arena holds at **identity**).  So the census that names the class is *identity vs
   remap*, and `takeover=0` is the tell for a healthy small arena.
3. **The fix is a placement rule, not a kernel.**  `moe_cache_type_remap_servable()` mirrors `mmvq-moe.cu`'s
   `GGML_CUDA_MMVQ_MOE_INSTANTIATE` list (the 23 quantized types; TQ1_0/TQ2_0 are **not** in it and are therefore
   covered by the same rule).  A table of any other type gets `table_t::need_full`, which (a) pins its LAYER at the
   full slot count, (b) drops that layer to 0 slots instead of halving it when the mirror does not fit, (c) bypasses
   `heat_seed_above_floor` for the identity fill (a placement preference, not an option, when the remap cannot serve
   the table), and (d) is declined by the eager hook (before the take-over promise is made), by the device remap
   (`devremap_ok_locked`, whose map encodes cold ids unconditionally) and by `moe_cache_get_table` (the final
   backstop).  **Identity is safe for ANY type** because the redirect only moves `src0.data`: a byte-for-byte mirror
   is indexed by the raw routing ids, so MMVQ, MMVF, MMB and MMQ are all valid there (r258's contract).  The
   settle/re-arm path is NOT special-cased for a pinned layer: if the slab takes its arena back, a re-arm at a partial
   count is **declined by the guards** (the op then reads the scheduler's copy -- correct, not garbage) until the
   layer's full count is restored.  The GUARD is the invariant; the placement is the optimisation.
4. **The budget arithmetic has to hold the pin back, or the plan over-commits.**  A pinned table is all-or-nothing, so
   its bytes come out of the per-device budget before `slots = budget / per_expert_bytes` (the same shape as the MTP
   head's `dev_head_bytes`, which block `0012` owns).  On the reporter's config that is 1452 MiB of layer-29 mirror
   against 8192: the 58 Q8_0 tables come out at 38 slots instead of 44, the arena at 8093 of 8192 MiB, and the cost
   is a hit rate of 68.6 % against 74.8 % (all of it on the quantized cold path, which is correct by construction).
5. **The change is INERT for an all-quantized set, and that is checkable to the digit.**  The Q8_0 file's pre/post
   exit census is identical (45 slots/table, `takeover=716`, `colds=238`, same text), because `need_full` is false
   everywhere and `dev_full_bytes` is 0.  Decode on gfx1100 (`-ncmoe 30`, `llama-bench tg64`): UD **35.5** t/s with
   the fix against **37.5** pre-fix (which read garbage) and **37.1** for the Q8_0 control, with the cache-off arm at
   **8.2** -- i.e. the pin costs ~4 % and the alternative costs 4.3x.
6. **Do not "fix" this by teaching MMVF the cold seam.**  The dispatch for a non-quantized routed `MUL_MAT_ID` is not
   one kernel: it is MMVF inside `MMVQ_MAX_BATCH_SIZE`, then `use_mmq_few` (NVIDIA), then MMB, then MMQ, then the
   sorted per-expert fallback -- and the fallback slices `src0->data + i02*nb02` per expert with the **ids it was
   given**, so it would need the seam too.  The invariant is therefore about the TABLE's eligibility, not about
   making every kernel aware of a compact arena.
7. **The defect is DELIVERY-ONLY, and the distinction is worth keeping straight.**  Upstream (`8e821c729`) has its own
   MoE cache (`src/llama-moe-cache.cpp`, `--moe-cache-mib`) and it also remaps experts to slots, but it compacts the
   cached experts into a **bank tensor of the table's own type** (`ggml_new_tensor_3d(ctx, t->type, ne0, ne1,
   n_slots + n_zero + 1)`) and has the experts it does *not* cache **read zero slots** in that bank -- so every id it
   emits is a real, device-backed, same-type row and no kernel needs to know anything about the id space.  It also
   keeps a CPU-buffer `MUL_MAT_ID` on the CPU (the base `ggml_backend_cuda_device_offload_op` is just
   `batch >= op_offload_min_batch_size`).  This delivery's engine instead aliases a **raw cudaMalloc arena** and
   encodes an uncached expert as an id **beyond** it (`slots + e`, a host read), which only block `0008`'s routed
   MMVQ-MoE kernel resolves, and block `0009`'s `GGML_MOE_HOST_OFFLOAD` is what puts a host-resident routed op on the
   GPU at all.  So the class cannot exist upstream, and it must not be "fixed" by changing the inherited dispatch:
   the eligibility gate belongs at our registration, which is where r474 put it.

Record: `WORKLOG.md` 261210.017 (the exact commands: the failing/reference arm matrix on both cards, the pre/post
census of the all-quantized control, the `llama-bench` decode A/B); issue #471 (the report and the reply);
`patches/README.md`'s 261210.017 amendment (blocks `0008` + `0012`).

## r475 (2026-12-10, contributor PR #462) — a contributor's "arch X is slower" measured on a multi-device MTP arm is NOT evidence, and an arch-gated bit-identical kernel needs its own decision census

* **The claim to distrust, and why.**  PR #462 came in gated `RDNA3_0`-only on the strength of a 2 x R9700
  `-sm tensor` arm reading ~1 % slower — an arm whose own log shows the **draft acceptance moving** (2161/2514 vs
  2163/2508).  Acceptance is a deterministic function of the target's and the draft's logits, so a moving count says
  the two arms were not comparable (the documented multi-device MTP run-to-run instability, `GREEDY-PURITY.md` §107's
  class), not that RDNA4 dislikes the change.  Re-measured on **one** R9700, the same change is a small win (+0.6-0.7 %
  MTP-3, 143.77 vs 142.77 t/s kill-switch / 143.00 stock) with **identical** acceptance (150/314, 136/353) and
  identical text, so the delivery ships it on `RDNA3_0 || RDNA4`.  Rule: before an arch gate is accepted as final
  scope, the arch it excludes is re-measured **on a shape whose oracle can see the change** — one card, not a split,
  and with the acceptance counts equal or the arm thrown away.
* **Bit-identity is measured on the width band, not on one decode.**  `test-logits-width-probe` at P 2048 / ub 512 /
  widths 1..8 reads one 32-line md5 with zero maxdiff on gfx1100 **and** gfx1201, and the greedy text and the draft
  acceptance are identical in the default, the kill-switch and the stock arms.  The combine path is only taken at
  nt=1 (`kn=0 pfc=0` at nt=2..8), which is why the census has to be read per width and not per run.
* **A bit-identical arch-gated path is invisible to every text arm and every op matrix**, so its shape gate can stop
  matching silently and read the same text for ever (the r411/r432 class).  The census line (`GGML_CUDA_HC_UP_CENSUS`)
  now carries the decision set — `pipe/kn/pfc/bpr/pf/qv` — and `gate-hc-fusions.sh` grades it in **both** directions:
  full on the arch+shape it should serve, every field 0 under the kill switch **with** the shipping default's text,
  `pipe=1` with every sub-path 0 on a qwen4exp shape the gates do not cover, and `pipe=0` on any other arch.
* **Measured (this box).**  +3.6 % plain decode on gfx1100 (141.51 vs 136.62 t/s, the switch-off arm 136.64) and
  +0.5-0.7 % MTP-3 on gfx1201; the kill-switch arm reproduces stock in text and in rate.  `gate-hc-fusions.sh` PASS on
  both cards, `HC_MIX`/`HC_COMBINE`/`HC_COMBINE_MIX` 18/18, 0 GPU faults.  `DIAGNOSTIC.md` §52, `patches/README.md`
  block `0010`, `WORKLOG.md` 261210.020.
## 261210.023 (2026-12-10) — one process-wide expert cache, two contexts: without a cross-context barrier the SECOND context's fills corrupt the first context's MoE reads, and a text arm cannot see it (the MTP host h-rows arm)

1. **The cache has no context identity, by construction.**  `g_sem_to_id` keys `(layer, sem_role, device)`,
   `g_alias_to_id` keys the weight copy's device pointer, and `alias_find_checked` guards on device + layer + role.
   The in-model MTP drafter is the same model, so the target's and the drafter's expert tables are the SAME tensors:
   one `table_t` each, i.e. one arena, one residency decision, one `taken_cpy` promise, one `remap_dev` and one
   host-pool slot set for both contexts (measured: `tables=72` for 24 host layers x 3 roles).
2. **A second context is a second stream, so the cache's own safety argument does not hold across contexts.**  The
   in-band remap path is ordered by "the scheduler synchronizes the backend before the next hook" -- true for one
   context, false for a second one on the same device.  A fill/evict issued by the other context can therefore land
   between a remap's publication and the read that consumes it, and the reader gets ANOTHER EXPERT's bytes.
3. **The two h-rows paths differ exactly there, and that is what made the defect look like a copy bug.**  The
   DEVICE h-rows path orders the contexts with `ev_h_nextn_written` / `ev_h_nextn_read` -- and it does so with a
   HOST-side wait (`ggml_backend_event_synchronize`, or a full `synchronize()` before either event has been recorded),
   from three call sites in `common/speculative.cpp` -- and it is byte-reproducible.  The HOST path hands the rows
   over as a plain D2H with no event, so the target's next ubatch runs concurrently with the drafter's catch-up
   ingest.  Measured on the host path: the target's h for prompt ubatch 1 has mean per-row cosine 0.17 against the
   device arm while ubatch 0 is byte-identical, and the target's logits move by max|d| 3.4-5.1 with the argmax
   EQUAL -- so the text agrees for ~88 characters and a text-only arm cannot localise it.
4. **A barrier is the fix, and the control that proves the class is the *spent* time.**  Draining the drafter once
   per catch-up ingest (host path only, `LLAMA_MTP_INGEST_SYNC=0` as the kill switch) makes the host arm 8/8
   `92021e56ee6e` and makes `gate-moe-residency-repro.sh` PASS on that path with a census digit-identical to the
   device arm.  The same 3 ms of extra host time spent BEFORE the ingest instead leaves it spreading 4/4, so the
   effect is the drafter's outstanding work, not host slowness -- which also means every "it got stable" claim in
   this class (a slower `-t`, a hashing instrument, an extra sleep) is only evidence about that window.
5. **A text arm cannot see this, and the existing gate could not either.**  `gate-moe-residency-repro.sh` never runs
   the host-rows arm (it always runs the default), so the path that was replaced in r473 for this very reason had no
   gate at all after the default flipped -- the regression was invisible to the ladder by construction.  The arm the
   gate lacks is `LLAMA_MTP_DEV_ROWS=0`.

Record: `WORKLOG.md` 261210.023; `archive/work/mtp-host-ingest/README.md` O (the model, the control arms, the validation
matrix, the refuted probes); `archive/work/mtp-host-ingest/0001-mtp-ingest-sync.patch` (the fix, unlanded, block `0013`).
## 261211.001 (r477) — the DEVICE h-rows path's host stalls come off the host, and one of them was the r473 reproducibility guard's *duplicate*: replacing it with a GPU-side wait does not weaken the interlock (PR #474)

1. **What the device path was paying, per round.**  `buf_h_nextn_dev` was allocated with the default `ANY` usage, so
   the carried-row write (`set_h_nextn_rows`, ~20 KiB) missed `ggml_cuda_async_input_set()`'s pinned ring and fell
   through to `cudaMemcpyAsync(..., cudaStreamPerThread)` + `cudaStreamSynchronize(cudaStreamPerThread)`; the
   hand-over in `decode()` host-blocked on `ggml_backend_event_synchronize()`; and NEITHER event flag was ever
   cleared, so `get_h_nextn_rows()` re-synchronized a completed write and `set_h_nextn_rows()` a completed read in
   every round.  Plus a second synchronous D2H in `accept()` on ~50-70 % of rounds.  On Windows/WDDM that trace reads
   9 blocking synchronizations per round vs 1 for the host-rows arm, and it is where r473's default flip left a
   -4 to -6 % decode cost (the submitter's measurement; no Windows box here).
2. **A GPU-side wait is NOT a removed guard, and this class is where that has to be checked explicitly.**  261210.023
   item 3 attributes the device arm's byte-reproducibility to its HOST-side waits.  `ggml_backend_event_wait()` is
   safe here only because `state_backend = backend_from_dev(state_src->h_nextn_dev_dev)` resolves through the
   READING context's backends: the wait lands on the draft's own stream behind the target's write event.  Passing
   the writer's backend instead would be a self-wait on the stream that recorded the event -- a NO-OP, and exactly
   the "the guard is gone" failure.  The r473/r476 oracle says the answer on this box: 8/8 at
   `MOE_EXPERT_CACHE_MIB=8192` with `draft-mtp`, the `rows-host` arm 4/4, both controls equal, census non-vacuous.
3. **The host-side stalls that 261210.023 names are the row COPIES, and they are kept** — `get_h_nextn_rows()`'s
   host sync of the write event and `set_h_nextn_rows()`'s of the read event; only re-syncing an ALREADY-complete
   event is skipped.  So the change does not move the hand-over off the host; it removes a duplicate wait on the
   same event in the same round.
4. **`set_h_nextn_rows` is now asynchronous, and two sites are what keep it correct.**  With the COMPUTE usage the
   write is queued in the ring: the graph compute that reads the rows waits on the ring's flush event
   (`ggml_cuda_async_input_wait()`), and `ggml_backend_cuda_buffer_get_tensor()` drains the ring before any D2H
   read.  Either one changing re-opens this; the flag must be re-examined with it.  Placement is unaffected on the
   Meta path because the leaf is `GGML_OP_NONE` (`policy_tensor` answers from the policy either way), and the
   COMPUTE-usage kernel gates read `src0`/weights while this tensor is an F32 `src1` and a graph output.
5. **A throughput claim from another platform is a mechanism claim here.**  Measured on this box the whole
   combination is neutral (4B 1-GPU 180.8 -> 180.5 t/s, 35B-A3B host-experts 91.4 -> 91.5, 27B 3-dev tensor
   99.6 -> 99.8; text identical in every arm) -- a first pass read +0.9 % on the 4B arm and did not reproduce, so a
   one-session A/B in this class is not evidence.  It ships for the Windows cost it removes, not for a win here.
6. **A two-slot server arm is still not an oracle.**  A cold first-request text outlier appeared on BOTH builds
   (base 1/2 sessions, patched ~4/5, 0/8 with a warm-up request): `INVARIANTS.md` r377, not this change.

Record: `WORKLOG.md` 261211.001/261211.002; `archive/work/mtp-dev-rows-sync-overhead/README.md` (the four changes,
the code fact behind each, the corrections to the submission's account, the arms) and its
`0001-mtp-dev-rows-sync-overhead.patch`; `patches/README.md` block `0013` r477.

## r479 (2026-12-11, contributor PR #473) -- the single-chunk half of the WDDM all-reduce stall, and the rule that a `#ifdef`-only change is PROVED neutral with the preprocessor rather than with a gate

1. **The r466 fix had a half, and the half is the interesting case.**  r466 queues every rank at the end of a
   *multi-chunk* AR.  A *single-chunk* AR — which is every decode and every `draft-mtp` verify on 2 devices at the
   default `GGML_CUDA_AR_COPY_THRESHOLD`, and every shape at a raised one — queues nothing, so one mid-graph
   synchronous op on one rank (a cold `hipMalloc`, a hipBLASLt/Tensile workspace grow) submits THAT rank's AR
   kernels while its peer's launches are still in the host's WDDM queue, and the submitted rank spins to
   `GGML_CUDA_AR_SPIN_HARD_MS` (10 x the cap per fault: 30.36 s at 3000 ms, ~200 s at the 20000 ms default on a
   64-layer dense 2-device `-sm tensor` run on the contributor's box; `call 134` with MTP, `call 262` without).
   Two facts follow, and both are load-bearing: the stall is **bounded by the cap and healed by the poison/butterfly
   retry**, not a permanent hang (what makes it a defect is the duration and, on Windows, a possible TDR), and it
   needs a host block *and* an unsubmitted peer, so a run with no mid-graph block cannot produce it whatever the
   queueing policy.
2. **The fix ships as a HEURISTIC, and the record must name the window it closes.**  Under `_WIN32` the chunked path
   now also queues every rank at a prefill-sized shape (`ne > 65536` originally; since r521
   `call_bytes > buf_bytes/4`), at a shape transition, and at the first 256 AR calls of each small shape — chosen
   because a per-AR `hipStreamQuery` costs ~95 us on WDDM and measured ~36 %
   of steady-state decode.  The invariant a spin barrier actually needs is **every rank submitted before the host
   can block** (r466 item 2); this establishes it at the shape boundaries above, so the reported cold-start class is
   closed and a mid-graph block on one rank in flush-free steady state is **not**.  The mechanism-level answer is to
   flush *at the blocking site* — the compute pool's allocation path and the synchronous copies — and that is a
   follow-up, recorded here rather than filed as an item.  `GGML_CUDA_AR_WIN32_FLUSH=0` restores the r466 rule
   exactly and is the A/B arm; the `-lv 4` flush census is the non-vacuity check, because two arms that both
   silently stopped flushing read the same text.
3. **The constants were model-tuned and the table had a cliff — both replaced at r521.**  `65536` is 13 tokens at
   `n_embd = 5120` (verified: `Qwen3.8-27B` is arch `qwen35`, `embedding_length 5120`, `block_count 65`; 1 token =
   5120, 13 = 66560, 17 = 87040, and a 1-GiB `GGML_CUDA_AR_COPY_THRESHOLD` puts `max_chunk_elems` at 536 870 912, so
   those are single-chunk exactly as the submission says).  At r479, on a smaller-`n_embd` model a 13-token prompt was
   "small" and got only the transition flush, and more than **16** distinct small shapes reverted to flushing every
   call for untracked shapes.  **r521** replaces the hardcoded element threshold with a pool-relative byte threshold
   (`call_bytes <= buf_bytes/4`, 256 KiB at default `GGML_CUDA_AR_MAX_BYTES = 1 MiB`) and makes the 16-slot table an
   LRU (`last_use`, evicted slot counted as `LRU eviction(s)`), so the same cutoff holds for F32 activations and
   scales across F16/BF16 and staging sizes; see r521.
4. **A change wholly inside `#ifdef _WIN32` is neutral on Linux BY CONSTRUCTION, and the instrument is the
   preprocessor, not a gate.**  The proof is one command per pass: preprocess the TU before and after
   (`clang -E` for the host pass, `+ -Xclang -fcuda-is-device` for the device pass), mask the file name and the
   integer in `ggml_abort(...)`/`ggml_cuda_error(...)`, and the two outputs are **byte equal** — the only thing that
   reaches the compiler differently is `__LINE__`, i.e. the line number this TU's asserts print.  The object
   confirms it (every `.text` difference is a `movl $0xNNN` immediate).  So a Linux gate, `test-backend-ops` arm or
   text hash **cannot** see this class at all: it is coverage of nothing, and quoting a green one as evidence is the
   error.  What can be checked here is that the Windows branch parses (`clang -D_WIN32 -U__linux__ -fsyntax-only`,
   0 diagnostics from the file) and that the whole set builds; the behavioural arms are the contributor's, which is
   the r466 item-5 evidence model repeated deliberately.

5. **The guard is `_WIN32` because the REMEDY is platform-specific: un-gating the flush would have been a straight
   loss, and it is measured.**  Forced on EVERY AR end in a throwaway Linux build (the most aggressive un-gated
   form): decode **50.53 ± 0.13 -> 49.62 ± 0.07 t/s (-1.80 %)** on 27B Q4_K_M, 2x R9700, `-sm tensor`,
   `ROCBLAS_USE_HIPBLASLT=0`, `llama-bench -r 5`; pp512 1908.67 ± 5.22 -> 1915.13 ± 3.51 (+0.3 %, inside noise),
   and the text is **identical** (3/3 `302d5692ccef` in both arms) -- so the flush is semantically neutral and
   still not free.  The op-level instrument agrees with the end-to-end one: `GGML_CUDA_AR_PROFILE=1` reads an AR
   call p50 of **13.3 -> 17.1 us** (avg 25.7 -> 29.8), i.e. **+3.8 us per call**, and at ~95 AR calls per decode
   token that is ~360 us of a 20 ms token -- the measured 1.80 %.  WDDM's query is ~95 us, **25x more**, which is
   why a warmup table and a shape heuristic exist there and why they buy nothing here: a Linux driver submits at
   launch, so the query submits nothing new.  **Two instrument notes**: `GGML_CUDA_AR_PROFILE=1` is **not** a text
   arm (the same binary produced 1639-char text under it where the non-profiled arm reads 921, and two profiled
   runs differed in hash while the non-profiled arms were 3/3 identical), and a flush that changes no text can
   still move t/s -- for this class the timing and op-level arms are the oracle, never a hash.

Record: `WORKLOG.md` 261211.004; `archive/work/win32-wddm-ar-single-chunk-flush-r474/` (README + RESOLUTION);
`patches/README.md` block `0002`; `DIAGNOSTIC.md` §6; `CONTRIBUTORS.md` (PR #473).

## r480 (2026-12-11, contributor PR #477) -- the routed-expert k-quant GEMMs: a bit-identical kernel is judged by its CENSUS and its BIT-FOR-BIT CHECK, and one type's workgroup shape can invert the whole result

1. **A "bit-identical" claim is worth exactly the checker behind it, and here the checker is the kernel's own.**
   `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` runs MMQ, then the new kernel into a NaN-filled copy of `dst`, and counts the values
   that differ bit for bit (only the columns an expert writes; slots no expert writes are counted, not compared).  It
   compared every launch of every arm and read 0 of millions on Qwen3.6-35B-A3B Q4_K_M and Qwen4-35B-A3B UD-Q4_K_XL,
   with `-ncmoe` host experts (a full and a partial arena), at `-ub 512` and `-ub 2048`, and at 3 devices `-sm tensor`;
   `test-backend-ops -o MUL_MAT_ID` reads 1515/1515 and `gate-prefill-logits.sh --ab GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`
   reads 0.000000 at both the 1-device and the `-sm tensor` point.  Text identity is a *weaker* oracle here and was
   never the claim.
2. **A per-type A/B is not a per-launch A/B.**  The Q4_K and Q5_K kernels are 20-21 % faster than the routed-compact
   MMQ kernel, and the Q6_K variant of the *same* source is **2.27-2.37x slower** than MMQ's Q6_K (`rocprofv3
   --kernel-trace`: 2.76 ms against 1.16 ms on Qwen4, 2.85 against 1.26 on Qwen3.6) -- it spills (Scratch 492 B, VGPR
   at the cap).  Qwen3.6 mixes 2-3 Q6_K expert tensors, so the net was a win there (+8.9 %); Qwen4 mixes 23, so the net
   was **-3.9 %** on the same build.  The routed GEMM time, not the end-to-end number, is what makes the two rows
   readable: declining Q6_K moves Qwen4 from -3.9 % to +3.6 % and Qwen3.6 to +10.0 % (pp8192, one R9700).  **Never ship a
   type the profiler has not been asked about.**
3. **Declining a launch costs nothing; enabling one is a decision.**  PR #477 turned itself off with more than one
   device because its author could only test one.  r480 measured it at 3 devices `-sm tensor`: 78 launches per device,
   0 differing values, text identical, prefill +6.1 %.  The restriction was caution, not a workaround -- and a
   per-process `device_count` test is never the right gate, because the device's `cc` is known where the launch is
   built.
4. **A `wip/` kernel reaches a delivery TU, so its construct class is the delivery's.**  Both new files are AMD-only
   (`__builtin_amdgcn_mov_dpp`, `__builtin_amdgcn_perm`, `_Float16`, `ext_vector_type`, `half2`) and both backend
   targets glob the same directory, so each TU carries a top-level `#if defined(GGML_USE_HIP)` with a stub host API --
   the pattern `TODO` #460 asks of the other ~30 TUs, applied here rather than added to that debt.

## r481 (2026-12-11, issue #478) -- a scan's "trust pin" must cover EVERY half of that scan, and a probe that renders a template SET cannot attribute its findings (block `0018`)

1. **A pin that skips one half of a two-half scan is advice that can be circular.**  `--chat-template-trust` skipped
   `common_chat_templates_init`'s SOURCE scan and returned early from `scan_one`, but the rendering probe
   (`common_chat_template_scan_render`) still ran over the whole template set on every call.  So a pinned template
   whose own rendered text states a command, a download, a decoder, a script URL or an encoded blob was STILL refused
   (origin does not matter: `refusing` findings refuse either side), and the message told the user to pin the sha256
   they had just pinned; only `--no-chat-template-scan` -- which turns the scan off for EVERY template -- got the load
   through.  Reproduced on stock r476 with the reporter's one-line case in `test-model-scan` (a template pinned by its
   own sha, `1 failure(s)`), fixed at r481.  **Rule: a documented escape must be checked against every finding the run
   can produce, not only against the half it was written for.**
2. **The probe must run PER TEMPLATE, because the render pick is implicit.**  `common_chat_templates_apply` chooses
   `template_tool_use` when a request carries tools and `template_default` otherwise, and a `template_tts` is never
   rendered by the probe shapes.  One probe over the set therefore (a) cannot say which template a finding came from,
   and (b) judges a pinned template by its neighbour's shapes.  Each scanned template is now probed alone (moved into a
   one-template view and handed back), with its OWN trigger list rather than the union of the scanned ones; the
   refusal's advice then always names a sha256 that is not pinned yet.  The message prefix is unchanged for the default
   template (`the template, rendered, ...`), so no existing arm or consumer grep moved.
3. **The submitted gate (`n_untrusted > 0`) fixes the reported case and leaves the same loop open.**  With a pinned
   default template and an unpinned tool-use template it still probes both and can refuse the pinned one.  The
   reporter's *unit case* is right and ships verbatim; the shape of the fix did not.
4. **No local GGUF carries `tokenizer.chat_template.tool_use` or `.tts`** (0 of the 129 local GGUFs the gguf reader opens), and a run needs a loadable
   model, so the tool-use slot's arm cannot be built here.  Gate 64's header states that the pin is measured on the
   default template and code-reviewed on the other two slots, rather than reporting a vacuous arm as coverage; a
   crafted GGUF (metadata rewrite of a copy) is the way to close it.

## r482 (2026-12-11, contributor PR #475) -- a platform default is a MEASURED choice on both platforms, and a compiled-out change is proved neutral with the preprocessor (block `0010`)

1. **`LLAMA_SEQPAR` defaults ON on Linux and OFF on `_WIN32`; the guard is the MEASUREMENT, not the OS.**  The split's
   token-axis gather is a `hipMemcpyPeerAsync`, and WDDM grants no GPU-to-GPU peer access, so every gather is staged
   through host memory there: 80 per 2048-token `Qwen4-35B-A3B` ubatch (verified from the delivery's own census,
   `T = 2048, 80 token_scatter + 80 all_gather nodes per graph`, against `n_layer` 40 / `block_count` 41), which the
   contributor measures costing more than the halved token-local compute buys (2x R9700, Windows 11 / ROCm 10.0:
   pp2048 2543 -> 3566 t/s, 16K server prefill 2082 -> 3103 t/s with the split off).  On Linux the split is a **win**:
   2x gfx1201 `-sm tensor`, Qwen4-35B-A3B Q8_0, `-b/-ub 2048`, 3 reps, both orders -- pp2048 **5168 vs 4554 t/s
   (+13.5 %)** and pp8192 **5276 vs 4659 t/s (+13.2 %)** for keeping it ON; at the default `-ub 512` the same A/B is
   +0.9 % / +1.8 %, i.e. inside the band.  So a GLOBAL flip would be a ~13 % prefill regression here, and a Windows
   flip is a ~40 % gain there: a per-platform default is the only shape that serves both.  `LLAMA_SEQPAR=1` forces the
   split on, which is the one place the delivery's "env vars only disable" rule is inverted -- documented in
   `DIAGNOSTIC.md` §21 and `ENVIRONMENT.md` §21 rather than fixed, because the alternative (a runtime peer-capability
   predicate) needs a comm/backend capability query this box cannot exercise on the platform that motivates it.
2. **A decode delta cannot come from sequence parallelism.**  The predicate's floor is 17 tokens (`LLAMA_SEQPAR_MIN`
   is clamped to `HC_BF16_MAX_TOKENS + 1`), so decode and verify graphs never engage it and the census says so once
   (`ubatch of 64 tokens ... decode and verify never split`).  The submission's `llama-server` table reported a decode
   `79.4 -> 86.0 t/s (+8.3 %)` beside its prefill numbers; that row is noise from one run, not an effect of the change,
   and it is not recorded as one (the campaign's `RESOLUTION.md` says so).
3. **A `#ifdef`-only change is proved neutral with the PREPROCESSOR, not with a gate** (`r479`'s instrument, reused).
   The TU's preprocessed token stream is **byte-identical** before and after with `__LINE__` pinned to 0 (245 050
   tokens, one sha256), and `clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only` on the patched TU
   reads **0 errors, 0 diagnostics from the file** -- the only compile check available for a Windows branch without an
   MSVC/Windows-HIP host.  A Linux text/KLD arm over such a change is a redundancy check on the harness, never evidence
   about the change: `gate-prefill-logits` reads 0.000000 because the code is not in the Linux binary.
4. **`make-release.sh`'s `.tip`/`.tree` derivation could not bootstrap a MOVED tree (r478's guard was circular).**  The
   derivation runs `apply-all.sh`, which asserts the applied tree equals `release.json.tree` -- the very field the
   caller is about to write -- so on any release that moves the tree (i.e. any block amendment) the only way through
   was to hand-seed `.tree` first.  Fixed here: `apply-all.sh` honours `RDNA_ALLOW_NEW_TREE=1` (it then WARNS and
   prints both trees instead of failing), the derivation sets it, and `make-release.sh` still refuses a hand-passed
   `--tip`/`--tree` that disagrees with what the series produces.  A consumer must never set it: for a consumer the
   assert is the point.
5. **The QSA derived-visibility census printed its token count with `%d` against an `int64_t`** (a latent truncation
   above 2^31 tokens, and a `-Wformat` warning on every platform, not only Windows).  It reads `tokens %lld` with the
   cast now; the warning disappearing from the build log is the confirmation that the fix compiled.

## r483 (2026-12-11, contributor PR #476) -- a ROUTE into another library is measured on THIS line and per weight type, and a kill switch has to reach every site the route touches (block `0003`)

1. **The route is a real win, but the win is the LIBRARY's line and the weight TYPE, not the patch.**  Dense `Q4_K` /
   `Q6_K` at `ne11 >= 1536` now dequantizes once into BF16 and runs on hipBLASLt instead of MMQ (RDNA4 returned true
   unconditionally, upstream #18537 having been measured at ub 512).  Re-measured here (gfx1201, Linux, ROCm 10.2, one
   R9700, interleaved, `-fa 1`): 27B **Q6_K +21 % pp1536, +29 % pp2048, +30 % pp3072/4096, +29.6 % / +20.3 %** at 2 and
   3 devices `-sm tensor`; 27B **UD-Q4_K_M +2.4 % pp2048, +2.2 % pp4096, +0.4 % pp1536**; 35B-A3B Q4_K_M −0.5..−0.3 %;
   Gemma4-12B neutral; decode flat.  The submitter's Windows / ROCm 10.0 arms read **+17.1 % (Q4_K) / +40.5 %
   (Q6_K)**: hipBLASLt's BF16 GEMM tops out at ~1435-1455 t/s on this line, which is where the delivery's Q4_K MMQ
   already is, so the Q4_K half has no headroom here and the Q6_K half is the value.  Never carry a route's number
   across a ROCm line, and never quote the best type's number for the whole change.
2. **Two sites that must agree must read ONE predicate.**  The submission gated the routing decision in
   `ggml_cuda_should_use_mmq()` on the kill switch and `ROCBLAS_USE_HIPBLASLT`, and changed the cuBLAS compute type in
   `ggml_cuda_mul_mat_cublas()` unconditionally, so `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` restored MMQ for the routed
   shapes but left BF16 selected for any `Q4_K`/`Q6_K` GEMM that reached cuBLAS by another door (`bad_padding_clear`,
   a non-F32 src1/dst).  Both now call `ggml_cuda_rdna4_kquant_cublas()` (`mmq.cuh`), so the A/B really is the
   pre-change arithmetic.  The compute type is worth its own arm: BF16 over F16 is **+4.0 %** at these shapes, because
   only the BF16 arm fills `ctx.bf16_src1_cache` for a shared RMSNorm src1.
3. **A width-gated route needs a KLD point that reaches its width.**  `gate-prefill-logits.sh`'s default ubatch never
   reaches `ne11 >= 1536`, and the canonical model is Q8_0, which the route excludes — both arms would read 0.000000
   vacuously.  The point of record is `--model <Q6_K model> --ctx 2048 --chunks 3 --ub 2048 --family-switch --ab
   "GGML_CUDA_RDNA4_CUBLAS_KQUANT=0"`: **0.000486 / 99.022 %** against the MMQ base, with the same-kernel ubatch
   control at **0.000392 / 99.316 %**, digit-identical over three fresh processes (no hipBLASLt solution lottery on
   this line for these shapes — consistent with `check-hipblaslt-lottery.sh`'s `NO-CHOICE` verdict for 10.2).
4. **The floor is a measurement, not a round number.**  Lowering the threshold to 128 for the probe (not shipped) puts
   `Q4_K` at −24 / −15 / −9 / −5 % at 128 / 256 / 512 / 1024 and ±0 at 1536, and `Q6_K` at −7 % at 512, +4.5 % at 1024
   and +21 % at 1536.  A shared floor of 1536 is therefore the conservative choice; a per-type 1024 for Q6_K would buy
   ~4.5 % at one width only, which does not justify a second threshold.

## r484 (2026-12-11, contributor PR #479) -- a host-blocking site is only safe to poke if the capture guard is part of it, and a Windows-only default is judged by numbers that reconcile

1. **A hook that queries a stream must not run inside a graph capture, and the guard belongs in the hook, not at
   the sites.**  `pool_leg::alloc`'s `capturing` branch calls `ggml_cuda_device_malloc` (r484's first hooked
   site), and the delivery's own comment 20 lines above the pool's cache flush states the rule: a capture must
   never reach the driver's synchronize/query path.  Measured on ROCm 10.2: `hipStreamQuery` on a stream being
   captured returns `hipErrorStreamCaptureUnsupported`, and `hipStreamEndCapture` then returns
   `hipErrorStreamCaptureInvalidated` with `graph == nullptr`; querying a *different* stream while a capture is
   active in the thread reads the same error in `hipStreamCaptureModeThreadLocal`.  The delivery captures with
   `hipStreamCaptureModeRelaxed` and got the identical result.  `ggml_backend_cuda_comm_flush` forwards anything
   that is not `hipSuccess`/`hipErrorNotReady` to `CUDA_CHECK`, i.e. an abort, so a hook reached from a capture is
   a hard crash on Windows and nowhere else.  **Rule: a wrapper that several call sites share carries the guard
   once** (`ggml_cuda_graph_capture_active()`), because a per-site guard is the one that gets forgotten -- the
   release build here does not reach that path (two 2-device arms, `graphs reused` 95 and 26, no pool miss during
   a capture), which is exactly why the guard is cheap insurance and a review item rather than a bug report.
2. **A `-7 %`-vs-`+7 %` pair of tables on the same configuration is a measurement defect, not a tie.**  The
   submission's 3-rep `llama-bench` table reads the both-on default as free-to-better (pp2048 1985.2 vs 1853.4,
   tg64 57.3 vs 56.6) and its single-run 2K+MTP torture arm reads the same pair as -7.3 % / -8.1 % -- with the
   *third* arm (site-only) winning both.  For a change that provably moves no token (the flush is a query), the
   timing arms are the oracle (`r479` item 5), so a single unrepeated point cannot decide a shipped default in
   either direction; it is recorded as the contributor's platform and owed a repeated arm.
3. **A per-token flush count is a cost model that has to reconcile.**  The contributor's own teardown census reads
   3 134 site flushes on tg64 = ~49 per token x 2 ranks of `hipStreamQuery`, which at r479's measured ~95 us per
   WDDM query would be ~9 ms of a ~17 ms token and is plainly not what their arm shows.  The two numbers are
   consistent only if the 95 us is the cost of a query that must *submit* and a query on an already-submitted
   queue is nearly free -- which is the mechanism the design assumes, so the record states it as the explanation
   and not as a measurement.  **A cost claim that rests on another entry's constant must reuse that constant
   honestly or name the difference.**
4. **The mechanism is 2-rank, and the record must say so.**  `ggml_cuda_ar_pipeline_init` serves exactly two
   devices, so both the r479 boundary flush and this site flush are inert on 3+ ranks and on every non-Windows
   platform; a green Linux arm over an `#ifdef _WIN32` block is coverage of nothing (`r479` item 4), and the
   behavioural evidence stays the contributor's.


## r485 (2026-12-11, `TODO` #410/#417/#363 closed, release r485, `WORKLOG.md` 261211.011) — a split mode is a PREDICATE not an enum, a launch width is measured at the op and never inherited, and a tag is only for a switch that can be certified

1. **`-sm relaxed-tensor` is the tensor path for every placement question; the ONE thing it relaxes is a replicated
   tensor's VALUE.**  Block `0300`'s mode places the weights exactly as `-sm tensor` (one Meta device over the
   sub-devices) and admits a per-device scalar whose value cancels exactly on a linear src1 rescale, so *every*
   "is this the tensor path?" test must read `llm_split_mode_is_tensor_like()` (`src/llama-impl.h`) and never compare
   against `LLAMA_SPLIT_MODE_TENSOR`.  `qwen4exp_seqpar_enabled()` was the last straggler: with the enum compare the
   delivery's sequence-parallel prefill silently declined on the mode the temporary block adds, printing a census line
   that said so.  Converted at r485; measured on Qwen4-35B-A3B Q8_0 (3 devices, `--ctx 512 --chunks 8`):
   **`-sm relaxed-tensor` with seqpar ON reads mean KLD 0.000000 / same-top-p 100.000 % against the `-sm tensor` base
   with seqpar ON**, the same greedy text (`6f8ff3d2e087`, `-n 32`), and the `-lv 4` census engages on both.  The
   pre-fix control declines with `split mode is not -sm tensor` (rebuilt tree, same command).
2. **A seqpar prefill point cannot be judged against `LLAMA_SEQPAR=0`.**  The feature splits the ubatch's token axis, so
   it is a *rounding-level* change of the whole per-token chain and of which prefill dispatch runs — measured at the
   same point as 0.025067 KLD / 94.216 % (both split modes, identical to the digit), and **0.022348 / 93.725 % with the
   F32 gather wire pinned** (`LLAMA_SEQPAR_GATHER_BF16=0`), i.e. the wire is not the carrier.  `scripts/gate-seqpar.sh`
   already knew this (its arm 3a/3b judge the mechanism against a same-kernel family-switch control, never against the
   unsplit arm); what r485 adds is the *positive* oracle for a split-mode change: **compare split mode against split
   mode with the feature state fixed**, which reads 0.000000 exactly.
3. **A narrow launch width is not free performance: measure it at the op.**  The delivery's fused `RMS_NORM + MUL +
   ROPE` kernel launches 256 lanes for every `ncols < 1024` where upstream's ladder narrows to `2*WARP` at 128 columns;
   the ladder was implemented, measured with `test-backend-ops perf -o RMS_NORM_MUL_ROPE` on **both** arches and reads
   identical within 1 % (`benchmarks/2026-12-11-norm-rope-block-width.md`), so it was **not landed**.  The narrow rows
   are launch-bound (2.3-3.1 µs) at the top and bandwidth-bound (271 / 153 GB/s) at the bottom, and neither bound
   depends on the lane count.  Upstream's last rung (`ncols <= 64` → 32 lanes) is unreachable by the heads the
   delivery's models present, so it stays unlanded rather than unmeasured.
4. **An `-of` tag owes a NON-VACUITY instrument, not just a row.**  The tag mechanism (`common_set_env`) is shared and
   already gated, so the marginal risk of a row is small — but a bit-identical feature and its off arm read the same
   text by construction, which makes "tag == env" unobservable without a census.  r485 added three rows, each with its
   own oracle: `ar-p2p` (a `P2P push all-reduce (GGML_CUDA_AR_P2P=1)` WARN at init; text `b065f37593b3` × 5 arms),
   `fa-kq-blocks-reuse` (`GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1` reading `reuse=on calls=40 built=5 reused=35` on a
   dense 9B at `-npl 4`, identical to the digit between the tag and the env spelling), and `rdna35-single-token-fuse`
   (RDNA3.5 only, so its oracle is the documented numeric move: tag == env `de61b9b1bed7` != default `8c39335bbceb`
   on gfx1151, `GREEDY-PURITY.md` §25).  **`GGML_CUDA_AR_P2P_LARGE` was deliberately NOT tagged**: silent,
   bit-identical, and its arm is the copy-engine two-phase form (`GGML_CUDA_AR_CE_SINGLE=0`) which no arm on either box
   reached — a tag nothing can certify is worse than no tag.
5. **A gate outside the release ladder drifts, and an unpinned host-expert text gate drifts FASTER.**
   `scripts/gate-ffn-even-split.sh` was RED on the shipped r484 tree for two independent reasons: its reference hashes
   were the r338 pair, and its arms are `-sm tensor` HOST-EXPERT text comparisons with **no residency pin and no
   hipBLASLt pin** (`GREEDY-PURITY.md` §89, `INVARIANTS.md` §44) — its own default-vs-default text moved when the pins
   were added (`63e371e354f1` unpinned → `26b5705fa653` pinned, each stable across repeats).  Fixed at r485 by
   exporting `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0` for every arm and re-recording the pair
   (`26b5705fa653` / `499b43e3d185`); the gate is green.  The lesson generalises: a reference hash on a *host-expert*
   shape is a statement about a pinned configuration, so the pin belongs in the gate, not in the operator's head.

## r486 (2026-12-11, `TODO` #394/#384 closed and #464 closed-then-RE-OPENED the same day -- see the r487 section, release r486, `WORKLOG.md` 261211.012) — an output width the model DECLARES is not the width its graph PRODUCED, and a gate limit is a measurement of its own shape, not of the tree that recorded it

1. **`hparams.n_embd_out()` is a DECLARATION; the embedding tensor's width is a FACT.  They differ on two archs, and
   the read must use the fact.**  `qwen4exp` and `deepseek4` set `n_embd_out_impl = hc_mult x n_embd` because their
   **nextn hidden** is that wide, while their graph's `res->t_embd` is the `n_embd`-wide hidden after the head
   mixer -- measured on Qwen4-35B-A3B: `n_embd` 2 048, `n_embd_out` **8 192**.  Every read that sized a row by
   `n_embd_out()` therefore over-read 4 tensor rows per row: at more than one output token it trips
   `ggml-backend.cpp` "tensor read out of bounds" (an abort at the *warm-up* batch, so a server never answers), and
   at ONE token it does not and silently hands out 4 rows as one embedding.  The reader now takes
   `t_embd->ne[0]`, keeps it in `llama_context::embd_row`, and reports it through `llama_get_embeddings_n_embd()`
   for a consumer that must size a response row; a model whose tensor really is `n_embd_out` wide (the qwen3vl
   deepstack class) is bit-identical, which is the control arm.  **What is NOT fixed, by design:** a consumer that
   must size a buffer *before* decoding has only `llama_model_n_embd_out()`, so upstream's `examples/embedding`
   still assumes the declared width on these archs -- that is upstream's declaration and an `upstream/` candidate,
   not a delivery workaround.  `scripts/gate-embeddings.sh` is the coverage (4 arms, the width is the oracle, the
   pre-fix build fails 2/2).
2. **A delivery with no arm for a code path has no evidence about it, and "no gate drives it" is not "it works".**
   The embeddings reader had been broken since before the r365 report and survived eighteen releases because
   **nothing in the repo ever asked for an embedding** (no gate, no arm, no `--embd`/`/embedding` grep).  A missing
   arm is a finding in its own right: when a class is reported and cannot be gated cheaply, the arm comes with the
   fix (`gate-embeddings.sh` is ~90 s on one model plus a control), not later.
3. **A bound anchored to a control is only as good as the claim that the arm and the control differ in nothing
   else -- and 4.7 % top-1 flips is NOT rounding level.**  `gate-fusion-alias-copy.sh` A.2 reads **0.002778 mean KLD
   / 95.276 % same-top-p** on Qwen3.6-35B-A3B at `-ub 14` (12 of 255 tokens with a different top-1, max KLD 0.0227),
   identical on r464/r465/r485/r486.  At r486 the limit was first widened to `0.005 / 94.0` on the argument that the
   shape is near-tie sensitive (its own same-graph `-ub 8` control 0.003318, its band-off arm 0.003644) -- and that
   was WRONG: the controls say the shape is noisy for EVERY comparison, which is what makes it a bad place to
   certify a fusion, not a licence to accept 4.7 % flips.  The limits are restored, the arm is RED, and `TODO` #464
   is re-opened.  **[SUPERSEDED at r487: the arm now reads 0.000040 / 100.000 % at the same limits and the cause is
   named in the r487 section below -- the router fold's gating-weight sum tree.  The reasoning here (do not widen a
   bound to make an arm green) stands and is what kept the item alive long enough to be found.]**  What the investigation established is in the item and in the gate's header: the instrument is
   symmetric (chain-vs-fused-base 0.002777), the machinery is exact on a DENSE 27B GDN (12 fold kinds, 2000+
   accepts, `0.000001 / 100.000 %`) and on a non-GDN MoE (gpt-oss `0.000008 / 99.213 %`), EVERY single fold declined
   on the failing shape leaves 0.002778 to 5e-6 (so the 14 folds' sum cannot be 0.0028), `-ncmoe 0`/`FORCE_MMQ`/a
   slab-reserve change leave it identical, and it is width-independent (`-ub 1` 0.0039, `-ub 14` 0.0028, `-ub 512`
   0.0046).  **A control that matches the arm's magnitude is evidence about the SHAPE; it is never evidence about
   the mechanism -- and a gate verdict needs the mechanism.**
   **THE SOURCE IS FOUND (the same day): the fused top-k MoE router (`ggml_cuda_topk_moe_fusion`, block `0006`) -- and
   NOT its softmax, and NOT its selection (both measured bit-identical, see item 5).**
   `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` takes the same comparison from `0.002778 / 95.276 %` to
   `0.000040 / 100.000 %` (reproduced on two clean-build runs), i.e. **all the other 14 folds together are rounding
   level and this ONE fold is the whole deviation.**  Dumping the ids at the point the routed op consumes them
   (`-ub 1`, 10 147 routed calls, both arms, `GGML_CUDA_DISABLE_GRAPHS=1`): **5 576 identical, 2 942 the same set in
   a different ORDER, 1 629 (16 %) a DIFFERENT EXPERT SET** -- e.g. layer 32, chain `{31,67,104,204,216,236,241,255}`
   vs fused `{31,67,104,204,233,236,241,255}`: one expert swapped at the top-k boundary.  The kernel's own header
   claims "bit-identical to the generic softmax -> block_reduce chain ... both the softmax reduction/normalization and
   the argsort tie-break are matched" -- that claim is FALSE at this shape: the ordering differs everywhere (a
   tie/ordering difference, benign in itself because the weights travel with the ids) and the SELECTION differs at
   near-ties, which is NOT benign (a different expert's contribution enters the sum).  The fold had no logit oracle
   (its switch was catalogued as a diagnostic, not as an A/B with a comparison), which is how a router that changes
   the selected experts shipped unnoticed.  It owes: match the chain's score computation and argsort order exactly,
   or re-scope the claim and gate the fold on this comparison.
4. **An assert that depends on the SCHEDULER's placement is a latent crash, and its reachability is the finding.**
   `gemma4.cpp`'s prune `copy_mask` is the one host-side reader of the packed kq mask that does not guard on
   `->buffer` (upstream's own unified-attention `set_input` does), and the delivery's derived-kq-mask arm can leave
   that mask UNALLOCATED when nothing else consumes it -- so `full->buffer == nullptr` is a real state, reachable
   only on a shape that takes the derived form.  The r365 abort does not reproduce at r485 (instrumented: the prune
   path runs on the co-batched shape with the mask on `ROCm_Host`, host = 1, 20 calls); an unverifiable null-guard
   in upstream's file would have bought a re-base surface for a bug that no longer fires, so the record is the
   re-entry condition instead.  **A file no block owns is a re-base surface: adding a hunk to it is a cost, and "the
   assert is wrong" is not on its own a reason to pay it.**
5. **A fold's SCORES and its SELECTION can both be exact and it can still change the answer -- and an "entry-point"
   change that silences a fold is not a fix.**  Item 3's cause was localised further the same day, and the first
   localisation was wrong in two ways worth recording:
   * **The fused softmax is bit-identical to `soft_max_f32`** on this arch (8/8 values equal to every printed digit at
     lane 0's expert indices `0,32,64,...` -- lane 0 holds `lane + i*32`, so a naive `[0..7]` read compares DIFFERENT
     experts, which is how a first pass mis-read it).  The trees match because `block_reduce<SUM,256>` is a 32-lane
     butterfly per warp then a butterfly over the 8 per-warp partials, and `softmax_warp_inplace` phase 1/phase 2 is
     that sequence; `ggml_cuda_get_physical_warp_size()` is **32** on gfx11/gfx12 (64 is gfx9/gfx8 only), so a
     wave64/wave32 mismatch does not exist here.
   * **The routers SELECT the same experts at prefill** (the kernel's row-0 ids equal the chain's `ffn_moe_argsort`
     ids on the first three MoE layers).  With identical scores and identical selection still reading 0.002778, the
     remaining candidates are the fold's gating WEIGHTS (`output_weights` -> `weights`, `w / wt_sum`, `scale_val`
     versus the chain's `GET_ROWS`+`SUM_ROWS`+`DIV`+`SCALE`) and the nodes it elides (the `FILL`/`SET_ROWS` group
     mask, the `probs` re-read).  At decode there is a THIRD path: `ggml_cuda_op_router_topk_moe` fuses the 1-token
     router MUL_MAT and recomputes it in-kernel, so it must reproduce `mat_vec_f` -- reachable only at `ne[1] == 1`.
   * **The lesson that cost the most:** entering the fold at the probs' `RESHAPE` instead of `SOFT_MAX` made the gate
     green at 0.000040 / 100 % -- and a routed `ARGSORT` was then dispatched 40 times, i.e. **the fold had stopped
     firing**.  That is a disable with extra steps.  The perf row said so and was misread: tg128 equalled the
     disabled arm to 0.2 t/s.  **When a "fix" makes a difference disappear, prove the mechanism still runs before
     believing the number.**
   * **[RESOLVED at r487]** the weights path was the answer and the elision was innocent: the gating-weight sum's
     ASSOCIATION ORDER differed from the chain's `sum_rows` (`reduce_rows_f32_short` at `n_expert_used <= 8`, a
     sequential accumulation, not a warp tree).  See the r487 section below for the measurement and the two rules it
     leaves behind.
## r487 (2026-12-11, `TODO` #464 closed, release r487, `WORKLOG.md` 261211.016) — a fold that feeds a DISCRETE decision is not judged by a KLD tolerance, and `sum_rows` has TWO reduction trees

6. **A ROUTER fold is exact only if its REDUCTION TREES match the chain's, and `sum_rows` has TWO trees.**  r487,
   `TODO` #464 closed.  The fused top-k MoE router summed the selected gating weights with a warp butterfly where
   the chain's `sum_rows` takes `reduce_rows_f32_short` at `n_expert_used <= 8`
   (`CUDA_REDUCE_ROWS_SHORT_NCOLS`, `reduce_rows.cuh`) -- a SEQUENTIAL `sum = 0; for i: sum += x[i]` -- so `wt_sum`,
   and with it every normalized gating weight, was ~1 ULP off, and a ULP in a routing weight is a different expert at
   the next near-tie: `gate-fusion-alias-copy.sh` A.2 read 0.002778 mean KLD / 95.276 % same-top-p (12 top-1 flips in
   255 tokens) and reads **0.000040 / 100.000 %** after 4 lines in `topk-moe.cu` (block `0006`), with the fold still
   firing (0 routed `ARGSORT` dispatches) and no measurable cost (5918-5962 pp512 / 124.10-124.53 tg128 vs 5921-5936 /
   124.14-124.39 pre-fix, same session).  **Two rules for the next fold that computes a `sum_rows`-style denominator:**
   (a) the width decides the tree -- <= 8 is sequential, 9..32 is a 32-lane butterfly with zeros above `ncols`, above
   that `reduce_row_f32`'s `sum_temp[8]` partials + a block tree; (b) a fold that FEEDS A DISCRETE DECISION (a top-k,
   an argsort, an expert pick) is not benchmarked by KLD tolerance -- the decision amplifies 1 ULP into a different
   branch, so the claim must be bit-identity on the fold's own outputs at identical input, and the arm must prove the
   fold still fires -- and "still fires" must be an ASSERTION, not an inference: `topk-moe.cu` carries a
   presence-only `GGML_CUDA_FUSE_TRACE` census (`FUSE_TRACE topk-moe FIRE ...`) that
   `gate-fusion-alias-copy.sh` requires on the fused leg and requires ABSENT on
   `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1`, because a comparison arm reads the same number whether the fold ran or
   its matcher stopped firing.  Corollaries measured the same day: the fold's softmax/group mask/ids/weights ARE bit-exact on
   identical input (258/258 layer-0 rows over all 20 ubatches of the gate's shape), so "the fold is ULP-off" is only
   ever shown by comparing a layer whose INPUT has already diverged -- layer 0 is the only honest venue; and a greedy
   text hash on a fused-router MoE model MOVES with this class of fix (`-n 256`, temp 0, Qwen3.6-35B-A3B: two
   different token sequences for the same answer), so a moved MoE anchor is a re-record with a `WORKLOG.md` note.
## r488 (2026-12-11, issue #482 fixed, release r488, `WORKLOG.md` 261211.017) — a memory LIMIT must be enforced on RESERVED bytes, and a buffer pool that resizes down keeps everything

1. **`std::vector::resize()` down keeps the CAPACITY, so a length-based limit cannot bound memory.**  r488, GitHub
   issue #482.  The delivery's prompt-cache spare pool (`LLAMA_SERVER_CACHE_REUSE`, block `0016`) put a restored or
   evicted state's buffer back in a pool and `take(n)` reused the smallest one that was **at least** `n` bytes,
   resizing it down: a ~35 MiB state then lived in the ~6.9 GiB buffer a ~195k-token context left behind, and
   `--cache-ram` was enforced on `size()` -- the LENGTHS -- while `recycle()`'s own cap summed the cached states'
   lengths against the pool's capacities.  The reporter (two ~195k-token slots on a 262144-cell unified cache,
   `--cache-ram 24576`) read **32.3 GiB of anonymous memory in 36 large mmap'd regions**, 11 of them >= 1 GiB and
   every large one carrying `take()`'s `MADV_HUGEPAGE` flag, and OOMed at 77.6 GiB.  **The rule:** every limit that
   stands for memory is enforced on `capacity()` (the bytes the allocator holds), never on `size()`, and a pool hands
   out a buffer only when it is a *reasonable fit* -- at most 2x the request here, because the pool exists for the
   next state of the SAME size and a bigger ratio only buys pinning.  The length-based figure stays where the
   question is about CONTENT (the token estimate `bytes/token`).
2. **A bookkeeping total must not count a moved buffer twice.**  Same issue, same file: `recycle()` ran while the
   entry it came from was still in `states`, so `size()` + the pool counted that buffer twice and the cap DROPPED it
   -- an over-count that made the pool throw away exactly the multi-GiB buffers it exists to keep (and, on the box's
   4B test shape, that accidental over-count is what bounded the pinning, so the pre-fix RSS divergence there is
   small: 1137 MiB of growth against ~831 MiB accounted).  **Move-then-recycle**, and enforce the budget on the
   post-move figure.  Measured r488 (gfx1201, 1 R9700, dense 4B Q8_0, 8 cycles): `limit` arm worst reserved
   **1423.2 of 2048 MiB** with 128 entry lines and 0 excess over 2x, `evict` **987.1 of 1024 MiB** with 13
   evictions, the `LLAMA_SERVER_CACHE_REUSE=0` reference **979.1 of 2048 MiB** and no spare buffer at all; the same
   traffic on the r487 build has no capacity census to fail (it prints `cache state: ... MiB` in LENGTHS), and one
   slot with the cache on reads the **same six 24-token responses byte for byte** before and after.  Gate 62
   (`scripts/gate-cache-ram.sh`); the census is
   `cache footprint: X MiB reserved = Y MiB in N state(s) + Z MiB spare in M buffer(s), limit L MiB` at `-lv 4`.
   Corollary for the next cache-like pool: a footprint that is not PRINTED is not measured -- the reporter's own
   `smaps` walk was the only instrument, and `cache state:` was `SRV_TRC`.

## r489 (2026-12-11, contributor PR #480 promoted into block `0005`, release r489, `WORKLOG.md` 261211.019) — "same arithmetic, different threading" is a claim a text hash cannot grade, and a graph walk that proves memory is unread is not worth 0.06 %

1. **A GDN prefill conv can keep every bit of the direct kernel's arithmetic while changing the threading, and the
   instrument that proves it is the census on both sides of the switch, not the text.**  The direct conv folds the q / k
   l2 norm pair and writes three outputs with one thread per channel and two block barriers per token; the wave form
   (`gdn_conv_norm_wave_kernel`) does it with one 32-lane wave per 128-channel group and no barrier.  Bit-identity holds
   because a head's 4 warp sums sit in the same lanes and the second stage is the same tree: the fused form computes
   `(v0+v2)+(v1+v3)` and the wave form computes `((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7))` with `s[4..7] = 0`, which is the
   same expression.  Measured: prefill logits mean KLD **0.000000 / 100.000 % top-p** on the canonical 27B Q8_0 point
   (base recorded from the r488 build), and one greedy hash across `default == kill switch == r488` on 27B Q4_K_XL, 35B-A3B
   UD-Q4_K_M, Qwen4 Q4_K_XL (the row-view `x`), on 3 GPU `-sm tensor`, and on gfx1100.  Gate 66
   (`scripts/gate-gdn-conv-norm-wave.sh`) is the mechanism: it requires the census on the default arm (`C=`, `T>16`, and
   the `x` shape), requires the census SILENT under `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0`, and then requires the two
   arms' text to be one hash — because two arms that both took the same path read identical text and prove nothing.
2. **A gate must be allowed to say SKIP, and a "no fold matched here" box is the case.**  On gfx1151 the *prefill* conv +
   norm fold declines (the SCALE outputs overlap `x`; the allocator hold is `T < 256` only), so the direct kernel runs
   without the norm and the wave form has no meaning there.  The gate names the `GDN_CONV_DIRECT` line it found, reports
   SKIP and exits 2 — a PASS on that box would be a claim about a kernel that never launched.  (The same reading applies
   to the contributor's own "the gate admits RDNA3/3.5": it does, and on RDNA3.5 it is inert.)
3. **A rule that leaves allocated memory unwritten must earn its 65 lines of graph walking.**  The submission skipped the
   conv output's q / k channels when a hand-written `use_count`/view walk (`gdn_conv_qk_consumer`, `gdn_conv_v_only_gdn`)
   proved nothing else read them.  It is correct-looking and conservative (it falls back to writing on any doubt), and it
   measured at **~6 % of the kernel's own gain** — 74.9 vs ~79.8 ms of an 8 K prefill over five profiles, i.e. under
   0.1 % of a prefill once the conv's ~1.6 % share is applied.  Dropped: the class it introduces (memory the allocator
   hands out unwritten; a reader the walk misses is silent garbage, not a wrong number) is not worth 0.06 %, and the
   decision would also flip between "write" and "skip" as the allocator's layout moves.  The wave form's own 45 % of the
   conv stands without it.
4. **The direct kernel's deferred conv-state gather is `T <= 16` by *its matcher's* bound, and every other path must
   assert that rather than inherit it.**  `gdn_conv_direct` already asserts `m.snap && m.T <= 16` when it finds the
   state's `GET_ROWS` deferred; the wave path returns before that check, so it asserts the same invariant from the other
   side.  Without it a future change to `ggml_cuda_gdn_conv_gather_deferrable` would make the wave kernel read a dead
   gather output silently while the direct kernel aborted loudly.

## r490 (2026-12-11, TODO #455 CLOSED) — an INTEGRATED (APU) device is not a validated split rank: as a SECONDARY rank of a row split it faults in a `mul_mat_q`, and the delivery's copies, transports, graphs and fusions are all refuted as the cause

**1. The shape is refused, and the refusal is the delivery's answer, not a workaround for something it can fix --
but it is keyed on the ARCH, never on "integrated".**
`llama_tensor_split_igpu_rank_ok` (block `0012`, `src/llama.cpp`) fails the model load when a tensor-like split's
rank >= 1 is an integrated device of an **AMD architecture this delivery does not validate**, naming the fault,
`-sm layer`, the reorder and the override (`LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1`).  `llama_igpu_arch_validated`
holds the allow list -- **gfx1151** (the delivery's validated APU, RDNA3.5 Strix Halo) -- read out of the device
DESCRIPTION's `(gfxNNNN)` token, which the CUDA backend already publishes for host-side per-arch policy; a device
whose description carries no AMD arch token is left alone entirely (a non-AMD integrated device is not this
delivery's to judge -- refusing one would violate the scope policy).  So an APU + discrete box is affected ONLY
when the APU is an unvalidated arch AND it sits at rank >= 1 of a ROW split: a Strix Halo user's mixed pair is
untouched in either order, as is every `-sm layer`/`-sm none` run and the reporter's discrete-V620 shape.  Numbers (fingon, gfx1100 7900 XTX + gfx1036 Raphael 610M, one
library per architecture, Qwen3.5-9B Q8_0, `-c 1024 -b 256 -ub 64`, 534-token prompt, `-dev ROCm0,ROCm1 -sm
tensor -ts 1/1`): **3 of 5** fresh processes fault, **4 of 4** with `HIP_LAUNCH_BLOCKING=1`; the same split with
the APU FIRST is **clean 7 of 7**; a 27B IQ3_S and a 9B Q8_0 both fault, in four templated `mul_mat_q`
instantiations.  So the trigger is the APU's RANK, not the model, the quant or the collective.

**2. The fault is a shader STORE into process memory the GPU has no mapping for, and that is how to classify one.**
`Queue error - HSA_STATUS_ERROR_MEMORY_FAULT`, `GPU index: 1`, and the journal's `[gfxhub] page fault ...
Faulty UTCL2 client ID: TCP (0x8) ... RW: 0x1`.  Sampling `/proc/<pid>/maps` through the run puts the faulting VA
inside an **anonymous `rw-p`** mapping, 67 MB past the iGPU's 10.01 MiB Meta compute buffer base: the kernel
stores past its destination into pages with no GPU page-table entry (no XNACK on these parts).  Every traced
`mul_mat_q` write target (`dst`, `x`, the q8_1 staging) is inside ITS OWN device's allocation and
`hipPointerGetAttributes` shows the owning device = the running device, so it is not a cross-device pointer.
**Do not read the ROCr hang analysis' `grid=[...]` as the faulting dispatch**: it read `[32, 256]`/`[32, 384]`
where every traced launch of that kernel had `block_nums_xy_tiling.x == 1`, so it names some other in-flight
dispatch, and the `kernel: void mul_mat_q<...>` line above it is the only reliable identity.

**3. Every delivery-side candidate is refuted, with its number — this is the list to check before blaming a copy
path again.**  `GGML_CUDA_AR_MIXED_CE=0` 1 of 4; staging EVERY cross-device copy through the pinned host bounce
(what `GGML_CUDA_NO_PEER_COPY` does to the four `ggml_cuda_slab_peer_copy_ok` sites) 1 of 4; both together 4 of 6;
`GGML_CUDA_DISABLE_GRAPHS=1` 3 of 4; `GGML_CUDA_DISABLE_FUSION=1` 2 of 3; `GGML_CUDA_ASYNC_INPUT=0` 1 of 3;
`GGML_CUDA_NO_PINNED=1` 2 of 7; `GGML_CUDA_P2P=1` 1 of 4; `GGML_SCHED_PIPELINE=0` faults; `GGML_FORCE_NO_INTEGRATED=1`
(which turns off every `integrated`-keyed delivery path: the host-buffer admission, the GTT store, `supports_buft`)
3 of 4.  `HSA_XNACK` does not exist on these GPUs (`rocminfo`: `XNACK enabled: NO`).  **Rule:** a mixed split's
peer-copy admission is not this class's cause; the TODO's r463 mechanism note is WRONG and must not be re-derived.

**4. The APU is not a validated COMPUTE device either, so `-sm layer` is an alternative and not a guarantee.**  The
same `mul_mat_q` fault appeared **1 of 9** `-sm layer` runs over the same two devices (`-c 2048 -fit off`).  The
refusal message therefore says `-sm layer` avoids the split copies; it does not claim the device is safe, and the
`-sm tensor` refusal is not a promise that every other arrangement is clean.

**5. Any arm that can fault on a mixed box MUST set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`.**  ROCr writes a
`gpucore.<pid>.gpu` into the CWD on a GPU exception — **8.7 GB** measured — and `HSA_ENABLE_COREDUMP=0` does NOT
stop it (the knob that does is `HSA_DISABLE_COREDUMP_ON_EXCEPTION`; `HSA_COREDUMP_PATTERN` redirects it).  A gate
that loops such an arm can fill a disk in a few runs.  `gate-arch-variants.sh` sets it on every invocation.

**6. Two instruments were blind, in ways that read as "nothing to grade".**  (a) `gate-arch-variants.sh`'s arm-6
candidate loop copied the candidate LIBRARY into the scratch view but not the arch PROBE, so the loader had an
empty visible-arch list, opened no variant library and enumerated "(none)" — SKIPping arms 6-11 on every box whose
second library lives outside the build's `bin/`.  (b) An inherited `ROCR_VISIBLE_DEVICES` overrides the gate's own
pin (ROCr honours it; HIP maps `HIP_VISIBLE_DEVICES` onto it), so arm 7 read `no ROCm-capable device is detected`
and again arms 6-11 SKIPped.  **Rule:** an arm that pins must unset the OTHER pin, and a view that is meant to be
probed must carry the probe.

Record: `WORKLOG.md` 261211.020; `gate-arch-variants.sh` arm 11 (`igpu-rank`), arms 8/10 SKIP on this shape;
`patches/README.md` block `0012`; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §56.

## r491 (2026-12-11, `WORKLOG.md` 261211.021) — the gate+up pair arms thread a matmul's NVFP4 weight scale; a fused two-dst arm owes the skipped-slot zeroing, and a "-1 cannot reach this" claim is only true if a test cannot select the arm (blocks `0011`/`0012`; `TODO` #405 retired)

1. **A fused arm may thread a scale only in the form its kernel APPLIES, and that form is the predicate.**  Upstream
   `a38695013` moved a weight scale onto the matmul (`ggml_get_src_scale()` = `src[2]` dense / `src[3]` routed) and
   applies it as a post-pass; an arm that elides the matmul node elides that pass.  So `ggml_cuda_mm_scale_foldable()`
   is now the ONE predicate for "may this pair thread it": **dense** per-tensor only (the fused epilogue indexes the
   scale by the routed ids and falls back to element 0, so a dense per-channel scale — gemma-4-26B-A4B QAT's
   `ffn_gate_inp.scale`, `[n_expert]` — has no index it can use), **routed** per-tensor or per-expert, and **NVFP4
   only**.  The fused MMVF arms admit F32/F16/BF16 only (`ggml_cuda_should_fuse_mul_mat_vec_f`), so their F8_E4M3
   scale epilogue is unreachable here; the MMQ gate arms apply no scale at all (the routed `has_gate` kernel passes
   `nullptr`, and the dense interleaved form is not instantiated in this delivery), so a K-quant pair keeps the
   decline even carrying a per-expert scale.  Widening the predicate is what a new fused epilogue owes a measurement.
2. **A cache-served routed table hands over SLOT ids, so a per-EXPERT scale cannot ride a folded launch.**  The
   kernel indexes `x_scale[ids[c]]`; the per-op chain applies that multiply from its own outer call, which still
   holds the graph's raw ids.  A per-tensor scale has no such coupling and is threaded either way.  (This is the
   same rule the r415 plain fold encodes by refusing the redirected re-entry.)
3. **A two-destination fused launch owes the `-1` slot's zero to BOTH destinations.**  `ggml_mul_mat_id`'s contract is
   "an id of -1 skips the slot: c[:,e,t] is set to zero"; the helper that builds the routing mapping also zeroes those
   rows (`ggml_cuda_launch_mm_ids_helper`), and the delivery's routed pair fusion passed **no** dst, reasoning that no
   graph here emits `-1` and "a test can never select the pair fusion".  The second half was false: `test-backend-ops
   -o MUL_MAT_FUSION`'s `type=q4_K … use_id=1,n_used=8,b=1,skip=1` row (17 tokens, i.e. above the MMVQ band) selects
   `ggml_cuda_mul_mat_q_pair_try_fuse`, and the arm then left one destination's skipped rows unwritten — uninitialised
   compute memory, read back as **NaN** (`1954/1955`, and `GGML_PAIR_ROUTED_OFF=1` read `1955/1955`).  The helper now
   takes a second destination (`dst2`) and zeroes both in the same launch (no extra launch, nothing zeroed when no
   `-1` is present): `1955/1955`.  **The rule: an unreachability argument needs the instrument that would see it, and
   "no test can select it" is a claim about the TEST, not about the arm.**
4. **The threaded pair is bit-identical to the chain it replaces, so only a launch-level census can prove it ran.**
   gfx1201, Qwen3.8-27B-NVFP4-Q8_0 (per-tensor `ffn_gate/up/down.scale`): same-seed greedy text identical against the
   pre-r491 build and against `GGML_CUDA_MMVQ_SCALE_FOLD=0` (the whole output except the rate footer), `MUL_MAT_FUSION`
   `with_lane_scale=1` rows unchanged, and tg128 **28.06 ± 0.00 → 28.41 ± 0.03 t/s (+1.2 %)**, pp512 neutral
   (1168.8 / 1166.3 → 1173.2 / 1161.7).  The census is `GGML_CUDA_FUSE_TRACE=1`'s `FUSE_TRACE PAIR_SCALE up=… gate=…`,
   printed from the launch itself and silent under the kill switch.  Unscaled models are untouched by construction
   (the pair folds run from the same place with the same predicates) and measured so: the MoE 3-device text and the
   `gate-mwr-exact.sh` anchors (`7bc800478d8e`, `18d8b09cd3d3`, `656524bf0387`, `8f02ded919ca`) are unmoved.

Record: `WORKLOG.md` 261211.021; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §40; `scripts/gate-mwr-exact.sh` (arm F) and
`test-backend-ops -o MUL_MAT_FUSION`; `patches/README.md` blocks `0011`/`0012`.

## r492 (2026-12-11, `WORKLOG.md` 261211.022) — the dispatcher's reader counts are a per-graph INDEX, not a walk per count; and a host-time win is not a wall-clock win on a bandwidth-bound shape (`TODO` #379 retired, block `0011`)

A fusion that elides a node's output counts that output's readers **through views**, and every such count used to walk
every source of every node (`ggml_cuda_count_uses`, r318/issue #331; the r355 amendment collapsed the GDN gate's three
into one walk).  One pass now fills every tensor's count for the whole graph (`ggml_cuda_use_counts`, built on the first
count a `graph_compute` takes, dropped with it), and the walk stays as the reference behind
`GGML_CUDA_USE_COUNT_INDEX=0|2`.

1. **The counts were most of the dispatcher's host time, and the ratio is per graph.**  gfx1201, Qwen3.8-27B Q8_0,
   one card, graphs off: `fuse` **104.3 → 70.1 ms** over the same 25 `graph_compute` (**4.17 → 2.80 ms each, −33 %**)
   and the backend's whole per-`graph_compute` host time **10.2 → 8.85 ms (−13 %)**.  An index pays `k` walks against
   one pass, so it pays **exactly where `k` is large and the graph is one big graph** — here `k ≈ 100` over 3 292
   nodes.  On a shape the scheduler CHOPS, `k` falls with `n` and the two are the same order: a 3-card `-sm tensor`
   split (48 nodes/`graph_compute`, Qwen4-35B-A3B) reads 205.3 vs 206.8 ms and the host-expert tier (591 nodes,
   Flash-Next IQ4_NL) 90.2 vs 91.6 ms.  **So a count cache is not a general win: measure the graph geometry before
   quoting one, and do not "finish the job" on a chopped shape.**
2. **A host-time win can be invisible in wall clock, and tg128 is then the wrong instrument.**  The same build reads
   **20.4 t/s at both arms** (pp512 1504 vs 1503) because a graphs-off 27B decode step hides ~9 ms of host behind
   ~40 ms of bandwidth-bound GPU; the r355 contributor's slower CPU saw the identical code class as a +2.1 % decode
   win.  The instrument for the claim is `GGML_CUDA_GCDBG=1`'s `fuse=` / per-call breakdown (and the graphs-ON
   capture arm, 54.9 → 43.1 ms); reporting a green text hash or a flat rate as "no change" would have discarded a
   real host-time half.
3. **Where the count lives is a BLOCK question, not a convenience one.**  `ggml_cuda_shexp_gate_sigmoid_try_fuse`
   (mmvf.cu) takes the same three counts, but that matcher is block `0003`'s and the index is `0011`'s: serving it from
   the index would create a `0003 → 0011` `check-block-closure.py` edge (SYMBOL + FIELD).  Since the folded shape
   measures neutral anyway (item 1), it keeps its walk — the closure rule decided a performance question, and that is
   the correct outcome, not a missed optimisation.
4. **The reader count is an ORACLE question, and `=2` answers it at every site.**  A count that moved would silently
   change which kernels run, so the walk is kept and `GGML_CUDA_USE_COUNT_INDEX=2` takes both and aborts on the first
   disagreement — `0` mismatches over eight model classes in both graphs modes (the r355 campaign's "re-run the
   pre-change matcher at every accept site" instrument, taken at every count instead).  Text identity is the weaker
   arm and it reads identical on all nine arms; `gate-lora-fusion.sh` is the arm that owns the count's MEANING and it
   still declines the LoRA shape (`readers=2 want=1`, `readers=3 want=2`) and fires without an adapter.

Record: `WORKLOG.md` 261211.022; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §57; `scripts/gate-lora-fusion.sh`,
`scripts/gate-prefill-logits.sh` (0.000000 / 100.000 %); `patches/README.md` blocks `0011`/`0016`.

## r493 (2026-12-12, contributor PR #484) -- the Windows WDDM single-GPU MoE expert cache: a pinned host allocation's ceiling is `AvailableForReservation`, not `MemAvailable`, and the figure the census printed for it was a WRAPPED sum

1. **The Windows pinned ceiling has a real, queryable figure, and it took a `D3DKMTQueryVideoMemoryInfo` call to
   get it.**  `D3DKMT_QUERYSTATISTICS_SEGMENT` is not one: on WDDM 3.x the implicit system-memory aperture segment
   (`SegType == SYSMEM`, where `hipHostMalloc` actually lands) reports `CommitLimit == ~0ULL`, so summing the
   aperture `CommitLimit`s wrapped unsigned 64-bit arithmetic by −1 byte and left `~100 %` of physical RAM (measured:
   `seg[1] 8190 + seg[2] 56710` MiB on a 64 GiB box; `68 883 MiB > TotalPhys` on an Intel iGPU).  The figure the
   pinned tier is charged against is the NON_LOCAL segment group's **`AvailableForReservation`** (24 002 MiB on that
   box, with a 47 748 MiB budget), and it moves byte-for-byte with every `hipHostMalloc`/`hipHostFree`.  A sentinel
   guard on the new figures is the same rule one layer down: `~0ULL` from the driver means "unknown", never a number.
2. **On WDDM a pinned allocation past that reservation does not fail cleanly, so the latch is not the guard.**  The
   delivery's mechanism-independent guard is "the first refused `cudaHostAlloc` latches the pinned tier off"
   (r227/r233); on Windows ROCm `hipHostMalloc(portable|mapped)` instead **stalls ~19 s and trips a GPU TDR**
   (`hipErrorLaunchFailure`, `current device: -1`), poisoning the context before any refusal reaches the latch.  The
   reporter's knife-edge sweep (a cap-vs-peak sweep at `GGML_CUDA_SLAB=0`) passed at **22.15 GiB** of shared use and
   TDR'd at **22.26 GiB**, i.e. the cliff is `AvailableForReservation − ~1.85 GiB` of ROCm pinned caches/ring, and
   it is sharp: 50 % of `MemAvailable` passed, 52 % crashed.  So the auto-sized pool is now capped on Windows HIP at
   `MOE_HOST_POOL_WIN32_SHM_PCT` (70 %) of `(AvailableForReservation − shared use)` — 70 % is a **measured margin**,
   not an optimum: at the reporter's own overhead (~1.95 GiB beyond the pool) it leaves ~4.1 GiB below the cliff
   where 85 % would leave ~0.4 GiB.  An explicit budget stays honoured in full (r278's rule) and only WARNs.
3. **The slab's Windows default is a platform fact, and defaulting it off costs nothing else.**  Arming the
   movable-boundary slab on Windows HIP access-violates inside `amdhip64_7.dll` (`hipMemSetAccess() + 0x3F`,
   `0xC0000005`, 11.8 s into a host-offloaded load).  `GGML_CUDA_SLAB` therefore defaults to 0 on Windows HIP.
   *(Corrected 2026-12-13 by r506 item 1: the crashing descriptor is the **non-owner (peer)** one -- the owner grant
   succeeds, which is why a 1-GPU Windows run never hit this and why the crash needs two or more Windows devices in
   the grant loop.  A single-arch box like the one that produced that number would still have listed the peer, so the
   default is unchanged; the scope of the fault is now named.)*  The
   scope is exactly the failing configuration because `g_slab_armed` is set **only** from
   `ggml_backend_cuda_device_moe_cache_preflight` -- a dense model and the GTT tier never arm it -- so no other
   Windows run loses the slab, and `GGML_CUDA_SLAB=1` still overrides for a future driver.
4. **A `#ifdef _WIN32`-only change is PROVED neutral here with the preprocessor, and the compile is the
   contributor's.**  Both passes (`clang -E` and `+ -Xclang -fcuda-is-device`) are byte-equal on all three TUs; the
   only difference that reaches the compiler is `__LINE__` (1756 → 1758, one `ggml_abort`).  A Linux gate, text hash
   or `test-backend-ops` arm cannot see this class at all, so none was quoted as evidence (the r479 instrument and
   evidence model, repeated deliberately); the Windows behavioural arms are the reporter's, recorded as theirs.

Record: `WORKLOG.md` 261212.001; `archive/work/win32-wddm-moe-cache-defaults-r493/` (SUBMISSION + RESOLUTION);
`patches/README.md` blocks `0001`/`0007`/`0008`; `ENVIRONMENT.md` §1.2.1, `DIAGNOSTIC.md` §1.3.

## r494 (2026-12-12, contributor PR #486 promoted; the maintainer's default-on decision) — the f16 routed-expert GEMM is the default because it is *more* accurate, not in spite of it; a tile/J selection change is bit-identical when it reorders nothing, and a value-neutral fusion needs a counter rather than a text arm

1. **"Value-changing" is a question about DIRECTION, and this one answers better.**  `GGML_CUDA_MOE_KQ_F16` was opt-in for
   one reason: no gate measured it, and the rule is that an ungated path is not shipped on.  The direction was never
   measured, and it is the direction that decides: the f16 kernel dequantizes each Q4_K / Q5_K / Q6_K value into f16 and
   accumulates in f32, with no integer per-sub-block scaling, so its product is closer to the f32 reference than MMQ's
   int8 dot product.  Measured on Qwen4-35B-A3B UD-Q4_K_XL (wikitext, 40 x 512, gfx1201, 2 devices): **PPL 6.4835**
   (`MOE_KQ_F16` on) against **6.5028** (off).  The delta (0.019) sits inside that point's ±0.17 standard error, so the
   honest statement is *"not worse, and closer to f32 by construction"* — but it rules out the hypothesis that the
   speedup is bought with fidelity, which is the only thing that would have blocked the flip.  The gate that now owns it
   is `gate-prefill-logits.sh --ab "GGML_CUDA_MOE_KQ_F16=0"` on a point that reaches the routed GEMM: two configurable
   arms of the same tree, judged by KLD, never by a text hash.
2. **A tile-size or J-width change is bit-identical only when it reorders nothing, and here that is checkable by
   reading.**  `mmb_f32split_kernel` accumulates over K in a fixed order (`k0` ascending in steps of 32, then `kk` 0/16)
   and its template parameters only choose which output rows/columns each block covers, so `<64,32,16,16>`,
   `<64,64,16,32>` and `<128,128,32,64>` are three grids over one arithmetic.  MMQ's `J` is a column tile; the K
   reduction lives inside the kernel.  So the two heuristics are value-neutral **by construction**, and the measurement
   confirms rather than establishes it: 0.000000 KLD / 100.000 % top-p on the 35B point, and one greedy text at every
   arm.  This is the distinction to keep: `GREEDY-PURITY.md` §121's routing change was value-changing because it handed
   the GEMM to a different library, not because it changed a tile number.
3. **A fused kernel that is value-neutral has no oracle in the text, so it must count itself.**  The triple fusion
   `{MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU}` reproduces the unfused chain byte for byte (it uses
   `ggml_cuda_op_silu_single`'s own `x / (1.0f + expf(-x))` and multiplies in the same order, and a division cannot be
   contracted into a fma), which means an arm that silently declined it reads *identical* output.  The submission had no
   census for it; the re-cut adds `f16_glu` to the `MOE_KQ_CENSUS` line, and that counter is the only evidence a gate
   can quote.  A default-on kernel with no non-vacuity oracle is not gate-able, and this is the second time the rule has
   paid (the first was the `mmq_j` / `mmq_in_place` columns of the same line).
4. **A cross-block patch belongs in the last block that touches each file, and the rebase says so loudly.**  PR #486's
   four patches span seven files whose last touchers are five different blocks (`0006` `0012` `0014` `0016`).  Folding
   them into the *feature* blocks (`0006`/`0007`/`0010`) was the first plan and it does not apply: the fused-GLU call
   site sits on the r491 `moe_cache_fusion_serve(op, src0, gate, ids, ...)` shape, which does not exist at rung `0006`,
   so the fold would drag later-block infrastructure backwards down the ladder — a closure violation, and an
   unbuildable rung.  The applied mapping is the repo's own recorded rule (`patches/README.md`, the r445/r450 fold): the
   last block that touches the file.  Re-cut by `git commit --fixup` + `rebase --autosquash`, it applied with one
   conflict, in `mmq.cu`, exactly where the two rules disagree.
5. **A default flip owes the *decode* arms too, not only the prefill gate.**  The f16 kernel serves the routed
   `MUL_MAT_ID` at verify width as well as at prefill width, so the flip moves the speculative verify batch's routed
   GEMM: the four-axis MTP protocol and `llama-batched-bench -npl 1,4,8` are owed beside `gate-prefill-logits.sh`, and
   the decode rate itself must be shown flat (measured: 77.40 -> 77.15 t/s, inside the arm's own noise).

Record: `WORKLOG.md` 261212.003; `benchmarks/r494-moe-kq-f16-and-prefill-tiles.md`; `patches/README.md` blocks
`0006`/`0012`/`0016` (261212.002 amendment); `DIAGNOSTIC.md` §53, `ENVIRONMENT.md` §53; `CONTRIBUTORS.md` (PR #486).

## r495 (2026-12-12, PR #484's review fold-in checks, reported by @zhq445078388; release r495) — a WARN that explains what a switch costs cannot sit behind that switch, and a `git am` whitespace warning is a delivery fact to fix rather than noise to ignore

1. **An early return on the switch a diagnostic is ABOUT makes the diagnostic unreachable, and no gate can see it.**
   r493 added two WARNs to the `MOE_HOST_POOL_RAM_PCT` machinery: one in `pool_ram_cap_locked()` (the ceiling switch
   also disables the Windows WDDM non-local reservation cap, whose failure mode is a TDR and not a refused allocation)
   and one for an explicit budget above `AvailableForReservation`.  Both live **downstream** of
   `pool_clamp_slots_to_ram()`'s `if (g_pool_ram_pct <= 0 || slots <= 0 || host_bytes == 0) return slots;`, so the one
   value they exist to warn about — `RAM_PCT=0` — returned before reaching either.  The reporter walked straight into
   it: `MOE_HOST_POOL_RAM_PCT=0` sized the pinned pool uncapped (365/512 slots, 71.3 %) and tripped a GPU TDR in
   `cuda_h2d_gbps` **with no WARN printed**.  The rule is the general one: a diagnostic's guard is the condition it
   reports on, never a filter over it — gate the early return on "nothing to do" (here `slots <= 0 || host_bytes == 0`)
   and let the callee answer 0 for the disabled case, which is what `pool_ram_cap_locked()` already does.  A
   `WARN`/`INFO` is invisible to every text hash, op matrix and KLD point in this repo, so the only instruments for
   this class are reading the trace and a `-lv 4` census on the arm the WARN is about.
2. **A platform-only *behavioural* delta can still be reached from platform-neutral code, so the r479 preprocessor
   instrument does not apply — the neutrality proof is the Linux arm.**  The edit is two conditions and a comment in
   shared code; everything it changes is inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`.  `clang -E` equality
   would therefore fail by design (the token stream DID change), and the honest proof is the opposite one: the Linux
   build must be unmoved, measured — same-seed greedy text identical on a host-expert pool arm with the ceiling on
   **and** off (`4ac3a523160f` in four runs, two builds), the `-lv 4` RESOLVED-layout line identical, and no new line
   emitted with `RAM_PCT=0` (the callee returns 0 before it measures, exactly as the early return did).
3. **`git am`'s `new blank line at EOF` is a defect to fix at the rung that introduced it, not apply noise.**  Seven
   warnings were printed by every apply of the r494 set (they predate this re-cut), and six of the lines survived to
   the tip — `src/llama-model.cpp` carried **four** trailing blank lines from rung `0012`.  The fix is per-rung because
   the warning is per-rung: each rung's version of an affected file is its previous content with the trailing blank
   lines removed, and where a blank was doing duty as the SEAM between two blocks' content the later block's added
   block starts with it instead — so the tip tree moves only by the six deleted lines while every later rung keeps its
   shape (verified per file and per rung, `git diff` of the two tip trees = those three files).  An
   intermediate-rung-only warning is still worth fixing, because the apply log is the first thing a consumer sees and a
   warning nobody has read for a hundred releases is one nobody reads on the day it means something.

Record: `WORKLOG.md` 261212.005; `patches/README.md` blocks `0008`/`0012` (261212.005 amendment);
`ENVIRONMENT.md` §1.2.1.

## r496 — the cuBLAS handle's device memory is paid once per CONTEXT, and the delivery can bound 49 of its 97 MiB

1. **Fact.**  A cuBLAS handle's first GEMM allocates, in that CUDA context and for the life of it: `32 MiB` inside
   `librocblas` (rocBLAS's own device memory), `25 + 8 MiB` inside `libhipblaslt`, and `32 MiB` for llama.cpp's own
   `cublasSetWorkspace` buffer -- **97 MiB per context**, measured on gfx1201 with
   `wip/vram-headroom-audit/hipalloc-trace.so` in issue #485's shape (a BF16 mmproj + Qwen4-35B-A3B IQ3_XXS, one
   card).  A multimodal run has **two** contexts (the mtmd clip context and the text context), so it paid 180 MiB
   (110 + 70) at the first GEMM of each.  r496 bounds the two the delivery owns -- `GGML_CUDA_CUBLAS_WS_MIB` and
   `ROCBLAS_DEVICE_MEMORY_SIZE` via `GGML_CUDA_ROCBLAS_DEVMEM_MIB`, both 8 MiB by default -- to **49 MiB per
   context**: 132 MiB for the pair, i.e. **48 MiB** back, on gfx1201 and identically on gfx1151 (43.1 + 32.1 = 75.2
   -> 19.1 + 8.1 = 27.2, the same 48).  The two bounds are `=0`-killable and the pre-r496 values are one variable
   away in both directions (`DIAGNOSTIC.md` §58).
2. **Rule: this cost scales with the DEVICE COUNT, not with the batch.**  The handle and its workspace are per
   `(context, device, stream)`; on a `-sm tensor` or `-sm layer` split every device a GEMM lands on creates its own.
   So the pre-r496 194 MiB is 194 per device that reaches cuBLAS (a two-card split paid 388), and a residency fix
   must be judged per device.  It is also why a *text-only* run can be free of it entirely: a Qwen4-35B-A3B
   Q8_0/IQ3_XXS text arm reaches cuBLAS **zero** times (logged with `GGML_CUDA_CUBLAS_MEM_LOG=1`), so the library is
   only loaded when a vision tower, a declined weight type, or a width-gated route reaches it.
3. **Rule: `ROCBLAS_DEVICE_MEMORY_SIZE` is read at handle CREATION, so exporting it from the backend's init bounds
   every context of the process without an API call.**  Verified by the interposer: the `librocblas` allocation goes
   32 -> 8 MiB with the variable set either way (delivery-set or shell-set), and a value the user exported wins
   (overwrite = 0).  This is the version- and ABI-free form of `rocblas_set_device_memory_size`, which
   `wip/vram-headroom-audit` F2 named as the programmatic alternative.
4. **A workspace-size change is a NUMERICS question, not only a memory one -- so it is measured, not argued.**
   Shrinking `cublasSetWorkspace` from 32 to 8 MiB can select a different (non-split-K) Tensile kernel on a ROCm line
   whose heuristics want scratch.  On ROCm 10.2 it does not: the prefill-logit point that reaches the RDNA4 dense
   `Q4_K`/`Q6_K` hipBLASLt route (`--ub 2048`, Qwen4-35B-A3B UD-Q4_K_XL, r483's route) reads mean KLD
   **0.000000 / same-top-p 100.000 %** between the 32/32 and 8/8 arms -- bit-identical logits, so the same kernels ran
   -- the multimodal greedy text is identical in all three arms on both boxes, and the cublas-heavy vision encode time
   is flat (396 vs 398 ms on gfx1201, 162 vs 161 ms on gfx1151).  On another line, re-measure before trusting it.
5. **Refuted as a memory fix: routing the vision tower's bf16 GEMMs to MMB.**  The mmproj FFN is the shape that
   reaches cuBLAS (4304-wide, `T` = the whole image), which is what pulled the libraries in for issue #485, so
   `GGML_CUDA_MMB_BF16_DENSE=1` looks like the fix that removes all 97 MiB.  Measured on the same arm it removes the
   library cost **and raises the peak by 869 MiB** (13994 -> 14863 MiB): the bf16-only output marks and the activation
   cache cost far more than the libraries do on a live-tensor-heavy graph.  Do not "fix" residency by moving a shape
   onto MMB; measure the peak, not the library line.
6. **An APU is unaffected structurally and gains the same 48 MiB.**  gfx1151 reads `slab=0 mapped=0.0
   outside_max=0.0` in both arms -- the GTT path never enters the slab/pool machinery, and these are plain
   `hipMalloc`s in the cublas path -- while the context-exit `free` moves by exactly the saving (64315.9 -> 64363.9
   MiB).  A residency change owes a halo arm for exactly this reason.

Record: `WORKLOG.md` 261212.007; `patches/README.md` block `0001` (261212.007); `ENVIRONMENT.md` §58;
`DIAGNOSTIC.md` §58; gate `scripts/gate-cublas-residency.sh` (gate 66); `benchmarks/` has no entry (the numbers are
the gate's own, repeated above).

## r497 (2026-12-12, `TODO` #387 retired) -- the stage-vs-gather crossover is a property of the staging FORM, and a byte RATIO cannot decide a tier where both transports move the same set

1. **A measured ratio only discriminates when the two volumes differ.**  The r375 rule stages when
   `fill bytes <= 2.0 x gather's counted read`.  On a `-sm tensor` split that ratio is **1.10x-1.35x at every
   coverage** -- a staged fill moves `(host - covered)` per ubatch and the device gather, at prefill width, routes
   through essentially the same set -- so the rule cannot reach its gather band and staged until the arena held the
   whole host set.  Measured on the r496 tree (2 cards, 89k prompt, `-ub 8192`, steady-state per ubatch): staging wins
   at 60 % coverage (73.5 µs/token, +3.0 %) and the gather wins at 70/80/90 % (55/37/19 µs, +0.8/+4.5/+8.7 %), i.e. the
   shipped default paid **4-9 %** in the band where the gather is better.  Rule: a byte comparison needs the two
   sides to be *different quantities*; when they are the same set measured twice, the tie-break must come from a
   model with a calibrated crossover, not from the ratio.
2. **The crossover belongs to the staging mechanism, not to the box, and the figure that transfers across quant
   sizes is fill BYTES per token over the link rate.**  The Meta backend's `stage_input` form has no fill-ahead (its
   drain consumes every pending entry at the next `graph_compute`, so a scheduler-level prefetch would serialize) and
   pays one extra device-to-device copy, so its fill hides less well than the slot form's (which primes `pipe_n_buf`
   fills before the first split and consumes in place): measured **62/67/70 µs/token** on host sets of 40.9 / 28.7 /
   19.9 GiB, against the slot form's 38.  Expressed in µs/token the crossing is quant- and residency-independent, so a
   *smaller* host set crosses at a *higher* coverage -- the Q4_K_XL at ~28 % where the 40.9 GiB set needs ~70 %.
   Coverage percentages are not transferable; do not calibrate a transport on them (`benchmarks/2026-12-12-stage-select-per-form.md`).
3. **A band boundary must not be cheaper to satisfy than the thing it replaced.**  The one-device tier measures ratios
   of 0.13x-0.72x and staging is +12.6 %/+18.7 % there at 56 %/45 % coverage -- where the exposure test alone (34 µs
   against 38) would gather.  So the measured ratio keeps its own domain (`<= 1.0` stages, `> GGML_SCHED_STAGE_FILL_RATIO`
   gathers) and the exposure only decides inside the band; replacing the ratio with it outright would regress the
   delivered one-device arms.
4. **A mixed pair's link is the SLOWEST child, and that is the right model.**  `ggml_backend_meta_stage_h2d_gbps()`
   returns the minimum over the children because every staged chunk must land before its split's consumer; measured on
   a x16 + x4 pair the selector reads 14.4 GB/s (the x4 card) and staging wins **+14.4 %** at 39.8 % coverage, so the
   form threshold needs no per-device term.  **The r381 fill-rate FLOOR was not covered by that rule** until r500: its
   verdict was latched per PROCESS (`g_transport_fill_verdict`, first device to ask wins), so in the mixed run the fill
   check printed for device 0 only and a pair whose slow card is below the floor still carved.  r500 makes the verdict
   per device with a decline that wins process-wide (see the r500 entry below).
5. **The exposure is "ceiling µs", so it embeds the box's fill:ceiling ratio.**  38/66 divide by the 512 MiB link
   calibration, while the fill's own rate at one DMA's granularity is lower (~0.64 of the ceiling here, measured
   18.4/28.6).  A latency-heavy box (a card behind a chipset: ceiling 12.5, fill 7.9) crosses at a proportionally
   lower metric value; the class's guard is r381's floor (below 10 GB/s fill nothing is carved) and both constants stay
   tunable.  State the ratio beside the constant whenever a threshold is quoted.
6. **The pipeline's depth counts SPLITS, and a host MoE layer is three of them.**  `pipe_host[]` holds one entry per
   stageable split (gate/up/down are separate splits: 206-231 MiB each, down 225-450 MiB on the field shape), each
   buffer is sized from the graph's largest single set (450 MiB -> region 1350 MiB at depth 3) and filled with ONE
   split.  Depth 3 therefore lands flush on a layer boundary -- the design's "compute layer L while L+1 and L+2
   stream in" needs `splits_per_layer + 1` (4 on this shape) or a layer-granular fill, and `GGML_SCHED_PIPE_MAX_BUFS`
   is 4 with the env clamped to 0..3, so that lead is not expressible today.  A deeper lead hides more of the fill
   and would move these crossovers UP: re-measure before pairing a depth change with a threshold.

Record: `WORKLOG.md` 261212.010; `patches/README.md` block `0012` (261212.010); `TODO` #387 retired;
`benchmarks/2026-12-12-stage-select-per-form.md`; gates `gate-stage-keepup.sh`, `gate-host-pool.sh`,
`gate-prefill-logits.sh` on tree `a72fbbff9`.

## r498 (2026-12-12, `TODO` #395 retired) — one destination is a property of the CODE, not of a switch: the non-split shape is region 0 of the packed set, and a census (not an argument) is what decides whether a backend arm still has a caller

`TODO` #395 scheduled the deletion of the batched state copy's single-region destination one release after r379 flipped the default; r380-r497 have run it, and r498 removes it together with `LLAMA_STATE_STAGE_PER_DEVICE`.

1. **The shapes the single region existed for do not need it.**  A non-split output device (one GPU; `-sm layer`, where `dev_output()` is not the Meta device) takes the SAME machinery: `state_stage_dev_begin` builds one `n_rows == 1` slice per window, the region is on the output device's own pinned host type, the group/event plan is unchanged, and the issued copy is the one whole-window 1-D read/write the deleted branch issued.  Measured (`gate-state-pipe.sh`, 1 GPU, 35B-A3B UD-Q4_K_M): `state stage: not a split, 1 region, 80 whole-window piece(s)`, `one-row 80 + tight 0 + strided 0`, **0 `d2h:` lines** (a one-row piece takes the plain whole-tensor read), 5/5 restored cycles byte-identical, **0.98x** the synchronous arm.  So "one destination per split, one per non-split" was two code paths for one behaviour.
2. **A decline lands on a path that already existed.**  A flush that cannot use the packed set (plan missing or not adding up, a window the split cannot read, an allocation failure, no host buffer type -- i.e. a CPU-only context) now falls to the per-tensor `ggml_backend_tensor_get_n` / `set_n` path, which is what `LLAMA_STATE_ASYNC=0` and the `LLAMA_STATE_ASYNC_MAX_MIB` cap always used.  It is not new code and it is not slower on the shapes that reach it: r379 measured the per-tensor path at 84.6/88.3/77.4 ms for a 566 MiB state (~7.5 GiB/s).
3. **`ggml_cuda_rows_to_host`'s arms keep callers, and the caller is not the state path** (this was the row's open question).  With the state destination packed, the state flush issues **480 `arm=tight` and 0 `arm=per-row`** on the 2-device split arm and no `d2h:` line on a non-split flush; `per-row` is live because the speculator's verify batch reads `result_output` as a multi-row async get (`d2h: dev N 'result_output' arm=per-row 496640 B x 2-4 rows, pitches 496640/993280`, **130 reads per gate arm** on 35B-A3B + DFlash2), and `staged` is what the SYNCHRONOUS arms use (120 `arm=staged`, the per-tensor 2-D getter route and the KV region helper).  Neither arm may be deleted on the strength of a state-path census — a lesson r379-wip recorded and this deletion re-used.
4. **A 2.1 GiB state at 58 691 tokens takes the batched path byte-identically, on both builds.**  27B Q8_0 dense, 3 devices `-sm tensor`, `-c 61440`, q8_0 KV, `--cache-ram`, five requests (cold prefill, a cache-prefix extension = restore, a displacing prompt, then the first two re-sent = two more restores), with `LLAMA_STATE_ASYNC_MAX_MIB=16384`: save **2 100.9 MiB in 196.85 ms (12.4 GiB/s)**, restore 155.76 ms, 128 pieces in 8 groups over 3 regions; the text is the r497 build's **and** the per-tensor arm's, request for request (`aff06ada6a66` / `4cae59542b3e` / `a0dfa9a72f0a` / `aff06ada6a66` / `4cae59542b3e`), and the 960-char answer names all twelve wikitext articles.  So a state-copy destination is `GREEDY-PURITY.md`-neutral at the largest size a release ships, not only at the 62-165 MiB sizes the gate's own arms use.
5. **The deletion is graded against the SYNCHRONOUS arm, because the control it replaced is gone.**  `gate-state-pipe.sh` (f) used to require `LLAMA_STATE_STAGE_PER_DEVICE=0` to reproduce the previous release's slow shape; the post-deletion control is the arm SET (2-device split, `-sm layer`, 1 device — every shape the packed path must not decline) graded on the gate's existing synchronous bound: measured **0.38x** canonical (was 0.36x at r497), **0.43x** with `KV_WINDOW=4096`, and `-sm layer` 1.01-1.28x.  A gate that loses its kill switch must move the claim to the reference the switch was only ever a proxy for.

Record: `WORKLOG.md` 261212.014; `patches/README.md` block `0012` (261212.014 amendment); `DIAGNOSTIC.md` §4 (the `LLAMA_STATE_TIMING` census, the switch's row deleted); `ENVIRONMENT.md` §4; gates `gate-state-pipe.sh` (split / `KV_WINDOW` / `-sm layer` / 1 GPU / DFlash2 census), `gate-ckpt-reuse.sh` on the old and the new build, `gate-prefill-logits.sh` **0.000000 / 100.000 %** on tree `f107e8af2`, `tests/test-llama-context` (`cp_d`/`cp_d_s`, 2-device `-sm tensor`) and `tests/test-backend-meta-plan` (26/26).

## r499 (2026-12-12, `TODO` #382 retired) -- the prompt's input spans are what keeps a special-token string text; a per-PART tokenize across separate calls cannot (a tokenizer call is not a fragment), and the census was not measuring the prompt the model read

r357 shipped the tool-text protection as a workaround: wrap each protected string in two noncharacter marks before the
template, then re-tokenize the marked regions by hand (`archive/work/tool-text/`).  #382 parked the real fix -- the
renderer already carries `common_chat_prompt_part::is_input` and nothing consumed it -- and r499 takes it.

1. **A span, not a fourth `parse_special` state, and not a per-part `tokenize` call.**  `parse_special = false` skips
   only CONTROL / UNKNOWN and still matches USER_DEFINED (`tokenizer_st_partition`), so "turn special tokens off" does
   not exist today.  The obvious fix -- call `tokenize()` once per `is_input` part -- is WRONG for every vocab with
   `add_space_prefix`: each call re-runs the SPM/Gemma4 prefix logic and inserts a space the client never sent.  So the
   suppression is a set of byte spans passed INTO the one call (`llama_tokenize_text_spans`, block `0012`), where the
   tokenizer already splits at special tokens and already carries `prepend_space` across those fragments.  A match that
   overlaps a span is skipped and the search resumes past it, so the characters are untouched and only what becomes a
   token changes.  Measured on a `gemma4` vocab (not byte-level BPE) with a `<mask>` in user text (`LSTRIP`): the
   span arm keeps the `/apply-template` text byte-identical at the template's own 7 special tokens, while the
   switch-off arm reads 9 and its `LSTRIP` drops the whitespace before each one out of the token stream (37 prompt
   tokens with the spans, 35 without) -- the class r357 had to break with a space, i.e. by altering the text.
2. **The census can describe a prompt the model never read, and nothing in the old gate could see it.**  On a server
   with an mmproj, `handle_completions_impl` took the mtmd branch FIRST (`chat_session.has_template()`), which
   re-tokenized the session's prompt string and ignored the token array `oaicompat_chat_params_parse` had produced.  So
   a TEXT-ONLY request on a vision server ran the *unprotected* prompt: measured on the r498 build with the r357 marks,
   the census reported 383 tokens and `/apply-template` reported the protected text, while the model actually received
   **390** (stock: 360) -- the forged strings as real tokens *plus* the mark characters as text, i.e. worse than the
   kill switch.  Both of the gate's oracles were computed inside the parse function, so both were green.  The fix is
   one condition (`prompt.is_array()` takes the generic path) plus the instrument that would have found it:
   `usage.prompt_tokens` must equal the census's `prompt_tokens` (gate 43 arm 4) -- an oracle that reads what the
   MODEL was given, not what the parse function decided.
3. **`is_input` is not role-scoped, so user and system text is covered for free** -- and that is the intended
   strengthening, not a side effect: a client that returns tool output in a `user` message, an environment dump, a
   sub-agent summary.  Measured (gate 43): a forged turn in a `user` message keeps the template's own 10 special tokens
   instead of 15, and the text the model reads is byte-identical.  `TODO` #383 is amended accordingly; the remaining
   limits are meaning-level injection (unchanged, no tokenizer can stop it), the realtime endpoint, and a request that
   carries media (the prompt must stay a string for mtmd, so it keeps the space fallback).
4. **The marks' defensive cost disappears with the marks.**  r357 had to strip a client's copy of U+FDD0/U+FDD1 from
   every message and tool, so `LLAMA_SERVER_TOOL_TEXT=0` was the only arm whose request was byte-identical to stock.
   With no mark space to defend, the default arm no longer rewrites anything: the client's noncharacters survive in
   both arms (gate 43 arm 7), the prompt string is stock for every request, and the second template render -- the +1 ms
   `/apply-template` cost and the `tool_text_marks_intact` intactness heuristic with it -- is gone.  The fallback
   survives for the two paths the spans cannot reach (media, the legacy `--jinja`-off route) and is still keyed on the
   REQUEST's media, never on the server's mmproj capability.
5. **`--special` no longer changes assistant text.**  r357 left an assistant's USER_DEFINED strings alone (a real
   generated `<tool_response>` echoed back should round-trip) and, with `--special`, its CONTROL ones too.  The spans
   are uniform -- the request body's characters are text -- so an echoed control-token string is now text pieces under
   `--special` as well.  The characters are identical; the token ids are not, so a prompt cache stops matching that
   tail.  That is the price of the uniform rule, and it is the rule #382 asked for.

Record: `WORKLOG.md` 261212.015; `patches/README.md` block `0016` (261212.015 amendment) and block `0012` (the
tokenizer); `DIAGNOSTIC.md` §26 / `ENVIRONMENT.md` §26; `MANIFESTS.md` gate 43; gate `gate-tool-text.sh` on tree
`b195df052` (**56/56 PASS, 0 skipped**); `TODO` #382 retired.

## r500 (2026-12-12, `TODO` #471 retired) — a per-LINK measurement that is spent on a process-wide decision must be taken over the SLOWEST child, and "the first device to ask" is an enumeration order, not a rule

1. **One latch answered for every card, and the answer was whichever card enumerated first.**  `slab_transport_fill_keepup()`
   kept its verdict in one `static int g_transport_fill_verdict` and returned early once set, so on a mixed-link pair
   the first device to ask answered for both and the second was **never probed** — while the region, the slots and
   the fill are per DEVICE, and every other pair-wide answer in this transport is already the minimum over the
   children (`ggml_backend_meta_stage_h2d_gbps()` returns the min link, `ggml_backend_meta_device_slab_stage_slots()`
   the min depth).  Measured on this box (r499 tree, x16 card `0` + M.2 x4 card `1`, floor raised between them with
   `GGML_SCHED_STAGE_FILL_GBPS=15`): the PAIR printed **one** fill check (device 0, **19.8 GB/s**, "at or above it")
   and carved `transport_req=1.32 GiB` on **both** devices, while card 1 **alone** at the same floor read
   **11.4 GB/s** -> `BELOW it` -> `transport_req=0.00 GiB`.  The same card, the same floor, two different answers:
   the defect was the latch, not the measurement.  Rule: a measurement of a LINK may only be memoised per link, and
   an answer that is spent process-wide must be the slowest child's (a split's consumer waits for all of them).
2. **The fix is a per-device memo plus a decline that WINS process-wide, and it needs no per-device region request.**
   `g_transport_fill_memo` holds `verdict[device]` (`-1` unknown) and a sticky `declined`; a KEEP latches only for the
   card that measured it, a DECLINE latches for the process.  The carve answer is still asked once (`g_transport_zero_carve`,
   because it takes the expert cache's mutex), so the latch gained one ESCALATION branch: a later device's decline flips
   the latched carve to 1.  Every preflight runs at model load before any slab exists, so the escalation lands before a
   carve is taken and the region request stays the one process-wide value it always was — the minimum across the
   devices that kept, which a decline pins to zero.  So `ggml_cuda_slab_set_stage_region()` did **not** need a device
   argument: with a decline winning there is no mixed carve/no-carve outcome left to express.  Measured after the fix:
   the pair reads `BELOW it` (device 1 probed at 11.4 GB/s), `transport_req=0.00 GiB` on **both**, in **both**
   enumeration orders (`HIP_VISIBLE_DEVICES=0,1` and `1,0`), and on the original `-sm tensor` shape (20.0 / 12.0 ->
   0.00 / 0.00); the fast card ALONE at that floor still carves 1.32 GiB, and the pair at the shipping floor of 10
   (25.0 / 13.8) still carves on both — the default's own arms are untouched by construction.
3. **A gate whose only decline arm forces EVERY device to decline cannot see this class.**  `gate-stage-keepup.sh`
   arm B raises the floor to 999, so every device agrees and the latch never has to disagree with itself; the
   missing arm was two cards with different fills and a floor between them.  Section F now measures each card alone,
   derives the floor from the two numbers (so it is reachable on any pair instead of hard-coding this box's
   ~19/~11.4), and asserts the pair reads `transport_req=0.00` on every device with `BELOW it` printed — plus three
   non-vacuity checks: the same pair at `GGML_SCHED_STAGE_FILL_GBPS=1` carves on both, the fast card alone carves at
   the derived floor, and the slow card alone declines.  On a homogeneous pair (fills within `MIX_MIN_DIFF` percent)
   the section SKIPS with the number; it never passes vacuously.  The pre-fix build FAILS exactly the two
   defect assertions and passes all three controls, which is what makes the arm evidence rather than decoration.

Record: `WORKLOG.md` 261212.016; `patches/README.md` block `0012` (261212.016 amendment); `MANIFESTS.md` gate 10;
`scripts/gate-stage-keepup.sh` section F; gates `gate-stage-keepup.sh` (A-F on the fast card, A-D on the slow card),
`gate-host-pool.sh`, `gate-prefill-logits.sh`, gate 47 + `gate-mixed-kv.sh` on the re-cut optional tree;
`TODO` #471 retired.

## r501 (2026-12-12, `TODO` #388 retired) — a staged slot is consumed where the consumer READS, and a lifecycle guard must outlive the launches it protects

1. **The Meta drain and its guard were scoped inside `needs_rebuild`, i.e. they ended before the child graphs were
   launched.**  `ggml_backend_meta_graph_compute` builds the per-device subgraphs in `if (needs_rebuild) { … }`, and
   the `stage_input` drain plus `ggml_backend_meta_stage_guard` were inside that block, which closes ~380 lines
   before the subgraph launch loop.  Consequences, both measured: (a) a graph the scheduler REUSED (same `uid`,
   `copy_inputs` still staging) was never drained — benign for a static host weight, but the slot's bytes are only
   guaranteed for the pass that staged them; (b) the guard restored `simple_tensor->data` (and would have dropped any
   cache view) **before** the consumer ran, so the consumer always read the never-filled split input.  That — not the
   expert cache — is why every in-place attempt on this form produced `3333…`/`////` (`wip/tensor-split-stage-overlap/`
   2026-11-27, `DIAGNOSTIC.md`'s old `GGML_STAGE_META_REDIRECT` row).  Rule: a drain whose effect is a *pointer or a
   view the consumer must see* has to run immediately before the launches, and its guard has to die after them.
2. **In place on this form is a CACHE-side feature, and it is now correct by construction.**  A host-offloaded expert
   table's consumer does not read `simple_tensor->data`: it asks `moe_cache_get_table`, which answers with the arena
   or a remap.  So the transport registers the ring slot as an **identity view** of the table
   (`moe_cache_pass_view`, keyed on the tensor pointer the transport repoints as well as on the table) and the cache
   serves it *before* every other branch: at any width, in any residency state, and even for a table whose own fills
   failed.  The slot layout is the identity geometry by construction — `stage_input` compacts each device's whole
   slice with expert `e` at `e * expert_bytes` — and the hook declines (`-1`) a geometry it cannot express (a fused
   multi-range or padded slot), which the transport then drains exactly as before.  `GGML_STAGE_META_INPLACE=0`
   restores the drain; the blind-redirect arm reads the same text on every coverage measured here, because the cache
   declines these prefill-width ops on a discrete box — correctness must not rest on that decline.
3. **The drain copy was worth 1.5-2.9 %, and it did NOT set the form's crossover.**  Measured on 2 cards `-sm tensor`,
   Flash-Next IQ3_XXS, 89k prompt, `-ub 8192`, idle box, rotating ABBA (n=2-3, spread 0.0-0.2 %): in place against
   the drain **3063.6 vs 3017.3 (+1.53 %)** at 39.9 % coverage and **3198.4 vs 3108.3 (+2.90 %)** at 60.0 %; the
   in-place/gather curve reads +7.9 % / +2.1 % / -1.6 % / -5.1 % at 39.9 / 60.0 / 69.9 / 80.0 % coverage, whose linear
   crossover is **≈ 62.7 µs/token** against r497's 62-70 and the shipped 66.  So `GGML_SCHED_STAGE_EXPOSE_US_SPLIT`
   stays 66 and the form-calibrated rule keeps picking the winner at every measured point.  The fill-ahead half of
   `TODO` #388 stays closed: a fourth buffer is 0.0 % on this form (r497).
4. **Two numbers from this investigation were contaminated by a desktop session and are not results.**  The same
   arms taken with Firefox open read a staged 2436.8 t/s at 80 % coverage (gather 3443.1) against 3285.4 / 3452.2 on
   the idle box, and 3046 vs 3001 for in place/ drain at 40 % against 3063.6 / 3017.3.  AGENTS.md item 7 (a timing
   arm needs an idle box) applies to `llama-cli` prefill arms, not only to multi-slot server arms.

Record: `WORKLOG.md` 261212.017; `benchmarks/2026-12-12-meta-inplace-consume.md`; `patches/README.md` block `0012`
(261212.017 amendment); `DIAGNOSTIC.md` §2 (`GGML_STAGE_META_INPLACE`) and §31; `ENVIRONMENT.md` §31;
`scripts/gate-stage-keepup.sh` section G (it FAILS on the pre-r501 build and PASSES here); `TODO` #388 retired, the
campaign moved to `archive/work/tensor-split-stage-overlap/`.

## r502 (2026-12-12, `TODO` #390 retired) — a pair of schedulers holds ONE set of backends, so a cache-managed routed-expert tier cannot be served by it: the arena is per DEVICE, not per lane, and "partition the slots" was the wrong fix

The optional two-lane prefill artifact (`optional/two-lane-prefill/`, block `0100`) runs two prefill ubatches on
two schedulers and submits their splits alternately.  `ggml_backend_sched_graph_compute_async_pair` asserts
`sched_a->backends[i] == sched_b->backends[i]`, i.e. **the pair shares every backend object between its lanes**, and
anything that hangs off a backend is therefore shared too.

1. **The staging transport's slots are one such structure, and they are already handled.**  `stage_buffer` /
   `stage_upload` take a slot index and one backend owns slots `0..depth-1`, so a second lane cannot own slots
   beside the first; the pair therefore clears `sched->pipe_on` for both schedulers (one INFO line) and both lanes
   keep the gather / the plain whole-table upload.  That is why `TODO` #390's r369 "livelock" is gone: the livelock
   was the pipeline being on for the pair.
2. **The routed expert engine is the structure that cannot be shared, and it is not the stage slots.**  Its arena,
   the per-table expert -> slot maps, the in-place admission (`MOE_EXPERT_PREFILL_IN_PLACE`) and the take-over
   promises are per-DEVICE state with a host-side residency policy and no notion of a lane.  Two interleaved lanes
   both admit experts into ONE arena and both rewrite the ids a consumer reads.  The `TODO`'s re-entry recipe
   ("partition the staging slots per lane, depth <= 2 each, and make the ids readback lane-local") is therefore
   **incomplete**: staging is not what bites, and the arena cannot be partitioned -- a second one does not fit in
   VRAM beside a 74 %-residency arena (24 225 MiB of a 32 640 MiB host set on the measured shape).
3. **Measured with the refusal removed** (35B-A3B Q8_0, 3 x R9700 gfx1201, `-sm layer -ot
   'blk\.0\.attn_q\.weight=ROCm0'`, `MOE_EXPERT_HEATMAP=load` pinned, `llama-bench pp2048 -b 2048 -ub 2048 -r 3`,
   A B B A): device-resident experts **7240.1 / 7189.5 -> 8447.0 / 8379.6 t/s (+17.1 %)**; the host-expert tier
   (`-ncmoe 40`) **6907.3 / 6932.8 -> 6122.7 / 6107.4 t/s (-11.8 %)**, and the same arm **aborts**
   (`GGML_ASSERT(id >= 0 && id < n_expert)`, the scheduler's used-expert readback) with real `[gfxhub] page fault`
   entries in the kernel journal for that pid.  An unpinned residency prior is worse still (one arm read 961 t/s
   against 6907 single-lane and then faulted): the arena the lanes fight over is also the arena the heat map seeds.
   `llama-cli` on the same tier sometimes *completes* -- the tier is not reproducibly correct, so the refusal cannot
   rest on a shape that happens to survive.
4. **Upstream's `--moe-cache-mib` engine is the same class and had no guard until r502** (its slot map is a host
   weight the scheduler's `callback_copy` fills, per backend), so the arm gate now refuses
   `cparams.moe_cache_size > 0` beside `!model.moe_host_expert_bytes.empty()`, and the WARN names both
   (`host_experts = %d, moe_cache = %d`).  A refusal whose predicate is narrower than the mechanism it protects
   cannot see the next arm in.
5. **A GPU fault costs the box two things that are not obvious** (measured while establishing (3), `check-gpu-faults.sh`
   header): a `gpucore.<pid>.gpu` **60-72 GiB** in the process's CWD (`HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` turns
   the dump off and leaves the fault visible), and a KFD **VRAM leak of the dead process's whole allocation**
   (`VM memory stats ... non-zero when fini`, no KFD pid; recover with `sudo rocm-smi --gpureset -d <n>` each card).
6. **`-ts` on `-sm layer` is not inert on this tree**: `-sm layer -ts a,b,c` puts the whole model in ONE buffer on
   the first card (35B-A3B Q8_0: `allocating 34667.78 MiB on device 0`, load fails; the same model loads on 3 cards
   without `-ts`).  The reachable pair layout is `-sm layer -ot <pattern>` alone, and the artifact's older arms that
   quote `-ts 1,1,1` were recorded on a tree where it was ignored.

The invariant: **a shared backend is a shared cache**.  A feature that interleaves two lanes over one set of
backends owes an account of every backend-scoped structure it touches, and a tier whose state cannot be partitioned
is refused, not tuned.  `scripts/gate-two-lane-prefill.sh` (gate 67) pins the refusal, its `--self-test` proves the
gate can see the defect, and the reachable layout keeps its +17.1 %.

Record: `WORKLOG.md` 261212.018; `optional/two-lane-prefill/README.md` (*The r502 re-cut*); `MANIFESTS.md` gate 67;
`scripts/gate-two-lane-prefill.sh`; `TODO` #390 retired.

## r504 (2026-12-12, contributor PR #493) — at `n == 2` the `q8ce` wire needs ONE rounding and ONE transfer, and the wire's COST is only meaningful with the arm it was measured against

1. **Fact.**  `GGML_CUDA_ALLREDUCE=q8ce` ran the general n-rank phases at every rank count, so a 2-rank reduction
   paid two q8_0 roundings per element (phase 0 quantizes, phase 1b **re-quantizes** the reduced chunk) and two peer
   transfers.  The 2-rank single-exchange form quantizes each rank's contribution once, moves it in one peer transfer,
   and both ranks form `fp32(own + peer)` and inverse-Hadamard it into the output.  Measured here on the gate point
   (2 devices `0,2`, `-sm tensor`, 27B Q8_0, ctx 512 / 10 chunks, `ROCBLAS_USE_HIPBLASLT=0`): mean KLD against a
   `ce` base **0.000583 -> 0.000569**, same-top-p **98.196 -> 98.549 %**, pp2048 **2511 -> 2544 t/s** (+1.3 % over the
   form it replaces; `ce` itself reads 2446).  The patched wire reads **0.000564** against its own pre-change base —
   so the form is a real, *different* rounding, not a no-op — and `GGML_CUDA_AR_CE_SINGLE=0` reproduces the pre-change
   switch-off arm to the digit (`-0.000000` / 100.000 %), i.e. the switch keeps meaning *this form does not apply*.
2. **The wire is still BELOW the 98.0 % same-top-p floor in both forms**, so it stays a documented opt-in
   approximation and is never a default; the lossless bf16 chain is the reference.  A submission's own KLD delta is
   not evidence for a smaller delta here: the direction reproduced (+0.35 pp of top-p, matching the contributor's
   +0.31 pp) while their -9 % mean KLD did not (-2.4 % here), and the `-13/-21 %` speed claim is the WDDM peer round
   trip, not the arithmetic.
3. **The base ARM is part of the POINT.**  At the same shape `q8ce` reads **0.000583** against the DEFAULT chain,
   **0.000569** against `ce` and **0.000564** against its own pre-change self, because `auto` keeps the internal
   pipeline for decode-sized tensors.  A bare "q8ce reads X" is therefore not a measurement, and a base recorded with
   `--record` but without `--ab` silently records the DEFAULT arm (a first cut of `scripts/gate-q8ce-single.sh` did
   exactly that and made every q8ce base read 0.000583): name each base file for its own arm.
4. **A text hash cannot see a form swap inside a lossy wire.**  All four text arms here (default, `ce`, 3-rank
   `q8ce`, 2-rank `q8ce`) read the same greedy `sha256=d03d0bc727a8`, which is why the gate's oracle is the KLD
   point against pre-change bases, and the `-lv 4` form line is the non-vacuity check.  A gate on this class must
   FAIL when the form line is absent rather than pass on the text.

Record: `WORKLOG.md` 261212.023; `patches/README.md` 261212.023; `scripts/gate-q8ce-single.sh`;
`archive/work/q8ce-single-exchange-r503/`; `MANIFESTS.md` gate 01; `DIAGNOSTIC.md` §6; `CONTRIBUTORS.md` (PR #493).

## r505 (2026-12-13, contributor PR #495 reviewed) -- "closer to f32 by construction" does not survive a change of LAYOUT, and a routed-expert kernel's type coverage is not gate-able until its types have an op case

1. **The r494 direction argument is a property of the arithmetic, not of "f16 vs int8", and it does not carry across
   quant families.**  The k-quant flip rested on two things: the f16 product reads closer to the reference (PPL
   6.4835 vs 6.5028) and, by construction, it has no integer per-sub-block scaling.  For an **IQ** layout neither
   holds: MMQ's IQ path keeps the *weight codes exact* (the grid indices and signs are resolved and only the
   per-sub-block scale is a multiply), so an int8 dot there is not the same kind of approximation it is on `Q4_K`,
   while the f16 kernel rounds the dequantized weight (11-bit mantissa) **and** the activation.  Measured on
   `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S` (wikitext, `-c 512 --chunks 40`, 3 devices `-sm layer`): the f16 IQ arm reads
   **PPL 2.7355 ± 0.0529** against the int8 arm's **2.7238 ± 0.0525** — inside the stderr, and *not* in the up
   direction, while the KLD A/B reads **0.022948 / 96.235 %** against the 0.005 / 98.0 % limits (the contributor's
   own point read 0.012965 / 94.886 %).  So the arm ships **opt-in, default off**
   (`GGML_CUDA_MOE_KQ_F16_IQ`), the `GGML_CUDA_MMB_FP8` rule, and the default tree stays bit-identical to r504.  The
   general form: *before* adopting a value change because the previous one of its class was adopted for accuracy,
   re-measure the direction on the new class — "same kernel shape, same story" is not an argument.
2. **A routed-expert kernel is not covered by the op matrix just because its `type_a` has cases.**  `test-backend-ops`
   carries `IQ2_S` / `IQ3_XXS` `MUL_MAT_ID` cases, and every one of them uses **4 experts** — below
   `mmq_rdna3_5_id_n_experts_ok()`'s 8 — so two of the six layouts this arm adds were reached by **no** op case at
   all: a green `test-backend-ops -o MUL_MAT_ID -p type_a=iq2_s` said nothing about the new kernel (its census read
   `f16=0 f16_declined=1`).  The fix is the case, not the reading: with an 8-expert case the arm reads `f16=4` and
   20/20 at NMSE ≤ 5e-4, and with the switch off `f16=0 / declined=6`.  **Check the census, not the verdict**, when a
   newly routed type is claimed to be op-tested.
3. **A bit-identical tiling selection has no text oracle, and its only honest instrument is that the arm MOVES the
   rate.**  The `J = 64` warp split reorders no accumulation (each output still reduces over K in one order), so
   `GGML_CUDA_MOE_KQ_F16_J64=0` reads the same greedy hash — and it also reads the same *rate* when the threshold is
   never crossed, which is how a vacuous "no effect" reading appears (`llama-bench`'s default ubatch 512 gives 5120
   tokens over 512 experts, 10 < 24, so the `J = 64` path is never selected; at `-ub 2048` it is, and the arm moves
   +2.2 % pp4096).  A width/tile knob therefore needs the **ubatch that reaches it** named in its record, exactly
   like a width-gated route needs a point that reaches the route.
4. **A `float4` fast path must prove the alignment of every pointer it vector-loads, and the grouping flag is not that
   proof.**  The submission's fast path opened on `vec4`, which checks `dst` / `xn` / `gamma` only, yet the single
   `float4` reads were of `block_out` and `res`; and `vec4` cannot simply be tightened because the same flag selects
   the **reduction grouping** that mirrors `rms_norm_f32`'s vec4 path (the r140 KLD anchor lives on it).  The
   alignment predicate belongs **inside** the fast-path condition, on its own pointers.  A misaligned vector load is
   a fault, not a slow path, and no gate in this repo would see it on the shapes that happen to be aligned.
5. **A default-off arm that the repo cannot validate is documented, not tracked.**  The hc store policy of the same PR
   is bit-identical and measured neutral here (+0.5 % pp4096 at best, two runs a side) while the contributor measured
   −4.8 % on the kernel's own time on Windows / 2 cards; it is accepted **default off** behind
   `GGML_CUDA_HC_NT_STORE`, recorded in `ENVIRONMENT.md` §7 and `patches/README.md`, and it grows **no `TODO` row** —
   same reasoning as the retired `TODO` #460: this repo does not carry a forward-looking item it can never validate.

Record: `WORKLOG.md` 261213.004; `benchmarks/r505-iq-moe-kq-f16-optin.md`; `patches/README.md` 261213.004;
`DIAGNOSTIC.md` §53/§45; `ENVIRONMENT.md` §53/§7; `CONTRIBUTORS.md` (PR #495).

## r506 (2026-12-13, contributor PR #496) -- the WDDM `hipMemSetAccess` crash is the PEER descriptor, not the owner, and it sits at two VMM map sites (blocks `0007` + `0012`)

1. **On Windows HIP the owner grant succeeds and the non-owner grant kills the process.**  `vmm_map()` grants the
   owner device `READWRITE` and then each peer on its own, best effort; on Windows HIP the owner call returns
   successfully (which is why a **1-GPU** `--kv-window` run always worked) while the first **non-owner** descriptor
   access-violates (`0xC0000005`) inside `amdhip64_7.dll` -- uncatchable, so a 2+-GPU windowed run died before its
   first token on both `-sm layer` and `-sm tensor`.  This is the **same driver fault** r493 recorded as the reason
   `GGML_CUDA_SLAB` defaults off on Windows HIP (`hipMemSetAccess() + 0x3F`), which is why the fix had to move to the
   second map site too -- `ggml_cuda_vmm_map_phys()` has the identical best-effort peer loop.  Both now skip the peers
   entirely under `#if defined(_WIN32) && defined(GGML_USE_HIP)` and log one `-lv 4` INFO line saying so.
2. **A VMM region needs owner access only in the shapes this delivery builds.**  A tensor-split child runs its own
   attention against its own KV shard (there is no peer-memory FA path in `fattn*.cu`), and the window's spill/restore
   is a device-local kernel (`vmm_device_copy`), so the peer grant was always defensive rather than load-bearing.  The
   evidence that skipping it is safe on WDDM is the contributor's own arms: 2x R9700, `--kv-window` at `c=32768`
   (W=8192) and `c=524288` (W=131072), `-sm layer` **and** `-sm tensor`, a 15 461-token prompt, no crash.  That is
   also what makes it a fix rather than a trade: WDDM grants no GPU-to-GPU peer access, so there was nothing to grant.
3. **`ggml_cuda_slab_peer_copy_ok()` does not know about VMM REGIONS, and that is a latent gap.**  It scans live
   **slabs** and answers "fine" for a destination outside every one of them, so a cross-device copy whose destination
   is a KV-region range takes the raw `cudaMemcpyPeerAsync` path with no grant question asked.  On Linux the grant is
   present and this is invisible; on Windows the grant is now skipped, so such a copy relies on WDDM staging it.  No
   shape in the delivery has been shown to do that copy, and the fix is a region mask in that query if one ever does
   -- recorded here rather than filed, because it cannot be measured from this box.
4. **The slab's Windows default is unchanged, and its reason is now narrower.**  `GGML_CUDA_SLAB` still defaults to 0
   on Windows HIP (r493).  What r506 removes is the **peer**-grant crash, so `GGML_CUDA_SLAB=1` there now reaches the
   owner grant -- with the peers skipped, `granted` keeps the owner bit only, `ggml_cuda_slab_peer_copy_ok()` answers
   "stage" for every pair and cross-device copies take the pinned-host path it exists for.  Whether the slab then works
   on WDDM is the contributor's to measure; nothing here asserts it.
5. **The submission's prose was wrong where its code was right, which is the failure mode to check for.**  Its commit
   message, PR body and README all print the guard as `#if !defined(_WIN32) || defined(GGML_USE_HIP)` -- true on
   Windows HIP, i.e. no fix -- while the patch itself carries `|| !defined(GGML_USE_HIP)`.  A De Morgan guard on a
   platform is read by humans as it is written, so the delivery spells it positively
   (`#if defined(_WIN32) && defined(GGML_USE_HIP)` + `#else`, matching the backend's own idiom) and the record says
   which form is the fix.

Record: `WORKLOG.md` 261213.006; `patches/README.md` 261213.006; `DIAGNOSTIC.md` §1.3; `CONTRIBUTORS.md` (PR #496).

## r506-wip (2026-12-13, `WORKLOG.md` 261213.008) -- upstream's `--moe-cache-cpu-share` CPU arm is NOT BUILT while the delivery's arena is enabled, and the reason is one predicate answering a probe it cannot see whole (`moe-cache-translation` P1; no delivery change)

1. **The `-1` routing id is unreachable while the arena is on, and not because a copy path intervenes.**  Upstream
   decides whether to build its per-layer CPU chain by asking every device
   `ggml_backend_offload_op(dev, &probe)` with a **bare** `MUL_MAT_ID` probe -- `op`/`type`/`ne[]` only, **no
   `src[0]`** (`src/llama-moe-cache.cpp:1236-1255`).  Block `0008`'s cache-band clause
   (`ggml/src/ggml-cuda/ggml-cuda.cu:16170`, `moe_cache_enabled() && MUL_MAT_ID && ne[2] <= band`) answers `true` for
   it, so `get_cpu_map()` returns `nullptr`, `build_lookup` never emits `cpu_ids` and `build_experts` adds nothing.
   Measured (Qwen3.6-35B-A3B Q4_K_M, one R9700, `--moe-cache-mib 5000 --moe-cache-cpu-share 1.0 --cpu-moe`): `cpu_map`
   is null on 441/441 `build_lookup` calls with the arena on and non-null on 242/242 with `MOE_EXPERT_CACHE_MIB=0`; the
   decode graph carries 3 routed ops per layer against 6, `nodes 4060 / splits 42` against `4340 / 162`; the delivery's
   own copy censuses (`takeover`, `get_ok`, `fills`, `staged in-place`) all read 0 in the arena-on arm, i.e. **no
   early-out is reached because there is nothing to copy**.  Never explain an inert upstream option by a delivery
   early-out without checking that the graph contains the consumer at all.
2. **The two clauses disagree exactly where upstream trusts the probe.**  The #323 host-expert clause needs
   `op->src[0]->buffer`, which a bare probe does not have, so a host-expert routed op the delivery will **always**
   offload is measured by upstream as "not offloaded at 2 tokens" (the generic `GGML_OP_OFFLOAD_MIN_BATCH` fallback) --
   and a CPU chain is built for it, whose `-1` ids then meet the scheduler readback's `GGML_ASSERT` on the GPU.  So this
   class is not an upstream bug that a tolerance fixes and leaves behind: it is one predicate answering two
   differently-shaped questions, and any fix must make the probe and the real op agree.
3. **This delivery selects CPU-vs-device for a routed op by WORKLOAD SIZE, never by expert.**  The rule is
   `get_op_batch_size(op) >= GGML_OP_OFFLOAD_MIN_BATCH` (32 rows) plus the cache-band and #323 clauses above it; nothing
   selects *which experts* a device computes.  Upstream's `--moe-cache-cpu-share` is a per-expert selection, so it has
   no equivalent here -- the mapping is empty for a reason, not for a missing feature.  The one arm that honours it is
   the arena off **plus** `GGML_MOE_HOST_OFFLOAD=0` (measured: 431 misses computed on the CPU, one text).
4. **`MOE_EXPERT_CACHE_MIB` is `atoll`-parsed, so a word is a silent `0`.**  `MOE_EXPERT_CACHE_MIB=auto` (or `auto_`, or
   any non-numeric string) is the cache **off** (`moe-expert-cache.cu:1764`), which reads as "the documented default"
   to a user and reaches the crash above; the documented auto is the variable being UNSET.  `g_enabled` is also cleared
   at run time by the non-slot-uniform check (`:7694`), the GTT cap refusal (`:7722`) and the shared-pool/APU guard
   (`:8014`, `:8026`), so "the arena is enabled" is a per-run property, not a per-command-line one.
5. **No text arm can see this class, even when the option IS honoured.**  All four running arms of
   `DIAGNOSIS.md` §3.4 -- including the one where the CPU computed 431 misses -- read `110 chars sha=461ca8cd0e88`.
   The oracles are upstream's `impl:`/`(N on the CPU)` census, the delivery's `tables=`/`takeover=` census, and (for a
   fix) a counted negative-id census.  Gate spec: `archive/work/moe-cache-translation/PLAN.md` P4.

6. **The two engines do not share a schedule: with both requested the delivery's arena is ALLOCATED, FILLED and INERT.**
   Measured on one R9700 (Qwen3.6-35B-A3B Q4_K_M, `--cpu-moe --load-mode none`): `--moe-cache-mib 5000` + the arena on
   reads `get_ok=117` (explicit arena: **0**) against **1234** when it owns the tables, while it still registers 120
   tables, fills all 30 720 slots and pins the 18 662 MiB host pool -- and both engines report the **same** device
   footprint (`7435 MiB self`), so this is not VRAM competition.  Cost: prompt **1133 -> 69-78 t/s**, generation
   **117.7 -> 40** on one card; 93.2/98.4 -> 28.3/29.8 on two devices `-sm layer`.  `MOE_HOST_POOL_MIB=0` and
   `GGML_MOE_HOST_OFFLOAD=0` both leave it at ~79/40, so neither the pool nor the #323 relaxation causes it (attribution
   of the 14x is owed).  Upstream's engine is functional here **only** with the arena off (370.4/51.7 t/s against the
   delivery's 1133/117.5 and the pure-CPU 313/22.7; same greedy text, `04041e572377`), and it **refuses `-sm tensor`**
   outright -- `MoE cache requires a GPU backend` (`llama-moe-cache.cpp:818-819`), surfaced as a model-load failure.
   A surface that keeps both engines therefore legitimises the delivery's worst measured state.
7. **A `moe_cache_enabled()`-gated decision also moves where a routed op's work goes**, so the flag is not a pure
   capacity knob: with it on while upstream owns the op, the fused decode chain loses its in-place arm
   (`mmvq_glu` 317/0 -> 0/119 staged).  Never grade "both engines on" by whether the text matches -- it does
   (`04041e572377` on all three arms) and the run is 3-14x slower.
8. **The `-1` abort is a host-side assert, not a device fault.**  `scripts/check-gpu-faults.sh --since "3 minutes ago"`
   after re-running it reads clean, and the both/`-sm layer` logs scan clean, so a fix has no device state to repair --
   which is why the tolerant half of the fix can be local.

Record: `archive/work/moe-cache-translation/` (`DIAGNOSIS.md` §3.4/§4, `COEXISTENCE.md`, `PLAN.md` P1/P1b, `OPTION-MAP.md` §2.4);
`ENVIRONMENT.md` §1.2; `AGENTS.md` untouched (no delivery change).

## r507 (2026-12-13, GitHub issue #494) -- a parse-time `LOG_WRN` is invisible at llama-cli's default, and a TOTAL budget has exactly one honest division

The campaign's shipped surface (upstream's two MoE-cache options translated onto this delivery's arena) produced four
facts worth not re-deriving.  Record: `WORKLOG.md` 261213.011, `patches/README.md` (the 261213.011 amendment + the
blocks' notes), `scripts/gate-moe-cache-cli.sh`.

1. **A WARN logged from an arg HANDLER is filtered in a default `llama-cli` run.**  `common_params_parse_ex()` calls
   `common_log_set_verbosity_thold(params.verbosity)` at its START and `llama-cli` sets `LOG_LEVEL_ERROR` before
   parsing, so `LOG_WRN` (verbosity 2) never reaches the threshold while the handlers run -- it becomes visible only if
   `-lv 2` came EARLIER on the command line (the threshold is re-set by the `-lv` handler as it is parsed).  Measured on
   r506: `llama-cli -c 64 -c 64` prints no DEPRECATED line; `-lv 2 -c 64 -c 64` does; `-c 64 -c 64 -lv 2` does not.
   So a notice that reinterprets the operator's command line uses the parse loop's own channel -- a bare
   `fprintf(stderr, "warn: ...")`, the form `parse_cli_args()` already uses for "environment variable is set, but will
   be overwritten" -- and `ggml`/`LLAMA_LOG_*` from a post-parse path is not a substitute either: it is also behind the
   threshold (`llama-cli` at ERROR shows no WARN at all).
2. **The total -> per-device division belongs where the device set is known, and only once.**  The arena's budget is
   per device and `parse_env()` runs at the first cache call (before any table registers), while the weighting source
   (`model->moe_host_expert_bytes`, i.e. the split's own outcome) is only complete after the model load: so the total is
   recorded as `MOE_EXPERT_CACHE_MIB_TOTAL` and divided in `alloc_all_locked` (`resolve_total_locked`), which is also
   the first point that may abort.  The weight is the per-device host-expert bytes as the LOADER recorded them and never
   reduced by a later pool takeover: under `-sm tensor` the model's device list is the Meta wrapper and the index-based
   `llama_model_moe_host_expert_bytes()` reads 0 on every device (measured: `8192 -> 4096 / 4096` on two tensor-split
   devices, `12288 -> 4277 / 4277 / 3733` on three `-sm layer`), so a per-device share computed from the Meta wrapper is
   a silently wrong 0, not a small number.
3. **The `--fit` reserve and the arena must be the SAME number, and they are computed by two different blocks.**  The fit
   margin withholds VRAM from the context for the arena (`common/fit.cpp`, block `0014`) and the arena takes it at sizing
   (`ggml-cuda/moe-expert-cache.cu`, blocks `0008`/`0012`); with a total, BOTH divide proportionally, and the arithmetic
   exists in both because `common_fit_params()` never sees `common_params` (it takes `mparams`/`cparams`), so the env var
   is the only channel that reaches the fit probe, the model-load preflight and the backend alike.  Gate 68's `mib` arm
   asserts the two agree (census budget == the translation line's share), which is what keeps them from drifting.
4. **An all-negative routing pass is a second hazard behind the `-1` skip.**  Skipping `id < 0` in the used-expert
   readback (block `0000`) leaves the used set EMPTY when every id is negative, and the copy path that follows begins by
   scanning for the first set bit -- an out-of-bounds read and a bogus `copy_experts`.  "Stages nothing" therefore needs
   an explicit early return, not just the skip, and the case is only reachable through a foreign graph, which is why the
   fault injector (`GGML_SCHED_IDS_NEGATIVE_INJECT`) exists: with the engine dormant, a delivery run cannot produce one.
   Same-page fact: an unparseable `MOE_EXPERT_CACHE_MIB_TOTAL` (`auto_`) reads as `0` = the cache DISABLED; it is
   reported once (r507) rather than silently disabling, because `MOE_EXPERT_CACHE_MIB=auto` doing the same thing is what
   took the reporter's run to the abort.

## r508 (2026-12-13, `archive/work/fa-tu-decoupling/` S1) — an FA *policy* body must live in a translation unit, because the instance TUs instantiates the LAUNCHER that calls it

**The fact.**  Every FlashAttention instance TU (`template-instances/fattn-*`) explicitly instantiates a
per-pair *case* function (`DECL_FATTN_TILE_CASE` / the MMA equivalent), and that case function is the launcher:
it computes the launch config and calls `launch_fattn<>`.  So the launcher's include cone — `fattn-tile.cuh`,
`fattn-mma-f16.cuh`, `fattn-common.cuh` and everything they include — is in the cone of all **171** instance
TUs, and any *inline body* in any of those headers is compiled 171 times.  Measured on the r507 tree with
`archive/work/fa-tu-decoupling/tools/rebuild-matrix.sh`: touching `fattn-rdna.cuh` (685 lines, 100 % delivery) or
`fattn.cuh` (26 lines) rebuilt 178 objects, 171 of them instance TUs; a **one-integer** policy edit
(`GGML_HIP_FA_BAND_H256_MIN_WORK` 20000→20001) cost 4 m 54 s wall / 111 m 34 s CPU at `-j 24` **with ccache on**
— ccache cannot help, because the preprocessed stream really changed (a `touch` with unchanged content is 1.6 s,
which is why "we have ccache" is not an answer to this class).

**The rule.**  The RDNA FA layer is split by **placement**, and the split is a compile-time contract:

* `ggml-cuda/fattn-rdna.cuh` = **kernel shape only** — `GGML_CUDA_FA_Q8_CHUNK`, `enum fattn_kv_native_type`,
  `FATTN_KV_NATIVE_PER_OPERAND`, and the `constexpr` `ggml_cuda_fattn_native_type_from_kernel<>` (the kernels
  read them in `if constexpr`, so they cannot move).
* `ggml-cuda/fattn-rdna-policy.cuh` = the **declarations** of the 10 runtime predicates (staging policy, tile
  pair selection, the band gates).
* `ggml-cuda/fattn-rdna-policy.cu` = their **bodies**, and it is the ONE object a policy edit recompiles.

Do **not** "inline it back for speed": these are host predicates asked a handful of times per launch, and the
measured cost of a policy body edit is 1 object / 1.3 s against 178 / 4 m 54 s.  A re-base that moves a body
back into `fattn-rdna.cuh` (or that re-adds a policy `#include` to a kernel header) silently restores the
178-object tax — the matrix is the detector, and it is cheap enough to run at every re-cut.
`archive/work/fa-tu-decoupling/` is the campaign; `tools/split-policy.py --self-test` re-derives the split byte-for-byte
from the pre-split header and is the tool a future re-cut must use.

**What is deliberately still expensive.**  A kernel-shape edit, a declarations edit, and any edit to
`fattn-common.cuh` / `common.cuh` / `vecdotq.cuh` still rebuild the set (179 / 318 / 209 objects) — that is
`S2`/`S3`/`S4`, not this entry.  The split moves the *policy* out of the cone; it does not shrink the kernel set,
which is the feature the delivery sells.

## r509 (2026-12-13, `archive/work/fa-tu-decoupling/` S2) — `common.cuh` is a 318-object cone, so a narrow delivery helper must not live in it

**The fact.**  **318 of the backend's 319 objects** include `ggml-cuda/common.cuh`, so an *edit* to anything in it
rebuilds the whole backend (a `touch` with unchanged content is free via ccache; an edit is not).  Inverting the
build's own dependency data (`build-rocm/.../depend.make`) gives every delivery addition an object fan-out, and
they are not alike: 14 of them are called by 1-13 objects, three (`is_copy_stream_index`, `slab_stats_on`,
`xor_lane`) are called *by* `common.cuh` itself, and four (`fattn_stage_max_bytes` 180, `grid_stall_pad` 185,
`mad` 195, `shfl_xor` ~all) are most-of-the-backend already.  `archive/work/fa-tu-decoupling/MEASUREMENTS.md` §M8 is the
census; `patches/README.md`'s r509 amendment is the placement table.

**The rule.**  The narrow helpers live in `ggml-cuda/common-rdna-host.cuh` (11 host) and
`ggml-cuda/common-rdna-dev.cuh` (3 device), each included only by its call sites, and:

> **`common.cuh` must never include either header, and nothing in them may be called from `common.cuh`.**

That is the whole invariant: the moment `common.cuh` includes one, its 318-object cone comes back and the split
buys nothing.  So a helper that `common.cuh` itself calls stays in `common.cuh` even if its own fan-out is 1.
A new narrow helper goes in `common-rdna-host.cuh`; a helper every kernel needs goes in `common.cuh`.

**Measured.**  A one-line edit in a moved function rebuilds **14 objects** (the cone of `common-rdna-host.cuh`)
against 318 before; the `dev` header is 10.  `tools/split-common.py --self-test` re-derives the split
byte-for-byte from the pre-S2 file, `tools/recut-s2.py` replays it across the six blocks that own the lines, and
gate 38 records the per-block deltas as `moved, not retired` rows naming the `git diff` that proves the tree did
not move.

## r510 (2026-12-13, contributor PR #497 -- a second lossy prefill opt-in) -- an int8 WMMA tile is EXACT arithmetic, so a quantized-activation arm's purity is set by the NUMBER of int8 conversions, and rescale granularity buys wall-clock rather than floor margin

**The fact.**  `v_wmma_i32_16x16x16_iu8` times two signed-int8 operands into an `int32` accumulator, and integer
addition is associative and exact: a tile that consumes the delivery's **existing** `q8_1` activations and the
**existing** integer weight values reproduces MMQ's arithmetic class, with only the reduction *order* free to
move (`mmvq-wmma.cu` is the shipping precedent, and the reason it is opt-in is the order, not the precision).
`GGML_CUDA_MMB_I8=1` is lossy for a different reason: it performs a **second** quantization, of already
quantized weights and of the activation, at `1x256` granularity after an FWHT-256 rotation.  Measured on
gfx1201 at ctx 512 / 10 chunks / `-ub 2048`, against the same exact base: `0.000833` / `0.000915` / `0.002775`
mean KLD and `97.569` / `98.000` / `97.804 %` same-top-p on 27B `Q8_0` / `Q6_K` / `UD-Q4_K_M` -- 8.7x / 8.2x /
3.2x closer to exact than the E4M3 arm it sits beside (`0.007219` / `0.007471` / `0.008889` and `94.471` /
`94.157` / `95.176 %`), and still under the `98.0 %` floor at two of the three.

**The rule.**  Two consequences, both of which cost a session to re-derive otherwise:

1. **The residual is the conversion count, not the granularity.**  The contributor's exact-integer `1x32` arm --
   weight error removed entirely, four rescales per 256 instead of one -- still reads **`98.00 %` on `Q8_0`**.
   So an arm whose residual is the 8-bit *activation* quantization cannot be tuned into default-eligibility: a
   finer rescale buys wall-clock cost and buys no floor margin.  Offer that as a measurement, never as a fix.
2. **Two lossy arms are two points on ONE curve, and each is measured against the EXACT base.**  "8x better
   than the other opt-in" is a real and shippable property (it is what makes `MMB_I8` worth carrying beside
   `MMB_FP8`) and it is **not** a purity claim: the floor is an absolute distance-from-exact test that decides
   whether a path may be on by default, and an arm can win the comparison and fail the floor at the same time.
   Never A/B two approximate arms against each other to decide purity -- that instrument answers "how different
   are they", not "which is closer to truth".  Both of r510's arms are cost-record gates for this reason.

**Measured instrument trap, folded into the gate.**  `MMB_CFG` (printed under the same `GGML_CUDA_MMB_LOG=1`)
carries `glu=1` for block `0006`'s own GLU fuser, so a census field read with a whole-log `grep -o` returns
`MMB_CFG`'s value instead of the census line's: `I8_GLU=0` then looks like it did not stand down while the
behaviour is correct.  Every field is read from the `MMB_I8_CENSUS` line itself.  The same class of mistake as
r507's parse-time WARN -- the value is present in the log and belongs to something else.

**Also recorded.**  The default path is untouched and that is measured, not assumed: logits byte-identical to
the pre-amendment build (same logit-file sha256, `mean KLD -0.000000 / same top-p 100.000 %`), census silent,
the fused `gate+up+SwiGLU` lane reproducing the unfused chain at `0.000000 / 100.000 %`.  The arm keeps **no
persistent weight cache** (transient `ctx.pool()` scratch, M-chunked at 32 768 rows), unlike the E4M3 arm's
`cudaMalloc` scale table.  A *default-path* experiment this campaign does NOT settle is whether an
int8-WMMA **prefill** tile with per-32 rescales and no rotation beats the VALU MMQ -- exact arithmetic, so a
reduction-order question, and the maintainer's to schedule.

## r511 (2026-12-13, contributor PR #498 -- the slab peer-copy query) — a slab grant is asked per PHYSICAL copy ENDPOINT, and a copy-path guard has no oracle until it names itself

**The fact.**  `ggml_cuda_slab_peer_copy_ok()` decides whether a raw `hipMemcpyPeerAsync` may run between two
device pointers, because a copy into a VMM range whose grants do not cover the copying device FAULTS the GPU
(uncatchable) instead of returning an error.  Three separate defects made its answer wrong, and the first two are
not platform-specific:

1. **The query asked about the DESTINATION range only**, so `slab -> plain cudaMalloc` slipped past `!in_slab` and
   handed an ungranted slab pointer to the copy engine as the SOURCE.  Its `pending` set was also built from the
   **logical** `g_slabs[]` index while every mask it is intersected with (`s.peer_mask`, `granted` in
   `ggml_cuda_vmm_map_phys()`) carries **physical** ordinals (`1u << phys`, `access[i].location.id`).  On this box
   the two coincide -- it serves exactly the three R9700s, so logical index == HIP ordinal -- which is why the
   mismatch never showed here; on a per-arch-library set (r401) they do not.
2. **`ggml_backend_cuda_buffer_cpy_tensor_n` had no guard at all** -- the one scheduler-copy site of the four
   without one.
3. **The foreign-library path passed `ggml_cuda_peer_copy_staged(dst_ctx->device, …, src_physical, …)`**, whose
   parameters are `(src_device, dst_device)`: the D2H ran on the destination device and the H2D on a *foreign
   physical ordinal*, which `ggml_cuda_set_device()` asserts on (`device < info.device_count`).
**A staged copy was also invisible**, which is what let the class live: `ggml_cuda_peer_copy_staged()` leaves the
current device on the SOURCE, so the same-library site's `cudaStreamSynchronize(cudaStreamPerThread)` after it
synchronized the source device's per-thread stream and never waited for the H2D it had just issued.

**The rule.**

1. **A grant question is asked for BOTH endpoints, in the ordinal space its mask is built in**:
   `need = pending | (1 << src_physical) | (1 << dst_physical)`.  The process-wide invariant is preserved -- a copy
   fails while ANY live slab's grants are incomplete, even between two fully granted devices: measured on three
   ~27 GiB slabs the masks come out `{0,1,2}` / `{0,1}` / `{2}` (3 of the 6 ordered grants refused) and the
   intersection is empty -- and the asymmetric case it was blind to (one device holds an owner-only slab, its peer
   fell back to plain `cudaMalloc`, i.e. what a WDDM commit cap produces) is now refused instead of approved.
   Pessimism is the right direction: a wrong "yes" kills the process, a wrong "no" costs a pinned-host round trip.
2. **A copy-path decision needs a census, because a wrong "no" is only slower.**  `-lv 4` now prints one line per
   (src, dst) physical pair -- `peer copy <src> -> <dst> touches slab memory whose grants do not cover both ends
   (granted 0x<mask>, needed 0x<mask>); staging it through host memory` -- which is the only oracle this decision
   can have: no text hash and no existing census can see it.  Non-vacuity on this box: the 3-device slab arm prints
   it (`granted 0x0, needed 0x7`), while the 1- and 2-device arms print **nothing** because their grants are
   complete (`DIAGNOSTIC.md` §1.3).
3. **The configuration the fix answers cannot be built on this box**, so it is the contributor's evidence, not a
   Linux result: Windows 11, 2x R9700, `dev=0` holding a 28.69 GiB owner-only slab and `dev=1` on plain
   `cudaMalloc` -- `0xC0000005` inside `hipMemcpyPeerAsync() + 0x5A` before, byte-identical greedy text after.
4. **On every arm this box can build the fix is decision- and text-neutral**, and that is measured, not assumed:
   one greedy hash across six arms (4B and 27B dense 3-device `-sm tensor`; 35B-A3B `-ncmoe 48` at 1 device and at
   2- and 3-device `-sm layer` and 2-device `-sm tensor`), and prefill logits `0.000000 / 100.000 %` against bases
   recorded from the **r510** build at the canonical point and at 3-device `-sm tensor`.  2 devices arm a slab on
   both with complete grants (query `true` in both builds); 3 devices arm all three with refused grants, where the
   pre-existing process-wide intersection already answered `false`, so no copy changes path here.

**Also recorded.**  `ggml_cuda_slab_peer_copy_ok()` still knows nothing about VMM **regions** (r506 item 3): a
destination in a KV-region range is outside every slab, so it takes the raw peer-copy path with no grant question
asked.  That gap is unchanged by this entry and remains unmeasured here.  The slab's Windows default remains `0`
(r493): this removes the peer-copy fault, and the reported follow-on (`-sm tensor` + `GGML_CUDA_SLAB=1` still
access-violating in a D2H `ggml_cuda_rows_to_host`, plus an OOM at the default reserve when both cards map slabs) is
a separate, Windows-only finding with no Linux instrument.

Record: `WORKLOG.md` 261213.021; `patches/README.md` block `0016`; `CONTRIBUTORS.md` (PR #498).

## r512 (2026-12-13, `TODO` #473 retired) -- the device codegen cost is per-TU and ADDITIVE, so a TU split cannot shorten a build; the opt level is a prefill question, not a build-time one

1. **There is no cross-TU device link in this backend, so "the fat chonk" is not a link.**  With no `-fgpu-rdc`,
   every `.cu` code-generates its own whole device IR in one `clang-linker-wrapper` pass
   (`--device-compiler=amdgpu-amd-amdhsa=-O3 -flto=full`); the step looks like a link and IS the TU's O3 codegen.
   The backend is already 319 independent TUs compiled in parallel, and the cost is per TU.
2. **The codegen cost is ADDITIVE, so splitting a monolithic TU does not reduce total work.**  `mmvf.cu` (the
   widest: 32 `ncols_dst` shapes) split by that dispatch axis, same command line, cold: whole **257.8 s**;
   halves 90.4 + 170.7 = **261.1 s** (+1.3 %); quarters 38.2 + 58.1 + 79.6 + 95.6 = **271.5 s** (+5.3 %).  The
   premium is a per-TU fixed overhead of ~4.6 s (host pass + wrapper step).  A TU split buys *incremental rebuild
   scope* and *tail parallelism* (longest piece 95.6 s against 258 s) and **nothing on a total build** -- and at
   `-j 16` the cold build's wall (392 s) sits only 24 s above its `sum/j` bound (368 s), so the tail was not the
   binding constraint.  Do not quote "LTO is superlinear in IR size" as a reason to split this backend.
3. **A lower device opt level trades a quarter of the build for most of the PREFILL.**  `-O1` (via
   `-DCMAKE_HIP_FLAGS_RELEASE="-O1 -DNDEBUG"`, which the driver propagates as `--device-compiler=…=-O1`): cold
   `ggml-hip` 392.1 s → **298.7 s** (−23.8 % wall, −24.8 % CPU), while `llama-bench` reads density pp512
   **8386.59 → 1628.19 t/s** (−80.6 %) and pp2048 7332.61 → 1568.20, MoE 35B-A3B pp512 **4240.91 → 1348.39**
   (−68.2 %), tg128 only −2.6 % / −1.9 %.  The op oracle names it: `MUL_MAT` q8_0 prefill shapes fall
   **82.85 → 12.57** and **79.53 → 12.86 TFLOPS** (mmq, the hand-unrolled GEMM loses LLVM's unroller at `-O1`)
   while the decode shape (mmvf, `n=1`) is unchanged (930.28 → 928.56 GFLOPS).  **And it moves no arithmetic**:
   `gate-prefill-logits.sh` against an `-O3` base reads **mean KLD 0.000000 / same-top-p 100.000 %** and same-seed
   greedy text is identical (`b065f37593b3`) -- so this class of change can be *decisive for performance and
   invisible to every text gate*; the oracle is `llama-bench` (or an op-level census), never a hash.
4. **`-j` is not memory-bound on a 16c/32t, 91 GiB box, and `TMPDIR` does not need to leave tmpfs.**  Cold
   `ggml-hip`: `-j 8` 739.3 s / 5 734 s CPU; **`-j 16` 392.1 s / 5 892 s**; `-j 24` 368.3 s / 7 861 s; `-j 24`
   with `TMPDIR` on xfs 373.1 s / 7 866 s.  Peak RAM 20 GiB with 70 GiB still available, and the in-flight
   `.hipfb` images peaked at ~2 GiB of tmpfs in total (the widest TU's per-process peak is 2.04 GB).  The only
   real effect is SMT: `-j` = the physical core count gives the same wall within 6 % for a quarter less CPU.
   A wide `-j` is legitimate when wall clock alone matters (the image build's `-j$(nproc)` is measured-safe).
5. **`mmvf.cu`'s 32 `ncols_dst` cases are REACHABLE**, so that axis is not an `#411`-class dead-instance prune:
   `MMVF_MAX_BATCH_SIZE_FLAT` is `MMVF_MAX_BATCH_SIZE` (8) × the 4-column hc/flat form, i.e. 32.

Record: `WORKLOG.md` 261213.023; `benchmarks/2026-12-13-device-codegen-levers.md`; `BUILDING.md` -> *Build
parallelism*.

## r513 (2026-12-13, optional block `0101` promoted as CODE) -- an artifact's DISPATCH and its INSTANTIATED PAIRS are separate decisions, and only the second one costs build time

1. **Folding a KV-pair artifact's code into a block is free; compiling its pairs is not.**  Measured cold
   (`ggml-hip`, `-j 16`, `-DGGML_CCACHE=OFF`, gfx1201, 16c/32t): the delivery default compiles **319** device TUs
   in 392.1 s; `0101`'s code applied with `GGML_CUDA_FA_QUANTS` unchanged also compiles **319** (the pair
   instances exist only when a build LISTS the pair, which is what `0101`'s own CMake-free design bought);
   `+q8_0-q4_0` is 343 TUs / 444.3 s (+13.3 %) and `+q8_0-q4_0;q8_0-q5_1` is 367 TUs / 503.0 s (+28.3 %).  So a
   "promote block 0101" decision has two independent halves and must be costed as two -- the code half is zero
   and the pair half is +24 TUs and ~+55 s wall per pair on EVERY consumer build, times the image's arch count.
   This is the r512 fact applied: instantiation is additive, so the only price of a pair is the pair.
2. **A KV-pair dispatch that no shipped build compiles needs its gate on a VARIANT build, and its refusal half on
   the default one.**  `gate-mixed-kv.sh --build` makes its own `-DGGML_CUDA_FA_QUANTS=<7 diagonals>;pair;pair`
   build (12/12 there, op matrix 7750/7750 and 7734/7734 in the two kill-switch arms, W=1..8 purity, both
   refusals), and the part that a release build CAN see -- that every mixed pair outside the one native form is
   still refused -- is `test-kv-cache`'s assertion, i.e. `scripts/check-offline-tests.sh` (gate 49).  A gate that
   silently skipped on the shipped tree would be a vacuous PASS, so the pair-free half is placed where it runs.
3. **The fold's oracle is the TREE, not the diff, when hunks land in different blocks.**  `0101`'s hunks went into
   `0004` (the FA dispatch), `0012` (the context gate) and `0014` (the generator, whose typed-instance structure
   only exists after that block), and two needed hand resolution at the earlier tree state.  The check that
   nothing was lost: the folded tip is **`ba30d475`** -- byte-identical to r511's "default + `0101`" tree -- and
   the cumulative tree with the optional `0100` is **`e22b30a2`**, r511's own cumulative value.  Two independent
   routes to the same hashes is the proof; a diff review cannot give it.

Record: `WORKLOG.md` 261213.024; `patches/README.md` (the `261213.024` amendment); `patches/FILE-SET-RETIREMENTS.tsv`.
4. **A hunk folded into an earlier block belongs to the rung that OWNS the construct's braces.**  The first
   attempt at 1-3 put `0101`'s context gate wholly into block `0012`, including
   `if (params.type_k != params.type_v && !kv_mixed_native) {`.  That line is not `0012`'s: `0012` DELETES
   upstream's plain form and `0300` re-adds it, so an added `{` at `0012` left that rung with one unclosed brace
   and `scripts/check-block-syntax.py` moved **76 -> 79** (rungs `0012`/`0013`/`0016`), while the folded TIP tree
   was already exactly right (`ba30d475`) -- the tree oracle of item 3 cannot see this class.  The fix is to keep
   the balanced computation in `0012` and the `if` line (plus its extended message) in `0300`, after which the tip
   tree is unchanged and the ratchet returns to 76.  So: correct by the RUNG that owns the construct, verify with
   the syntax ratchet AND the tree hash -- each catches what the other cannot.

## r514 (2026-12-14, contributor PR #516) — the Q6_K hc-up fused mixer is a NUMERIC ARM, and the RDNA3_0 Q6_K short-K mmvq block is bit-identical

1. **Two halves, two classifications.**  PR #516 adds (a) a **bit-identical** RDNA3_0 dispatch rule (block `0003`): a
   dense Q6_K weight with `K <= 512` takes the 1-warp `small_m` mmvq block — at that K the 8-warp ksplit block leaves
   warps 1..7 idle (K=256: lanes 0..15; K=512: lanes 0..31) and they only added `+0.0f`, so the 1-warp block computes
   every row with the same lanes, items and reduction (W=1..8 probe maxdiff 0, identical same-seed greedy text on
   Qwen4 UD-IQ4_XS and Qwen3.6 UD-IQ3_S, gfx1100; `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0` restores the 8-warp block);
   and (b) the **fused hc mixer for a Q6_K up weight** at low rank 256 (blocks `0010`/`0012`), which is a numeric arm
   of the same class as the shipped Q8_0 fused mixer.  `LLAMA_HC_MIX_Q6K=0` keeps the unfused chain.
2. **The ub <= 8 Q6_K-hc point is re-baselined; the canonical prefill point is not.**  On UD-IQ4_XS (base r513 vs PR
   default, `llama-perplexity -c 512 -b 512 -ub 8 --chunks 64`) the fused mixer reads mean KLD **0.022543 / 93.817 %**
   (gfx1201), **0.023572 / 93.836 %** (gfx1100) and **0.023945 / 93.824 %** (gfx1151), PPL 7.1738 -> 7.2054 /
   7.2054 -> 7.1888 / 7.1932 -> 7.1863; the 0001-only arm reads **-0.000000 / 100.000 %** on all three.  This is a
   re-baseline (over the 0.005 / 98 % absolute limits, the same magnitude as the Q8_0 fused mixer's 0.0226 / 93.9 %
   against its chain), not a rounding-level change, and prefill at ub > 8 (and the canonical dense-27B point) keep the
   exact chain.  Width purity W=1..8 maxdiff 0 on all three arches.  tg128: gfx1100 102.94 -> 146.31 (+42 %), gfx1201
   94.17 -> 119.13 (+27 %), gfx1151 55.26 -> 60.99 (+10 %); 0001-only +9.6 % on gfx1100 and inert on the other two.
3. **gfx1151's unpinned width probe failed on the stock r513 build too — D112's few-row MMQ WMMA exception, not this
   change.**  `DIAGNOSTIC.md` §34's RDNA3_5-only few-row WMMA kernel was width-dependent by accepted decision (W 1-2 /
   3-5 / 6-8 regimes); with `GGML_CUDA_MMQ_FEW_WMMA=0` base, 0001-only and PR default all PASS, base == 0001-only
   hashes, and PR default differs only by the fused mixer.  **r531 removed the exception and deleted the arm**, so the
   stock build is now pure unpinned there too (`INVARIANTS.md` r531).
   `gate-hc-fusions.sh` also learns the Q6_K-up class: its `census` arm requires a `w_up=q6_K` line, and its
   stand-down control is `LLAMA_HC_MIX_Q6K=0` (the Q6_K arm has no `UP_PRELOAD` path; a Q8_0 head may still print).
4. **A shared op constructor that admits a new type pair owes the CPU reference and the op oracle.**  `ggml_hc_mix`
   is shared (`ggml.c`), so allowing Q8_0-down / Q6_K-up there without a Q6_K-up branch in `ggml-cpu/ops.cpp` aborts on
   any backend that falls back to the CPU (the PR's text assumed the CPU op still asserts matching types).  The fold
   adds the CPU Q6_K-up reference (using `ggml_get_type_traits(Q6_K)->to_float` per block), the `test-backend-ops`
   `HC_MIX` / `HC_COMBINE_MIX` Q6_K-up cases at nt = 1..8 (62/62 and 23/23, with and without
   `GGML_CUDA_HC_MIX_PIPE=0`), and the rank-256 shape predicate (`ne[0] == QK_K`, `src[2]->ne[1] == QK_K`, `hc == 4`,
   `w_up->ne[1] == 4*n_embd`) on `supports_op`, `ggml_cuda_hc_combine_mix_fusable` and `build_hc_mix` (the latter also
   checks `nb[1] == ggml_row_size(Q6_K, 256)`).  `ggml_hc_mix` accepts the pair; the CUDA kernel and the CPU reference are
   the oracle.

Record: `WORKLOG.md` 261214.001/002; `patches/README.md` blocks `0003` / `0010` / `0012`; `DIAGNOSTIC.md` §59;
`GREEDY-PURITY.md` §123; `benchmarks/2026-12-14-hc-mix-q6k-up.md`; `archive/work/hc-mix-q6k-r512/`.

## r515 (2026-12-14, contributor PR #500) -- the Windows WDDM `-sm tensor` + `GGML_CUDA_SLAB=1` crash is a missing
`ggml_cuda_set_device()` on the async copy paths, and a WDDM `hipMemMap` bills 1x host RAM + 2x commit

1. **An async copy needs its owning device CURRENT, and three shared paths did not select it.**  The 2-D async
   twins always called `ggml_cuda_set_device(cuda_ctx->device)`; `ggml_backend_cuda_get_tensor_async()` never did
   before its D2H `cudaMemcpyAsync`, `ggml_backend_cuda_set_tensor_async()` only did it inside the small
   upload-ring branch (leaving the fallback H2D unguarded), and `ggml_backend_cuda_cpy_tensor_async_impl()` lacked
   it on the same-physical and same-backend D2D branches.  `ggml_backend_tensor_get_2d_async()` delegates
   `n_copies <= 1` to the 1-D getter, so a `-sm tensor` readback from an owner-only VMM slab with another device
   current access-violated (`0xC0000005` reading `0x0C`) inside `amdhip64_7.dll`.  All four sites now select their
   own device (the fix is shared code; Linux gates are neutrality: coherence, `gate-prefill-logits` 0.000000 /
   100.000 %, `gate-state-pipe` PASS).
2. **On Windows WDDM/HIP, `hipMemMap` of a VMM slab costs 1x host RAM + 1x extra commit + 1x non-local aperture
   on top of `hipMemCreate`'s 1x commit.**  The contributor's direct `amdhip64_7.dll` 10 GiB step probe
   (Win11 / 64 GiB / 2x R9700 / ROCm 10.2): `hipMalloc` = 0 phys, 1x commit; `hipMemCreate` = 0 phys, 1x commit;
   `hipMemMap` = +1x physical host RAM, +1x commit, +1x WDDM non-local, held until `hipMemAddressFree`.  So two
   GPUs mapping ~28 GiB slabs exhaust commit and starve each other, and `pool_ram_cap_locked()`'s
   `AvailableForReservation` clamp only saw the current adapter.  `GGML_CUDA_SLAB` therefore stays default `0` on
   Windows WDDM, now for the measured cost rather than the r493/r506 `hipMemSetAccess` crash (the owner grant was
   measured working here with `GGML_CUDA_SLAB=1` on 1 GPU, `-sm layer` and `-sm tensor`).
3. **The WDDM cap is per device and its device index is the logical table position.**  Under
   `_WIN32 && GGML_USE_HIP`, `ggml_cuda_slab_init_locked()` caps `want` and `va` at the remaining devices' fair
   share of `min(35% TotalPhys - mapped_so_far, (avail_commit - 4 GiB)/2, avail_phys - 4 GiB)`;
   `ggml_cuda_slab_mapped_bytes_other(exclude_device)` is added to the pinned-pool WDDM clamp.  The submission
   passed a raw `cudaGetDevice()` runtime ordinal to that query, which compares against the logical `g_slabs[]`
   index -- the same mismatch r511 fixed in the peer-copy query, since r401's per-arch filter renumbers them.  The
   fold uses `ggml_cuda_get_device()`, the table-position translator, and records it in the block's comment.
4. **Evidence model (r466/r479/r493/r506):** the Windows arms are the contributor's (the accounting probe, the
   symmetric 11.06 GiB slab pair, byte-identical 35B-A3B and Flash-Next IQ3_S greedy hashes `SLAB=0` vs `SLAB=1`
   on 1 GPU / `-sm layer` / `-sm tensor`, and the 3-arch compile of the changed TUs).  On this Linux box the
   `_WIN32` blocks compile out (`validate-set.sh` green, rung reconciliation 0 unexplained, closure 11 =
   baseline, block syntax 76 = baseline, `gate-optional-build` PASS on tree `2339889df`, the whole-set `all` build
   clean, `check-shlib-symbols` 16/16), and the shared change is neutral in text and logits.

Record: `WORKLOG.md` 261214.003; `patches/README.md` blocks `0001`/`0008`/`0012`/`0016`; `DIAGNOSTIC.md` §1.3;
`CONTRIBUTORS.md` (PR #500); `archive/work/win32-slab-smtensor-r511/`.

## r516 (2026-12-14, contributor PR #499) -- the routed-expert IQ/Q2_0 path is EXACT integer arithmetic, so it becomes
the default; the r505 f16 arm stays an opt-in

1. **An exact-integer Q8_1 x integer-code INT8-WMMA path is bit-identical to stock MMQ on the delivery's oracle.**
   For `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `IQ4_NL` / `Q2_0` routed experts on RDNA4, `mmq-moe-kq-f16.cu`'s
   new `mkqi_*` kernels quantize the activations with MMQ's own Q8_1 formula, decode the exact integer grid/table
   codes, and accumulate with MMQ's own order `acc += ((float) iacc * ws) * yda` (not an fma-style rescale).  On
   `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S` (3 devices `-sm layer`, `ROCBLAS_USE_HIPBLASLT=0`) the prefill-logit gate reads
   **mean KLD 0.000000 / same-top-p 100.000 %** at J=32 (ctx 512, 4 chunks) and **-0.000000 / 100.000 %** at J=64
   (ctx 2048, 2 chunks) against `GGML_CUDA_MOE_KQ_I8_IQ=0` (max KLD `0.000049`); one greedy hash (`169 chars
   sha=f92f706b58d8`) spans default / `I8_IQ=0` / `F16_J64=0` / `F16_GLU=0` / `F16=0`, and `test-backend-ops -o
   MUL_MAT_ID -p 'type_a=(iq|q2_0)'` is 255/255.  So it is **default ON** (`GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock
   MMQ), with the measured win `llama-bench` pp4096 **+24.6 % at `-ub 512`** (1614.32 -> 2011.18 t/s) and **+9.7 % at
   `-ub 2048`** (2298.89 -> 2521.90 t/s), tg64 flat.
2. **The r505 opt-in f16 IQ arm is still selectable and still NEVER a default.**  `GGML_CUDA_MOE_KQ_F16_IQ=1` takes
   precedence over the exact path and selects the r505 f16 kernels (mean KLD 0.022948 / 96.235 %, over the 0.005 /
   98.0 % limits); `GGML_CUDA_MOE_KQ_F16=0` remains the master kill switch for all routed-expert WMMA.  The r505
   diagnosis (no dequant bug or overflow; a 512-expert router amplifies tiny per-op/1-ULP differences) is consistent
   with r505/r510 and explains why the default path had to keep MMQ's exact arithmetic rather than approximate it.
3. **One TU, RDNA4-guarded, and the census reuses the f16 counters.**  The whole change is in
   `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (block `0006`, zero hunks elsewhere; the file blob was unchanged from r511)
   and every new kernel body is `#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)`.  gfx1100 and gfx1151 single-TU
   cross-compiles are clean with 0 warnings and take no code path (the caller's RDNA4 `eligible` gate keeps it off
   there).  The existing `moe_kq_census[5..7]` counters (`f16`, `f16_declined`, `f16_glu`) count both the f16 and the
   exact INT8-WMMA IQ path: non-vacuous on that model (`f16=94 f16_glu=47` across 3 devices default vs `f16=0
   f16_declined=94` with `I8_IQ=0`), which is the oracle for the fused gate+up+SwiGLU lane too.

Record: `WORKLOG.md` 261214.005; `patches/README.md` (261214.005 amendment + block `0006`); `DIAGNOSTIC.md` §53;
`ENVIRONMENT.md` §53; `CONTRIBUTORS.md` (PR #499); `benchmarks/2026-12-14-pr499-iq-moe-i8.md`;
`archive/work/rdna4-iq-moe-i8-exact-r511/`.

## r517 (2026-12-14, contributor PR #501) -- an exact per-32 Q8_1 x Q8_0 INT8-WMMA dense prefill tile is a reduction-order change, so it becomes the default; the direct block loader and its partial tiles are the contract

1. **Exact per-32 integer arithmetic is not a precision arm.**  The new RDNA4 dense `Q8_0` path in `mmb.cu`
   reads the native 68-byte `block_q8_0` pairs straight into `LD = 72` LDS (no rotation, no weight staging),
   quantizes F32 activations with MMQ's exact Q8_1 per-32 rule (cached per graph), and accumulates
   `fmaf((float) iacc * dA, dB, acc)` per 32-K block through `v_wmma_i32_16x16x16_iu8`.  Against the recorded
   r516 canonical 27B `Q8_0` base the prefill-logit gate reads **mean KLD 0.000000 / same-top-p 100.000 %**;
   one greedy hash spans default / `Q80_I8=0` / `Q80_I8_GLU=0` / `MMB=0` (`153 chars sha=d03d0bc727a8` on the
   5,298-token prose prompt) and the coherence arm is unchanged (`111 chars sha=7e6229b260f6`).  Only the FP32
   split-K reduction order differs, so it is **default ON** on RDNA4 (`GGML_CUDA_MMB_Q80_I8=0` restores stock
   MMQ, `_GLU=0` stops only the fused lane, `_MIN_T` defaults 128), subordinate to `GGML_CUDA_MMB=0` and to
   the opt-in `MMB_I8=1` / `MMB_FP8=1` arms.  Speed: pp2048/pp4096 **+7.9 %/+7.7 %** 1 device, **+9.5 %/+9.0 %**
   2 devices `-sm tensor`, **+8.1 %/+7.5 %** 3 devices; decode flat.
2. **The op oracle must reach the new default path, including partial tiles.**  `test-backend-ops`'s existing
   default `Q8_0` `MUL_MAT` cases are below `T = 128` or `M = 128`, so the PR's default path was reached by
   **zero** cases (`MMB_Q80_CENSUS gemms=0` over the old filter).  The fold adds three `MUL_MAT` Q8_0 cases in
   `tests/test-backend-ops.cpp` -- `m=193,n=257,k=320` (partial M/T/K), `m=128,n=128,k=64`, `m=300,n=500,k=512`
   -- and the census reaches 3 launches on them; all `type_a=q8_0` cases read **127/127** against CPU.
3. **A default-on arm's teardown census may not share a text-hash run with `MMB_LOG=1`.**  `MMB_Q80_CENSUS` is a
   raw stderr line printed at context teardown; with `MMB_LOG=1` on the default arm it lands between the generated
   text and the `[ Prompt: ... ]` footer, so `extract-generated.py` -- which drops only llama log-prefixed lines --
   includes it in the hash (`329` vs `108` chars).  `gate-mmb-fp8.sh` hashed an `FP8=0 MMB_LOG=1` arm to prove the
   default path was untouched; it now runs the text arm and the `MMB_LOG=1` census arm **separately** (AGENTS.md
   Verify), and `gate-mmb-fp8` / `gate-mmb-i8` still pin only their own census line's silence.
4. **RDNA4-guarded and runtime inert elsewhere.**  `gfx1100` / `gfx1151` single-TU cross-compiles are clean
   (`rc=0`, 0 warnings); on `halo` (gfx1151) and `fingon` (gfx1100) the default text equals the kill-switch arm
   (`108 chars b2db551df1f9`, `116 chars 0fcee4c7c9cb`) with no `MMB_Q80_CENSUS` line (the generic non-RDNA4
   MMB dense path serves Q8_0 there).

Record: `WORKLOG.md` 261214.007; `patches/README.md` (261214.007 amendment + block `0006`); `DIAGNOSTIC.md` §10.6;
`ENVIRONMENT.md` §10.5; `CONTRIBUTORS.md` (PR #501); `benchmarks/2026-12-14-pr501-q80-i8-dense.md`;
`archive/work/rdna4-q80-exact-i8-dense-r511/`.


## r518 (2026-12-14, contributor PR #505) -- the peer-copy query also answers for live VMM regions, with a no-region atomic fast path and a platform-independent selftest control

1. **A live `ggml_cuda_vmm_region` is a second ungranted-range hazard for `cudaMemcpyPeerAsync`.**  r506 item 3 /
   r511 recorded that `ggml_cuda_slab_peer_copy_ok()` only scanned live movable-boundary slabs, so a cross-device
   copy touching a live region (`--kv-window` / `LLAMA_KV_REGION`) asked no grant question.  The query now calls
   `ggml_cuda_vmm_region_peer_copy_ok()` after releasing the slab mutex (no nested lock order): the region module
   tracks live instances in a vector and each region's `cuMemSetAccess` grant intersection across its mappings
   (owner bit only on Windows WDDM/HIP; best-effort peer grants on Linux).  Both copy ranges are tested against
   every live region and both physical endpoints must be covered, else the copy stages through pinned host memory.
   All four `cudaMemcpyPeerAsync` sites are covered through the existing slab predicate with no `ggml-cuda.cu`
   edit.  A wrong "no" only costs a host round trip; a wrong "yes" kills the process, so the intersection only
   shrinks over a region's life (a missing/replaced mapping grant keeps a peer bit cleared).
2. **The count publication race.**  The submission's lock-free fast path (`g_vmm_region_count == 0`) was paired
   with a create path that pushed the region BEFORE storing the count: a concurrent reader could observe zero while
   a live region was in the vector and skip the guard.  The fold stores the count (release) before the `push_back`,
   both under `g_vmm_region_mtx`, so a reader seeing non-zero blocks on the mutex until the entry is visible.
3. **The selftest needed a platform-independent control.**  As submitted, the only checks that distinguished the
   fix were inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`; the Linux "same-device allowed" arm passed before
   and after the patch.  The fold adds a refusal through the real slab predicate using physical ordinal `31`
   (outside `GGML_CUDA_MAX_DEVICES = 16`, so no grant can ever cover it) for both src and dst, and makes the
   freed-region unregister check unconditional.  Measured here: `granted 0x1, needed 0x80000001` on 1 device,
   `granted 0x3` on 2 devices, then clean unregister after `ggml_cuda_vmm_region_free()`.
4. **Linux neutrality, and the Windows evidence model.**  With complete grants the new query returns true, so the
   shared code is neutral here: coherence `111 chars sha=7e6229b260f6` == r517, prefill-logit `0.000000 / 100.000 %`,
   `gate-kv-window-split` PASS on every arm (`win3 == ref3 057ea27b1009`, `win2 == ref2 7a7430617465`),
   `gate-kv-residency --window-only` PASS on every window arm (`wref == wres == wspill be904e86f248`, 16 flips,
   64 MiB host), `gate-host-pool` 57/57, whole-set `all` build + `check-shlib-symbols` 16/16, gfx1100/gfx1151
   cross-compiles clean.  **One pre-existing gate-environment fact measured here:** with ROCm 10.2 on gfx1201 the
   host-mapping-hazard quarantine control (`LLAMA_KV_REGION_QUARANTINE=0`) PASSES on the pre-change r419 build and
   on this tree alike -- the hazard does not reproduce on this driver, so `gate-kv-residency` needs `gfx1201` in
   `SELFTEST_HOLD_VACUOUS_ARCHS` on this line; it is not caused by this change and the gate script was not edited.
   The contributor's Windows arms (3-arch compile, selftest with `0 -> 1` / `1 -> 0` staging lines, deep
   `--kv-window` `-sm layer` text + `-sm tensor` KLD `100.000 %` same top-p / max KLD `0.000059`) remain theirs.

Record: `WORKLOG.md` 261214.009; `patches/README.md` (261214.009 amendment + block `0016`); `DIAGNOSTIC.md` §1.3;
`CONTRIBUTORS.md` (PR #505); `archive/work/win32-vmm-region-peer-copy-r512/`.

## r519 (2026-12-14, contributor PR #518) -- the Windows/hybrid-CPU scheduler fix is a `#ifdef _WIN32`-only change proved neutral on Linux by the preprocessor and folded into block `0012`

1. **A change wholly inside `#ifdef _WIN32` is neutral here by construction, and no Linux gate is evidence for it.**
   The PR adds 137 lines across `ggml/src/ggml-cpu/ggml-cpu.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c` and
   `ggml/src/ggml-backend.cpp`, all inside `_WIN32` regions.  On this box the three TUs' full preprocessed token
   streams (all includes, `__LINE__` and `__FILE__` pinned) before and after are byte-identical
   (`4b7c9a0ee257c6fa` / `14a8809ab5e37828` / `840b981b990be859`), and a Windows-target
   `clang --target=x86_64-w64-windows-gnu -fsyntax-only` check over the modified TUs reads 0 errors and 0 new
   warnings.  What can be checked here is neutrality plus that the Windows branch parses; the behavioural arms are
   the contributor's (r466/r479/r482/r518 evidence model), recorded as theirs: `> 16 MiB` census lines on 27B
   (`83 902 464 bytes`) and 35B-A3B (`33 570 816 bytes`), decoupling from `GGML_CPU_MOE_OFFLOAD_THREADS=0`, KLD
   `-0.000000 / 100.000 %` same top-p vs unmodified r515, greedy parity under `--prio 2 --cpu-mask 0xFF
   --cpu-strict 1`, and the warm speed/jitter tables.
2. **The gather cap is independent of the MoE cap, and its threshold is the same `max_bytes` the tiny-graph rule
   uses.**  On Windows only, `ggml_backend_cpu_graph_n_threads()` caps a pure-gather split (all nodes `GET_ROWS` or
   empty, total output bytes `> 16 MiB`) at `min(4, max(1, hardware_concurrency()/2))` threads, honouring only
   `GGML_CPU_GATHER_THREADS` (`0` = uncapped) and emitting a one-shot INFO census line.
   `GGML_CPU_MOE_OFFLOAD_THREADS` no longer changes gather threading and its `=0` warning no longer fires for a
   non-MoE graph.  The gather cap is folded in block `0012` because that is the rung that owns both the
   `max_bytes`/`total_bytes` declarations and the scheduler's `compute_splits` seam, so the proc export and caller
   stay in one rung; closure and block syntax are unchanged.
3. **The idle-worker poll and the paused single-thread bypass preserve priority and affinity.**  A secondary worker
   polls only if it ran the previous graph (`was_active`), so an unused worker sleeps instead of spinning the poll
   budget.  When `n_threads == 1 && threadpool->pause`, `ggml_graph_compute()` increments `n_graph` with a
   single-thread mask without waking the N-1 paused workers, and applies `threadpool->prio` and
   `workers[0].cpumask` exactly as the kickoff path does; `--prio`, `--cpu-mask` and `--cpu-strict` therefore keep
   their effect on single-thread CPU splits.  The pause flag stays set (the next multi-thread kickoff resumes it).
4. **The scheduler pause covers both compute branches and has one kill switch.**  In
   `ggml_backend_sched_compute_splits()`, after a CPU split whose next split is non-CPU, the CPU threadpool is paused
   immediately (after the `if (!sched->callback_eval) ... else ...` block), so spinning workers do not contend with
   the GPU split's synchronous copy, kernel submission or host-staged all-reduce.  `GGML_SCHED_PAUSE_CPU_SPLIT=0`
   restores the post-graph pause; `ggml_backend_cpu_pause_threadpool` is exported under `_WIN32` and looked up
   through the CPU backend's proc-address table; `GGML_ENV_STR` is used in `ggml-backend.cpp`.
5. **The optional `0100` artifact moved with the tree.**  Inserting the pause hunk in `ggml-backend.cpp` moved the
   context of the artifact's hunk there; it was re-applied with `git am -3` (auto-merge clean, own diff unchanged),
   applies strictly on the new default tree, and its exported sha256/tree are `e03cc15b...` /
   `a75ea94962fdbd3ea005f63efd4ea348385e4f3a`.

Record: `WORKLOG.md` 261214.011; `patches/README.md` (261214.011 + block `0012`); `ENVIRONMENT.md` §5;
`DIAGNOSTIC.md` §5; `CONTRIBUTORS.md` (PR #518); `archive/work/win32-cpu-gather-handoff-r515/`.

## r520 (2026-12-14, contributor PR #502) -- the host-pool ceiling logs name the ceiling that bound, and a Windows-only attribution is proved neutral on Linux at RUNTIME rather than by the preprocessor

1. **The three host-pool scaling log strings name the ceiling that actually bound.**  On Windows HIP the
   `MOE_HOST_POOL_WIN32_SHM_PCT` ceiling (or the 30 %-of-`MemAvailable` fallback when the D3DKMT query is
   unavailable) can be tighter than `MOE_HOST_POOL_RAM_PCT`, which overwrites `g_pool_ram_cap`; before r520 the
   clamp line in `pool_clamp_slots_to_ram()` and both budget strings in `pool_report_layout_once_locked()` still
   printed `MOE_HOST_POOL_RAM_PCT %d %% of MemAvailable` and `g_pool_ram_pct`.  The fold records
   `g_pool_ram_cap_src` (`0` = RAM_PCT, `1` = WIN32_SHM_PCT, `2` = WDDM fallback) and
   `g_pool_ram_cap_win32_pct` exactly where `pool_ram_cap_locked()` overwrites `g_pool_ram_cap`, adds
   `pool_ram_cap_desc()`, and widens `scaled[96]` -> `[144]` / `budget[256]` -> `[320]` (the longest Windows
   description is 76 chars, the longest `scaled` line 84 and the longest `budget` line 154).  No sizing,
   cap-selection or arithmetic line changes; the separate `host pool RAM ceiling:` INFO line still names the RAM
   ceiling when it is computed, followed by the Windows cap's own INFO line when that one binds.
2. **A change that adds code visible to the Linux compiler is neutral by construction only at RUNTIME, and the
   preprocessor-equality instrument does not apply.**  Unlike r519's `_WIN32`-only work, this adds two globals,
   a helper and the `src == 1|2` branches unconditionally; on non-Windows / non-HIP builds `src` is always 0, so
   the three lines are the pre-change text byte for byte.  Measured here: the r519 and r520 builds run the
   Flash-Next IQ4_NL `-ncmoe 48` pool arm at `MOE_HOST_POOL_RAM_PCT=15 -lv 4` and print the same three scaling
   lines with timestamps and the MemAvailable/planned figures normalised (empty diff); `MOE_HOST_POOL_WIN32_SHM_PCT`
   is inert on Linux as before.  Every checkable claim in the submission reproduced (single file, +50 / -14,
   LF-only, sha256 `273438cd...`, exact context at the block `0008` rung, 3-arch compile: gfx1201 whole-set build
   plus gfx1100/gfx1151 single-TU `rc=0` with 0 warnings); no code correction was needed.
3. **Where it landed and what it did not move.**  All three functions belong to block `0008`, so the fold amends
   only that block; block closure stays at 11 and block syntax at 76, and the rung reconciliation against r519
   reads 0 unexplained / 0 new.  The optional `0100` artifact was re-cut on the new default tree (own diff
   unchanged, only its exported commit id / index lines / sha256 moved: `e2398385...`, tree `5782bcf3...`).
4. **The Windows live arms remain the contributor's** (Windows 11, Qwen4-35B-A3B Q4_K_M `-ncmoe 48`, R9700
   gfx1201): `MOE_HOST_POOL_WIN32_SHM_PCT=30` cites the WDDM non-local reservation in the clamp and layout
   strings (checked on both `-lme auto` and `MOE_HOST_POOL_FRAC=100`), and `MOE_HOST_POOL_RAM_PCT=15` tighter
   still cites `RAM_PCT 15 % of MemAvailable`.  Verified here: `validate-set.sh` OK (strict apply/tree, optional
   strict apply/tree, rung reconciliation 0 unexplained, closure 11, syntax 76, credit 0 debt, Windows
   portability 1375 files clean), whole-set `all` build clean, `check-shlib-symbols` 16/16, coherence
   `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits` `0.000000 / 100.000 %`, `gate-host-pool`
   61/61 (every pool arm `156 chars sha=83d058e8af9c`, the 2-device `tsplit` pair `147 chars sha=e8e834bc572a`, GPU faults clean), gate 47 PASS on optional tree `5782bcf3...`, `check-gen-docs` ok, `check-windows-paths`
   safe (6267 paths), `check-module` covers all 11 arches, GPU-fault scan clean since the run window.

Record: `WORKLOG.md` 261214.013; `patches/README.md` (261214.013 amendment + block `0008`); `CONTRIBUTORS.md`
(PR #502); `optional/two-lane-prefill/README.md`; `archive/work/win32-host-pool-log-wording-r512/`.

## r521 (2026-12-14, contributor PR #503) -- the `_WIN32` all-reduce heuristic's 16-slot LRU and pool-relative byte
threshold, folded into block `0002`

1. **Small-shape tracking is a 16-slot LRU and the threshold is pool-relative bytes.**  The `_WIN32` AR queueing
   heuristic's `win32_shape_warm` gains `last_use` (stamped from `win32_flush_seen + 1`) and on a miss with all 16
   slots occupied evicts the minimum-`last_use` slot, resetting its 256-call warmup; `win32_warm_evict` is reported
   as `LRU eviction(s)` in the `-lv 4` teardown census.  The hardcoded `65536` element threshold becomes
   `call_bytes <= buf_bytes/4` (`call_bytes = ne * input_type_size`, `256 KiB` at default
   `GGML_CUDA_AR_MAX_BYTES = 1 MiB`): identical cutoff for F32 (`65536 * 4 B = 262 144 B`) and a byte-based one for
   F16/BF16 and any staging size.  Every hunk is 100% inside `#ifdef _WIN32`.
2. **The submission's claims reproduced, with one claim clarified.**  Base `v19-8e821c729-r512` tree
   `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`; applying the patch to it produces
   `1d6a6c9ad08ba52aea79712a7ee14687f3d7bac3` exactly; `+49/-23`, LF-only, sha256
   `93b1cf77720888ad321a0637f06ab065941d47365ac76a824a0624e4fbd17520`; `allreduce-hip.cu` is byte-identical
   r512..r520 so it applies zero-offset at r520.  The **“3-arch compile”** claim does not exercise the changed
   lines on Linux (the branch compiles out); this repo's evidence is instead the preprocessor proof in both passes
   with file/line pinned (host `bfd25552...`, device `343ef997...`, raw diff only `__LINE__` in
   `ggml_abort`/`ggml_cuda_error`) and a Windows-target parse (`clang -D_WIN32 -U__linux__ -fsyntax-only`, 0
   diagnostics from the file, rc=0).  The contributor's Windows arms remain theirs (Qwen4-35B-A3B Q4_K_M + MTP
   Q8_0, 2x R9700: flush counts `497/8481` main + `421/719` draft identical to r512, 4 small shapes, 0 LRU
   evictions, greedy `060f9186146dd16d` byte-identical to r512).
3. **The LRU's limit is the warmup on a miss, not a correctness gap.**  With more than 16 *simultaneously* cycling
   distinct small shapes, each miss evicts a slot and re-enters the 256-call warmup, so those calls still flush;
   the change removes the *permanent* flush-every-call state for shapes that recur within the LRU window, and the
   census names evictions.  No code correction was needed; the fold keeps the submitted patch body unchanged and
   amends only the block `0002` message with an r521 paragraph.
4. **Where it landed and gates.**  Block `0002` amended (blocks `0003`-`0300` replayed cleanly); optional `0100`
   re-cut on the new default tree (own diff unchanged, sha256 `4e61a7ba...`, tree `65f72b48...`, strict apply).
   Verified on tree `b626ca2b2ebd` / optional tree `65f72b48...`: `validate-set.sh` OK (strict apply/tree, optional
   strict apply/tree, rung reconciliation 0 unexplained / 0 new, closure 11, syntax 76, credit 0 debt, Windows
   portability clean), whole-set `all` build clean, `check-shlib-symbols` 16/16, coherence `111 chars
   sha=7e6229b260f6` == r520, canonical `gate-prefill-logits` `0.000000 / 100.000 %`, `gate-optional-build` PASS,
   `check-gen-docs` ok, `check-windows-paths` safe (6270 paths), `check-module` covers all 11 arches, GPU-fault
   scan clean.

Record: `WORKLOG.md` 261214.015; `patches/README.md` (261214.015 + block `0002`); `DIAGNOSTIC.md` §6;
`CONTRIBUTORS.md` (PR #503); `optional/two-lane-prefill/README.md`; `archive/work/win32-ar-lru-threshold-r512/`.

## r522 (2026-12-14, contributor PR #504) -- the remaining `_WIN32` blocking-site `comm_flush` hooks, folded additively into block `0016`

1. **The r484 blocking-site flush engine gains the remaining sites the r484 review named.**  Contributor PR #504
   adds 19 hook sites across 14 functions in `ggml/src/ggml-cuda/ggml-cuda.cu` (`+63/-0`, 18 hunks, all inside
   `#if defined(_WIN32) && defined(GGML_USE_HIP)`): `buffer_init_tensor`'s padded memset,
   `async_input_arm_locked`'s ring allocation, `buffer_cpy_tensor`'s and `buffer_cpy_tensor_n`'s
   synchronizations, `kv_stage_seg_grow`, `kv_stage_mirror_fill`, `kv_stage_ring_resize`,
   `kv_stage_mirror_refresh`, `kv_region_init_tensor`, `kv_region_dev_stage`, the three `rows_from_host`
   synchronizations, `ggml_cuda_host_malloc`, `set_tensor_2d_async`'s splice-ring growth and event wait, and the
   pre-capture entry immediately before `ggml_cuda_lock_counter.fetch_add(1)` (the wrapper's capture guard is
   still false there, so the flush drains the comm domains before `kv_stage_capture_begin` and
   `graphInstantiate`; a hook inside those would be vacuous because `lock_counter > 0`).  Both
   `GGML_CUDA_WIN32_SITE_FLUSH` and `GGML_CUDA_AR_WIN32_FLUSH` stay default on, and the capture guard lives in
   the wrapper.  No Linux code is reachable: every added line compiles out.
2. **The submission's checkable claims reproduce, with two wording corrections.**  Base `v19-8e821c729-r512` tree
   `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` -> `6d34eed7d9156c13ccd46b9496d7d2b44fd4dacf` exactly;
   `+63/-0`, LF-only, sha256 `902963e6276201f0add404da5aed4ec51d7e9097910a58817c9dfd6e487b68d1`; it applies
   cleanly at the r521 block-`0016` rung (`ggml-cuda.cu` is byte-identical from block `0016` to `0300`).  Linux
   neutrality is the preprocessor instrument: both full-TU passes are byte-identical with source path and
   diagnostic line numbers pinned (host
   `27713c8ee26b9b9f9131b299fd4fafe2781448b7b0700f92b8173472471322cf` / device
   `c578b5a53ea4854d4a250272663d600e8213fc556e2503019c6ab062e137d374`; 6 591 028 / 6 591 924 bytes).  The
   Windows branch parses (`clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`): the same 2
   pre-existing errors and 695 warnings before and after, no diagnostic at any added line.  The submission's
   `3-arch compile` claim does not exercise the branch on Linux; here the gfx1201 whole-set build is clean and
   gfx1100/gfx1151 single-TU `ggml-cuda.cu` cross-compiles are `rc=0` with the same 5 pre-existing warning
   locations.  (**Wording corrections:** the body says `18 hooks across 14 functions`; the patch has 18 hunks
   carrying 19 sites, one hunk in `set_tensor_2d_async` carrying two.  And `the remaining mid-run host-blocking
   sites` is the r484 list's set, not a proof of exhaustiveness -- staged `rows_from_host`'s
   `ggml_cuda_pin_chunk` can allocate before a flush, and teardown/diagnostic helpers remain unhooked, which is
   why the heuristic stays the additive backstop.)
3. **Where it landed and gates.**  Folded into block `0016` (the r484 rung; blocks `0017`/`0018`/`0300` replayed
   strictly and the folded tip tree equals the r521 tip with the submission applied); optional `0100` re-cut on
   the new default tree (own diff unchanged, sha256 `cf5b89e0...`, tree `cd53a423...`, strict apply).  The
   contributor's Windows live arms remain theirs (Windows 11, 2x R9700, Qwen4-35B-A3B Q4_K_M + MTP Q8_0: census
   `19269 (alloc=102, sync=19167)` -> `19622 (alloc=111, sync=19511)`, `SITE=1, HEUR=0` graphs reused 100, pp
   2150.4 / tg 127.9 t/s, clean greedy `060f9186146dd16d` == r512).  Verified on tree
   `4fd669ffb13828ffcdc0a1e661b9409ea3747f0d` / optional tree `cd53a4234606416911cbacc626529fee7b412930`:
   `validate-set.sh` OK (strict apply/tree, optional strict apply/tree, rung reconciliation 0 unexplained / 0 new
   vs r521, closure 11, syntax 76, credit 0 debt, Windows portability clean), whole-set `all` build clean,
   `check-shlib-symbols` 16/16, coherence `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits`
   `0.000000 / 100.000 %`, `gate-optional-build` PASS, `check-gen-docs` ok, `check-windows-paths` safe (6273
   paths), `check-module` covers all 11 arches, GPU-fault scan clean since the run window.

Record: `WORKLOG.md` 261214.017; `patches/README.md` (261214.017 + block `0016`); `DIAGNOSTIC.md` §6;
`CONTRIBUTORS.md` (PR #504); `optional/two-lane-prefill/README.md`;
`archive/work/win32-site-flush-remaining-r512/`.

## r523 (2026-12-14, contributor PR #522) -- bounded banded state streaming, compact 2-D splice and Windows VMM host binding, folded into blocks `0012` + `0014`

1. **The state copy no longer has a `LLAMA_STATE_ASYNC_MAX_MIB` cliff.**  Contributor PR #522
   (`@zhq445078388`, register in `CONTRIBUTORS.md`) replaces the hard refusal above the cap with
   bounded bands through the existing per-device packed pinned stage: `state_stage_dev_begin` can plan
   without allocating, `llama_state_build_bands` splits oversized slices on row or 64-byte-aligned 1-D
   boundaries, packs bands to a per-device budget `<= max_bytes / (n_slots * n_dev)`, and runs 2-slot
   ping-pong on the existing 8 per-backend events (single slot + per-band sync when a backend has no
   events).  `LLAMA_STATE_BANDED=0` restores the pre-r523 refusal for A/B.  The host splice is a
   compact 2-D descriptor with contiguous runs collapsed to 1-D and a scoped worker pool reused across
   the flush, preserving the r152 streaming-copy rule.  On the host side the per-device `ROCm_Host`
   buffer type carries `&dev_ids[device]` and the allocator/pin chunk call `ggml_cuda_set_device`
   before `cudaMallocHost`; under `_WIN32 && GGML_USE_HIP`, foreign-device pinned pointers on
   owner-only VMM (`--kv-window`) regions bounce through the owning device's pin chunk in the setter,
   getter, KV-region row helpers and their fallbacks.
2. **Every checkable claim reproduced; three corrections were folded.**  Applying the submitted patch
   (`+750/-269`, 4 files) to r517 tree `8447a0230d2f99b8` gives its claimed patched tree
   `f68bbe932f951ceb` exactly; it rebases onto r522 with only the block-`0016` `rows_from_host`
   flush-hook context moved.  Corrections: (a) the band `dev_cap` floor is now 64 B instead of 1 MiB,
   so the staged-byte bound `n_slots * sum_j(max_dev_need[j]) <= max_bytes` holds for every positive
   MiB-granular `LLAMA_STATE_ASYNC_MAX_MIB` (the 1 MiB floor could exceed a small cap on a
   multi-device split); (b) the cap bounds the **staged bytes**, not the pinned allocation, because
   `state_stage_dev` still rounds each grow-only region up to 16 MiB -- the submission's "strictly <=
   MAX_MIB pinned" wording was corrected (their own `MAX_MIB=16` row shows 32 MiB pinned on 2
   devices); (c) the Win32 foreign-pinned bounce now covers the per-row `rows_to_host` fallback and
   the `rows_from_host` fallback (`GGML_CUDA_STAGE_PIN=0` / oversized rows / declined staging) as well
   as the tight and staging paths, so the "all four VMM transfer paths" claim is true rather than only
   true on the default bounce branch.
3. **Linux is a real win, not a Windows-only story.**  Measured here (gfx1201, ROCm 10.2, 2x R9700,
   `-sm tensor`, Qwen3.8-27B-Q4_K_M, 20 350-token prompt = 1 406.5 MiB state): `MAX_MIB=256` streams in
   12 bands / 2 slots with save ~97 ms / restore ~97 ms vs the synchronous pre-r523 path ~197 ms /
   ~220 ms, matching unbounded `MAX_MIB=2048` (~95 / ~101 ms) at ~256 MiB staged instead of ~1.4 GiB.
   Qwen4-35B-A3B `KV_WINDOW=4096` restores a 505.0 MiB state (5 bands, 11 mirrored slices)
   byte-identically; canonical, `-sm layer`, 1-GPU and `KV_WINDOW=4096` gate arms are byte-identical
   to `LLAMA_STATE_ASYNC=0`.  `gate-state-pipe.sh` now has `banded`/`banded0` arms with a census check
   (max 28 bands at `MAX_MIB=16`, kill-switch emits no band census).
4. **Where it landed and gates.**  Blocks `0012` + `0014` amended (block `0016` replayed with its
   r522 flush hooks preserved; no new block, closure 11, syntax 76, rung reconciliation 0 unexplained /
   1 new env `LLAMA_STATE_BANDED`).  Verified on tree `7bf277680f20441042d037f3d9d12f1ab67ddf64` /
   optional tree `86992f564d0013f81ad6d87a6e4d7af7251564e2`: `validate-set.sh` OK, whole-set `all`
   build clean, `check-shlib-symbols` 16/16, coherence `111 chars sha=7e6229b260f6`, canonical
   `gate-prefill-logits` 0.000000 / 100.000 %, `gate-state-pipe` PASS canonical and `KV_WINDOW=4096`,
   `gate-ckpt-reuse` PASS, `test-backend-meta-plan` 26/26, `test-llama-context` unchanged (17 pass / 1
   skip / 1 known `rf` failure), `gate-optional-build` PASS, `check-gen-docs` ok, `check-windows-paths`
   safe, `build-containers --check-module --force` covers 11 arches, GPU-fault scan clean.  The
   contributor's Windows live arms remain theirs.

Record: `WORKLOG.md` 261214.019; `patches/README.md` (261214.019 + blocks `0012`/`0014`);
`ENVIRONMENT.md` §4; `DIAGNOSTIC.md` §4; `CONTRIBUTORS.md` (PR #522);
`optional/two-lane-prefill/README.md`; `archive/work/state-pipe-banded-streaming-r517/`.

## r524 (2026-12-14, GitHub issue #523, @DanoPTT) -- the pool-backed gather/stage decision must agree with the pipeline's width gate, and the gather sample must be read one graph late

1. **A split the pipeline will not stage must GATHER, not fall through to the serial whole-table upload.**
   `sched_input_gatherable`'s mode-1 (pool-backed) branch asked `sched_stage_exposure_decides` before applying
   `sched_stage_min_tokens`, while `sched_pipe_split_set` enforces that gate when it sizes the pipeline: a split
   below the gate was told "stage" by the selector, refused by the pipeline, and took the serial whole-table
   host upload instead of the gather.  On the reporter's Flash-Next IQ4_XS + MTP shape (`--host-experts pool`,
   150k cached prefix) the first ubatch of a 25-67-token turn is 16..63 tokens; the serial upload moves ~46 GiB
   for a few dozen tokens (the 4-11 s stall in issue #523).  The gate check now returns GATHER before the
   selector, matching the pipeline's own predicate.
2. **The issue #368 gather-read sample was never recorded because its mirror event is asynchronous.**
   `moe_cache_gather_read` returns the last COMPLETE copy of the device counter (an event is recorded behind the
   async D2H); reading it at the END of the graph that issued the gather, as the old sampler did, normally sees
   the pre-graph value and records a zero delta, leaving `tr_gather_bpt == 0` for the whole run.  Every
   >=64-token prefill then fell back to the unmeasured exposure rule and staged whole tables regardless of
   width (83/124/331-token appends after the big prefill: 2042/2077/2129 ms).  The sample is now taken at the
   START of the next graph (one-graph delay) against the previous graph's own widest hosted-set token count;
   the existing wider-sample / minimum-at-width rule is unchanged.  Measured here: at 8188 tokens fill
   5.93 MB/tok vs measured gather 4.91 MB/tok = 1.21x -> STAGE (9884-token prefill 6273 ms); at 41/83/124/125/
   331 tokens the ratio is far above the 2.0x gather threshold -> GATHER (502/705/754/786/1006 ms).
3. **Both decisions are transport choices, so text is identical by construction; the oracles are the gate
   `scripts/gate-stage-keepup.sh` (sections A-G, text identical across default/decline/kill-switch and
   pipeline on/off), `scripts/gate-host-pool.sh` (61/61, one text per shape), and the canonical prefill-logit
   gate 0.000000 / 100.000 %.**  The optional `0100` two-lane refactor carries the same `pipe_begin`/`pipe_end`
   sample seam; its re-cut had to resolve that hunk to the delayed-sample design (optional tree
   `9c81ec319b8cec299f11b00de4d7f4507a89133b`).

Record: `WORKLOG.md` 261214.021; `patches/README.md` (261214.021 + block `0012`); `CONTRIBUTORS.md` (issue #523);
`optional/two-lane-prefill/README.md`.

## r525 (2026-12-14, contributor PR #514, @zhq445078388) -- the host-staged full-duplex N-GPU large-tensor all-reduce

1. **What it is and where it can fire.**  `ggml_cuda_ar_large_kernel` replaces the internal pipeline's
   large-tensor path (`>= copy_threshold`, `!p2p_large`, `!fused`): one launch per up-to-16 MiB wire chunk over
   `host_large` as two 16 MiB planes, ~2 MiB full-duplex stages split across the lower/upper halves of a
   256-thread block, 8 blocks (`<= 6 MiB` wire) or 16, `float4` at 2 ranks and canonical rank order at 3+.
   `GGML_CUDA_AR_LARGE_KERNEL=0` restores the fallback; `GGML_CUDA_AR_LARGE_BLOCKS` overrides the count
   (clamped to 64).  The Linux default `auto` chain routes large tensors to the delivery's own copy-engine arm
   in `ggml-cuda.cu`, not the internal pipeline, so this kernel is reached on Windows' default internal chain,
   `GGML_CUDA_ALLREDUCE=internal`, and the collective module when P2P_LARGE is off (`GGML_CUDA_AR_INIT_P2P_LARGE`
   is on for the module, so the module's default stays the peer-pulled copy-engine path).
2. **Arithmetic and non-vacuity.**  2 ranks are bit-identical to the previous copy-engine path (KLD
   `0.000000 / 100.000 %` on the 3-device 9B tensor arm's 2-device sibling; greedy hash `1de99b7e6ee6`
   unchanged).  3+ ranks sum in canonical rank order instead of own-first-then-peers, so they are bit-identical
   **across ranks** but not bit-identical to the old chunked order: measured `0.000040 KLD / 100.000 %`
   same-top-p on Qwen3.5-9B-Q8_0 3-device `-sm tensor` (within the 0.005 floor).  The `-lv 4` teardown line
   `host-staged large-tensor kernel: N call(s), M chunk(s) served` is the path's census (63/63 on the
   long-prompt arm, absent on a short-prompt arm that never reaches it); no GPU faults were recorded.
3. **Review corrections folded (the submission's order was unsafe).**  (a) The stage fences were
   `__syncthreads(); __threadfence_system(); signal`, so tid 0 could publish the arrival token before the other
   threads' system fences ran; both stages now fence every thread, then barrier, then publish (the chunked
   kernel's order).  (b) The upper-half broadcast used bare `__shfl(ok, 0)` with the 32-lane `WARP_SIZE`,
   which is not Wave64-safe; it uses `ggml_cuda_get_physical_warp_size()` and `ggml_cuda_shfl`.  (c) The new
   `_WIN32` queueing branch ignored `GGML_CUDA_AR_WIN32_FLUSH=0` and counted chunks as AR calls; it now counts
   AR calls and honours the switch (the default queues every rank at every chunk's spin barrier; `=0` queues
   only the end of a multi-chunk AR).
4. **Claim corrections.**  The submission's `+490/-3` is `+487/-3` (490 changed lines); "0 extra host RAM"
   is `POOL_SIZE * n * 64 * 64 B` (~16 KiB for 2 devices) of pinned arrival ring; `LARGE_KERNEL=0` restores
   the fallback arithmetic but on 3+ ranks keeps the unused `dev_tmp` skipped.  The submission's Windows
   WDDM `llama-bench` tables and custom 3/4-rank stress harness remain the contributor's (no Windows host here;
   three GPUs here cannot exercise 4 ranks).
5. **Measured here (gfx1201, ROCm 10.2, `GGML_CUDA_ALLREDUCE=internal`).**  `llama-bench pp512` on
   Qwen3.8-27B-Q4_K_M: 2 devices 1953 -> 2078 t/s (+5.1 % vs copy-engine fallback; 1967 with
   `COPY_THRESHOLD=0`), 3 devices 1797 -> 1937 t/s (+7.8 % vs chunked fallback).  Greedy text identical to
   the pre-change build on 2 and 3 devices and with `LARGE_KERNEL=0`, `LARGE_BLOCKS=1/64` and
   `BF16_THRESHOLD=0`.  The fold touches blocks `0002`, `0003`, `0007`, `0012` and `0016` (no new block;
   closure 11, syntax 76); `GGML_CUDA_AR_LARGE_KERNEL` is `DIAGNOSTIC.md` §6 and
   `GGML_CUDA_AR_LARGE_BLOCKS` is `ENVIRONMENT.md` §6.

## r526 (2026-12-14, contributor PR #519, @zhq445078388) -- native mixed K/V in QSA/QSA3 and the compiled-pair context gate

1. **QSA/QSA3 mixed pairs are real native arms, and the default pair list is untouched.**  `flash_attn_qsa` is
   templated on `<D, type_K, type_V>` with a native K=Q8_0 / V=`q4_0|q5_1` dequant staging arm;
   `qsa3_pack_values_{q4_0,q5_1}_kernel` packs natural V views directly for the F16 QSA3 blocks.  The pack path is
   restricted to the **mixed** pair (K=Q8_0, V=`q4_0|q5_1`): diagonal `q4_0/q4_0` and `q5_1/q5_1` qwen4exp
   prefill paths keep their graph F16-cast V pack (the submission's production code allowed direct V packing for
   any K, disagreeing with its own test helper and changing diagonal behavior without an oracle; the fold
   restored the K=Q8_0 restriction across `qwen4exp.cpp`, `fattn-qsa3.cu` and `ggml.c`).  `GGML_CUDA_FA_QUANTS`
   stays seven diagonal pairs; `test-backend-ops -o FLASH_ATTN_QSA` is **53/53** (33 diagonal + 20 mixed cases:
   VEC D=128/256, GQA 8/12 and QSA3 packed WMMA GQA 8/12) on both the default and the mixed-pair builds.
2. **The context gate now refuses an uncompiled mixed pair instead of silently running it on CPU.**
   `llama_kv_mixed_pair_supported()` builds minimal FLASH_ATTN_EXT (and, for qwen4exp, FLASH_ATTN_QSA) probe
   tensors and asks each KV layer's assigned device via `ggml_backend_dev_supports_op()`.  On the default build
   `-ctk q8_0 -ctv q4_0|q5_1` is cleanly refused at context creation on Qwen3.8-27B and Qwen4-35B-A3B with the
   `"models require the same K and V cache types"` message (previously Qwen3.8-27B was accepted and every FA node
   was placed on the CPU; Qwen4-35B-A3B was refused by the old QWEN4EXP check).  On a build that lists the pair,
   both models run both mixed pairs with zero `assigned to device CPU` at `-lv 2`; `GGML_CUDA_FA_KV_MIXED=0`
   makes the pair unsupported and the context is refused (so `DIAGNOSTIC.md` §8's old "gate still accepts, =0 is
   only an A/B staging arm" text was stale and is corrected).
3. **A log-grep gate arm must raise the verbosity the message lives at.**  The submission's new
   `scripts/gate-mixed-kv.sh` qwen4exp arm grepped for the `resolve_fused_ops` device-mismatch warning while
   running `llama-cli` at its default ERROR threshold, so the check was vacuous (measured on unpatched r525:
   the WARN is absent with no `-lv` and present at `-lv 2`).  The arm now passes `-lv 2`.  This is the same
   AGENTS.md `-lv` mapping that hides library INFO/WARN below level 2/4.
4. **Where it landed / what did not change.**  All six files' final shapes live in block `0012` (the QSA kernel
   template and QSA graph/context seams are already there); the block `0300` error line carries the new
   compiled-pair message.  No new block; closure 11, block syntax 76.  The mixed real-model measurements in the
   submission's README were run together with #520; the QSA mixed support is self-contained without #520 and
   #520's alloc/host fixes are separate.  `scripts/gate-mixed-kv.sh --build`, `check-shlib-symbols.sh`,
   `check-offline-tests.sh`, `gate-prefill-logits.sh`, the whole-set `all` build, coherence and the optional
   `0100` re-cut are the gates.

Record: `WORKLOG.md` 261214.025; `patches/README.md` (261214.025 + block `0012`); `CONTRIBUTORS.md` (PR #519);
`DIAGNOSTIC.md` §8; `MANIFESTS.md` gate 7; `optional/two-lane-prefill/README.md`; `archive/work/qsa-mixed-kv-r515/`.


## r527 (2026-12-14, contributor PR #520, @zhq445078388) -- mixed-KV FA host/scratch sizing and asymmetric K/V cell geometry in the KV window and attendance pool

1. **A compiled mixed pair reads both K and V natively, so the host-stage query and the F16-scratch sizing must both say so.**
   `ggml_cuda_fattn_kv_pair_native_host()` required `tile == type_k && tile == type_v`, which a mixed pair can never
   satisfy (the tile type is K's q8_0 while V is q4_0/q5_1); it now returns true for a compiled mixed pair (the
   `--fit` / memory-breakdown staging reserve is 0 for it).  `ggml_cuda_flash_attn_ext_get_alloc_size()` reserved a
   whole-cache F16 scratch for a pair its TILE (non-indexed) or MMA instance reads natively; it now skips it when
   `ggml_cuda_fattn_tile_kv_mixed_ok(K, V)` holds, matching the launcher's `need_f16_K/V`.  The band predicate's
   mixed term carries the same `ggml_cuda_fattn_tile_kv_mixed_compiled(V->type)` guard as
   `ggml_cuda_flash_attn_ext_supported()`.  Measured on gfx1201/ROCm 10.2 with the mixed-quant build: `test-backend-ops
   -o FLASH_ATTN_EXT` 7750/7750 default (mixed0/native0 7734/7734), `FLASH_ATTN_QSA` 53/53, width purity `maxdiff 0`
   on q8_0/q8_0 and both mixed pairs, greedy text on all three, and no GPU fault.
2. **`--kv-window` and the attendance pool accept asymmetric K/V cell strides.**  `kv_window_setup()` rejected a cache
   unless every operand had the same row size (`ck == cell && cv == cell`), even though the VMM region growth
   (`ggml_backend_cuda_kv_region_grow_cells`) and the KV stage ring already used each tensor's own `nb1`.  It now
   tracks uniform `cell_k` and `cell_v` separately and accumulates `cell_sum += ck + cv` per layer (`cell_all =
   cell_sum * n_stream`), with the same separate tracking in the attendance-pool geometry check.  Verified on
   gfx1201: a Qwen3.8-27B-Q4_K_M `q8_0/q4_0` cache at `-c 24576 --kv-window 4096` enabled the window (1088 B K / 576 B
   V per cell), made 64 host mapping flips with no `refusing to flip`, and read the same greedy text as the no-window
   arm (`52 chars sha=b3de97c70c88`); Qwen3.6-35B-A3B and Qwen4-35B-A3B-UD-Q4_K_XL on 2 devices `-sm layer` also
   enabled it.  Default/coherence path unchanged (`111 chars sha=7e6229b260f6`; canonical prefill-logit 0.000000 /
   100.000 %).
3. **The submitted attendance-pool relaxation needed its assert correction.**  `ggml_kv_pool()` (`ggml.c`) and
   `ggml_cuda_kv_pool()` (`kv-pool.cu`) still asserted `mirror_k->type == mirror_v->type && pool_k->type ==
   pool_v->type`, so the moment the pool geometry check accepted a mixed pair the graph build aborted
   (`GGML_ASSERT(mirror_k->type == mirror_v->type && pool_k->type == pool_v->type) failed` at `ggml.c:6008`).  The
   fill and verify kernels already copy/check each operand with its own row stride, so the asserts now require
   `mirror_k->type == pool_k->type` and `mirror_v->type == pool_v->type` plus the shared cell grid (and the V-side
   `ne[1]`/4-byte-row checks).  Verified on Qwen4-35B-A3B-UD-Q4_K_XL (`-sm layer`, 2 devices, `-ctk q8_0 -ctv q4_0`,
   `LLAMA_QSA_DENSE_DECODE_UNTIL=0 LLAMA_QSA_DENSE_SHORTCUT=0 --kv-attendance-pool on`): `ATTENDANCE POOL ENABLED`,
   675 claims / 62976 ids / 238 resolves, no `KVPOOL_BAD`, same greedy text as the pool-off arm (`128 chars
   sha=46abf3608b8f`).
4. **Gates on tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523` (optional tree
   `dd42d89113418b0fa115fb10e028581934a1bbf7`).**  `validate-set.sh` OK (strict apply/tree, optional strict apply/tree,
   rung reconciliation 0 unexplained / 0 new, closure 11 = baseline, block syntax 76 = baseline, credit 0 debt,
   Windows portability/system-header/hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` 16/16;
   `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6285
   paths); `gate-mixed-kv.sh` 13/13 (`FLASH_ATTN_EXT` 3 arms, `FLASH_ATTN_QSA` 53/53, width/text/refusal/qwen4exp);
   `gate-kv-window-split.sh` PASS; `gate-kv-residency.sh --window-only` PASS 19/19 and `--pool-only` PASS on the
   default path (run with `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"` -- the documented gfx1201/ROCm 10.2
   quarantine-control environment fact from r518); `gate-prefill-logits.sh` 0.000000 / 100.000 %;
   `gate-optional-build.sh` (gate 47) PASS on the optional tree (`all`, 16/16 shlibs); GPU-fault scan clean.
   The contributor's Windows arms remain theirs.


## r528 (2026-12-15, contributor PR #526, @zhq445078388) -- the RDNA4 MMB and routed-expert predicates encode each layout's vector-load width, and the write-back's 16-byte store is part of the predicate

1. **What the alignment guards are, and why they are correctness not tuning.**  The RDNA4 MMB dense kernels and the
   routed-expert k-quant kernels dereference weight blocks through vector types (`uint4` / `uint2` / `uint32_t` /
   `uint16_t` / `const int4 *` / `__builtin_assume_aligned(b, 2)`) and read `src1` through `const float4 *`; the
   admission predicates assumed 16-byte or 32-byte aligned GGUF weights and pool activations, which normal model
   tensors are, but an arbitrary-offset `ggml_view_*` is not.  The predicates now check the base pointer (and, for
   the routed-expert weight, the row/expert strides) against the width the kernels actually issue:
   `mmb_fp8_supported_mm()` — `src0->data` 16 B for Q4_K/Q5_K (`uint4`), 4 B for IQ4_XS/Q8_0/IQ4_NL (`uint32_t`),
   2 B for Q6_K (`uint16_t` / the offset-aligned 32-bit loads in `mmb_ld8_u32_2b`), `src1->data` 16 B, `dst->data`
   4 B; `mmb_i8_supported_mm()` — `src0->data` 8 B for Q4_K/Q5_K/IQ4_XS (`uint2`), 2 B for Q6_K/Q8_0/IQ4_NL
   (`uint16_t`), `src1->data` 16 B (`mmb_i8_cvt_f32_fwht256_kernel` reads `float4`), `dst->data` 4 B;
   `mmb_q80_i8_supported_mm()` — `src0`/`src1`/`dst` 4 B with null-safe checks; `mkqf_glu_shape_ok()` /
   `mkqf_mul_mat_id()` — `src1->data` 16 B, weight base/`nb[1]`/`nb[2]` 16 B for Q4_K/Q5_K and 2 B for
   Q6_K/IQ/Q2_0, and `dst`/`glu_dst` 16 B.  The predicates already require contiguity and a K multiple of the
   type's k-alignment, so checking the base pointer covers the row stride for the dense arms; the routed-expert
   weight can be a strided view, so its strides are checked explicitly.  A declined misaligned view falls back to
   MMQ; non-RDNA4 is inert by construction (the arch check returns before the guards).
2. **The submission's two guard widths were too narrow, and the fold corrected both.**  (a) `mmb_fp8_supported_mm()`
   checked `src1->data` at 4 B, but `mmb_cvt_f32_fp8_row_1pass_kernel` / `_2pass_kernel` cast it to
   `const float4 *` — 16 B is required, matching what the `mmb_i8` arm already checked for
   `mmb_i8_cvt_f32_fwht256_kernel`.  (b) `mkqf_mul_mat_id()` and `mkqf_glu_shape_ok()` checked `dst` / `glu_dst` at
   4 B, but the write-back takes a `float4` store when `(stride_col_dst | i0) & 3 == 0`; that predicate checks
   the stride and the row offset, not the base pointer, so a 4-aligned base would still issue a misaligned
   `float4` store — the guard is 16 B.  (The submission's prose names `mmb_i8_fwht_act_kernel` and
   `mkqf_f32_to_f16_*` are the tree's `mmb_i8_cvt_f32_fwht256_kernel`, `mmb_cvt_f32_fp8_row_*`,
   `mkqf_rows_to_f16` / `mkqf_flat_to_f16`.)
3. **Where it landed / gates on tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52` (optional tree
   `0006c9ceef9f24698e34a8a147822120b3f898c8`).**  Block `0006` only (both TUs' code lives there; closure 11,
   block syntax 76); `validate-set.sh` OK, whole-set `all` build clean, `check-shlib-symbols` 16/16,
   `check-offline-tests` PASS (4 environment-exempt), `check-gen-docs` ok, `check-windows-paths` 6289,
   `gate-optional-build` PASS (all, 16/16 shlibs), coherence `111 chars sha=7e6229b260f6`, canonical
   `gate-prefill-logits` 0.000000 / 100.000 %, `test-backend-ops MUL_MAT_ID` 1527/1527, `MUL_MAT Q8_0` 127/127,
   `MUL_MAT Q4_K` `MMB_I8=1` 159/159 and `MMB_FP8=1` 158/159 (expected E4M3 NMSE 0.001336 > 0.0005),
   `gate-mmb-fp8.sh --skip-kld` PASS, `gate-mmb-i8.sh --skip-kld` PASS (14/0/4), Qwen3.6-35B-A3B-UD-Q4_K_M
   prefill text `73 chars sha=86b7f9b5aa80` twice with `MOE_KQ_CENSUS f16=156 f16_declined=0 f16_glu=78`,
   gfx1100/gfx1151 single-TU compiles clean, GPU-fault scan clean.  The contributor's Windows/gfx1201 arms remain
   theirs; the non-RDNA4 gate arms are owed on those boxes per the gates' own SKIP notes.

## r529 (2026-12-15, contributor PR #527, @zhq445078388) -- the RDNA4 quantized dense activation cache is keyed by shape and converter kind, and a reused pool buffer keeps its original capacity

1. **What the cache is and why the key matters.**  `mmb_fp8_activation()` (opt-in `MMB_FP8`),
   `mmb_i8_activation()` (opt-in `MMB_I8`) and `mmb_q80_i8_activation()` (default-on `MMB_Q80_I8`) all store
   their converted-activation buffers in the shared per-context list `g_mmb_fp8_act`, cleared at graph
   end/begin.  Matching an entry only on `(root, src1->data, n_bytes)` is not a valid key: both the Q8_1 per-32
   arm (`n_pairs = (K>>6)*T`) and the FWHT-256 arm (`n_scales = (K>>8)*T`) derive `total_bytes` from `T*K`
   alone, so two reshaped views of the same root at the same data pointer with equal products (e.g.
   `[K=256,T=512]` vs `[K=512,T=256]`) collide and reuse bytes laid out for the other shape; the list is also
   shared by three converters with different scale layouts.  `mmb_fp8_act_entry` now carries `K`, `T` and
   `kind` (`MMB_ACT_FP8` / `MMB_ACT_I8_FWHT256` / `MMB_ACT_Q8_1_PER32`) and requires all of them on lookup.
   (`kind` is currently also mutually exclusive at runtime by predicate ordering; recording it is the cache's
   own contract.)
2. **Pool buffer capacity is separate from the tensor's byte count.**  On eviction the oldest entry's buffer is
   reused when `cap_bytes >= total_bytes`; the re-pushed entry must keep the buffer's ORIGINAL capacity, not
   overwrite it with the new smaller `total_bytes`.  The previous code wrote the smaller size back, so a
   buffer allocated for a large activation permanently recorded the smaller size after serving a smaller one
   and was killed on the next larger activation.  `cap_bytes` equals the size the buffer was created with and
   the `pool_stack_push()` registration is unchanged.
3. **`view_src` unwrapping is defence-in-depth, not a separate reachable bug.**  `ggml_new_tensor_impl()`
   flattens a nested view to its root at creation (`if (view_src->view_src) { view_offs += ...; view_src =
   view_src->view_src; }`), so ordinary graph views already have a one-hop `view_src`.  The new
   `mmb_fp8_act_root()` walks the chain with the same `while (r && r->view_src)` form used by GDN/dsv4/MMB
   sites, which is safe against locally constructed view slices.  The submission's claim of a reproduced
   nested-view bug is overstated on that point; the code is kept.
4. **Where it landed / gates on tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` (optional tree
   `d10796193322d81b78de5fb61830f72b0af49cdd`).**  Block `0006` only (blocks `0007`-`0300` replayed strictly;
   closure 11, block syntax 76 unchanged); optional `0100` re-cut sha256
   `9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`.  `validate-set.sh` OK, whole-set `all`
   build clean, `check-shlib-symbols` 16/16, `check-offline-tests` PASS (4 environment-exempt),
   `check-gen-docs` ok, `check-windows-paths` 6293, `gate-optional-build` PASS (all, 16/16 shlibs), coherence
   `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, `test-backend-ops
   MUL_MAT_ID` 1527/1527, `MUL_MAT Q8_0` 127/127, `MUL_MAT Q4_K` `MMB_I8=1` 159/159 and `MMB_FP8=1` 158/159
   (expected E4M3 NMSE 0.001336 > 0.0005), `gate-mmb-fp8.sh --skip-kld` PASS (default `108 chars
   sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189 act_cvt=762 act_hit=240`), `gate-mmb-i8.sh --skip-kld`
   PASS 14/0/4 (default `sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63 act_cvt=254 act_hit=80`), gfx1100 and
   gfx1151 single-TU compiles of `mmb.cu` clean (0 warnings), GPU-fault scan clean.  The contributor's
   Windows/gfx1201 arms remain theirs; the non-RDNA4 runtime gate arms remain skipped on this gfx1201 box (the
   changed code is RDNA4-gated and compiles clean for both other arches).

## r530 (2026-12-15, contributor PR #528, @zhq445078388) -- an exact per-32 `Q8_1 x IQ4_NL` INT8-WMMA dense path is default-on on RDNA4, and it must intercept the tall-shape BF16 path before `mmb_tall_shape` decides

1. **What the arm is and why it is default-on.**  `mmb_iq4nl_exact_gemm_kernel<128,128>` / `<64,64>` and
   `mmb_iq4nl_exact_glu_kernel` (mmb.cu, block `0006`) read the native 18-byte `block_iq4_nl` (`d` + 16 packed
   nibbles), unpack `kvalues_iq4nl[16]` through 3x `v_perm_b32` into signed int8, and run
   `v_wmma_i32_16x16x16_iu8` against the exact per-32 `Q8_1` activation quantizer/cache PR #501 added
   (`mmb_q80_i8_activation`, kind `MMB_ACT_Q8_1_PER32`), accumulating with `fmaf((float) iacc * dA, dB, acc)`.
   The arithmetic is exact per-32 integer, so the only difference from stock MMQ is the FP32 split-K reduction
   order.  Admission: `IQ4_NL` dense weights, `M >= 16`, `K >= 64` and `K % 64 == 0`,
   `T >= GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (128), contiguous, non-compute weight buffer, 4-byte-aligned data;
   RDNA4 only.  Knobs `GGML_CUDA_MMB_IQ4NL_I8` (default 1, kill switch restores stock MMQ),
   `GGML_CUDA_MMB_IQ4NL_I8_GLU` (default 1), `GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (default 128); census
   `MMB_IQ4NL_CENSUS` under `GGML_CUDA_MMB_LOG=1`.  Subordinate to `GGML_CUDA_MMB=0` and the opt-in
   `MMB_I8=1` / `MMB_FP8=1` arms.
2. **It must intercept ahead of `mmb_tall_shape`, and the regression claim needs an IQ4_NL tall weight.**
   On RDNA4 `mmb_tall_shape` admits an `IQ4_NL` dense GEMM at `M <= 384, K >= 4096, T >= 2048` into the
   7-bit BF16 tile; an IQ4_NL GDN recurrent gate projection (`M=48, K=5120`) took that path and read mean KLD
   `0.016157` / max `19.05` against stock MMQ on the contributor's 15.01 GiB all-IQ4_NL requant.  The standard
   local 16.24 GiB `Qwen3.8-27B-IQ4_NL` keeps `ssm_alpha`/`ssm_beta` **F32**, so its default-vs-`MMB=0` KLD at
   `-c 2048 --chunks 4 -ub 2048` reads `0.000000` and the regression is NOT a standard-file property: it needs a
   file whose tall `IQ4_NL` weights were actually quantized.  The new arm's predicate is checked before the
   generic tall/dense path in `ggml_cuda_mmb_supported_mm`, so `M >= 16` shapes are intercepted; `M < 16`
   (the qwen4exp `hc_*_inject` M=4, below the tall tile's `tall_min_m=16`) is deliberately declined and keeps
   its pre-existing path.
3. **Measured here (gfx1201, 3x R9700, ROCm 10.2; canonical point ctx 512 / chunks 10 / `-ub 512` on
   `Qwen3.8-27B-IQ4_NL`).**  `gate-prefill-logits.sh --ab "GGML_CUDA_MMB_IQ4NL_I8=0"`: mean KLD **0.000000** /
   same-top-p **100.000 %** (base PPL 7.4023, base sha256 `109c7b14...`); fused vs unfused
   (`--ab "GGML_CUDA_MMB_IQ4NL_I8_GLU=0"`, chunks 4) **0.000001 / 100.000 %**; one greedy hash (`171 chars
   sha=c04477909872`) across default / `_IQ4NL_I8=0` / `_GLU=0` / `MMB=0`; `llama-bench` pp512/pp2048/pp4096
   **+4.5 %** on the standard file (its 257 IQ4_NL layers are mixed with Q6_K/Q8_0; the contributor's
   all-IQ4_NL file measured +9.7..11.2 %).  `test-backend-ops MUL_MAT type_a=iq4_nl` **97/97** default
   (`gemms=4 dense_128=1 dense_64=3`) and **97/97** with `MIN_T=16` (`gemms=13 dense_128=3 dense_64=10`,
   `fallback=2` with `m_lt_16=1,k_not_mult=1`); `MUL_MAT_FUSION iq4_nl` 1/1; `MUL_MAT Q8_0` 127/127;
   `MUL_MAT_ID` 1527/1527.
4. **The submission's one test case left the dense kernels unreached at the default `min_t`; the fold added
   four.**  At `MIN_T=128` the pre-existing IQ4_NL `MUL_MAT` eval cases never reach the arm (`gemms=0` before the
   fold), so the submission's only added case (one `MUL_MAT_FUSION iq4_nl`, which reaches the fused lane) gave
   no oracle for either dense tile.  The fold adds `m=48,n=257,k=320` and `m=193,n=257,k=320` (`<64,64>`, partial
   M/T), `m=128,n=128,k=64` (aligned minimum) and `m=1024,n=1024,k=64` (`<128,128>`, 64 workgroups past the
   `nsm*2` threshold); the two tile geometries are now both exercised at the default.
5. **`MMB_IQ4NL_CENSUS` is NOT silent on every non-RDNA4 prompt.**  On gfx1100/gfx1151 a long prompt is served
   by the generic non-RDNA4 MMB dense path and prints no line, but a prompt in `[128, mmb_min_t)` is declined at
   the `non_rdna4` fallback and the census prints `non_rdna4>0` -- the same pattern as `MMB_Q80_CENSUS`.  Runtime
   inertness was verified on both boxes (default text == `_IQ4NL_I8=0`), and `mmb.cu` compiles clean on
   gfx1100/gfx1151.
6. **Where it landed / gates on tree `f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f` (optional tree
   `b4bf0a2971eb7b142d77b93cf9e5db76368a021d`, sha256
   `9bba6661966a41c89005eb8c742ff3e033e2bd05f2940a1b3a731b3fdc2bb56e`).**  Block `0006` only (blocks
   `0007`-`0300` replayed strictly; closure 11, block syntax 76).  `validate-set.sh` OK; whole-set `all` build
   clean; `check-shlib-symbols` 16/16; `check-offline-tests` PASS (4 environment-exempt); `check-gen-docs` ok;
   `check-windows-paths` 6296; `gate-optional-build` PASS (all, 16/16 shlibs); coherence `111 chars
   sha=7e6229b260f6`; canonical `gate-prefill-logits` 0.000000 / 100.000 %; `gate-mmb-fp8.sh --skip-kld` PASS
   (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189`); `gate-mmb-i8.sh --skip-kld` PASS
   14/0/4 (default `sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63`); gfx1100/gfx1151 compile + runtime
   inert; GPU-fault scan clean.  The contributor's Windows/gfx1201 arms remain theirs.


## r531 (2026-12-15) — the RDNA3_5 few-row MMQ WMMA exception is removed and the arm is deleted (no tombstone)

1. **The exception and the reproducer.**  D112 made upstream's few-row WMMA arm default-on for RDNA3_5 only
   (`mmq_few_use_wmma()`), a deliberate exception to `GREEDY-PURITY.md` invariant 1: the per-type windows start at
   3/6/7 columns, so a W=1..5 decode takes MMVQ while a W=6..8 verify takes WMMA.  On the r530 tree an **unpinned**
   `test-logits-width-probe` (`GGML_CUDA_MMB=0`, `P=512`, `ubatch=512`) on gfx1151 reads `Qwen3.6-27B-Q6_K`
   **FAIL worst 0.172496** flat / **0.262796** boundary, and `Qwen3.8-27B-UD-Q4_K_XL` under the old default (`=1`)
   **FAIL 0.621185**.  It survived because the canonical width-probe model is `Qwen3.8-27B-Q8_0`, which the arm never
   serves (Q4_K/Q5_K/Q6_K/IQ4_NL only), and the r514 K-quant gfx1151 run pinned `GGML_CUDA_MMQ_FEW_WMMA=0`.  r419 had
   fixed the *other* gfx1151 band impurity (`mmvq` Q8_0 cap), not this one.
2. **The uniform extension was measured and rejected.**  Lowering the RDNA3_5 minima to 1 makes the probe width-pure
   (PASS maxdiff 0 on both K-quant models) but the WMMA tile computes eight columns even when one is used:
   `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` n=1 goes ~52 -> ~103 µs on the 27B shapes and `llama-bench`
   tg64 on `Qwen3.8-27B-UD-Q4_K_XL` drops **7.25 -> 5.39 t/s** (~25 %).  A 2x decode loss is not repaid by the n=8
   verify win (invariant 5).
3. **The fix is deletion, not another default-off arm.**  The RDNA WMMA code is removed from the applied tree:
   `mmq-few.cu`'s `AMD_WMMA_AVAILABLE` device body, `mul_mat_q_few_wmma` kernel, launchers, `mmq_few_wmma_ncols_range`,
   `mmq_few_use_wmma` and the three dispatch branches; `quantize.cu`/`quantize.cuh`'s WMMA `wmma` template arms,
   `quantize_mmq_few_wmma_q8_1_cuda` and `MMQ_FEW_WMMA_*` layouts/constants; and the `GGML_CUDA_MMQ_FEW_WMMA` env
   override (a leftover export is ignored; the env's retirement is a decision row in
   `patches/FILE-SET-RETIREMENTS.tsv`).  On AMD `ggml_cuda_mmq_few_min_ncols()` now returns 0 at the
   `ampere_mma_available` gate, so the band is the delivery's uniform MMVQ/MMQ family.  NVIDIA's non-WMMA few-row path
   and the MUSA stub are untouched.
4. **Measured across all three arches on the applied r531 tree.**  gfx1151: probe PASS maxdiff 0 on both K-quant
   models; `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl **449/449**; MTP `draft-mtp n_max 7` on 27B `UD-Q4_K_XL` **24.3 -> 26.8-26.9
   t/s** arm-on -> arm-off (Qwen3.6-27B Q6_K MTP neutral).  gfx1100 (`fingon`, RX 7900 XTX): `Qwen3.8-27B-UD-Q4_K_M`
   probe **PASS maxdiff 0**, `MUL_MAT` **449/449**.  gfx1201 (`radix`, R9700): `Qwen3.8-27B-Q6_K` probe **PASS
   maxdiff 0**, `MUL_MAT` **449/449**.  A leftover `GGML_CUDA_MMQ_FEW_WMMA=1` is ignored and the probe stays PASS.  The
   remote builds were restored clean after testing.  RDNA3_0/RDNA4 default behaviour did not change (they were already
   off).
5. **Rule.**  An accepted per-arch exception is still an impurity: measure both uniform choices (extend the window to
   W=1, or remove the arm) and take the one that satisfies invariant 1 without losing invariant 5; do not leave a
   default-off tombstone or a permanent pin.  A width-purity gate must run an unpinned K-quant probe on every arch —
   an RDNA-only K-quant arm is invisible to the canonical Q8_0 probe.

Record: `WORKLOG.md` 261215.007; `DIAGNOSTIC.md` §34/§34.2; `ENVIRONMENT.md` §34;
`patches/README.md` (261215.007 + block `0007`); `patches/FILE-SET-RETIREMENTS.tsv`;
`benchmarks/2026-12-15-few-row-wmma-removed.md`.

## r532 (2026-12-15) — the RDNA4 Q5_0 dense path is the exact per-32 Q8_1 x Q5_0 INT8-WMMA (`Q50_I8`), and Q5_0 leaves the RDNA4 generic MMB sets

1. **The defect.**  On r531 a 27B Q5_0 GDN requant (18.08 GiB, 505 tensors Q5_0, `output.weight` Q6_K) at
   `-c 2048 --chunks 8 -ub 2048` (`prompts/kld-corpus-35b-in-domain.txt`, `ROCBLAS_USE_HIPBLASLT=0`, 1 device)
   read r531 default (RDNA4 `mmb_dense_tmask` Q5_0 7-bit BF16 tile) vs stock MMQ (`GGML_CUDA_MMB=0`) **mean KLD
   0.016190 / same-top-p 97.654 %** (base PPL 2.4852, base sha256 `648fcb27...`) — FAIL against the 0.005 / 98.0 %
   prefill-logit limit.  The contributor's submitted point and fix numbers reproduce exactly.
2. **The fix and the kill-switch semantics.**  RDNA4 serves Q5_0 dense through `mmb_q50_i8_supported_mm` +
   `mmb_q50_exact_gemm_kernel<128,128>`/`<64,64>` + `mmb_q50_exact_glu_kernel` (exact per-32 `Q8_1 x Q5_0`, the
   per-32 `Q8_1` activation cache from r517/PR #501; `M >= 16`, `K % 64 == 0`, `T >= Q50_I8_MIN_T=128`,
   4B-aligned, RDNA4 only).  Q5_0 is removed from RDNA4's `mmb_wtype_mask()` and `mmb_dense_tmask()` and refused
   by a `mmb_dense_type_ok()` RDNA4 guard, so **no RDNA4 Q5_0 shape ever enters the BF16 dense tile**:
   `GGML_CUDA_MMB_Q50_I8=0`, the opt-in `MMB_I8=1`/`MMB_FP8=1` arms, `M < 16`, a raised `MIN_T` and every
   alignment/contiguity decline all land on stock MMQ.  On the Q5_0 point the r532 default, `Q50_I8=0` and the
   fused-vs-unfused chain (`Q50_I8_GLU=0`, chunks 4) all read **-0.000000 / 100.000 %** against the MMQ base; the
   canonical Q8_0 point reads 0.000000 / 100.000 %.
3. **The submission's op test was vacuous; the fold adds the oracle.**  The submitted `MUL_MAT type_a=q5_0`
   63/63 default run never reached the dense kernels (every case is below `min_t=128`).  The fold adds four
   `MUL_MAT type_a=q5_0` cases reaching both tile geometries at the default (`m=48,n=257,k=320`;
   `m=193,n=257,k=320`; `m=128,n=128,k=64`; `m=1024,n=1024,k=64`): 67/67 default (`gemms=4 dense_128=1
   dense_64=3`) and 67/67 at `MIN_T=16` (`gemms=9 dense_128=1 dense_64=8`, `fallback=2` with
   `m_lt_16=1,k_not_mult=1`), `MUL_MAT_FUSION q5_0` 1/1 (`glu_pairs=1`), `MUL_MAT q8_0` 127/127, `iq4_nl` 97/97,
   `MUL_MAT_ID` 1527/1527.
4. **Speed on gfx1201.**  2 interleaved `llama-bench` rounds (pp512/2048/4096, `-ub 2048`, `ROCBLAS_USE_HIPBLASLT=0`):
   r531 BF16 Q5_0 1147/1235/1212 t/s, stock MMQ 1449/1460/1435 t/s, r532 exact **1568/1584/1541 t/s** —
   **+36.7 / +28.3 / +27.1 %** vs r531 and **+8.2 / +8.5 / +7.4 %** vs MMQ.  The contributor's vs-MMQ row
   (+30 %+) is their slower MMQ baseline; the vs-BF16 row reproduces.
5. **The defect is real on gfx1100/gfx1151 too, and deliberately NOT fixed in r532.**  r531 default vs `MMB=0`
   at the same point reads **0.015982 / 96.848 %** on both `fingon` (gfx1100) and `halo` (gfx1151) (base PPL
   2.5097, base sha256 `1a152bba...`, identical on both); Q5_0-and-Q6_K excluded gives `-0.000005 / 100.000 %`.
   On non-RDNA4, `mmb_dense_flag()` defaults true and `mmb_dense_tmask()` is `~0ull`, so the generic BF16 dense
   tile covers **every** quantized type: on this mixed file the `Q6_K output.weight` alone leaves a separate
   0.002015 / 97.923 % residual against MMQ.  Routing Q5_0 to MMQ there would cost pp512/2048/4096 **-0.9 /
   -3.5 / -3.4 %** on gfx1100 and **-19.8 / -8.7 / -8.9 %** on gfx1151.  The maintainer's decision (2026-12-15):
   r532 stays RDNA4-scoped; non-RDNA4 behaviour is unchanged and both findings live in the new campaign
   `wip/rdna3-mmb-bf16-precision/` for a follow-up session on those boxes directly.  Do not read the r532 fix as
   covering RDNA3/RDNA3_5.
6. **Rule.**  A default-on approximate dense path that fails the prefill-logit limit is replaced by exact
   arithmetic (or MMQ) on the arch where it is fixed, with the type removed from that arch's generic MMB sets so
   the old tile is not merely hidden behind a kill switch; a same-arch claim must be validated on every arch in
   scope, and a wider arch's old path is recorded as debt rather than silently removed when there is no exact
   replacement.

Record: `WORKLOG.md` 261215.009; `DIAGNOSTIC.md` §10.8; `ENVIRONMENT.md` §10.7; `patches/README.md` (261215.009
+ block `0006`); `benchmarks/2026-12-15-pr529-q50-i8-dense.md`; `wip/rdna3-mmb-bf16-precision/README.md`;
`CONTRIBUTORS.md` (PR #529).

## r533 (2026-12-15) — the RDNA4 IQ3_S dense path is the exact per-32 Q8_1 x IQ3_S INT8-WMMA (`IQ3S_I8`), and IQ3_S leaves the RDNA4 generic MMB dense set

1. **The defect.**  On r532 a 27B IQ3_S requant (12 008.30 MiB, 440 IQ3_S + 65 Q4_K + `output.weight` Q6_K +
   360 F32, sha256 `f104c1aa...`) at `-c 2048 --chunks 8 -ub 2048` (`prompts/kld-corpus-35b-in-domain.txt`,
   `ROCBLAS_USE_HIPBLASLT=0`, 1 device) read r532 default (RDNA4 `mmb_dense_tmask` IQ3_S 7-bit BF16 tile) vs
   stock MMQ (`GGML_CUDA_MMB=0`) **mean KLD 0.031992 / same-top-p 96.579 %** (base PPL 3.1250, base sha256
   `c510fea7...`) — FAIL against the 0.005 / 98.0 % prefill-logit limit.  The contributor's submitted point and
   numbers reproduce to the digit; the local 27B UD-IQ3_S file reads 0.011106 at the same point.
2. **The fix and the kill-switch semantics.**  RDNA4 serves IQ3_S dense through `mmb_iq3s_i8_supported_mm` +
   `mmb_iq3s_exact_gemm_kernel<128,128>`/`<64,64>` + `mmb_iq3s_exact_glu_kernel` (exact per-32 `Q8_1 x IQ3_S`:
   `iq3s_grid[512]` staged in 2 KiB LDS, 64-element quarters read from 2B-aligned `block_iq3_s` fields, the
   four sign bits applied as `(grid ^ (lsb * 0xFF)) + lsb`, the per-32 `Q8_1` activation cache from PR #501;
   `M >= 16`, `K % 256 == 0`, `T >= IQ3S_I8_MIN_T=128`, 2B-aligned weights / 4B-aligned src1+dst, RDNA4 only).
   IQ3_S is removed from RDNA4's `mmb_dense_tmask()` and refused by a `mmb_dense_type_ok()` RDNA4 guard, so
   **no RDNA4 IQ3_S dense shape ever enters the BF16 dense tile**: `GGML_CUDA_MMB_IQ3S_I8=0`, the opt-in
   `MMB_I8=1`/`MMB_FP8=1` arms, `M < 16`, a raised `MIN_T` and every alignment/contiguity decline all land on
   stock MMQ.  `mmb_wtype_mask()` is untouched (the routed IQ3_S path is separate and already exact).  On the
   IQ3_S point the r533 default reads **-0.000000 / 99.988 %** (the submission's 0.000000 / 99.988 ± 0.012 %),
   `IQ3S_I8=0` and the fused-vs-unfused chain (`IQ3S_I8_GLU=0`, chunks 4) both read **-0.000000 / 100.000 %**
   against the MMQ base; on UD-IQ3_S the default reads -0.000000 / 100.000 %.
3. **The submission's op tests did not reach the dense kernels; the fold adds the oracle.**  The submitted
   `MUL_MAT type_a=iq3_s` 56/56 default never reached the new dense kernels (its cases are below `min_t=128`;
   the `MIN_T=16` arm reached `dense_64=6`).  The fold adds four `MUL_MAT type_a=iq3_s` cases with `K=256`
   (`m=48,n=257`; `m=193,n=257`; `m=128,n=128`; `m=1024,n=1024`) reaching both tile geometries at the default:
   **60/60** default (`gemms=4 dense_128=1 dense_64=3`) and **60/60** at `MIN_T=16` (`gemms=10 dense_128=1
   dense_64=9`, `fallback=1 m_lt_16=1`), `MUL_MAT_FUSION iq3_s` 1/1 (`glu_pairs=1`).
4. **Speed on gfx1201.**  2 interleaved `llama-bench` rounds (pp512/2048/4096, `-ub 2048`): r532 BF16 IQ3_S
   1136/1225/1203 t/s, stock MMQ 1405/1406/1379 t/s, r533 exact **1453/1483/1458 t/s** — **+27.9 / +21.1 /
   +21.2 %** vs r532 and **+3.4 / +5.5 / +5.8 %** vs MMQ.  The contributor's vs-BF16 claim (+24..32 %)
   reproduces; their vs-MMQ row (+5.4..7.3 %) is against their slower ROCm 10.0 MMQ baseline.
5. **RDNA3/RDNA3_5 are unchanged (RDNA4-scoped).**  The exact path is RDNA4-only (compiled and 60/60 on
   gfx1100 `fingon` and gfx1151 `halo`, census `gemms=0 non_rdna4=3`); on non-RDNA4 `mmb_dense_flag()` defaults
   true and `mmb_dense_tmask()` is `~0ull`, so the generic BF16 dense tile still serves IQ3_S there and the same
   precision class applies.  It is the same deferred campaign `wip/rdna3-mmb-bf16-precision/` (the r532
   decision), not fixed here.
6. **Rule.**  A default-on approximate dense path that fails the prefill-logit limit is replaced by exact
   arithmetic on the arch where it is fixed, with the type removed from that arch's dense set so the old tile
   is not merely hidden behind a kill switch; a submitted op test must actually reach the new kernel at the
   default floor (a 56/56 that never launches it is vacuous).

Record: `WORKLOG.md` 261215.011; `DIAGNOSTIC.md` §10.9; `ENVIRONMENT.md` §10.8; `patches/README.md` (261215.011
+ block `0006`); `benchmarks/2026-12-15-pr530-iq3s-i8-dense.md`;
`archive/work/fix-mmb-bf16-iq3s-exact-i8-r527/`; `CONTRIBUTORS.md` (PR #530).

## r534 (2026-12-15) — the CPU multimodal projector is mapped from its file (`MTMD_MMAP`), and the alignment check must precede the host-pointer buffer

1. **The mechanism and its accounting.**  With the projector on the CPU (`--no-mmproj-offload`), block `0018` maps
   the mmproj file (`mtmd_map_cpu_weights()`; `mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE)`, a `CPU_Mapped` buffer
   from `ggml_backend_dev_buffer_from_host_ptr`, one `ggml_backend_tensor_alloc` per tensor; `data_map` declared
   before `ctx_data`/`buf` so it unmaps last).  Measured on gfx1201/ROCm 10.2 (Qwen3.5-4B Q8_0 + 642 MiB
   `mmproj-F16`, one image): mapped RssAnon `868 512 kB` / RssFile `1 584 268 kB` against `MTMD_MMAP=0` RssAnon
   `1 525 168 kB` / RssFile `927 668 kB` = **-641.3 MiB RssAnon, +641.3 MiB RssFile** (the log reads 641.26 MiB
   mapped), identical greedy text (`9e2be0712272`), encode time unchanged (8.59 vs 8.57 s).  A mapped page is not
   written by any mtmd code (RssAnon stays flat across the image request).
2. **The alignment check runs BEFORE the buffer is created.**  `ggml_backend_cpu_buffer_from_ptr()` asserts
   `(uintptr_t) ptr % TENSOR_ALIGNMENT == 0` (32).  The submitted patch called
   `ggml_backend_dev_buffer_from_host_ptr(dev, base + lo, ...)` before checking alignment, so a legal GGUF with
   `general.alignment=16` and its data section 16 mod 32 (reproduced here: `mmproj-F16` rewritten to alignment 16,
   data offset 18032) aborted in `ggml_backend_cpu_buffer_from_ptr` <- `load_tensors` with exit 134 instead of
   falling back.  `mtmd_map_cpu_weights()` now rejects `it->second % align != 0` for every tensor (and re-checks
   `(uintptr_t)(base + lo) % align != 0`) before creating the buffer; the file falls back to the read path and
   loads with the same text.
3. **Progress and DBG.**  The mapped path completes `progress_callback` at 1.0 (the read loop drives it to 1.0;
   the submitted mapped path returned without a call, leaving the server's mmproj load progress at 0), and logs its
   own mapped DBG line instead of the `no_alloc is set` one.
4. **Rule.**  A loader that hands an mmap'd pointer to `ggml_backend_dev_buffer_from_host_ptr()` must validate the
   buffer type's alignment before the call, not after: the CPU implementation asserts on the pointer, so a legal
   GGUF with a smaller `general.alignment` is a crash rather than a fallback, and no text or rate gate can see it.
   The oracle is `scripts/gate-mtmd-mmap.sh` (gate 69).

Record: `WORKLOG.md` 261215.013; `DIAGNOSTIC.md` §60; `ENVIRONMENT.md` §60; `patches/README.md` (261215.013
+ block `0018`); `benchmarks/2026-12-15-pr511-mmproj-mmap.md`; `archive/work/mmproj-mmap/`;
`upstream/mmproj-mmap/`; `CONTRIBUTORS.md` (PR #511).

## r535 (2026-12-15) — optionally-compiled code is still paid for every PR: optional `0100` (two-lane prefill) becomes block `0019`, off by default behind `--two-lane-prefill` / `-tlp`

1. **Promotion, and the option.**  Two-lane prefill was optional block `0100` (`optional/two-lane-prefill/`),
   which forced every PR/release validation to build the optional-applied tree a second time (gate 47).  It is
   now official block **`0019`** in the default delivery (20 official + temporary `0300` = 21 patches, release
   `v20-...`), **off by default**, activated by the new `--two-lane-prefill` / `-tlp` CLI option
   (`llama_context_params.two_lane_prefill` -> `cparams.two_lane_prefill`); `LLAMA_PREFILL_LANES` is retired.
   The arm gate in `llama_context::sched_reserve()` sets `prefill_lanes = 2` only when requested AND
   `n_gpu >= 2`, no pipeline parallelism, not a draft, `no_alloc` false, and no host-expert/cache-managed tier;
   any requested-but-ineligible context prints `--two-lane-prefill (-tlp) ignored (...)` to stderr so it is
   visible at llama-cli's default verbosity (the old `LLAMA_LOG_WARN` was filtered without `-lv`).
2. **The gate arm was stale since r507.**  `scripts/gate-two-lane-prefill.sh` expected `moe_cache = 1` for
   `--moe-cache-mib` on a device-resident model, but r507 made that option translate to
   `MOE_EXPERT_CACHE_MIB_TOTAL` and leave `cparams.moe_cache_size = 0`; the pair therefore armed with budget 0
   (no arena, `MOE expert cache: ... budget 0 MiB/device`) and the arm failed 2/14.  Fixed: the arm now runs
   `--moe-cache-mib 8192` on the cache-managed host tier (clearing the 2048 MiB/device floor) and asserts
   `host_experts = 1`; the C-API `moe_cache = 1` branch remains in the arm gate for callers that set
   `llama_context_params.moe_cache_size` directly.
3. **Rule.**  An option that activates a shared-scheduler feature must print its refusal visibly when requested
   on an ineligible layout; a gate arm that names a CLI flag which has since been translated to another
   mechanism is vacuous or misleading — re-anchor it on the tier the translation actually reaches.
4. **Tree and gates.**  Default tree `2c85882f1d818ce5844432949b2b2c53526c0cb0` / tip `fd8be1651` (deterministic
   apply at `8e821c729`).  `validate-set.sh` OK (21/21 strict, 0 optional, promotion decision row in
   `FILE-SET-RETIREMENTS.tsv`, closure 11, block syntax 76); `all` build clean; `check-shlib-symbols.sh` 16/16;
   `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6318); `check-windows-portability.sh` OK;
   `gate-optional-build.sh` SKIP (0 artifacts); `gate-two-lane-prefill.sh` **PASS 15/15** (engaged census +
   `pair decided: ... interleaved=1`, text `86b7f9b5aa80` across default and `-tlp`, refusals on tensor / host /
   moe-cache host tier, GPU journal clean); coherence 4B `-p "The capital of France is" -n 20` = `1c5d32ac537d`
   (default off); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `check-offline-tests.sh` PASS;
   generated docs regenerated in block `0019`.

Record: `WORKLOG.md` 261215.015; `patches/README.md` (261215.015 + block `0019`); `MANIFESTS.md` gate 67;
`ENVIRONMENT.md` §61; `DIAGNOSTIC.md` §61; `archive/work/two-lane-prefill/`;
`scripts/gate-two-lane-prefill.sh`; `CONTRIBUTORS.md` (@slavap).

## r536 (2026-12-15, contributor PR #515, @zhq445078388) — generalized `hc_gate_mix`: exact RDNA4 `IQ4_NL`/`Q8_0` default-on, BF16 opt-in, RDNA3/3.5 neutral at `mmb_min_t()`

1. **The defect fixed on the RDNA4 shipping default.**  The legacy `hc_gate_mix_kernel` was IQ4_NL-only, required
   a cached BF16 `xn16` and used a BF16-WMMA gate epilogue; on r535 it fires on IQ4_NL only at `T >= 2048` and
   then diverges from the unfused exact dense baseline (Flash-Next IQ4_NL `-c 8192 -ub 2048`: baseline default
   83 chars `894070e522f7` vs `LLAMA_HC_GATEMIX=0` 82 chars `7a8734a9f1a6`).  The exact RDNA4 `Q8_1 x INT8-WMMA`
   `hc_gate_mix_i8_kernel` for `IQ4_NL`/`Q8_0` with live F32 `xn` and `use_fma` epilogue parity with
   `DSV4_HC_PRE` makes the default bit-identical to the unfused chain: Flash-Next IQ4_NL ctx512/chunks4
   `-0.000000 / 100.000 %` vs `LLAMA_HC_GATEMIX=0`, Qwen4 UD-Q4_K_XL ctx512/chunks4 `0.000001 / 100.000 %`;
   new default text on the `-ub 2048` point == mode 0 (`82 chars 7a8734a9f1a6`, 95/95 mixers).
2. **BF16 is never default-on.**  On RDNA4 under shipping `ROCBLAS_USE_HIPBLASLT=1`, `BLOCK 0012`'s fused BF16
   WMMA gate replaces hipBLASLt's reduction order: Flash-Next GSQ-RCO-IQ3_S ctx512/chunks2 reads mean KLD
   `0.022542 / same-top-p 94.706 %` vs mode 0 (FAIL the 0.005 / 98.0 % prefill-logit limit); pinned
   `ROCBLAS_USE_HIPBLASLT=0` reads `0.000000 / 100.000 %`.  It stays explicit opt-in `LLAMA_HC_GATEMIX=2`.
   Greedy/text arms cannot see this class; the KLD point is the oracle.
3. **The 256 floor is RDNA4-only.**  The exact i8 path matches the dense chain at `T >= 256` (dense exact
   starts at 128), so RDNA4 lowers `min_t` to `min(mmb_min_t(), 256)`.  On RDNA3/RDNA3_5 there is no exact INT8
   gatemix path (`i8_exact=0`); the generalized kernel is the BF16-WMMA tile, and lowering to 256 puts it in
   the `[256, 512)` band where stock serving is exact MMQ: measured gfx1100 Qwen4 UD-IQ4_NL at T=389 moves
   greedy text `852 chars 2f5ad6a382fe` -> `840 chars cc39f79e3153`.  gfx11 keeps `mmb_min_t()` (512).
4. **RDNA3/RDNA3_5 generalized admission at `mmb_min_t()` is text/loss-neutral and faster, so it is
   default-on there too.**  Same BF16-WMMA arithmetic as the non-RDNA4 MMB dense default; Qwen4 UD-Q4_K_M
   gfx1151 ctx512/chunks4 `0.000001 / 100.000 %` KLD, pp2048 1962.55 -> 2030.89 t/s (+3.5 %); Qwen4
   UD-IQ4_NL gfx1100 ctx512/chunks2 `-0.000002 / 100.000 %`, pp2048 4053.80 -> 4123.56 (+1.7 %); greedy text
   identical on both (`94 chars 6eb2f35ba14d` / `96 chars 711e2772efd3`).  RDNA3_0's `gatemix` default flips
   from 0 to 1.
5. **The test/gate oracle.**  `test-backend-ops -o DSV4_HC_PRE` 24/24 in default / 0 / 2 on gfx1201, gfx1151
   and gfx1100 (RDNA4 default fires `i8_exact=4`, 2 BF16 cases stay unfused; mode 2 fires all 6;
   gfx11 mode 2 fires all 6 with `i8_exact=0`).  `scripts/gate-hc-fusions.sh` long-prompt census asserts the
   default `i8_exact>0` on RDNA4 and silent BF16, `mode=2` firing all three types, and `mode=0` silence.
   A text hash cannot see a value-neutral fusion; the census is its non-vacuity oracle.

Record: `WORKLOG.md` 261215.017; `patches/README.md` (261215.017 + block `0012`); `ENVIRONMENT.md` §10.9;
`DIAGNOSTIC.md` §10.10; `benchmarks/2026-12-15-pr515-hc-gatemix-general.md`;
`archive/work/hc-gatemix-general-r513/`; `CONTRIBUTORS.md` (PR #515).
