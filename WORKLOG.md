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

## 261211.022 (r492) -- TODO #379 CLOSED: the fusion dispatcher's reader counts are taken ONCE per graph (a per-graph index), which cuts a third of its host time on a 64-layer hybrid

**The item.**  #379 was the follow-up the r355 amendment (contributor PR #361) left open: the GDN norm-gate match no
longer paid its three reader counts twice, but *other* matchers also counted readers over the whole graph, and every
count walked every source of every node.  A graphs-off decode of a 64-layer hybrid takes **~100 such counts per
`graph_compute`** — three per GDN layer in `ggml_cuda_gdn_norm_gate_match` and one per gated MUL in
`ggml_cuda_find_mul_q8_1_matmul` (the silu/sigmoid/softplus → MUL → matmul chain fires in every FFN layer) — because
a fusion may not elide a node's output until it knows every reader of that output **through views** (r318, issue #331).

**What lands (block `0011`, one line of it in `0016`).**  `ggml_cuda_use_count()` reads a per-graph index
(`ggml_cuda_use_counts`): one pass over the graph fills every tensor's count — a source slot counts once for `src` and
once for `src->view_src`, which is exactly what the walk counted — built on the first count a `graph_compute` takes and
dropped with it (`ggml_backend_cuda_context::use_counts_cur` — the same per-graph lifetime the GDN gather index
(`gdn_gather_index_cur`) already uses).
`ggml_cuda_gdn_norm_gate_match()` takes the index as an argument, `ggml_cuda_count_uses3()` became three lookups, and
`GGML_CUDA_USE_COUNT_INDEX=0` keeps the walk as the A/B arm while `=2` answers both ways and **aborts on a
disagreement** — the r355 campaign's "re-run the pre-change matcher at every accept site" oracle, taken at every count
instead.  The walk stays in the tree as the reference; nothing was deleted to make this fit.

**Measured (gfx1201, ROCm 10.2, Qwen3.8-27B Q8_0, one card, `GGML_CUDA_DISABLE_GRAPHS=1` so the node loop runs every
token; 64 tokens = 25 `graph_compute`; two rounds per arm, one binary, the switch as the only difference).**
`fuse` **104.0–106.3 → 70.0–70.2 ms** = **4.17 → 2.80 ms per `graph_compute` (−33 %)**, and the backend's whole
per-`graph_compute` host time **10.2 → 8.85 ms (−13 %)**; the graphs-ON capture path reads 54.9 → 43.1 ms, and Qwen3.5-4B
146.1 → 111.0 ms over 131 calls.  **tg128 and pp512 are flat** (20.4 t/s both arms; 1504 vs 1503 t/s) because this box
is bandwidth-bound: ~9 ms of host is hidden behind ~40 ms of GPU, so the win is host time — the same class the r355
contributor measured as a **+2.1 % decode** win on a slower CPU.  `INVARIANTS.md` r492 item 2 records the instrument
lesson (`GGML_CUDA_GCDBG=1`'s `fuse=`, never tg128, for a host-time claim).

**Where it is NEUTRAL, and that decided a code question.**  An index pays `k` walks against one pass, so it pays where
`k` is large on one BIG graph.  A 3-card `-sm tensor` split and the host-expert tier chop the graph (48–591 nodes per
`graph_compute`), and both read neutral (Qwen4-35B-A3B tensor: 205.3 vs 206.8 ms; Flash-Next IQ4_NL host-expert:
90.2 vs 91.6 ms).  `ggml_cuda_shexp_gate_sigmoid_try_fuse` (mmvf.cu) takes the same three counts, but that matcher is
block `0003`'s: serving it from a `0011` symbol would be a `check-block-closure.py` edge (SYMBOL + FIELD) bought for no
measured win, so it keeps its walk.  A performance question was answered by the block-closure rule, and that is the
right answer rather than a missed optimisation.

**Decisions identical, measured not argued.**  `GGML_CUDA_USE_COUNT_INDEX=2` ran the index and the walk at every count
over **eight model classes in both graphs modes** (27B Q8_0, Qwen3.5-4B Q8_0, Qwen3.6-35B-A3B 3-card `-sm layer`,
Qwen4-35B-A3B 3-card `-sm tensor`, Qwen3.8-Flash-Next IQ4_NL `-ncmoe 47` host-expert, Gemma4-E4B, Inkling-2-Mini,
Llama3-8B TQ1_0): **0 mismatches**.  Same-seed greedy text is **identical between the walk and the index on all nine
arms** (27B both graphs modes `da2e2d192e21`, 4B `6ff72e08d38b`, TQ `22ff6174ef85`, Gemma4 `5dd272b4f316`, Inkling-2
`4f62f5ee0fa9`, 35B-A3B 3-card `cf7f8b23f404`, Qwen4 3-card tensor `51c2fa2b7338`, Flash-Next host-expert
`0584eff2ada6`).

**Gates.**  `validate-set.sh` GREEN (20 default + 2 optional, applied tree `a8d7ad6b`, every file/define/env/option of
r491 reconciled, closure 11 — unchanged, within the ratchet — syntax 76 — unchanged — credit 51 handles / 0 debt);
`gate-lora-fusion.sh` **PASS** (A/B/C/E hashes `faad90258a16` / `fe967e92321a` / `984e0da01c40` / `942ef687096b`, the
declines `ne=4096 readers=2 want=1` and `readers=3 want=2` still firing on the LoRA arm and **never** without an
adapter — the arm that owns what a reader count MEANS); `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p
100.000 %** (no decision moved, so no kernel moved); the whole set builds `all`; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` ok; `check-gpu-faults.sh` clean in every arm.

**Re-cut.**  Block `0011` carries the index, the accessor and the four converted call sites; block `0016` carries the
one line of the qwen4exp CONT/gate arm that reads the count (that line is `0016`'s own, and a later block may read an
earlier block's symbol).  Both optional artifacts were re-cut onto the new default tree and apply strictly
(`f03be39d` / `96d0ed92`, cumulative `4fdbe518`); `release.json` is `v19-8e821c729-r492`, tip `2a719b2c4`, tree
`a8d7ad6b`, optional tree `4fdbe518`.  No block was created, renumbered or moved.

Record: `INVARIANTS.md` r492; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §57; `patches/README.md` blocks `0011`/`0016`;
`TODO` #379 retired.

## 261211.021 (r491) -- TODO #405 CLOSED: the gate+up pair folds THREAD a matmul's NVFP4 weight scale (one launch per scaled FFN layer), and the routed pair fusion's `-1` slot is zeroed in both destinations

**The item.**  #405 was narrowed twice (r402 closed the sites that were *wrong*, r415 restored the plain fold) and
what was left was performance only: a scaled matmul never entered a fused arm, because an arm that elides the matmul
node elides the graph node that applies its weight scale (upstream `a38695013` moved the scale onto the operand).  On
a scaled model that cost the FFN gate+up pair three launches per layer (two MMVQ + the GLU) plus the scale pass.

**What lands (blocks `0011`/`0012`).**  The pair loop moved into `ggml_cuda_gate_up_pair_try_fuse()`, and a pair whose
lanes carry a scale threads it into the fused MMVQ launch when `ggml_cuda_mm_scale_foldable()` accepts the form:
NVFP4 weights, per-tensor (dense or routed) or per-expert (routed).  A scaled node now runs that arm family and
nothing else (the class guard from r402 keeps every other arm off it), and the declines that remain each have a
reason: a dense per-channel scale (gemma4 QAT's router scale has no index the epilogue can use), a per-channel x
per-expert scale, F8_E4M3 (the fused MMVF arms admit F32/F16/BF16 only, so that scale form is unreachable here — the
finding is recorded rather than "fixed" into a path nothing measures), the MMQ gate arms (no scale epilogue: the
routed `has_gate` kernel passes `nullptr`, and the dense interleaved form is not instantiated), and a cache-served
routed table under a PER-EXPERT scale (a served table hands over slot ids while the kernel indexes the scale by the
ids it reads, so the per-op chain's outer call must apply it).

**Measured (gfx1201, Qwen3.8-27B-NVFP4-Q8_0: per-tensor `ffn_gate/up/down.scale`).**  tg128 **28.06 +- 0.00 ->
28.41 +- 0.03 t/s (+1.2 %)**, pp512 neutral (1168.81 / 1166.33 -> 1173.19 / 1161.68), and the greedy text is
**identical** to the pre-r491 build (whole stdout except the rate footer).  The fusion is bit-identical by
construction (the kernel's `result *= x_scale[channel]` on the reduced row is `ggml_cuda_op_mul_mat_scale`'s
post-multiply), so the census is the proof it ran: `FUSE_TRACE PAIR_SCALE up=per-tensor gate=per-tensor` from the
launch (`GGML_CUDA_FUSE_TRACE=1`), silent under `GGML_CUDA_MMVQ_SCALE_FOLD=0` — which is now the A/B for BOTH halves
of the class.  Unscaled models are untouched (MoE 3-device text identical pre/post) and `gate-mwr-exact.sh` is green
with its anchors unmoved (`7bc800478d8e`, dense `18d8b09cd3d3`, host-expert `656524bf0387`, scaled `8f02ded919ca`).

**Found on the way, and fixed: the routed MMQ pair fusion left the `-1` slot UNWRITTEN.**  `test-backend-ops -o
MUL_MAT_FUSION` had been reading `1954/1955` on this tree, and the failing row is `type=q4_K, use_id=1, n_used=8,
b=1, skip=1, 17 tokens` — above the MMVQ band, so it selects `ggml_cuda_mul_mat_q_pair_try_fuse`.  The pair passed no
dst to `ggml_cuda_launch_mm_ids_helper`, on the reasoning that "no graph in this tree emits an id of -1 ... and a test
can never select the pair fusion"; the second half was false, and the un-written destination read back as **NaN**
(`GGML_PAIR_ROUTED_OFF=1` read `1955/1955`).  The helper now takes a second destination and zeroes both skipped-slot
rows in the blocks that launch already starts (no extra launch, nothing written when no `-1` is present):
`MUL_MAT_FUSION 1955/1955`, `MUL_MAT 2998/2998`, `MUL_MAT_ID 1515/1515`.  This is the general lesson in
`INVARIANTS.md` r491 item 3 — an unreachability argument needs the instrument that would see it.

**Also fixed: `make-release.sh` inherited a stale cumulative optional tree.**  On a re-cut the default tree moves, and
the optional artifacts are cut against it, so their cumulative tree moves too — the script carried the previous
release's `optional_tree` silently (it wrote r490's `09150abf` for a tree that had changed).  It is now an ERROR when
`optional_tree` was inherited and the default tree moved, with the `--optional-all-tree` remedy; r491's value
(`32cdad5d`) was re-derived by a strict `git am` of 0100 then 0101 on the new default tree, and both artifacts were
re-cut against it.

**Gates.**  `validate-set.sh` OK (20 default + 2 optional, trees reconciled, closure, credit 51 handles, 0 debt);
`gate-mwr-exact.sh` PASS (13 arms, no GPU faults); `gate-prefill-logits.sh` mean KLD 0.000000 / same-top-p 100.000 %;
`test-backend-ops` `MUL_MAT_FUSION` 1955/1955 (was 1954/1955), `MUL_MAT` 2998/2998, `MUL_MAT_ID` 1515/1515; greedy text
identical on the NVFP4 27B and on the 3-device 35B-A3B MoE.  Re-cut: block `0011` carries the pair folds and the
`-1` zeroing (it is the fusion layer, and the zeroing exists because of its arm), block `0012` carries the
`ggml_cuda_can_fuse` twin's `thread_scale` argument (that is where those two calls are added).

Record: `INVARIANTS.md` r491; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §40; `patches/README.md` blocks `0011`/`0012`;
`TODO` #405 retired.

## 261211.020 (r490) -- TODO #455 CLOSED: a `-sm tensor` split whose second rank is an INTEGRATED device is REFUSED at load, because the fault is the APU's rank and not any path this delivery owns

**The item, re-entered on the r489 tree and closed with a guard.**  #455 asked for three discriminators on the
r463 tree (`-DGGML_CUDA_NO_PEER_COPY`, `HSA_XNACK=0`, `GGML_SCHED_PIPELINE=0`) and nominated the delivery's
peer-copy admission as the mechanism.  All three are now answered, the mechanism is refuted, and the shape is
refused at load with an override and a gate arm.  The box is `fingon` (gfx1100 7900 XTX + gfx1036 Raphael 610M,
one library per architecture, ROCm 10.2), the model Qwen3.5-9B Q8_0 at `-c 1024 -b 256 -ub 64` on a 534-token
prompt unless a number says otherwise, and `LD_LIBRARY_PATH` was cleared so the build's own 10.2 runtime is used.

**It reproduces, on two weight types and four templated instantiations.**  The original 27B IQ3_S report faulted
`mul_mat_q<(ggml_type)19, 48, ...>`; the 9B Q8_0 faults `mul_mat_q<(ggml_type)8, 64, ...>` -- **3 of 5 fresh
processes** (and 4 of 4 with `HIP_LAUNCH_BLOCKING=1`).  Every abort is the same three lines: `Queue error -
HSA_STATUS_ERROR_MEMORY_FAULT`, `[host: fingon, GPU index: 1, faulting addr: 0x...]` and the amdgpu journal's
`[gfxhub] page fault ... Faulty UTCL2 client ID: TCP (0x8) ... PERMISSION_FAULTS: 0x5, RW: 0x1` -- a **shader
STORE** from the APU rank.

**What the write target is: process memory the GPU holds no mapping for.**  A harness sampled
`/proc/<pid>/maps` every 50 ms through the run and the faulting VA was inside an **anonymous `rw-p` mapping**
(1.8 GB of host memory), 67 MB past the iGPU's 10.01 MiB Meta compute buffer base -- i.e. the kernel stores past
its destination into pages the GPU has no page-table entry for (no XNACK on these parts).  Every `mul_mat_q`
write target the trace could see -- `dst`, `x`, the q8_1 staging -- is inside its own device's allocation, and
`hipPointerGetAttributes` shows each one owned by the device that runs the kernel, so this is not a cross-device
pointer.  The ROCr hang analysis' grid (`[32, 256]`, `[32, 384]`, `[32, 544]`) does not correspond to any traced
launch's `block_nums_xy_tiling` (`gx=1`) and is not a reliable witness of the faulting dispatch.

**It is the APU's RANK, not the split's copies.**  `-dev ROCm1,ROCm0` (the APU as device 0, same `-ts 1/1`, same
everything else) read **clean 7 of 7** at 86.5 t/s prefill / 3.9 t/s decode, against 98.5 / 6.6 for the faulting
order.  `-mg 1` does not change it (1 of 4), so it is not the output/main-GPU placement.

**Every delivery-side candidate is refuted, with its number.**  `GGML_CUDA_AR_MIXED_CE=0` (butterfly) **1 of 4**
faults; staging EVERY cross-device copy through pinned host memory (a temporary `ggml_cuda_slab_peer_copy_ok` ->
false, which is what `GGML_CUDA_NO_PEER_COPY` does to the four copy sites) **1 of 4**; both together **4 of 6**;
`GGML_CUDA_DISABLE_GRAPHS=1` 3 of 4; `GGML_CUDA_DISABLE_FUSION=1` 2 of 3; `GGML_CUDA_ASYNC_INPUT=0` 1 of 3;
`GGML_CUDA_NO_PINNED=1` 2 of 7; `GGML_CUDA_P2P=1` 1 of 4; `GGML_SCHED_PIPELINE=0` faults; and
`GGML_FORCE_NO_INTEGRATED=1` -- which turns off every `integrated`-keyed code path (the host-buffer admission,
the GTT store, `supports_buft`) -- **3 of 4**.  `HSA_XNACK` is not supported on these GPUs (rocminfo reports
`XNACK enabled: NO`, and setting it changes nothing: 1 of 5).  The mix is not it either: the module is absent so
the split's collective is `mixedce` by census, and the same two devices are clean on `-sm layer` **8 of 9** at the
same model/context (the one exception is recorded below) -- so the defect needs a row split's placement, not a
collective.

**The safe stance, and how narrow it is.**  The shape is REFUSED at model load (`src/llama.cpp`,
`llama_tensor_split_igpu_rank_ok` + `llama_igpu_arch_validated`, block `0012`), and the rule is keyed on the
integrated device's **ARCHITECTURE**, not on "integrated":
* a tensor-like split whose rank >= 1 is an integrated device of an **unvalidated AMD APU arch** (gfx1036, gfx1103,
  ...) fails the load, naming the fault, `-sm layer`, the reorder and the override;
* **gfx1151 -- the one APU this delivery VALIDATES (RDNA3.5 Strix Halo) -- is a split rank like any other and is
  never refused.**  The people who run a Strix Halo iGPU with a discrete card attached are unaffected, in either
  `-dev` order, at any `-ts`;
* a device whose description carries no AMD arch token is not this rule's to judge: refusing it would be a
  *Scope policy* violation for a non-AMD backend, so it is left alone;
* nothing changes for a DISCRETE second rank (the reporter's V620 shape, the delivery's validated pair), for one
  device, or for `-sm layer`/`-sm none`.

`LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1` runs a refused shape anyway and says so at load (so an arm can prove the
override ran rather than inferring it).  This is a correctness guard, so it may default OFF (`AGENTS.md`,
*Default-on policy*); it is the TODO's own third candidate, and the first two are refuted above.

**One honest caveat, recorded rather than papered over.**  The APU is not a validated compute device: the same
`mul_mat_q` fault appeared **once in nine** `-sm layer` runs over the same two devices (the gate's own
`a8.layer` control, `-c 2048 -fit off`).  The refusal therefore does not claim `-sm layer` is *safe* -- it says
`-sm layer` avoids the split copies, and the device is not validated either way.  A user who needs the 610M must
expect that; the delivery cannot make an unvalidated device reliable.

**Gates.**  `validate-set.sh` **GREEN** (fresh-tarball strict apply, tree `2b8f1103a`; file-set reconciliation,
credit, system headers, Windows portability, closure ratchet 11 of 32 unchanged -- the guard adds no edge);
`gate-arch-variants.sh` **PASS on the r490 tree** with a NEW **arm 11 `igpu-rank`**: `-dev ROCm0,ROCm1 -sm tensor`
(gfx1036 at rank 1) is refused (exit 1) naming the rank, `-sm layer` and the override, `LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1` loads
(exit 0, its own line), the `-sm layer` control over the same two devices loads with no guard line, and no run
faults the GPU -- every arm 11 run is LOAD-ONLY (`-n 0 --no-warmup`) on purpose.  Arms 8/10 now **SKIP** with the
reason on this box (their premise is a *supported* mixed split, and the guard refuses this pair) and are
unchanged on a box with a discrete second rank.  Coherence: the same-seed greedy text is **identical**
(`268aa5777066`) to the pre-change build.  Release `v19-8e821c729-r490`, tip `f43999f11`, tree `2b8f1103a`;
optional artifacts re-cut against the new tree (`0100` tree `528c60dc4`, `0101` tree `1b8b536c8`, cumulative
`09150abfe`).  Records: `INVARIANTS.md` r490, `DIAGNOSTIC.md` / `ENVIRONMENT.md` §56, `patches/README.md` block
`0012`.

**Two gate defects found and fixed on the way (both in `gate-arch-variants.sh`).**  (1) The arm-6 candidate loop
copied the candidate library into the scratch view but NOT the arch probe (`libggml-hip-arch.so`), so the loader
had an empty visible-arch list, opened no variant library, and the candidate enumerated "(none)" -- which read as
"this library serves no visible device" and SKIPped arms 6-11 on every box whose second library lives outside
the build's `bin/` (exactly the `--second-lib` case the gate documents).  (2) An inherited
`ROCR_VISIBLE_DEVICES=0` in the caller's shell silently overrode the gate's own pin (ROCr honours
`ROCR_VISIBLE_DEVICES`; HIP maps `HIP_VISIBLE_DEVICES` onto it), so arm 7 read `no ROCm-capable device is
detected` and arms 6-11 SKIPped on a box with a card AND an iGPU.  Every invocation now unsets the other pin, and
the gate sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` on every run -- without it ROCr writes a **8.7 GB
`gpucore.<pid>.gpu`** into the CWD on each fault (`HSA_ENABLE_COREDUMP=0` does NOT stop it; the knob is
`HSA_DISABLE_COREDUMP_ON_EXCEPTION`).

**Release mechanics.**  `check-offline-tests.sh` (gate 49) **PASS** — the refusal is a configuration upstream
accepts, so upstream's own `ctest` was owed and reads green (4 environment-exempt: `test-tokenization-*`... see the
check's own list; the delivery's five tests are never exempt).  Fork `rdna-boosts` refreshed and pushed to the
personal fork: it carries **`f43999f11` == `release.json.tip`**, tree `2b8f1103a` — the tree this box built
(`build-rocm`) and gated, so no result was re-bought for the same tree.  The delivery repo and the tag are pushed
(`e1baa112`, `v19-8e821c729-r490`); the ROCm images are the off-host worker's (`CONTAINERS.md`), not this box's.
One bookkeeping note for anyone re-running a gate here within the hour: `check-gpu-faults.sh` reads the KERNEL
journal, so it fails on the faults this session's experiments put there until they age out of the window
(`21:00` was the last one); the release tree's own log is clean (it filters the echoed prompt lines and read
`clean`).

## 261211.019 (r489) -- contributor PR #480 PROMOTED into block `0005`: the GDN prefill conv + q / k l2 norm pair as one wave per 128-channel group (bit-identical, +0.47 % / +0.74 % prefill), with the submission's q / k channel-skip DROPPED as measured at ~0

**The submission.**  `@overdoingism`'s `wip/gdn-conv-norm-wave-r484/`: in a prefill ubatch the direct GDN conv folds the
q / k l2 norm pair and writes the conv output plus the two normalized `SCALE` outputs one thread per channel, with two
block barriers per token for the norm; `gdn_conv_norm_wave_kernel` writes the same three outputs with one 32-lane wave
per 128-channel group, 64 tokens a block, and **no block barrier**.  Their README claims bit-identity, a 25 % faster
conv kernel and +0.2..+0.9 % end-to-end prefill, on gfx1201 only, off by default as a `wip/` item.

**Bit-identity: confirmed, and the logit-level claim is stronger than theirs.**  The arithmetic re-derives against
`gdn-conv-body.inc`: the same taps in the same order, the same silu, the same contraction, and a head's four 32-channel
chunks hit the same lanes -- the fused second stage `(v0+v2)+(v1+v3)` is the wave form's
`((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7))` with `s[4..7] = 0`.  Measured: `gate-prefill-logits.sh` at the canonical point
(27B Q8_0, ctx 512, chunks 40, f16, dev 0) against a base recorded from the **r488** build reads **mean KLD 0.000000 /
same-top-p 100.000 %**; and one greedy hash across `default == GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0 == r488` on Qwen3.8-27B
UD-Q4_K_XL (`6a4f4535a2d7`), Qwen3.6-35B-A3B UD-Q4_K_M (`e2dde701fc04`), Qwen4-35B-A3B UD-Q4_K_XL -- the merged-qkv
**row-view `x`** (`f58836e8bb87`) -- 3 GPU `-sm tensor -mg 0` (`6d3d7b1cc2e0`), and gfx1100 27B UD-Q4_K_M
(`d765fa744575`).

**Performance: confirmed, and understated.**  `rocprofv3` with identical launch counts on one 8 K prefill (27B
UD-Q4_K_XL): the conv **128.69 -> 70.71 ms at 512-token ubatches (−45 %)** and 129.09 -> 99.08 ms at 2048 (−23 %, which
is their number; their absolute figures are a ub-2048 point).  End to end, `llama-bench pp8192`, three interlaced rounds,
every wave round above every stock round: **+0.47 %** on one card (1329.5 -> 1335.7 t/s) and **+0.74 %** on three
(5364.9 -> 5404.7, 35B-A3B `-sm tensor`).  Decode is untouched by construction (`T > 16`) and the text says so.

**What the review changed.**  (1) **The q / k raw-channel skip is GONE**: the submission also skipped the conv output's
q / k channels when a ~65-line `use_count`/view walk proved nothing but the folded norm pair read them.  Rebuilt with the
skip disabled and profiled both -- **74.9 ms with it, ~79.8 ms without** over five runs -- so it is **~6 % of the
kernel's own gain, under 0.1 % of a prefill**, for a rule that leaves allocated memory unwritten and a decision that flips
with the allocator's layout.  (2) the deferred conv-state-gather invariant (`T <= 16`, which the direct path asserts) is
now asserted on the wave path too, instead of inherited.  (3) the census keys on **`T`** as well as `C` and the `x`
shape -- the submitted key dropped `T`, so it printed whichever shape came first (`T=42` here) and its own README's
`T=2048` lines never reproduced.  (4) the default flipped on (`GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` is the kill switch,
named after its sibling `GGML_CUDA_FUSE_GDN_CONV_NORM`).

**gfx1151 is INERT, and the gate says so rather than passing.**  On halo the wave form is never reached: the *prefill*
conv + norm fold itself declines there (the SCALE outputs overlap `x`; the allocator hold covers `T < 256` only), so
`gdn_conv_direct_kernel` runs without the norm at ub 128/512/2048 and there is no wave form to take.  The submission's
"the gate admits RDNA3.5" is true and vacuous.  New **gate 66** (`scripts/gate-gdn-conv-norm-wave.sh`) therefore reports
a box whose prefill fold does not match as **SKIP with the reason and exit 2** -- never a PASS.

**Gates (tree `93cd91ecd`, r489).**  `validate-set.sh` PASS (fresh-tarball strict apply, tree matches; file-set
reconciliation 0 unexplained / 2 new; credit OK; closure ratchet 11 of 32, unchanged); gate 66 PASS on gfx1201 (1 GPU
`C=10240 T=512`, 3 GPU `-sm tensor` `C=3840`, 3 GPU `-sm layer` `C=10240`, one hash over 2 repeats each) and gfx1100
(`C=10240 T=512`), SKIP on gfx1151; `gate-prefill-logits.sh` **0.000000 / 100.000 %** against an r488 base;
`gate-optional-build.sh` PASS (cumulative optional tree `24eb7fea1`, `all`, 16 libraries resolve); `check-shlib-symbols.sh`
PASS; `check-gen-docs.sh` PASS (no option moved); `check-gpu-faults.sh` clean inside gate 66.  The optional artifacts were
re-cut against the new default tree (`0100` -> `babf0c78d`, `0101` -> `c2362cffb`).  Release `v19-8e821c729-r489`, tip
`1b7916dcb`.  Records: `INVARIANTS.md` r489, `DIAGNOSTIC.md` / `ENVIRONMENT.md` §55, `patches/README.md` block `0005`,
`CONTRIBUTORS.md` (`@overdoingism`, `register`), `archive/work/gdn-conv-norm-wave-r484/`.

## 261211.018 (r488 follow-up) -- the optional artifacts were re-cut against the r488 tree, because their exported commits had outlived their parent

**Found while cutting r488.**  `scripts/make-patches.sh --optional` refuses an artifact whose commit's parent is not the
release tip, and both optional artifacts (`0100` two-lane-prefill, `0101` mixed-kv) named commits from the r481
lineage whose parents no longer exist in the checkout at all, so the r488 cut had to re-apply the existing bytes and
record the moved applied trees instead of re-exporting.  Their `From` headers therefore named commits nobody can
resolve, which is exactly the drift the guard exists to prevent.

**Done now.**  Each artifact was re-cut against the release tip: a worktree at `2878b5da2`, the old patch applied
with the pinned committer identity and `--committer-date-is-author-date` (`apply-all.sh`'s stamp), exported from the
resulting child commit (`0100` -> `91a5f5598b6cbb698f94ab8b0ec56ccdc323b674`, `0101` ->
`57331386399cb3d9d20b6798fb024a781de56a48`), and written with the stable artifact names.  **Only the `From` header
moved**: both artifacts' own diffs are byte-identical, so the applied trees are exactly the ones r488 already
recorded (`0100` -> `5561ae68`, `0101` -> `a6b47e46`, cumulative -> `98119367`) and only the two sha256 values in
`release.json` changed (`0100` -> `b90604d1`, `0101` -> `a06f193a`).

**The r488 tag and the images are untouched**: the default delivery set, `.tree` and `.tip` did not move, nothing in
the optional artifacts reaches the fork branch, `rdna-boosts-all.patch` or an image.  `scripts/validate-set.sh`
re-derives all three optional trees on every run and is green, and gate 47 (`scripts/gate-optional-build.sh`) builds
the cumulative optional tree.  `optional/*/README.md` carry the new cut line and sha256.

## 261211.017 (r488) -- issue #482 CLOSED: `--cache-ram` now bounds what the prompt cache RESERVES, and the footprint is finally printed

**The report.**  With `LLAMA_SERVER_CACHE_REUSE` (default on) the prompt cache's spare pool reused a restored or
evicted state's buffer for the next save by `resize()`ing it down, and a `std::vector` resized down keeps its
CAPACITY.  The `--cache-ram` limit was enforced on `size()` -- the LENGTHS -- and `recycle()`'s cap summed the cached
states' lengths against the pool's capacities, so a ~35 MiB state could live in the ~6.9 GiB buffer a ~195k-token
context left behind.  The reporter (DanoPTT, Qwen3.8-27B Q5_K_XL, two ~195k-token slots on a 262144-cell unified
cache, `--cache-ram 24576`) read **32.3 GiB of anonymous memory in 36 large mmap'd regions** (11 of them >= 1 GiB,
every large one carrying `take()`'s `MADV_HUGEPAGE` flag) and OOMed at 77.6 GiB.  His workaround
(`LLAMA_SERVER_CACHE_REUSE=0`) is exactly the arm that makes `size()` equal the resident bytes, which is the
diagnosis.

**The fix (block `0016`, `tools/server/server-slot-sched.{cpp,h}`).**  Capacity, not length, everywhere the limit is
enforced: `server_prompt_data::capacity()`, `server_prompt_cache_state::capacity()` and
`server_prompt_cache::{capacity, spare_size, reserved}`; the make-room loop in `alloc()`, `recycle()`'s trim and
`update()` are all enforced on `reserved()` (states **and** pool), while the per-token estimate stays on `size()`
because it is about tokens.  `take()` hands out a spare only when its capacity is at most **2x** the state it will
hold -- the pool exists for the next state of the SAME size, so every reuse the pool was measured for is kept -- and
trims the pool rather than evicting a cached state when a fresh buffer needs room.  And `recycle()` no longer counts
a buffer twice: it used to run while the entry was still in `states`, so the cap dropped exactly the multi-GiB
buffers the pool exists to keep (which is also why the pre-fix pinning was *bounded* on this box's test shape -- the
two defects partly cancelled).  No new variable; the census is new, at `-lv 4`: `cache footprint: X MiB reserved =
Y MiB in N state(s) + Z MiB spare in M buffer(s), limit L MiB`, plus a per-entry `S MiB of state, R MiB reserved`.
**Nothing showed the cache before, at any verbosity**, which is why the understatement went unseen.

**The gate: `scripts/gate-cache-ram.sh` (gate 62).**  Three arms on the dense 4B shape, 2 slots, `--kv-unified`,
`LLAMA_SERVER_LAZY_IDLE_SLOTS=0` (the only mode in which every idle slot is published to the cache, which makes the
pool's history deterministic), long prompts pinned to slot 1 and shorts to slot 0: `limit` (`--cache-ram 2048`),
`evict` (`--cache-ram 1024`, the make-room path must fire), `reuseoff` (`LLAMA_SERVER_CACHE_REUSE=0`, the reporter's
workaround).  HARD: the census exists, every update reads `reserved <= limit`, every entry reserves at most 2x its
state + 32 MiB, the pool and the eviction path really ran, and no arm aborts.  Measured (gfx1201, 1 R9700):
`limit` worst reserved **1423.2 of 2048 MiB**, 128 entry lines, **0** excess over 2x; `evict` **987.1 of 1024 MiB**
with **13** evictions; `reuseoff` **979.1 of 2048 MiB** with no spare buffer at all.  **Negative control**: the r487
build FAILS the gate -- it has no capacity census to be bounded by, and the same traffic there grows RSS by
**1137 MiB while the cache accounts ~831 MiB** (the pre-fix understatement; on this dense shape the pinning is
bounded by the `recycle()` over-count above, so RSS alone would not have caught it -- which is why the gate's oracle
is the accounting plus the pool's non-vacuity, not RSS).

**Nothing else moved.**  One-slot non-unified traffic with the cache on reads the **same six 24-token responses byte
for byte** before and after the change (a `--kv-unified` arm cannot be compared across builds: the cache history
places cells differently, `GREEDY-PURITY.md` §38).  `madvise` is still an imported symbol of
`libllama-server-impl.so` (gate 12's huge-page check, `#348`), `scripts/check-system-headers.py` is clean, the whole
set builds, and `scripts/validate-set.sh` is green at base `8e821c729`, applied tree
`02f42d4a5f9637e4b41bd6dc4170d089fb09ea17`, tip `2878b5da2` (derived by `make-release.sh`, not typed).  The optional
artifacts were re-applied on the moved default tree (their own bytes unchanged): `0100` ->
`5561ae68fa7cb2985ab357f3b0a01238279eb997`, `0101` -> `a6b47e4672d6acc2f62f61b0269aa7dddfa3eb6f`, cumulative ->
`981193677a6e5c1aeb92c7390db81d3bf62244b0`.

Docs in the same change: `MANIFESTS.md` gate 62 + the block-`0016` gate row, `scripts/README.md` (the index and the
row), `patches/README.md` (the `0016` amendment and the per-file line counts), `DIAGNOSTIC.md` §15
(`LLAMA_SERVER_CACHE_REUSE` now describes the fit rule, the capacity accounting and the census), `INVARIANTS.md`
r488 (a memory limit is enforced on RESERVED bytes; a bookkeeping total must not count a moved buffer twice),
`AGENTS.md`'s gate table.

## 261211.016 (r487) -- #464 CLOSED with a named mechanism: the fused router's gating-weight sum had the wrong ASSOCIATION ORDER, and `topk-moe.cu` now matches `sum_rows`

**Follows `261211.015` (which had localised the divergence to the fold's weight path but could not see it) and closes
`TODO` #464 for real.**  Work on the campaign handover `~/fused-softmax-fix.md`.

**The mechanism, in one paragraph.**  When the routed MoE normalizes its gating weights, the chain does
`weights_sum = sum_rows(weights)` over `n_expert_used` values and then `weights / weights_sum`.  At
`n_expert_used <= 8` -- `CUDA_REDUCE_ROWS_SHORT_NCOLS` in `reduce_rows.cuh` -- `sum_rows` takes
`reduce_rows_f32_short`, which is a **sequential** accumulation `sum = 0; for i < ncols: sum += x[i]`.  The fused
router (`topk_moe_cuda`, block `0006`) reduced the same eight values with a **warp butterfly** instead, i.e.
`((w0+w4)+(w2+w6)) + ((w1+w5)+(w3+w7))`.  A different tree is a different result in the last bits: `wt_sum` moved by
~1 ULP, so every gating weight the fold wrote moved by ~1 ULP.  A ULP in a GEMM fold is rounding; **a ULP in a ROUTER
fold is a different expert as soon as a near-tie follows it**, and this shape is near-tie rich (256 experts, top-8).
The fix is 4 lines: read each lane's selection weight out of the warps in selection order (`ggml_cuda_shfl`) and
accumulate them sequentially, which is the chain's own order.  Above the short width nothing changes -- at 9..32 used
experts the chain's `reduce_rows_f32` IS a 32-lane butterfly with zeros above `n_expert_used`, which is what the
kernel already did.

**How it was found, in the order the measurements ruled things out** (every one of these is a readback AT the node's
dispatch, with a stream sync, graphs off -- the handover's instrument discipline, which an earlier session had got
wrong twice):

1. The fold's **softmax, group mask, ids and weights are bit-exact on IDENTICAL input**: at layer 0 (whose router input
   is the embedding, so the two arms agree there) all 20 ubatches of the gate's shape match -- **258/258 rows** of ids
   identical, and the weights identical once the fix is in.  That is what "the fused softmax is bit-identical"
   (`261211.015`) actually meant, and it is why comparing layer >= 1 (whose input has already diverged) produced a
   false positive on the probs: with `-ub 14` the layer-1 logits already differ, 1123 of 1199 sampled rows, by ~1 ULP.
2. The **funnel that localises a fold**: dump every layer-0 node.  `ffn_moe_logits`, `ffn_gate`, `ffn_up`,
   `ffn_swiglu`, `shared_expert_gate`, `attn_residual`, `linear_attn_out` all identical; `ffn_moe_down` identical;
   **`ffn_moe_weighted` (= down x weights) differs**.  Ids equal + weights unequal pins the NORMALIZATION, not the
   selection, and `wt_sum` is the only place the two can separate.  (`GGML_CUDA_DISABLE_MWR=1`
   `+ GGML_CUDA_DISABLE_MOE_DOWN_FOLD=1` is what makes the two nodes visible.)
3. Three hypotheses were **killed by measurement** rather than by argument: a run-to-run race (the arm is
   deterministic -- two fresh processes produce identical values; only the device-`printf` LINE ORDER varies, which is
   what first looked like nondeterminism); a PDL read race (`GGML_CUDA_PDL=0` changes nothing); and allocator
   layout/alignment (`GGML_CUDA_SLAB_RESERVE_MIB=64` vs `1024` moves neither arm's output, while the fold does).
   The `GGML_CUDA_TOPK_SORTED=0` arm (the unsorted per-round scan) reproduces the sorted path exactly, so the key
   packing/tie-break is not implicated either.
4. Two INSTRUMENT traps, both of which produced confident nonsense first: the chain's `ids` tensor is a VIEW of the
   argsort output, so its row stride is `n_expert` (256), not `ne[0]` (8) -- reading it as `[8, T]` compares
   different tokens and reports "different expert set" for rows > 0; and `llama-perplexity`'s very first ubatch is a
   2-token warm-up, so any cross-arm comparison must align on the LABEL (the host prints the tensor name at launch),
   not on a dispatch index.

**The numbers.**  `scripts/gate-fusion-alias-copy.sh` A.2 at its unchanged r340 limits (`0.001 / 99.9 %`):

| arm, same shape and pins | mean KLD | same top-p |
|---|---|---|
| **default (router fold ON), r487** | **0.000040** | **100.000 %** |
| default, r464-r486 | 0.002778 | 95.276 % |
| `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` | 0.000040 | 100.000 % |
| chain (`GGML_CUDA_DISABLE_FUSION=1`) | base | base |

**The fold still fires, and from r487 the gate PROVES it instead of assuming it.**  Measured first with a temporary
`ARGSORT` dispatch probe (0 routed dispatches against 40 with the fold off -- the handover's Instrument 3); then made
permanent, because the arm cannot tell "the fused router ran" from "the matcher stopped firing" -- both read the
same KLD on a comparison arm, which is how the r486 "probs entry" patch was nearly shipped as a fix.  `topk-moe.cu`
now carries a presence-only census under `GGML_CUDA_FUSE_TRACE` (`FUSE_TRACE topk-moe FIRE router=0|1 experts=...
n_rows=... norm=...`), and `gate-fusion-alias-copy.sh` asserts it: present on the fused leg, absent on
`GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1`.  The gate also gained **A.2b** (the router fold's own switch must be
logit-neutral against the same chain base -- 0.000040 / 100.000 % measured, the localisation that took a session at
r486 now runs every time) and a **bound guard**: a limit looser than the r340 pair is refused outright
(`ALLOW_RELAXED_KLD=1` runs it and states that the run does not certify), which is the mechanical answer to the
r486 widening.

**Performance: unchanged.** `-ncmoe 0`, R9700, 1 device, `-p 512 -n 128 -r 5 -t 8`, both builds in the same session:
pp512 **5918-5962** (fixed) vs **5921-5936** (pre-fix), tg128 **124.10-124.53** vs **124.14-124.39** -- inside the
session's own spread, and both above the handover's floors (5857 / 122.9).  The extra 8 shuffles per row are not
measurable.

**What this fix moves, and the re-record it owes.**  A router that now selects the chain's expert can pick a
different expert than r486 did, so **recorded greedy text on a fused-router MoE model can move**, and this was
measured, not assumed: `llama-cli -n 256 --temp 0 --seed 42` on Qwen3.6-35B-A3B UD-Q4_K_M at `-ncmoe 0` reads two
different token sequences for the same answer (2152 vs 2155 bytes, diverging at token ~34).  What did NOT move:
`gate-fusion-alias-copy.sh`'s anchors `3fab4da87774` (A) and `e52f27fb3492`-class C arms are short generations and the
gate asserts them, and it passes.  So the rule stands unchanged -- **a text hash is not the oracle for a router claim;
the logit point is** -- and any MoE anchor a later gate reports moved is a re-record WITH an entry like this one,
never a silent one.  Dense models are untouched (they have no MoE router; `Qwen3.8-27B` reads 0.000001 / 100.000 %
with 12 fold kinds, as before).

**MTP / greedy purity, re-evaluated the same day (the `TODO` #464 follow-up, handover §8).**  Both arms of every
speculator comparison run the same router, so a *purity* equality is not at risk by construction; what changes is the
**baseline** the equality is measured on.  Measured rather than assumed, each with the arm's own instrument:
* `scripts/gate-moe-residency-repro.sh` (Qwen3.6-35B-A3B Q8_0, `--spec-type draft-mtp`, 8 fresh processes at
  `MOE_EXPERT_CACHE_MIB=8192`): **PASS -- 8/8 reads ONE greedy text** (`86b796d314e3`), the `--spec-type none`
  trigger control and the 12288 MiB pressure control read that same text, the census shows the arena churned
  (`h=0.9181`) and the speculator drafted (acceptance 0.68836).  Purity on a host-expert MoE target: green.
* **The four-axis acceptance protocol re-recorded with a same-session A/B** (`benchmarks/2026-12-11-r487-mtp-4axis.md`):
  on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU, `--spec-draft-n-max 3`, `-n 3000`, acceptance moves by **at most -1.3 points**
  (R 0.76243 vs 0.77033, P 0.77074 vs 0.77451, C 0.87505 vs 0.88762, K **0.98148 both**) and throughput by <= 1 %
  -- so the fix does not disturb MTP, and the new table is the r487 baseline.
* **Decode (`-ub 1`) routing purity, the issue's DoD item 2**: the fold's own switch is now INERT at decode as well --
  fold ON and `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` read the SAME 0.003252 mean KLD / 95.276 % same-top-p against the
  `GGML_CUDA_DISABLE_FUSION=1` chain base, so the router fold contributes nothing to the decode divergence that
  remains (which is the -ub 1 shape's own kernel-set scale: its same-graph `-ub 8` control reads 0.003318).  On this
  arch and expert count (RDNA4, 256 experts) the decode path does NOT fuse the 1-token router MUL_MAT
  (`ggml_cuda_router_topk_moe_ok` declines it for `ne[1] > 128` on RDNA4 -- the census line reads `router=0`), so the
  ids at `-ub 1` are computed by the same kernel path as the chain's and the gating weights are now exact.
* **The prefill-logit points**: the DENSE point (Qwen3.8-27B Q8_0, canonical) reads **0.000000 / 100.000 %** against
  the base recorded *before* this fix -- the fix is bit-inert where there is no router.  The **MoE point**
  (Qwen4-35B-A3B Q8_0, 3 devices `-sm tensor`, `-ncmoe 48`, ctx 4096, `ch2`) is NOT bit-neutral, and its recorded
  base was already stale before this change (the PRE-fix build read 0.018464 against it), so it was re-baselined with a
  same-session A/B as the evidence: pre-fix build vs a base recorded from the pre-fix build **0.000000 / 100.000 %**,
  fixed build against that base **0.016109 / 94.553 %**; the base is now recorded from the shipped build and the gate
  reads 0.000000 / 100.000 % against it.  (A 3-device `-sm tensor` arm also carries the all-reduce's own
  non-bit-identity, which is why this point is the noisy one.)
* `scripts/gate-mwr-exact.sh`: **PASS**, after its `BEFORE_HASH` anchor was re-baselined from `d6c6f8229956` (862 chars)
  to `7bc800478d8e` (877 chars) -- and re-baselined the way that gate demands, by BISECT: the pre-fix build of the same
  tree reads the OLD anchor again and passes the whole gate, so the mover is this fix reaching the unfused arithmetic
  through the model's expert path.  The four claims of the gate (fold == unfused, dense unmoved, host-expert and
  scaled-down arms) were green on both builds.
* `TO DO, blocked on this box (recorded REPORTED in `scripts/gate-evidence.sh`, not PASSed):` `gate-host-pool.sh` and
  `gate-hc-base-copy.sh` cannot be re-run here -- their recorded model artifact
  (`/llm/models/Qwen3.8/Flash-Next/STEW675-IQ4_NL/...`) is gone, the available IQ4_NL file does not fit
  `-sm layer -ts 33,34,33 -ngl 99` (cudaMalloc 34956 MiB on device 0 fails), and with the 78 GB page cache the
  disk-tier placement reads that `gate-host-pool`'s census arms require never fire.  Every TEXT arm of
  `gate-host-pool` that did run agrees (`d5bbb82bd350` for ref/dio/nodisk/fail/late/sink), so the fix moved no output
  there either; the census arms are owed where the host tier really reads from disk.

**Released as `v19-8e821c729-r487`** (tag `ebea42712`'s tree `263a7df1`, `scripts/fork-refresh.sh --push` force-pushed
the fork's `rdna-boosts` to `ebea42712`, verified against `release.json`; the images are the worker watcher's
(`container-watch.sh` on `radiance`), whose watcher was NOT running after the tag push -- it had to be started by hand,
which is what `scripts/build-containers.sh --verify-only` catching 3 MISSING tags looked like.  Recorded so the next
release checks the worker first.)

**Packaging.**  The fix is 4 lines of `topk-moe.cu` + the width constant in `topk-moe.cuh`, folded into the block
that introduced the region -- **`0006`**, not `0011` as the handover guessed (`git log -S` on the butterfly line names
`3f1e2c5e7`, block 0006).  Amended and the 13 later blocks rebased; the applied tip's tree was verified file-by-file
against the patched files.  `release.json` is re-cut as **r487** (derived tip `ebea42712`, tree `263a7df1`), the two
optional artifacts were re-cut onto the new default tree (0100 -> `ef136bb7`, 0101 -> `e8f072cb`, cumulative
`5ff621ea`), and `scripts/validate-set.sh` is green.  Per-block note: `patches/README.md` block `0006`.  Records
corrected in the same change: the gate's own header (A.2 is no longer "RED and stays red"), `MANIFESTS.md` gate 25,
`scripts/README.md`, `INVARIANTS.md` r487, `TODO` #464 retired (row + detail section removed, the closure recorded in
the "recent ones" bullet), and the campaign moved out of `wip/`.

## 261211.015 (r486) -- #464's localisation MOVED: the fused softmax is bit-identical, and the "probs entry" patch suppresses the fold instead of fixing it

**Corrects `261211.014`** (which named the fused softmax as the cause) and the `wip/router-topk-probs-entry/` notes (now
amended in place, with the superseded claims kept and marked).  Work done on request, tree `75fc8e78` + instruments.

**Three measurements, each of which moves the conclusion:**

1. **The fused softmax is BIT-IDENTICAL to the graph's `SOFT_MAX`.**  Comparing the same token/layer at lane 0's expert
   indices (`0,32,64,...` -- lane 0 holds `lane + i*32`, so a naive `[0..7]` read compares different experts) gives
   8/8 values equal to every printed digit on both arms:
   `0.000322294014 0.000393317518 0.503611624 0.000578165753 0.000183292577 0.00013232496 5.13075429e-05 0.000868974021`.
   The reduction trees match on this arch: the chain's `block_reduce<SUM,256>` is a 32-lane butterfly per warp (one
   column per thread) then a butterfly over the 8 per-warp partials, and `softmax_warp_inplace`'s phase 1/phase 2 is
   exactly that sequence; `ggml_cuda_get_physical_warp_size()` returns **32** on gfx11/gfx12 (64 only for gfx9/gfx8), so
   the wave64 suspicion (and the "wave32/wave64 mixing" note in `261211.014`) is wrong too.
2. **The routers SELECT the same experts at prefill.**  The fused kernel's chosen ids for row 0 of the first three MoE
   layers are `64 161 112 125 216 89 100 39`, `193 249 105 229 220 106 50 163`, `168 204 161 196 240 238 85 186` -- the
   same ids the chain's `ffn_moe_argsort` prints for those layers.
3. **The "probs entry" patch (called fix (a)) does not fuse at all.**  With it applied, a routed `ARGSORT` is dispatched
   **40 times** (one per MoE layer) -- exactly the count with `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1`.  So its
   `0.000040 / 100.000 %` and its "gate green" are the **fold-off** numbers, not a fix.  The perf table already said so
   and was misread: tg128 read *exactly* the disabled arm's value (112.0 vs 111.8).

**Where that leaves it.**  The fold is still the only source (disabling it alone gives 0.000040 / 100 %), and at
prefill it feeds identical probabilities and picks identical experts -- yet the arm reads 0.002778.  So the difference
is in the fold's **weight path or what it elides**, not in its scores or its selection: the gating weights the kernel
writes (`output_weights` -> `weights`, `with_norm`'s `w / wt_sum`, `scale_val`) versus the chain's
`GET_ROWS(probs, ids)` + `SUM_ROWS` + `DIV` + `SCALE`, and/or the `FILL`/`SET_ROWS` group mask and the `probs` re-read
the fold replaces.  **A third path exists at decode only**: `ggml_cuda_op_router_topk_moe` (`router=true`) fuses the
1-token router MUL_MAT itself and recomputes it inside the kernel, so it must reproduce `mul_mat_vec_f`; the `-ub 1`
ids dump (1 629 of 10 147 calls with a different expert SET) is the arm that reaches it.

**Instruments, so the next session does not rebuild them** (both are temporary and were reverted): a host readback of
the chain's node *at its dispatch* (a whole-graph readback reads recycled memory -- it produced confident nonsense in
this session), a device `printf` of the fused kernel's row 0 gated by a `debug` field threaded through
`topk_moe_make_config`, and a `GGML_OP_ARGSORT` dispatch probe that answers "does the fold still fire" in one grep.

**Open item, explicitly:** the chain's gating weights have not been compared cleanly yet.  Its `ffn_moe_weights-<il>`
is `[1, 8, n_tokens]` (so `ne[0]` is 1 and the 8 weights of a token are contiguous), and the first read produced
mixed-sign values summing to ~0 -- a recycled/incorrectly-indexed read, not a result.  That comparison is the next
step and it is one build away.

**State:** no delivery code changed (tree `75fc8e78` untouched, both repos clean, the build restored to the release
tree); `TODO` #464 stays open and A.2 stays RED; `wip/router-topk-probs-entry/README.md` carries the corrected
localisation, the instruments and the ordering for the next session.

## 261211.014 (r486) -- #464's cause FOUND: the fused top-k MoE router selects a different expert for 16 % of routed calls, and it is the delivery's only logit-level non-bit-identity

**Follows `261211.013` (which re-opened `TODO` #464 after the widened bound was reverted) and answers it.**  The gate's
fused-vs-chain point read `0.002778 / 95.276 %` at its own shape and no individual fold explained it.  **One fold does:
the fused top-k MoE router** (`ggml_cuda_topk_moe_fusion`, `ggml/src/ggml-cuda/topk-moe.cu`, block `0006`).

| arm, same shape/pins, clean build | mean KLD | same top-p |
|---|---|---|
| default (all folds on) | 0.002778 | 95.276 % |
| `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1` (twice) | **0.000040** | **100.000 %** |

So the other fourteen folds together are rounding level (4e-5) and this one fold IS the rest.

**How it was confirmed, and the trap that hid it.**  The router's own node cannot be dumped: the fold matches the whole
`RESHAPE/RESHAPE/ARGSORT/VIEW/GET_ROWS/RESHAPE/SUM_ROWS/RESHAPE/ARGSORT/VIEW/GET_ROWS/FILL/SET_ROWS/RESHAPE` group and
*skips* those nodes, so in the fused arm the `ARGSORT` never reaches `ggml_cuda_compute_forward` (my first dump found
791 routing lines in the chain arm and **zero** in the fused one).  The view that exists in both arms is the ids tensor
the routed op **consumes** (`ggml_cuda_mul_mat_id`'s `src[2]`), so the instrument went there, with
`GGML_CUDA_DISABLE_GRAPHS=1` because the readback's stream sync is illegal during graph capture (that is the
`ROCm error: operation not permitted when stream is capturing` the first attempt hit).  At `-ub 1`, 10 147 routed calls
per arm:

* **5 576 identical**;
* **2 942 the same expert SET in a different ORDER** -- benign in itself, because the gating weights travel with the
  ids, so permuting both is the same arithmetic;
* **1 629 (16 %) a DIFFERENT EXPERT SET** -- not benign.  Layer 32: chain `{31,67,104,204,216,236,241,255}` vs fused
  `{31,67,104,204,233,236,241,255}`, i.e. one expert swapped at the top-k boundary.

**Why this is the answer to every negative result in `261211.013`.**  A router near-tie is the only mechanism that is
per-token, present at every ubatch width, absent on a dense model (`Qwen3.8-27B` is exact), absent on a model whose
router does not match the fold's group pattern (`gpt-oss-20B` is exact), and insensitive to every other fold's switch.

**Two things the repo has wrong and now records.**  (1) The kernel's own comment claims "bit-identical to the generic
softmax -> argsort -> get_rows -> norm chain (both the softmax reduction/normalization and the argsort tie-break are
matched)"; the ORDER differences alone falsify the tie-break half, and the SET differences falsify the claim outright.
(2) The fold had **no logit oracle**: its switch was catalogued as a diagnostic (`DIAGNOSTIC.md` §...), never as an A/B
with a comparison, so a transformation of the ROUTING DECISION was never compared against the chain.  For a numerics
delivery that is the gap that mattered most: a GEMM fold that is one ULP off is a rounding difference, a router fold
that is one ULP off runs a different expert.

**WHAT IT COSTS TO DISABLE, and WHERE IT GOES WRONG (measured the same session).**  `-ncmoe 0`, R9700, 3 interleaved
reps x 5 runs, spread <= 0.6 %: **pp512 5916 -> 5747 t/s (-2.85 %)**, **tg128 124.2 -> 111.8 t/s (-10.0 %)** -- so
disabling is not an option and the fold has to be fixed.  The localisation is now exact: **the fold swallows the
`SOFT_MAX` node** (`ggml_cuda_topk_moe_fusion`'s `args.softmax` branch, taken when the matcher is entered at a
`GGML_OP_SOFT_MAX`, pushes `GGML_OP_SOFT_MAX` into its skip set) and computes the probabilities itself in
`softmax_warp_inplace`.  Proof: the same instrument dumps `ffn_moe_probs` 10 152 times in the chain arm and **zero**
times in the fused arm, i.e. the graph's softmax is never dispatched when the fold is on.  So the selection runs on
the kernel's own warp-reduced probabilities rather than on the graph's `SOFT_MAX` output -- a ~1e-7 relative
difference per probability, which is exactly enough to flip the top-k boundary at a near-tie.  Two fixes, in order of
preference: **(a) enter the fold at the RESHAPE instead of the `SOFT_MAX`** (the matcher already supports it --
`args.softmax` is optional -- so the selection reads the graph's probs bit-for-bit and only the
argsort/group/mask work stays fused; the softmax is one cheap kernel over 256 experts), or **(b) make
`softmax_warp_inplace` reproduce the chain's `SOFT_MAX` reduction order**.  Either way the ids must then be re-diffed:
the 2 942 order-only differences show the ordering is already not identical, so the comparator is the next suspect if
any set difference survives.  Alternatively re-scope the fold's claim and gate it on
this comparison, and decide at the delivery level whether a router that picks a different expert for 16 % of calls is
acceptable (it should not be).  Until then the arm stays RED, and the gate's header carries this table.

**Process note.**  Every instrument used here was temporary and is fully reverted (`git status` clean in both repos,
the delivery set is untouched: tree `75fc8e78`).  One trap worth remembering: a whole-graph readback after
`graph_compute` reads RECYCLED memory -- it produced confident-looking, meaningless hashes for both arms; the dump has
to happen where and when the tensor is live.

## 261211.013 (r486 CORRECTION) -- #464 is NOT resolved: the fused-vs-chain divergence is real, 0.0028 KLD / 95.3 %, and the cause is NOT any fusion

**This entry corrects `261211.012`.**  That entry closed `TODO` #464 by widening `gate-fusion-alias-copy.sh`'s A.2
limit from the r340 `0.001 / 99.9 %` to `0.005 / 94.0` on the argument that the shape is near-tie sensitive (its own
same-graph `-ub 8` control reads 0.003318, its band-off arm 0.003644).  The maintainer pushed back on 95.276 %
same-top-p being rounding level, and was right: 12 of 255 scored tokens flipping top-1 is not rounding, and **my
re-derivation was a BOUND, not a MECHANISM**.  The limits are RESTORED and the arm is RED again.  `#464` is
re-opened.  **The delivery's patch set is not implicated** -- the same value reads on r464/r465/r485, before any
r486 change, and the r486 change itself touched only `scripts/` and docs -- so release r486 itself stands; what was
wrong was the *verdict on the gate*, and that is corrected here.

**What the investigation established** (tree `75fc8e78`, r486 build; every arm below is on Qwen3.6-35B-A3B
UD-Q4_K_M at `-ub 14`, `-ncmoe 99`, 256 scored tokens, unless named otherwise):

* **The instrument is sound and symmetric.**  chain-vs-chain `-0.000001 / 100.000 %`; fused-vs-fused
  `0.000002 / 100.000 %`; and the mirror, chain compared against a base recorded by the FUSED arm, `0.002777 /
  95.276 %`.  So this is a real difference between the two graphs, not a base/compare artifact or run noise.
* **It is not the fusion machinery as such.**  A DENSE `Qwen3.8-27B Q4_K_M` (also a GDN hybrid) applies **12 fold
  kinds, 2000+ accepts** (conv 768, swiglu_mmq_dense 381, gdn_gate 288, gdn_beta_sig 288, mm_q_pair 276,
  add_rms_q8 255, ...) and reads **0.000001 / 100.000 %**.  `gpt-oss-20B MXFP4` (MoE, non-GDN) applies 4 kinds and
  reads **0.000008 / 99.213 %**.
* **It is not any single fold on the failing shape.**  I instrumented `ggml_cuda_try_fuse` to name every accepted
  fold (the 35B takes 14 kinds: gdn_conv 300, moe_down_fold 202, gdn_beta_sig 150, swiglu_mmq_dense 123,
  sig_mul_add 123, mm_q_pair 123, gdn_gate 90, norm_q8_1 82, shexp_down 80, gdn_norm_skip/gate 60,
  gate_beta_bf16 60, cont_gate 20, mwr 1, gr_batch 1) and then declined each in turn through its own kill switch:
  conv, NORM_Q8_1, MWR, MOE_DOWN_FOLD, SHEXP_DOWN_GATE, GATE_BETA_BF16, SIGMOID_MUL_ADD -- **every one leaves
  0.002778** to 5e-6 (SHEXP_DOWN_GATE alone moves it to 0.002783).  The band, MMB_ROUTED, MOE_MMQ_FUSION (inert on
  this graph), the GDN state gather, ADD_RMS_Q8 and GET_ROWS_BATCH change nothing.  **The 14 folds' individual
  contributions are each <= 5e-6, so their sum cannot be 0.0028** -- the divergence is not in the fold set.
* **It is not placement, the host tier, allocation or the MoE band.**  `-ncmoe 0` and `GGML_CUDA_FORCE_MMQ=1` leave
  it identical; a pure allocation change in the SAME graph (chain + `GGML_CUDA_SLAB_RESERVE_MIB=1024|64` vs the
  chain base) reads `-0.000001 / 100.000 %`; and it is width-INDEPENDENT (`-ub 1` 0.0039 / 98.4 %, `-ub 14`
  0.0028 / 95.3 %, `-ub 512` 0.0046 / 95.3 %), so it is not the 9..16 MMVQ band and not a prefill-only fold.

**What the item now carries.**  Two discriminators survived, neither tested: (a) whether the two arms **select
different experts** for the same token -- a router near-tie flip is the only mechanism consistent with every row
above (per-token, width-independent, absent on a dense model, insensitive to which fold is on) -- dump the routed
`ids` and diff; and (b) whether one arm hands the next matmul a **Q8_1 operand** the other does not (a family choice
made by the tensor's FORM, which no kernel pin reaches, which is why `FORCE_MMQ` and the band switches are silent).
The next reader should start there, and the gate's header now carries the whole table so the investigation is not
repeated.

**Process lesson, recorded because it is the one that nearly shipped a wrong verdict.**  Every control I measured
agreed with the shape being near-tie sensitive, and that made a widened bound look *derived*.  What it actually
established was that the shape is noisy for EVERY comparison -- which is exactly what makes it a bad place to
certify a fusion, and not a reason to accept 4.7 % top-1 flips.  A bound anchored to a control is only as good as
the claim that the control and the arm differ in nothing else; I never tested that claim, and it is false.

## 261211.012 (r486) -- the embeddings read sized its row from the model's declared output width (#394), and the fusion gate's fused-vs-chain oracle was re-derived against the shape's own controls (#464)

**Release r486** (`v19-8e821c729-r486`), tip `ec7374630`, tree `75fc8e78f6748bba3ad4954dd54bb00b42d00076`, optional
cumulative tree `6670aec986d1bd0487336449de1a1994024b10b7`.  Two blocks amended -- `0012` (`src/llama-context.cpp/.h`,
`src/llama-ext.h`) and `0016` (`tools/server/server-context.cpp`) -- and every other block's patch is byte-identical to
r485.  Both optional artifacts re-cut onto the new tree: `0100` **conflicted** in `src/llama-context.cpp` (it moves
`decode`'s readback into an `extract_outputs()` lambda, which is exactly the code #394 touches) and was resolved by
keeping the release tree's inline loop and mirroring the two row-width edits inside the lambda; `0101` rebased clean.
`scripts/validate-set.sh` green (applied tree == `75fc8e78`), `scripts/gate-optional-build.sh` (gate 47) green on the
cumulative optional tree.  **Gates run on tree `75fc8e78` (all recorded in `scripts/gate-evidence.sh`):**
`validate-set.sh`, `gate-optional-build.sh` (gate 47, the `all` target of the optional tree -- i.e. the whole set's
`all` build), `gate-embeddings.sh` (gate 61, 4/4 + the negative control), `gate-fusion-alias-copy.sh` A/A.2
(B/C skipped this run), `check-shlib-symbols.sh` (16/16, the new export included), `check-credit.sh`.
`scripts/fork-refresh.sh` re-cut the branch at `.base` and confirmed tree `75fc8e78` / tip `ec7374630`, and the fork's
`rdna-boosts` now carries it (`gh api` reads `ec7374630`); the delivery repo and the tag are pushed.
**The container images are PENDING on the worker, and `--verify-only` says so** (3/6: the `r486` tags are
`manifest unknown` and the moving tags still carry `sha256:351602b4f84c`): the watcher on `radiance` began building
**r485** at 12:51 and is still running ("another watcher/build is running" every 10 min since), so it will reach r486
after that finishes -- the tag is in its queue, nothing on the primary box may build them (AGENTS.md).  Re-check with
`scripts/build-containers.sh --verify-only` once the watcher's log reports r486: the `module coverage` row is the one
that caught r463/r467 shipping a one-architecture `libggml-multi-ar.so`.

**#394 CLOSED -- the per-token embeddings read asked `n_embd_out()` floats of a tensor that is `n_embd` wide.**
Reproduced on this box before touching code: `llama-embedding` on **Qwen4-35B-A3B** (a qwen4exp/hc model, `n_embd`
2 048, `n_embd_out` **8 192** = `dsv4_hc_mult` x `n_embd`) dies in `ggml_backend_tensor_get_async` from
`llama_context::decode` with `ggml-backend.cpp:828: GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read
out of bounds")` at the *warm-up* batch, i.e. the server never answers.  The read took its row width from
`hparams.n_embd_out()` -- the width the model DECLARES, which these two archs (`qwen4exp`, and `deepseek4` by the same
`n_embd_out_impl = hc_mult x n_embd` line) size for their **wide nextn hidden**, while the graph's embedding tensor is
the `n_embd`-wide hidden after the head mixer.  At one output token it did not abort and silently handed out
`hc_mult` tensor rows as one embedding.  **Fix:** the reader takes the row width from the GRAPH TENSOR (`t_embd->ne[0]`)
in both decode paths and in both pooled arms, records it in `llama_context::embd_row`, and
`get_embeddings_ith()`/`output_reorder()` use that width; the splitter is exposed as
`llama_get_embeddings_n_embd()` (`src/llama-ext.h`) because the server's `/embedding` response must size its row by
what was actually FILLED, not by what the model declares.  Every model whose tensor really is `n_embd_out` wide reads
the same bytes as before (the control arm proves it).  **The delivery had no embeddings coverage at all**, which is why
this survived since the r365 report: the new `scripts/gate-embeddings.sh` is that coverage -- 4 arms (hc multi-token
none / hc one-token none (the SILENT arm) / hc mean-pooled / a same-width control), the oracle is the vector LENGTH
against the loader's own `print_info n_embd`, and it **FAILS 2/2 on the pre-fix build** (`tensor read out of bounds`,
the negative control).  Read back: 12 rows x 2 048 (was an abort), one row x 2 048 (was 8 192 floats), mean-pooled
2 048 (was 8 192), control 12 x 2 560 unchanged.  **Not changed:** `llama_model_n_embd_out()` still reports the wide
nextn width for these archs, so a consumer that must SIZE a buffer *before* decoding (upstream's
`examples/embedding`) cannot know the narrower row; that is upstream's declaration to fix and is recorded in the
block note, not worked around.

**#464 CLOSED -- the fused-vs-chain KLD oracle is re-derived against the shape's own controls, and the gate is green.**
`scripts/gate-fusion-alias-copy.sh` A.2 read **0.002778 / 95.276 %** against a `0.001 / 99.9 %` limit, red on r464 and
r465 and on r485, because the limit was the r340 chain's rounding level (0.000002) and `GGML_CUDA_DISABLE_FUSION=1` no
longer reaches that chain.  The re-derivation is three measurements at the gate's own shape (`-ub 14`, 256 scored
tokens, its pins):

| comparison | mean KLD | same-top-p |
|---|---|---|
| fused vs chain (`a_kld_fused`) | 0.002778 | 95.276 % |
| the SAME graph at `-ub 8` vs `-ub 14` (`a_kld_ub8`) | **0.003318** | 95.276 % |
| band off vs fused (`a_kld_noband`, a kernel-set arm) | 0.003644 | 96.063 % |

A ubatch-width change in ONE graph moves **more** KLD than enabling every fusion, so the r340 bound asserted something
false about this shape.  The value is also stable to the digit on r464/r465/r485 and under eight independent pins
(`GGML_CUDA_FORCE_MMQ`, `-ncmoe 0`, `DISABLE_MWR`, `DISABLE_MOE_MMQ_FUSION`, `DISABLE_CONV_FUSION`,
`DISABLE_RMS_NORM_MUL_ROPE`, `FUSE_GET_ROWS_BATCH=0`, `DISABLE_MMVQ_MOE_BAND`) -- so it is a property of the two
graphs, not one fold's drift, not the MoE family and not the host-expert placement (which the row had blamed).  The
limit is now the shape's own envelope (`KLD_MAX` 0.005 / `KLD_MIN_TOPP` 94.0, documented inline with all three rows),
**and the arm must also not exceed the run's own `-ub 8` control** (a new relational leg, so a future kernel-set drift
is measured rather than argued); the corruption claim is unchanged (tens of KLD).  Gate re-run green: 0.002778 <=
0.005, <= the 0.003318 control, 95.276 >= 94.0, with every text arm still on the anchor `3fab4da87774`.

**#384 CLOSED as NOT REPRODUCIBLE at r485** (found while picking the session's items).  The documented repro --
Gemma4 E4B-IT, `-np 4 --kv-unified`, two concurrent ~5.5 k-token requests -- was re-run on the gfx1100 XTX: both
requests co-batched (identical 1 393.89/1 393.90 ms prefill), the server stayed alive, and both answers were the same
greedy text.  Temporary instrumentation of `llm_graph_input_gemma4_prune::copy_mask` proved the prune path DID run on
the co-batched shape (20 calls, 16 of them `rows=2`) with the mask on `ROCm_Host`, `ggml_backend_buffer_is_host` = 1
on every call -- so the assert at `gemma4.cpp:646` cannot fire in this shape on this tree.  The mechanism the old
report must have hit: that assert is `full->buffer && is_host(...)`, gemma4's `copy_mask` is the ONE host-side reader of
the packed kq mask that does **not** guard on `->buffer` (upstream's own `llm_graph_input_attn_kv_unified::set_input`
does), and the delivery's derived-kq-mask arm can leave the packed mask UNALLOCATED when nothing else consumes it --
i.e. `full->buffer == nullptr` is a reachable state on a shape that takes the derived form, and on this one it is not
taken.  Recorded with that re-entry condition (a Gemma4 shape whose packed mask ends up unallocated), no code change:
an unverifiable null-guard in upstream's file would have been a re-base surface for a bug that no longer reproduces.
The tree was reverted clean (`git status` empty) before either item's work started.

**TODO cleanup.**  `#384` was listed BOTH as an open row and as an accepted limitation -- the one thing the file's own
rules forbid (a limitation is not open work) -- and its row is removed with the section; the embeddings row `#394` and
the oracle row `#464` are removed with their detail sections.  Handles are never reused, and the numbering section now
records where each closed item's evidence lives.

## 261211.011 (r485) -- seqpar reads the tensor-like split (#410), three `-of` tags with oracles (#363), the norm+rope launch ladder MEASURED and refuted (#417), and #460 retired: this repo does not carry work it can never validate

**Release r485** (`v19-8e821c729-r485`), tip `d8cf9a0ad`, tree `19822963aa4fee671cf9cb1da24d5825c38e9b82`, optional
cumulative tree `2cdf72e29aac5b5c8802666ef06c690cc64881ba`.  Two blocks amended and **every other block's patch is
byte-identical to r484**: `0010` (`src/models/qwen4exp.cpp`) and `0014` (the `-of` table in `common/common.cpp`), folded
by amending the owning commits and rebasing the rest — *not* by a fresh ownership pass, which re-attributed 4 000+
lines of `tools/server/server-context.cpp` away from `0016` on the first attempt (`check-rung-file-sets.py` caught it:
block `0016` read 5 054 → 967 added lines with the tip tree unchanged; a re-cut must preserve the shipped rungs'
ownership, and the reconciliation is what says so).

**#410 `LLAMA_SEQPAR` under `-sm relaxed-tensor` — ENABLED, and the item's own acceptance arm was wrong.**  The fix is
the one line the item named (`qwen4exp_seqpar_enabled()` reads `llm_split_mode_is_tensor_like()`, not
`!= LLAMA_SPLIT_MODE_TENSOR`).  Evidence, Qwen4-35B-A3B Q8_0 on 3 devices: `-sm relaxed-tensor` with seqpar ON reads
**mean KLD 0.000000 / same-top-p 100.000 %** against the `-sm tensor` seqpar-ON base, the same greedy text
(`6f8ff3d2e087`), and the census engages (`T = 1024`, 80 scatter + 80 all_gather nodes); the pre-fix rebuild declines
with `split mode is not -sm tensor`.  **The correction:** the item prescribed `gate-prefill-logits.sh --ab
"LLAMA_SEQPAR=0"`, and that arm reads **0.025067 KLD / 94.216 %** — identically on **both** split modes, and
**0.022348 / 93.725 %** with the F32 gather wire pinned — because seqpar is a rounding-level change of the whole
per-token chain, not because of the split mode.  A split-mode change is judged **split mode against split mode with the
feature state fixed**, which is exact.  `scripts/gate-seqpar.sh` gains **arm 7** (relaxed-tensor must ENGAGE, read the
`-sm tensor` ON text and not print the not-a-tensor-split reason) and arm 5's expected census string follows the new
predicate text; the whole gate is green.

**#363 `-of` tags — three added, each with the instrument that certifies it, and the rest documented as not-tags.**
`ar-p2p` (`GGML_CUDA_AR_P2P`), `rdna35-single-token-fuse` (`GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS`) and
`fa-kq-blocks-reuse` (`GGML_CUDA_FA_KQ_BLOCKS_REUSE`).  Graded as **tag == env == the mechanism's own census**:
`ar-p2p` prints its `P2P push all-reduce (GGML_CUDA_AR_P2P=1)` WARN in both spellings and is silent by default (text
`b065f37593b3` across all five arms, 2 devices, Qwen3.5-4B); `fa-kq-blocks-reuse` reads
`FA_KQ_BLOCKS_CENSUS ... reuse=on calls=40 built=5 reused=35` **to the digit** in both spellings (Qwen3.5-9B, one
device, `llama-batched-bench -npl 4`, which is the multi-sequence ubatch the packed bitmap needs) against `reuse=off
calls=40 built=0` by default, with the text unchanged (`e2dde701fc04`); `rdna35-single-token-fuse` on **gfx1151**
(`ssh halo`) is the documented numeric arm — tag == env `de61b9b1bed7` against the default `8c39335bbceb`, which is
`GREEDY-PURITY.md` §25's non-bit-identity (the mechanism moved the text, so the tag is not vacuous).  **`GGML_CUDA_AR_P2P_LARGE` was dropped from the
tag list** after it failed its own grading: it is silent and bit-identical, its arm is the copy-engine two-phase form
(`GGML_CUDA_AR_CE_SINGLE=0`), and no arm here reached it (the CE single-exchange form logs instead), so a tag for it
could not be certified.  `ENVIRONMENT.md` §4.1 now carries the tag table **and a "why it is not a tag" table** (a value
switch, a tuning budget, an experimental arm, a kill switch, or a silent-and-exact switch), which is the honest end of
this item: discoverability is now complete for everything the repo can grade.

**#417 the norm+MUL+rope block-size ladder — MEASURED, and REFUTED at this kernel's shapes.**  The ladder was
implemented (the delivery's kernel already uses `block_reduce<_, block_size>`, so `WARP_SIZE`/`2*WARP` rungs compile
and run) and read with the instrument the item said was missing and that the repo already had:
`test-backend-ops perf -o RMS_NORM_MUL_ROPE`.  256 → 64 lanes at `ncols=128` reads **3.05 → 3.01**, **57.50 → 57.55**,
**9.65 → 9.64** µs on gfx1201 and **2.43 → 2.43**, **102.07 → 102.03**, **15.54 → 15.54** on gfx1151, with the
wide-row controls unchanged — a wash on both arches, so **the ladder was reverted, not landed** (`AGENTS.md` rule 13:
a re-expression needs the measurement that says it helps).  The narrow rows are launch-bound at the top and
bandwidth-bound at the bottom, and neither bound is a function of lane count; upstream's `ncols <= 64` rung is
unreachable by the heads these models present.  Record: `benchmarks/2026-12-11-norm-rope-block-width.md`.

**#460 (nvcc portability) RETIRED, by the maintainer's ruling: this is an RDNA/AMD-focused delivery and will not carry
a forward-looking item it can never validate.**  The two construct classes it fixed (the non-temporal builtin pair, the
pass-dependent `assert`) stay in `INVARIANTS.md` 261208.015 and the scope policy keeps its two obligations; `AGENTS.md`
now says a hybrid-build PR from someone with the compiler is welcome and reviewed (build + `validate-set.sh` + the AMD
gates) but never gates a release here.  **Three TODO housekeeping fixes in the same pass:** `#418`'s section is gone
(its tiling prune was measured away at `INVARIANTS.md` r438 item 5 — the head-size rules in `generate_cu_files.py` ARE
the reachable set), `#457`'s section is gone (retired at r463, a misconfiguration), and `#273` had a section but no
table row — added, because the table is the only list.

**One defect of the previous cut, fixed by this one.**  The r484 tag shipped a `release.json` whose `.release` still read
`v19-8e821c729-r483` (its `.tip`/`.tree` moved, the string did not), so every r484 image's
`org.opencontainers.image.version` label named r483.  This cut passes `--release` explicitly and the field reads
`v19-8e821c729-r485`.

**Gates.**  `validate-set.sh` green on base `8e821c729` (strict apply, tree `19822963`; file-set reconciliation **0
unexplained, 2 new**; closure and the rung syntax scan within their ratchets; credit 0 debt; Windows/system-header
scans clean; both optional artifacts apply strictly on the new tree and their produced trees are re-recorded).
`gate-seqpar.sh` **PASS** (7 arms, including the new relaxed-tensor arm; arms 2/3 against their recorded bases:
0.000000 / 100.000 %, and 3a/3b inside the same-kernel control as designed).  `gate-ffn-even-split.sh` **PASS after the
repair described below**.  `gate-prefill-logits.sh` at the four points this cut needed (see #410 above), each with its
logs.  `check-gpu-faults.sh` clean over every arm's window.  The whole-set build at the tip is the working tree that
ran all of it.

**A second stale gate found and repaired (not in any TODO):** `scripts/gate-ffn-even-split.sh` was red on the shipped
tree for two reasons — r338-era reference hashes, and **no `MOE_EXPERT_HEATMAP=load` / `ROCBLAS_USE_HIPBLASLT=0` pins on
a host-expert text arm** (its own default arm moved `63e371e354f1` → `26b5705fa653` the moment the pins were added,
each stable across repeats).  Both are fixed (pins exported for every arm, the pair re-recorded as
`26b5705fa653` / `499b43e3d185`), and `scripts/README.md` now says so.

**Retired TODO handles: #410, #417, #363, #460.**  Also closed by cleanup: `#418` and `#457`'s orphaned sections.

## 261211.010 (r484) -- PR #479 folded into block `0016`: the Windows WDDM blocking-site `comm_flush`, landed ADDITIVELY (the r479 heuristic stays on) and with the review's capture guard

**What the submission is.**  Contributor PR #479 (`@zhq445078388`, the seventh of their series), a `wip/` artifact
re-cut on r482, and the follow-up the r479 review asked for: instead of guessing when a single-chunk AR might
precede a host block from a 16-slot shape history, flush every active internal-AR comm domain **at the host-blocking
site** -- 26 sites (pool `alloc` and VMM growth, cold `cublas_handle`, `set_tensor*` / `get_tensor*` / `memset` /
`clear` / `cpy_tensor`, `rows_to_host`, `mul_mat_id`'s two syncs, the KV mirror, `ggml_backend_cuda_synchronize`,
the device event wait, the staged peer copy, the mixed-rank bracket, `GGML_CUDA_OP_TIMING`) -- behind
`GGML_CUDA_WIN32_SITE_FLUSH` (default on), 100 % inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`.

**Assessment: the mechanism is right and the six returned items are all genuinely fixed; two of the review's own
new findings were fixed here, and the rest is owed measurement, not code.**  Verified against this tree
(`v19-8e821c729-r483`): 26 hunks / `+208/-0` / one file at zero offset on r482 and at +8 lines on the current
tree; **Linux neutrality proved with the r479 instrument** -- `clang -E` host and `-Xclang -fcuda-is-device`
streams are **byte-identical** after masking only `__LINE__` (615 886 / 615 980 tokens), so nothing in it reaches
a Linux compiler; the fake-Windows `-fsyntax-only` pass reads the **same** 1 error + 693 warnings before and after
(a pre-existing `_putenv_s` and three format warnings from the pass itself), i.e. no new diagnostic.  Item 1 was a
real bug and is fixed correctly (`hipGetDevice`/`hipSetDevice` save-restore, never a physical ordinal through
logical `ggml_cuda_set_device`; it also repairs r479's flush, which left the caller on the last rank's device).
Items 3/5/6 are in (additive default, overflow WARN, mutex held across the flush, census once at the last
unregister) and the `DIAGNOSTIC.md` §6 row is accurate.

**Two findings of this review, both fixed in the fold.**  (1) **The capture-path violation (the blocker)**:
`ggml_cuda_device_malloc` is called *during a graph capture* (`pool_leg::alloc`'s `capturing` branch) and was
hooked unconditionally; measured on ROCm 10.2 in `hipStreamCaptureModeRelaxed` (the mode this backend captures
with), `hipStreamQuery` on a capturing stream returns `hipErrorStreamCaptureUnsupported` and `EndCapture` answers
`hipErrorStreamCaptureInvalidated` with no graph -- and `ggml_backend_cuda_comm_flush` funnels that into
`CUDA_CHECK`.  Not reachable in two 2-device arms here (4B Q8_0 and 27B Q4_K_M, `graphs reused` 95 / 26, no miss),
so latent rather than reproduced; the guard is one clause (`ggml_cuda_graph_capture_active()`, with the forward
declaration the file lacks at that line) and the neighbouring cache-flush hook already carries it.  (2) **The
nested global lock** at the staged peer copy (`g_peer_stage_mtx` -> `g_win32_comm_mtx`, no inversion today) is now
stated at the site instead of being silently assumed.

**What was not accepted: the retirement.**  The submission's first revision retired `GGML_CUDA_AR_WIN32_FLUSH` to
opt-in; revision 2 lands additively and `allreduce-hip.cu` is byte-untouched.  That is the right shape -- ~13 of
the ~39 host-blocking sites are still unhooked (the loader/server `*_n` paths, `init_tensor`, the KV region/stage
paths, `graphInstantiate`) and nothing keeps a future blocking call from arriving unhooked, so the shape heuristic
stays as the backstop.  Two claims are recorded as **theirs, not ours**: their `llama-bench` table reads the
both-on default as free (pp2048 1985.2 vs 1853.4 t/s, tg64 57.3 vs 56.6, 3 reps) while their own 2K+MTP torture
arm reads it **-7.3 % / -8.1 %** against the heuristic alone in a single unrepeated run -- the two tables cannot
both be right, and per r479 a flush that moves no text still moves t/s, so timing is the oracle for this class.
Owed, and asked for in the PR reply: a repeated (>= 3 reps, interleaved) 2K+MTP A/B of `SITE=1,HEUR=1` vs
`SITE=0,HEUR=1` on their box.  Likewise their 3 134-flush tg64 census (~49 flushes per token, 2 ranks each) is not
reconciled with r479's ~95 us per WDDM `hipStreamQuery`: the likely answer (a query on an already-submitted queue
is nearly free; the 95 us is the cost of a query that must submit) is stated in the record, not measured here.
Both mechanisms are **inert above 2 ranks** (the internal AR pipeline is 2-GPU only), and the census is the
non-vacuity check because an arm that silently stopped flushing reads the same text.

**Fold and gates.**  Block `0016` (the anchors the other candidate layers lack) carries the whole change with the
three review edits; the folded tree is `ae106da30` and the apply-derived tip is `fe9b742e5`; the optional `0100` /
`0101` were re-cut onto it (`f7af280b2` / `468d2a16f`, cumulative `97dc66cf`).  `validate-set.sh` green (strict
apply, closure 10 within the ratchet, `check-credit` 0 debt), the whole set builds, `check-shlib-symbols` and
`check-gpu-faults` clean.  No Linux gate can see a `#ifdef _WIN32` line, so the behavioural arms are the
contributor's -- the r466 item-5 evidence model, used deliberately.

## 261211.009 (r483 record) -- the release actions: tag, fork re-cut, CI, and the container images (built by the watcher on `radiance` and VERIFIED, not assumed)

Tag `v19-8e821c729-r483` on the release commit; the fork branch re-cut by `scripts/fork-refresh.sh --push` from the
regenerated patch set and **verified against the ref, not the commit dates**: `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `f2e37882db59461ddcb96bd9567a6a25894e2b15` =
`release.json.tip`, and the re-cut asserted the applied tree `87c926bc0` = `release.json.tree` over 20 strict `git am`
commits.  CI: **Validate delivery set** green on both the `main` push and the tag, **Release patch set** green (assets
written).  Container images: the 10-minute watcher on `radiance` (`~/.cache/rdna-containers/watch.log`) picked the tag
up at 11:00 and pushed at 11:24; `scripts/build-containers.sh --verify-only` then read all six tags back
(`full-rocm-10.2`, `-8e821c729`, `-v19-8e821c729-r483`, `rocm-10.2`, `rocm-10.2-v19-…`, `latest`, all at
`sha256:9ca44b4a9705`) and the collective module covers `gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151
gfx1152 gfx1153 gfx1200 gfx1201` — so unlike r354-r358 (#364) the push was confirmed rather than assumed.  PR #476 was
commented with this line's numbers (what reproduces, what does not, and the three amendments) and closed; its content is
in block `0003`, not in a `wip/` directory.

## 261211.008 (r483) -- PR #476 folded into block `0003`: the RDNA4 dense K-quant large-batch route to hipBLASLt BF16, shipped with ONE predicate for both sites and this line's numbers (Q6_K +21..30 %, Q4_K +2..3 %)

**What the submission is.**  Contributor PR #476 (`@zhq445078388`, the fifth of their series), a `wip/` artifact cut on
r476: `ggml_cuda_should_use_mmq()` returns `true` unconditionally on RDNA4 (upstream #18537 was measured at ub 512), so a
**dense** `Q4_K` / `Q6_K` prefill GEMM ran MMQ's per-32-element 6-bit subblock unpack; from `ne11 >= 1536` the weight is
now dequantized **once** into BF16 and the GEMM handed to hipBLASLt, with `compute_type = BF16` instead of the default
F16 so the BF16 arm also fills `ctx.bf16_src1_cache` for a shared RMSNorm src1.  Kill switch
`GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`; `ROCBLAS_USE_HIPBLASLT=0` keeps MMQ rather than dropping to rocBLAS Tensile.

**Assessment: the mechanism is right, the Q6_K half is a large win, and two claims do not transfer to this line.**
Applied to the r482 tip with offsets (+11/+16; "zero offset" is true at its own r476 base), and both hunk sites exist
verbatim as early as block `0003`'s tree, so the fold point is clean.  Re-measured here (gfx1201, Linux, **ROCm 10.2**,
one R9700, interleaved rounds, `-fa 1`): 27B **Q6_K +21 % pp1536, +29 % pp2048, +30 % pp3072/4096**, and **+29.6 % /
+20.3 %** at 2 and 3 devices `-sm tensor` pp2048 — the submission's headline mechanism reproduces, and its 2-device
figure (+19.5 %) is conservative.  (1) The **Q4_K +17.1 %** does not: this box reads **+2.4 % pp2048, +2.2 % pp4096 and
+0.4 % pp1536**, because the Q4_K_M MMQ baseline here is the same ~1400 t/s the submitter measured while hipBLASLt's
BF16 GEMM on this line tops out at ~1435-1455 t/s (the Q6_K arm reaches exactly that ceiling) where their Windows /
ROCm 10.0 arm reached 1686 t/s.  So the Q4_K half is a small honest win and **the Q6_K half is the value**, and their
numbers are recorded as that platform's, not this one's.  (2) Their "numerics are **better** than the same-kernel
control" is not a general property: at a point that reaches the route the candidate reads **0.000486 / 99.022 %**
against the same-kernel ubatch control's **0.000392 / 99.316 %** — the same class, marginally worse, and 10x inside the
limit.  No gate change follows from it (`--family-switch` already supplies that calibration, and the limit is an upper
bound on divergence, not a quality score).  The untouched set was verified by code and by measurement: Q8_0 and every
other type, `ub <= 1024`, `T <= 16`, routed `n_experts > 0`, `ROCBLAS_USE_HIPBLASLT=0`; decode is flat on every split
(tg64 within ±0.1 %).  35B-A3B Q4_K_M (−0.5..−0.3 %, mostly routed experts) and Gemma4-12B Q4_K_XL are neutral — no
regression found on any model measured.

**The amendment that was not optional: two sites that must agree now read ONE predicate.**  The submission gated the
routing decision in `ggml_cuda_should_use_mmq()` on the kill switch and `ROCBLAS_USE_HIPBLASLT`, and changed the cuBLAS
compute type in `ggml_cuda_mul_mat_cublas()` **unconditionally**, so `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` restored MMQ for
the routed shapes but left BF16 selected for a `Q4_K`/`Q6_K` GEMM that reached cuBLAS by another door
(`bad_padding_clear`, a non-F32 src1/dst) — the A/B would not have been the pre-change arithmetic.  Both sites now call
`ggml_cuda_rdna4_kquant_cublas()` (`mmq.cuh`).  The comment's Windows figures were replaced with this line's,
platform-tagged, and the switch is documented.

**The crossover, measured so nobody re-tunes it blind** (floor lowered to 128 for the probe, NOT shipped): `Q4_K`
−24 / −15 / −9 / −5 % at 128 / 256 / 512 / 1024 and ±0 at 1536; `Q6_K` −7 % at 512, **+4.5 % at 1024**, +21 % at 1536.
A shared floor of **1536** is therefore the conservative choice; a per-type 1024 for Q6_K would buy ~4.5 % at one width
only.

**What shipped.**  Block `0003` (the quantize / dispatch layer, which owns the `should_use_mmq` policy and the cuBLAS
compute-type selection) grew by 53 lines over three files (`mmq.cu`, `mmq.cuh`, `ggml-cuda.cu`).  Docs: `patches/README.md`
§`0003` (the note names PR #476 and its handle), `CONTRIBUTORS.md` (`register`, 114 rows, 0 debt), `DIAGNOSTIC.md` §54 +
`ENVIRONMENT.md` §54, `INVARIANTS.md` r483, `GREEDY-PURITY.md` §121, and the AGENTS gate table's new **route** row (a
width-gated route needs a KLD point whose ubatch reaches it — at the tool's default ubatch, or on a Q8_0 model, both
arms read 0.000000 vacuously), which the gate's header now states too.  Campaign record:
`archive/work/rdna4-cublas-kquant-r476/README.md`.

**Release:** `v19-8e821c729-r483`, tree `87c926bc01739de9533107eab4a5379424718b3e`, tip `f2e37882d`, optional tree
`0f4a43410c7142c82c39ec2c50e47c6fcc435bd6`.  Gates: `gate-prefill-logits.sh --family-switch` at `--ctx 2048 --chunks 3
--ub 2048` on 27B Q6_K → **PASS 0.000486 / 99.022 %**, control 0.000392 / 99.316 %, digit-identical over three fresh
processes; greedy text identical route-on vs off at `-ub 512` **and** `-ub 2048` (`sha=b98cbc2b089e`);
`test-logits-width-probe RS=0` worst maxdiff **0** at P = 1024/4096 with the route engaged; `test-backend-ops -o MUL_MAT`
159/159 (q4_K) and 86/86 (q6_K); `validate-set.sh` green (closure 10 ≤ ratchet 32, unchanged); `gate-optional-build.sh`
(47) **PASS** on the re-cut optional tree; `check-shlib-symbols.sh` green and `check-gpu-faults.sh` clean over every arm.
The gfx1151 arm was skipped deliberately: the route is `GGML_CUDA_CC_IS_RDNA4`-gated, so it is inert there by
construction, and a halo arm would only prove that.

## 261211.007 (r482) -- PR #475 promoted into block `0010`: `LLAMA_SEQPAR` defaults off on Windows WDDM and nowhere else, decided by a Linux counter-measurement (+13.5 % / +13.2 % for keeping the split here)

**What the submission is.**  Contributor PR #475 (`@zhq445078388`, the fourth of their WDDM series after #465, #466
and #473), a `wip/` artifact: under `_WIN32`, `qwen4exp_seqpar_enabled()`'s default flips from on to off, and the
not-engaged line learns to distinguish the platform default from a user-set value.  Their report: WDDM grants no
GPU-to-GPU peer access, so every token-axis gather in the split (`hipMemcpyPeerAsync` in
`ggml_cuda_ar_ce_all_gather_bf16`) is staged through host memory; on 2x R9700 under Windows 11 / ROCm 10.0 they
measure pp2048 2543 -> 3566 t/s and a 16K server prefill 2082 -> 3103 t/s with the split off.

**Assessment: the shape is right and two of its claims are not.**  The patch applies **zero-offset at the r481 tip**
(not only at the r476 base it names), and 100 % of it is inside `#ifdef _WIN32`.  Its "40 layers = 80 collectives
per ubatch" is **exact**: this box's own census at `-ub 2048` reads
`sequence parallelism (LLAMA_SEQPAR) on: T = 2048, 80 token_scatter + 80 all_gather nodes per graph` against
`n_layer` 40 (`block_count` 41), i.e. 2 per layer.  Its "single-GPU and non-`-sm tensor` never enter it" is true
(the 1/2/13/64-token ubatches all print `not engaged`).  Corrections, recorded rather than silently rewritten
(`archive/work/win32-qwen4exp-seqpar-default-off/RESOLUTION.md`): (1) the `llama-server` table's **decode row
(`79.4 -> 86.0 t/s`, "…+8.3 %") cannot be an effect of this change** -- decode and verify graphs never engage the
split, the floor is 17 tokens, and the submission says so itself -- so it is one run's noise and is not recorded as a
win; (2) "**keeping the residual stream in pure F32**" names the wrong gathers: the 80 bf16-wire gathers are the
per-layer attention-output and FFN-input *activation* gathers, while the residual gathers were already the F32 wire.

**The counter-measurement is what made the decision, and it went the other way here.**  On 2x gfx1201 `-sm tensor`
(Qwen4-35B-A3B Q8_0, `-fa 1`, 3 reps, both orders): pp2048 **5168.39 ± 20.15 (split on) vs 4553.77 ± 42.42 (off)** and
pp8192 **5275.73 ± 63.03 vs 4658.92 ± 36.60**, i.e. **+13.5 % / +13.2 % for KEEPING the split** (reversed order at
pp2048: 5418.52 vs 4676.01, +15.9 %).  At the default `-ub 512` the same A/B is inside the band (+0.9 % / +1.8 %),
which is also the honest answer to "does the split matter at all here".  So the per-platform default is the only
correct shape: a GLOBAL flip would have been a ~13 % prefill regression on this box, and a Windows flip is a ~40 %
gain on theirs.  `LLAMA_SEQPAR=1` forces the split on, which is the one place the delivery's "env vars only disable"
rule is inverted -- documented in both catalogues rather than fixed, because the alternative (a runtime
peer-capability predicate, which would also cover the Linux boxes whose slabs make the driver REFUSE peer access,
`INVARIANTS.md` r347) needs a comm/backend capability query this box cannot exercise on the platform that motivates it.

**What a Linux box can honestly claim about an `#ifdef`-only change.**  Nothing here compiles it, so the instrument
is the preprocessor, not a gate: the TU's **preprocessed token stream is byte-identical** before and after with
`__LINE__` pinned (245 050 tokens, one sha256), and `clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec
-fsyntax-only` on the patched TU reads **0 errors, 0 diagnostics from the file** (the 1004 `-Wignored-attributes`
warnings are clang-on-Linux noise from `ggml.h`'s `__declspec(dllimport)`).  The coherence arms are byte-identical
across the two builds (4B 2-device and 3-device `sha=9bf26f362e01`, 35B 2-device `-sm tensor` with the split engaged
`sha=d2e48555672f`), and the `-lv 4` census confirms the Linux default still engages the split while `LLAMA_SEQPAR=0`
still reads `LLAMA_SEQPAR=0`.  `gate-seqpar.sh` cannot see the change and is not owed: its Linux arms run the
unchanged code.

**Two delivery fixes found while cutting it, both done here rather than filed.**  (1) **The r478 `.tip`/`.tree`
derivation could not bootstrap a MOVED tree**: it runs `apply-all.sh`, which asserts the applied tree equals
`release.json.tree` -- the field the caller is about to write -- so every block amendment needed a hand-seeded tree
first (this release hit it immediately: `applied tree 13ee51b2b != release.json tree cd3b1d08…`).
`apply-all.sh` now honours `RDNA_ALLOW_NEW_TREE=1` (warn and print both trees instead of failing), the derivation sets
it, and `make-release.sh` still refuses a hand-passed `--tip`/`--tree` that disagrees with the series
(`INVARIANTS.md` r482 item 4).  (2) **The QSA derived-visibility census printed `tokens %d` against an `int64_t`** --
a `-Wformat` warning on every platform and a latent truncation; it is `%lld` with the cast now, in block `0012` where
the line lives, and the warning's disappearance from the build log is the confirmation (`INVARIANTS.md` r482 item 5).

**Gates, all PASS and recorded against tree `13ee51b2b`** (`gate-evidence.sh show --tree 13ee51b2b`):
`validate-set` (fresh-tarball strict apply -> `13ee51b2b`, per-artifact sha256, credit, the Windows lints, file-set
reconciliation **0 unexplained** (0 loss / 0 gone / 0 shrunk; the one `NEW/INFO` row is `block 0010 env
LLAMA_SEQPAR`, which moved into the block with the guard), closure 10/32 ratchet, both optional artifacts re-applied),
the whole set's `all` build at the tip (`f0ad3cdfb`, the changed TU recompiling in its unity chunk),
`check-shlib-symbols` (16/16 libraries), `gate-optional-build` (gate 47: cumulative tree `72eb7e67943…`, `all` target,
`OPTIONAL_BUILD=PASS`), `gate-prefill-logits` (**mean KLD 0.000000, same-top-p 100.000 %** -- the compiled-out reading,
a redundancy check on the harness and not evidence about the change), `check-gpu-faults`, and
`build-containers.sh --check-module` (the module covers all eleven image arches).  The Windows behavioural arms are the
contributor's and are recorded as theirs -- this box has no Windows host, which is the r466 item-5 evidence model
repeated deliberately.

**Records.**  The campaign is `archive/work/win32-qwen4exp-seqpar-default-off/` (the submission's `README.md` and
patch kept verbatim, plus a `RESOLUTION.md` carrying the verdict, the counter-measurement, the two corrections and the
gate list); block `0010`'s commit carries the change and their `Co-authored-by` trailer; `patches/README.md` block
`0010` gains the r482 note; `INVARIANTS.md` r482 has the five facts (the per-platform default and why, that a decode
delta cannot come from this feature, the preprocessor as the instrument, the derivation bootstrap, the `%lld` fix);
`DIAGNOSTIC.md` §21 and `ENVIRONMENT.md` §21 carry the platform-dependent default and the measured Linux counter-case;
`CONTRIBUTORS.md` gains the row (co-author); `scripts/README.md` documents `RDNA_ALLOW_NEW_TREE`.  PR #475 is answered
on GitHub with the findings and the promotion.

**261211.007 amendment -- the r482 container images are QUEUED, not published, and that is the one release step still owed.**  `scripts/build-containers.sh --verify-only` run after the tag read `3/6 present`: the three `v19-8e821c729-r482` tags are `MISSING` and the moving tags (`rocm-10.2`, `full-rocm-10.2`, `latest`) still carry the r479 image (`sha256:ac4ae5570124`), so the module-coverage grade had no image to read (`0/6` for that arm).  Cause: the off-host worker on `radiance` was still building **r480** when r481 and r482 were tagged (three releases pushed in a short window), and it builds one release at a time -- it skips its own 10-minute poll while a build is in flight.  Nothing is wrong with the release; the images are simply behind.  **Owed:** when the worker's `~/.cache/rdna-containers/watch.log` reports the r482 build done, re-run `scripts/build-containers.sh --verify-only` and expect `6/6 present` plus the module line `covers 'gfx1030;...;gfx1201'`.  Do **not** run the image build on the primary box to shortcut it (`AGENTS.md`, Build the release container images).

**No gfx1151 arm was run and none is owed.**  100 % of this change is inside `#ifdef _WIN32`, so a `halo` (gfx1151) build would compile exactly the code it compiles today; for an `#ifdef`-only change the preprocessor IS the instrument (`INVARIANTS.md` r479 item 4, r482 item 3), and a green arm there would be coverage of nothing.  The r479 precedent is applied deliberately, not as a shortcut.

## 261211.006 (r481) -- issue #478: `--chat-template-trust` skips the rendering probe too, because the probe now runs per template instead of over the whole set

**The report, and the reproduction.**  `common_chat_templates_init` returned early from `scan_one` for a template whose
sha256 was pinned, which skipped the SOURCE scan, and then ran
`common_chat_template_scan_render(tmpls, triggers)` over the whole template set whatever was pinned.  So a pinned
template that states a command, a download, a decoder, a script URL or an encoded blob in its OWN rendered text was
still refused -- and the refusal asked for the sha256 the user had just pinned, so the scan's own escape changed
nothing; only `--no-chat-template-scan`, which turns the scan off for every template, worked.  Reproduced on stock r476
with the reporter's one-line case in `test-model-scan` (`command` pinned by `common_chat_template_sha256(command)`):
**1 failure**, `the rendering probe ignored the pin`, naming the pin the case had just made.

**The fix takes the reason, not the submitted shape.**  The report proposed counting the templates that are scanned and
not pinned and gating the probe on `n_untrusted > 0`.  That fixes the reported case and leaves the same loop open one
configuration over: with a pinned default template and an unpinned tool-use template the probe still runs over both,
and a finding from the pinned one still refuses (the shapes with tools render the tool-use template, so a single probe
over the set cannot even say which template produced a finding).  So the probe is now **per template**:
`common_chat_template_scan_render_one()` moves one `common_chat_template` into a one-template view, renders the shapes
through it (tools or not) and hands it back, and `scan_one` runs it only for a template the scan did not skip, with
that template's OWN trigger list rather than the union of the scanned ones.  Consequences: a finding is prefixed with
the template that produced it (`the tool-use template, rendered with tools, ...`) while the default template's wording is
byte-identical to before (`the template, rendered, ...`), the sha256 a refusal names is always one that is not pinned
yet, and the TTS template keeps its source half only (it is not a chat template; the probe shapes never render it).  The
reporter's unit case ships verbatim.

**What could not be reached here, and is said out loud.**  The tool-use and TTS slots need a model file that carries
`tokenizer.chat_template.tool_use` / `.tts`, and **0 of the 129 local GGUFs has one** (checked with the `gguf` reader,
not with `strings`) -- so gate 64 measures the pin end to end on the DEFAULT template and its header states that the
other two slots render through the same helper and are code-reviewed, instead of reporting a vacuous arm as coverage.  A
crafted metadata rewrite of a model copy is the way to close it; it is not in this change.

**The instruments.**  `tests/test-model-scan`: the reporter's case, plus every existing template check unchanged
(`86` shipped templates clean, 1 failure before the fix and 0 after).  Gate 64 gains **arm H**, the same case through
`llama-cli`: `command-instruction.jinja` (its command in its own text, so no trigger of the source gates it) is refused
unpinned and **loads** with its own sha256 pinned, reading `trusted (--chat-template-trust)` with no rendered finding and
no WARN in the log.  Gate: **PASS 19/19**, negative-tested against the pre-fix build (stashed `common/chat.cpp`, rebuilt
`llama-cli`: the same template and the same pin are refused there, so the arm can fail).  The pinned arm's log legitimately
contains the template's text -- the server prints it as `example_format` -- so the "not probed" assertion greps the
scan's own finding prefix and the graded WARN, not the words.

**What shipped.**  Block `0018` amended (`+1767 / −24` over 28 files, was `+1740 / −24`), authored by the reporter as
before -- the commit is theirs, so `git commit --amend` kept `overdoingism`'s `From:` and added an `AMENDED AGAIN
(r481, issue #478)` paragraph to its message; the same message's stale "83 templates in models/templates" now reads 86.
`patches/README.md` block `0018` (the pin's two halves, the per-template probe, arm H, the diffstat), `CONTRIBUTORS.md`
(a `register` row for issue #478 -- the report, the reproduction and the proposed fix are @overdoingism's, and the row
says which shape of the fix did not survive review), `MANIFESTS.md` gate 64 (arm H, the r481 PASS), `INVARIANTS.md` r481.
No env var, no option and no default changed: the scan is still opt-in, so nothing in `ENVIRONMENT.md` / `DIAGNOSTIC.md`
moved.

**A second box.**  On `halo` (gfx1151, Strix Halo) the same branch (`572be494c`, fetched and checked out as a consumer
would) rebuilds and passes `test-model-scan` (86 shipped templates, 0 failures), and the arm H pair reproduces there at
`-ngl 99 -sm layer`: the unpinned template is refused (exit 1, two rendered findings), the pinned one loads (exit 0, one
`trusted (--chat-template-trust)` line, no rendered finding).

**`-ngl 0` on that APU was looked at and CLOSED as not-a-defect (the maintainer's ruling, 2026-12-11).**  Setting the
arm up, `llama-cli -ngl 0` (fully CPU inference with the GPU present) aborts on gfx1151 in
`ggml_backend_cuda_get_tensor_async` (`unsupported buffer type`), reached from `ggml_backend_sched_prefetch_inputs`; it
reproduces with no scan flags at all, gfx1201 does not, and `GGML_SCHED_PREFETCH_AFTER=0` avoids it (so it sits in the
r458 split-input prefetch, block `0012`).  gfx1151 is an APU with unified memory and `-ngl 0` on it is not a
configuration anyone runs, so there is nothing to fix here and no item was filed.  The observation is kept only so the
same crash is not re-derived from scratch if that configuration ever becomes supported.

**Release: `v19-8e821c729-r481`**, tree `cd3b1d0838a2adc3b53e2775818fd7f848afdd0e`, derived tip `572be494c`.  The
optional artifacts were re-derived on the new default tree and re-recorded: `0100` alone `b5ed9036b`, `0101` alone
`70646c55c`, cumulative `863af9102`.  Gates, all PASS: `validate-set.sh` (strict apply from a fresh tarball, 0
unexplained rung rows -- 0 loss, 0 gone, 0 shrunk, 5 new; 1216 rows from another transition not applied; credit
register 112 rows / 0 debt; both optional artifacts strict on the new tree and matching their recorded trees),
`check-shlib-symbols.sh` (16/16), `check-gpu-faults.sh` clean, the whole-set `all` build at the tip, `gate-model-scan.sh`
(gate 64) 19/19 with arm H negative-tested against the pre-fix build, and `gate-optional-build.sh` (gate 47) on the new
cumulative optional tree `863af9102` -- 2 artifacts, `all` target, and `check-shlib-symbols.sh` 16/16 on that build as
well.  `check-gen-docs.sh` and `check-offline-tests.sh` are not owed (no option, no `common/arg.cpp` line and no upstream
policy replaced), and neither is the prefill-logit gate (no prefill kernel moved; the scan is a load-time path and is
opt-in).  The corpus arms did not need re-running either, by construction: no rule, cap or pattern changed, and no local
template set has a tool-use slot for the new per-template path to behave differently on.

**Release actions.**  Delivery repo `main` at `9b5e7b32` (`ea76953d` records this entry), tag `v19-8e821c729-r481`
annotated and pushed, the GitHub release published with its four assets (`patches.tar.gz`, `rdna-boosts-all.patch`,
`release.json`, `SHA256SUMS`) and both CI runs green on the tag (`Validate delivery set`, `Release patch set`).  The
personal fork's `rdna-boosts` branch was re-cut by `scripts/fork-refresh.sh` and force-pushed to `572be494c`, verified
back through the API (`.commit.sha` `572be494c2beec084df853a7182a7efc1a4ce278`, tree
`cd3b1d0838a2adc3b53e2775818fd7f848afdd0e`).  **The container images are NOT verified for this release**: when the
session ended the off-host watcher on `radiance` was still on r480's build (started 14:30Z, the r481 tag was pushed at
14:47Z, and the watcher builds the newest tag on its next free poll), so `build-containers.sh --verify-only` has not been
run against `v19-8e821c729-r481`.  That check is owed before this release is announced anywhere, and it is the only
release step still outstanding.

## 261211.005 (r480) -- PR #477 folded into block `0006`: the routed-expert k-quant GEMMs, shipped as the bit-identical Q4_K / Q5_K kernel with Q6_K declined, the single-device restriction lifted, and the opt-in f16 variant

**What was assessed.**  `wip/moe-kq-gemm-r475/` (two patches cut on r475, both applying cleanly to the r479 tip): `0001`
replaces the routed-compact MMQ dispatch (`mul_mat_q_routed_compact`, J = 32) for Q4_K / Q5_K / Q6_K expert matrices with
an int8 kernel claiming MMQ's output bit for bit; `0002` adds an f16 variant that changes values.  The maintainer's call:
take `0001` with the amendments below, take `0002` as an **opt-in**, fold both into block `0006`, and lift the
single-device restriction.

**The claims, re-measured (one R9700, gfx1201, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`, interleaved rounds).**
Bit-identity reproduces exactly: `test-backend-ops -o MUL_MAT_ID` 1515/1515 and the new `GGML_CUDA_MOE_KQ_GEMM_CHECK=1`
found **0 differing values** across every launch of Qwen3.6-35B-A3B Q4_K_M and Qwen4-35B-A3B UD-Q4_K_XL, at `-ub 512`
(468 launches) and `-ub 2048` (117), with `-ncmoe 20` host experts, with the in-place arm, and at 3 devices `-sm
tensor` (78 per device); text identical in every arm.  `gate-prefill-logits.sh --ab GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`
reads **KLD -0.000000 / top-p 100.0 %** on 1 device and **-0.000000 / 99.99 %** at `--device 0,1,2 --sm tensor`.  The
prefill numbers on this box: Qwen3.6 **+10.0 %** (pp8192, 7 143 vs 6 491 t/s) — the PR claimed +5.5..6.3 %; Qwen4 **+3.6 %**
(4 836 vs 4 666) against the PR's +4.1..5.0 %, and decode flat (tg128 116.86 → 116.84 and 103.02 → 103.08).

**The one claim that does not reproduce, and why.**  As submitted, the Qwen4 arm is a **-3.9 % regression** (4 457 vs
4 640 t/s), not a win.  `rocprofv3 --kernel-trace` on its 117 routed launches: Q4_K 35.0 → 27.6 ms (48 launches), Q5_K
37.8 → 30.6 ms (46), **Q6_K 26.8 → 63.5 ms (23)** — the kernel's Q6_K workgroup shape (16 waves x 16 rows) is
**2.37x slower** than MMQ's Q6_K on every launch it takes (2.76 ms against 1.16 ms; 2.27x on Qwen3.6, where only 2
launches are Q6_K and the net stays a win).  It spills (Scratch 492 B, VGPR at the cap); `<8,2>` measured worse still
(8.27 ms).  **Q6_K therefore declines** and MMQ keeps it: Qwen4 becomes +3.6 %, Qwen3.6 +10.0 %, and the routed GEMM on
Qwen4 goes 99.6 ms (stock) → 87.3 ms.  The delivered kernel is Q4_K / Q5_K only.

**The other amendments.**  The submission turned itself off with more than one device ("not run"); measured here, it is
**bit-identical at 3 devices** and worth **+6.1 %** there (pp8192 `-sm tensor`: 8 043 vs 7 584 t/s), so the
`device_count == 1` test is gone — the arch decision already lives where the launch is built, per device.  Both new TUs
are AMD-only (clang/HIP builtins, `_Float16`, `ext_vector_type`) and were bare in shared source; each now carries a
top-level `#if defined(GGML_USE_HIP)` with a stub host API, so a CUDA pass of a hybrid tree declines and keeps MMQ
(`INVARIANTS.md` 261208.015, `TODO` #460's pattern rather than its debt).  `0002` ships as `GGML_CUDA_MOE_KQ_F16=1`
(**off**): it changes values and no gate measures it, which the maintainer accepted because it is not a default.  Its
value: a further +5.2 % (Qwen4) / +5.8 % (Qwen3.6) over the int8 path, i.e. +8.5 % / +15.9 % over stock, consistent with
the submission's own +6.6..7.9 % / +8.9..10.7 %.

**What shipped.**  Block `0006` (the MoE-family layer, which owns the routed-compact dispatch it replaces) grew by four
files (+941 lines) and two hooks; the opt-in f16 hook sits in `mmq.cu`'s two `MUL_MAT_ID` paths.  Docs:
`patches/README.md` §`0006` (the note names PR #477 and its author), `CONTRIBUTORS.md` (`register`), `DIAGNOSTIC.md` §53 +
`ENVIRONMENT.md` §53 (the four switches; `GGML_CUDA_MOE_KQ_F16` is documented as an opt-in that changes values and is
therefore **not** default-on under the default-on policy, which is about features that help), `INVARIANTS.md` r480.
Release: `v19-8e821c729-r480`, tree `37a29d1759b746f431d763adb05f65c5f88777ee`.  Gates: `validate-set.sh` green (0
unexplained rung rows, 5 new files, credit register 111 rows / 0 debt), `check-shlib-symbols.sh` green on all 16
libraries, `check-gpu-faults.sh` clean over every arm log, and the two prefill-logit points above.

## 261211.004 (r479) -- PR #473 promoted into block `0002`: the SINGLE-chunk half of the WDDM all-reduce stall, shipped as a heuristic with a kill switch and a census, and proved neutral with the preprocessor instead of a gate

**What the submission is.**  Contributor PR #473 (`@zhq445078388`, the same submitter as r466's #465), a `wip/`
artifact: under `_WIN32`, the chunked all-reduce's queueing site stops being multi-chunk-only and also queues every
rank at a prefill-sized shape (`ne > 65536`), at a shape transition, and at the first 256 AR calls of each small
shape.  Their report: with r466's fix in place a 64-layer dense 2-device `-sm tensor` run on Windows STILL stalled on
the very first short prompt, because r466 deliberately left the single-chunk AR queueing nothing; one mid-graph
synchronous op on rank 0 (a cold `hipMalloc`, a hipBLASLt/Tensile workspace grow) submitted rank 0's AR kernels
while rank 1's single-chunk launches were still buffered, and rank 0 spun to the hard cap -- `call 134` with MTP,
`call 262` without, 30.36 s at `GGML_CUDA_AR_SPIN_HARD_MS=3000` and ~200 s at the 20000 ms default.  Promoting it
completes the fix we already ship: r466's condition is a strict subset of the new one, so the multi-chunk case
cannot regress.

**Assessment: every checkable claim was accurate.**  It applies **zero-offset at the r477 tip**, not only at the
r474 base it names (`allreduce-hip.cu` has not moved since r473); `1 file, 2 hunks, +49/-8` is exact; 100 % of the
change is inside `#ifdef _WIN32`; and the `ne` arithmetic in the README checks out against the model it names --
`Qwen3.8-27B` is arch `qwen35`, `embedding_length 5120`, `block_count 65`, so 1 token is 5120, 13 is 66560, 17 is
87040, and a 1 GiB `GGML_CUDA_AR_COPY_THRESHOLD` puts `max_chunk_elems` at 536 870 912, i.e. single-chunk exactly as
claimed.  Its mechanism story is the delivery's own documented fact (`INVARIANTS.md` r466 items 1-3).

**Four findings, and what was done with each.**  (1) "Deadlock elimination" is really "the reported cold-start
windows are closed": the invariant a spin barrier needs is *every rank submitted before the host can block*, and the
patch establishes it at shape boundaries, not at the blocking site -- so a mid-graph block in flush-free steady state
is still uncovered.  Recorded as the invariant rather than a TODO item (`INVARIANTS.md` r479 item 2), and the block
note says it.  (2) The `65536`/`256`/`16` constants are model-tuned for `n_embd = 5120`.  (3) More than 16 distinct
small shapes reverts to flushing *every* call for the shapes the table cannot track -- the safe direction, silently
costing the same ~36 % flushing everything costs.  (4) There was no diagnostic and no A/B arm on the only platform
that compiles it.  **This repo's additions close (4) and make (2) and (3) observable**: `GGML_CUDA_AR_WIN32_FLUSH=0`
restores the r466 rule exactly (the kill switch and the A/B arm), and `-lv 4` names the policy once at init plus
`Windows WDDM queueing: policy=heuristic, N flush(es) over M AR call(s), K small shape(s) tracked` at teardown --
the non-vacuity check, because two arms that both silently stopped flushing read the same text.  Both additions are
inside the same `#ifdef _WIN32`, and both are syntax-checked (below) because they cannot be built here either.

**The release tag: `v19-8e821c729-r479`** -- r478 (the `.tip` derivation) rides with it, as its entry said it would.

**Verification, and what a Linux box can honestly claim about an `#ifdef`-only change.**  Nothing here compiles the
change, so the instrument is the preprocessor, not a gate:

* the TU's **preprocessed token stream is identical** before and after, in **both** the host pass and the device
  pass (`clang -E`, and `+ -Xclang -fcuda-is-device`): masking the file name and the integer in
  `ggml_abort(...)`/`ggml_cuda_error(...)` makes the two outputs **byte equal**.  The only thing that reaches the
  compiler differently is `__LINE__` -- the line number this TU's 102 assert sites print;
* the object confirms it: every `.text` difference between the two builds is a `movl $0xNNN, %ecx/%esi` immediate;
* `clang -D_WIN32 -U__linux__ -fsyntax-only` on the patched TU: **0 errors, 0 diagnostics from this file** -- the
  only compile check available for the Windows branch without an MSVC/Windows-HIP host.

Gates, all PASS and recorded against tree `2c87a4d0b` (`gate-evidence.sh show --tree 2c87a4d0b`): `validate-set`
(fresh-tarball strict apply, per-artifact sha256, file-set reconciliation 0 unexplained, closure 10/32 ratchet,
credit, the Windows lints, both optional artifacts re-applied), the whole set's `all` build at the tip,
`check-gen-docs`, `check-shlib-symbols` (16/16 libraries), `gate-optional-build` (gate 47, cumulative optional tree
`7f96db962f72`, matching `release.json.optional_tree`), `gate-prefill-logits` (mean KLD **0.000000**, same-top-p
**100.000 %** -- exactly what a compiled-out change must read, and **not** evidence about the change),
`check-gpu-faults`, and `build-containers.sh --check-module` (11 arches, the module covers the image's list).  The
coherence arms are byte-identical across the two trees: 4B Q8_0 `-sm tensor` 2-device and 3-device
`254 chars sha=057ea27b1009`, 27B Q4_K_M 2-device `-sm tensor` `154 chars sha=6c847ce06d5e`, the `-lv 4` census
confirming those arms reach block `0002`'s pipeline and the copy-engine form.  The Windows behavioural arms are the
contributor's and are recorded as theirs -- this box has no Windows host, which is the r466 item-5 evidence model
repeated deliberately, not a gap discovered late.

**261211.004 amendment -- the release verify step could hang for an hour, and now cannot.**  Running
`scripts/build-containers.sh --verify-only` on the primary box after the images were published sat 4.5 minutes with
nothing on screen and no traffic: the *module grade* pulls the published `full` image (a registry query cannot see
inside a `.so`), r479's image was not in this box's store, and the pull **stalled** -- 6.8 GB written, staging dir
flat at 1.4 GB, `write_bytes` static to within 143 KB, the process asleep on the registry socket inside
`timeout 3600`.  `podman run` pulls implicitly and has no short read timeout, so that is up to an hour of a release
step looking like nothing is running (and the aborted call left an orphaned `podman run` holding the storage lock).
Fixed in the same session: the pull is its own step under `CONTAINER_PULL_TIMEOUT` (default 900 s), the graded run
uses `--pull=never` so a second one cannot hide in it, and a failed/timed-out pull reports
`UNKNOWN ... unverifiable` instead of hanging.  Verified both branches: a stub engine with a stalled registry is cut
at 5 s and reported (all 6 r479 tags `PRESENT`, `sha256:ac4ae5570124`, 1 unverifiable), and against an image that IS
local the no-op pull plus `--pull=never` run grades the module normally (`covers 'gfx1030;...;gfx1201'`).  The
release's own check is the worker's run of the tag's `--push --verify-only`, which had the layers and printed
`OK: all 6 tags for v19-8e821c729-r479 resolve and every moving tag carries this release` plus the same module line;
this box independently reproduced the digest equality for all six tags with `skopeo inspect` before the fix, so
nothing was unverified while the tooling was repaired.  `CONTAINERS.md` carries the rule and the reason.

**Records.**  The campaign moved WHOLE out of `wip/` to
`archive/work/win32-wddm-ar-single-chunk-flush-r474/` (README + a new `RESOLUTION.md`); block `0002`'s commit
carries the change and its message states the heuristic's window; `patches/README.md` block `0002` gains the r479
note; `INVARIANTS.md` r479 has the four facts (the half r466 left, the invariant vs the heuristic, the model-tuned
constants and the table cliff, and the rule that a `#ifdef`-only change is proved neutral with the preprocessor
because no Linux gate can see it); `DIAGNOSTIC.md` §6 gains `GGML_CUDA_AR_WIN32_FLUSH`; `CONTRIBUTORS.md` gains the
row (co-author); `wip/CAMPAIGNS.md` records the promotion.  PR #473 is merged as its own commit (`9c930bcd`, author
`yikuaier`) and answered on the PR.

## 261211.003 (r478) -- the `.tip` trap is closed by DERIVING the field: `make-release.sh` applies the series at `.base` in the fork checkout and writes `.tip`/`.tree` from the result, so a working-chain tip can no longer be recorded

**No new tag: no patch block changed** (the maintainer's instruction).  This rides with the next release.

* **The trap, stated once.**  The `.tip` rule (`AGENTS.md`, "`.tip` means the fork branch tip and it is the
  only SHA to record") has been written down for a long time and was still broken at **r476** (recorded the
  working chain's `1da074fcb`) and again at **r477** (recorded `dcaeca68f`).  Not carelessness: the correct
  value is only knowable by *performing* an apply, and the apply happened in `fork-refresh.sh` **after**
  `make-release.sh` had already written the field, because the tag needs `release.json` first.  Two
  representations of one fact -- the patch series and the branch it expands to -- and only the series is
  hand-editable, so every amend-plus-rebase re-derives the branch's ids and leaves the working chain with the
  same tree and different commits.
* **The fix (`make-release.sh`).**  `.tip` and `.tree` are now **derived**: the script adds a temporary
  `git worktree` at `.base` in the fork checkout (`--fork`, default `../llama.cpp`), runs
  `scripts/apply-all.sh` there -- the same code path the fork branch uses, with the same pinned committer
  identity and the `committer-date := author-date` stamp -- and writes both fields from the result.  A
  hand-passed `--tip`/`--tree` that disagrees is an **ERROR naming both values** (tested: `--tip dcaeca68f`
  exits 1 and writes nothing).  `--no-derive` is the CI/no-checkout escape and it says so; a missing checkout
  or a `.base` that is not in it warns rather than silently trusting a typed value.  Cost: one apply
  (~20-30 s) per `make-release.sh` run, in a worktree removed on exit.
* **Regression test that it is right:** re-running `make-release.sh` on the r477 release reproduces
  `release.json` **byte for byte** (derived tip `7d2634a25`, tree `49d54521a`), and the same derivation is what
  `fork-refresh.sh` prints for the branch.
* **Docs aligned** so nothing instructs a human to type the field any more: `scripts/README.md` (release
  order), `AGENTS.md` (the `.tip` rule, with trap (a) now naming r476/r477 and the derivation),
  `scripts/fork-refresh.sh`'s mismatch NOTE (re-run `make-release.sh`; typing is only for a box with no
  checkout), `MANIFESTS.md`, `BASELINE.md`, `README.md`.
* **Not done, deliberately:** `fork-refresh.sh` still treats a `.tip` mismatch as a NOTE plus a prompt rather
  than a hard failure (the (b) half of the analysis).  With the field derived it should not fire; making it
  fatal is a behaviour change to the tool every release runs, so it stays a separate decision.

## 261211.002 (r477) -- the release actions: `main` `f448eae5`, tag `v19-8e821c729-r477`, the fork branch at `.tip` `7d2634a25`, images verified over 11 arches, and the `.tip` trap caught again

* **Delivery repo.** `main` carries `20824207` (the promotion: block `0013` amended + artifacts + records) and
  `f448eae5` (the `.tip` correction below).  `release.json` = `v19-8e821c729-r477`, base `8e821c729`, tip
  `7d2634a25`, tree `49d54521a`, optional trees `c465dec8e` / `0c5b06b11`, optional-all `8cdceea58`.  CI on the
  tag and on `main`: *Validate delivery set* **success** (x2) and *Release patch set* **success**.
* **The `.tip` trap fired again, and this time it was caught by the tool.**  `release.json.tip` was first
  written as `dcaeca68f` -- the *working chain* tip after the block-`0013` amend-and-rebase, same tree
  `49d54521a`, different commit ids.  `scripts/fork-refresh.sh` printed `7d2634a25` for the branch and said
  `does NOT match`.  Corrected in `f448eae5`, the tag moved onto it (the r476 shape), the fork branch
  force-pushed to `7d2634a25` (verified: `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
  .commit.sha`), and the trap is now closed by derivation -- 261211.003.
* **Recorded before the tag:** `validate-set.sh` OK (strict `git am` from a fresh tarball to tree `49d54521a`,
  both optional artifacts re-cut onto the new default tree and applied alone and cumulatively, Windows
  portability scan, `check-credit.sh` 0 debt, rung reconciliation 0 loss / 0 gone / 0 shrunk, system-header
  closure, tree hygiene, block closure 10 < ratchet 32); the whole set's `all` build at the tip;
  `check-shlib-symbols.sh` 16/16; `check-gpu-faults.sh` clean; `llama-batched-bench -npl 1,4,8`; and the three
  gate PASSes recorded with `gate-evidence.sh` on tree `49d54521a` (`gate-moe-residency-repro.sh`,
  `gate-mtp-dev-rows.sh` on gfx1201 **and on gfx1151 via `ssh halo`**, `gate-spec-purity.sh`).
* **Images.** The worker on `radiance` published ~10 min after the tag; `build-containers.sh --verify-only`
  reads **all 6 tags present** for `v19-8e821c729-r477` at `sha256:76fa4b4175e2` (the moving tags
  `full-rocm-10.2`, `rocm-10.2`, `latest` all carry this release) and the module covers all 11 architectures
  (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).
* **PR #474** is answered on the pull request with the promotion, the two corrected claims and the record's
  location.

## 261211.001 (r477) -- PR #474 promoted: the DEVICE h-rows path's per-round host stall comes off the host (block `0013`), neutral here and a Windows win there; the submission's baseline claim was stale and its oracle was the wrong one

**Promoted on the maintainer's decision** (the same shape as r476's: an amendment to block `0013`), after an
assessment that rejected two of the submission's own claims and re-ran the ladder on the r476 tree instead of
inheriting it.  Contributor `@zhq445078388` (`yikuaier`), PR #474, cut against r474; `CONTRIBUTORS.md` row
`register`, campaign record `archive/work/mtp-dev-rows-sync-overhead/`.

* **What it does (four changes, all on the DEVICE path, each with the code fact behind it).**  (1)
  `buf_h_nextn_dev` is `GGML_BACKEND_BUFFER_USAGE_COMPUTE`, so the ~20 KiB carried-row write takes
  `ggml_cuda_async_input_set()`'s pinned ring instead of `cudaMemcpyAsync(cudaStreamPerThread)` +
  `cudaStreamSynchronize`; (2) the target->drafter hand-over in `decode()` is a GPU-side
  `ggml_backend_event_wait()` instead of a host `event_synchronize()` (Metal keeps the host sync); (3) the two
  h-rows event flags are cleared once consumed -- **in the r476 tree neither was ever cleared**, so a completed
  write and a completed read were re-synchronized every round; (4) a small verify batch (`h_rows <= 16`) is read
  in one D2H in `process()` and `accept()` is a host memcpy, instead of a second synchronous read on ~50-70 % of
  rounds.
* **Two submission claims did not survive review, and both are corrected in the record.**  (a) *"unchanged in
  these 3 files since r473 / zero-offset against r474"* is stale: r476 landed the host-ingest barrier in the same
  three files, so the patch applies with offsets and every gate was re-run.  (b) *A single-process greedy hash is
  not the oracle for this code.*  The invariant these files carry since r473/r476 is fresh-process reproducibility
  on a partial expert arena with a speculator armed, and it is invisible to a text arm (~88 good characters in
  front of a moved near-tie, 261210.023 item 5).  Their arms could not see it; `gate-moe-residency-repro.sh` could.
* **The one change that looked like a correctness regression was not, and it was checked as a class, not argued.**
  261210.023 item 3 attributes the device arm's byte-reproducibility to its HOST-side waits, and change (2) turns one
  of them into a GPU-side wait.  It is safe only because `state_backend = backend_from_dev(h_nextn_dev_dev)`
  resolves through the READING context's backends, so the wait lands on the draft's stream behind the target's
  write event; the writer's backend would have been a self-wait NO-OP, i.e. the guard actually gone.  The
  host-side stalls 261210.023 names are the row COPIES, and they are kept -- only re-syncing an already-complete
  event is skipped.
* **A semantic change that must not be lost:** `llama_set_embeddings_nextn_rows()` is **asynchronous** from now on
  (deferred through the ring).  It stays ordered because the consuming graph compute waits on the ring's flush
  event and `ggml_backend_cuda_buffer_get_tensor()` drains the ring before any D2H read; change either and the flag
  must be re-examined.  On the Meta path the placement is unchanged (the leaf is `GGML_OP_NONE`, so `policy_tensor`
  answers from the policy either way) and the COMPUTE-usage kernel gates read `src0`/weights while this tensor is an
  F32 `src1` and a graph output.
* **Measured here (Linux, gfx1201, ROCm 10.2, the r476 tree + this patch): neutral, and text-identical everywhere.**
  4B Q8_0 1 GPU `draft-mtp` n4: 180.8 -> 180.5 t/s (5+5).  35B-A3B Q8_0 `-ncmoe 24 -lme 8` arena 8192, 1 GPU:
  91.4 -> 91.5 (3+3).  27B Q8_0 3-dev `-sm tensor` n4: 99.6 -> 99.8 (3+3).  A first pass on the 4B arm read
  +0.9 % and did NOT reproduce, which is why it is recorded as noise: a one-session A/B in this class is not
  evidence.  `llama-batched-bench -npl 1,4,8` (27B, 3 dev tensor): 1448 / 1714 / 2241 t/s prefill, 39.2 / 147.6 /
  254.2 generation.
* **The win is Windows-only and is the submitter's**: +2.1 to +5.5 % on a dense 27B and +2.1 to +6.2 % on a
  Qwen4-35B-A3B sidecar-MTP arm (recovering ~73-87 % of the gap to `LLAMA_MTP_DEV_ROWS=0`), from a trace of 9
  blocking WDDM synchronizations per round vs 1 -- a mechanism the code supports (four of the nine are the
  fallback copies this removes).  Their arms carry their own WDDM AR flush patch, so they are not this delivery's
  baseline, and there is no Windows box here.  It ships for the cost r473's default flip left on a platform this
  repo cannot measure, at zero measured cost on the ones it can.
* **Verified before the re-cut (a gate PASS is a fact about a tree; recorded with `gate-evidence.sh` on
  `49d54521a`).**  `gate-moe-residency-repro.sh` **PASS** -- 8/8 one text at `MOE_EXPERT_CACHE_MIB=8192` with
  `draft-mtp`, the 12288 and `--spec-type none` controls equal, the r476 `rows-host` arm 4/4, census non-vacuous
  (`h=0.9211 fills=16752 evictions=9048`, acceptance 0.673), no GPU faults.  `gate-mtp-dev-rows.sh` **PASS** at 1
  and 3 devices (`-sm layer`): device ingest default with the buffer allocated, `LLAMA_MTP_DEV_ROWS=0` restoring
  the host rows with no buffer, text and draft acceptance 87/119 identical.  `gate-spec-purity.sh` **PASS** --
  `plain == draft-mtp` on q8_0 and bf16 at 3-device `-sm tensor`, all ten four-axis points, plus the width probe
  (flat and 256-cell-boundary, worst maxdiff 0).  `check-shlib-symbols.sh` 16 libraries all resolved,
  `check-gpu-faults.sh` clean.
* **Not covered, and NOT filed as debt:** a multi-sequence server arm (the carry row is per sequence, so the patch
  is per-sequence by construction; a probe run showed a COLD first-request text outlier on BOTH builds -- base 1/2
  sessions, patched ~4/5, 0/8 with a warm-up -- which is the r377 class, not this change), and Windows throughput.
* **Re-cut.**  Block `0013` amended in `~/llama.cpp` and the chain rebased onto it (blocks `0014`-`0300` re-cut,
  trees unchanged); `make-patches.sh` re-exported the 20 default patches and both optional artifacts against the
  new default tree; `make-release.sh` refreshed `release.json` = `v19-8e821c729-r477`, tip `dcaeca68f`, tree
  `49d54521a`, optional trees `c465dec8e` / `0c5b06b11`, optional-all `8cdceea58`.
  `validate-set.sh` **OK**: checksums, strict `git am` from a fresh tarball to tree `49d54521a`, both optional
  artifacts alone and cumulatively on the new tree, the Windows portability scan, `check-credit.sh` (0 debt),
  the rung reconciliation (0 loss / 0 gone / 0 shrunk against r476, 22 blocks, 1432 files), the system-header
  closure scan, tree hygiene, and block closure at 10 violations -- within the ratchet (32).
* **Records.**  `patches/README.md` block `0013` (an r477 paragraph with the async semantic and the "change the
  drain and re-examine the flag" rule, and the block's `diff --shortstat` refreshed to `+2106 / -136 · 14 files`),
  `INVARIANTS.md` 261211.001, `CONTRIBUTORS.md`, `archive/work/mtp-dev-rows-sync-overhead/` (README + the landed
  patch), `WORKLOG.md` 261210.* rolled over to `archive/worklog/WORKLOG-20261210.md`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
