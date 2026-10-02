# Gather vs staging for host-resident MoE prefill — findings & pending options

**Date:** 2026-10-03 · **Base:** delivery `v16-84e76d8a2-r34` (`f6577af57`)
**Status:** root cause + candidate fixes done; **selection deferred** pending more thought and a
different hardware configuration (see §7).  Nothing is promoted; all of it is opt-in/WIP.

> **One-line summary.** The prefill of a `-ncmoe` MoE model is **expert-transfer bound, not compute
> bound** (the measured compute floor is 3–12× the achieved prefill).  The device **gather** moves only
> the routed experts and, fixed up (fix 2), is correct and **wins the ub1024–4096 band by up to +30 %**;
> the whole-shard **staging** transfers more but overlaps on the copy engine and **wins ub8192 by
> 16–25 %**.  No single path dominates, and the win region is model/link-dependent, so the choice wants
> a width band and/or a runtime probe — not a hard default.

---

## 1. Artifacts (where the work lives)

| thing | location |
|---|---|
| delivery branch (this write-up + patches) | `wip/moe-gather-persistent` (commits `01aa014`, `e31ae26`, `9ec5052`) |
| fork branch (build/test tree) | `~/llama.cpp` branch `wip-moe-gather-persistent`, tip `6a209412a` (base `f6577af57`) |
| fix 2 (persistent destination) | `wip/moe-mmq-overread/fix2-persistent-gather-destination.patch` |
| fix 2b (overlapped gather) | `wip/moe-mmq-overread/fix2b-overlapped-gather.patch` |
| measurement record | `wip/moe-mmq-overread/FIX2-RECORD.md` (matrix + method) |
| prior investigation | `HANDOVER.md`, `RESOLUTION.md` (r30/r31 story) |

Env knobs (all **off by default**; require `GGML_SCHED_DEVGATHER=1` and `MOE_EXPERT_CACHE_MIB`):

| knob | effect |
|---|---|
| `GGML_SCHED_DEVGATHER=1` | enables the device gather at all (r34 default: off) |
| `MOE_EXPERT_CACHE_MIB=<MiB>` | arms the cache; **required** for fix 2 (the consumer seam is gated on it) |
| `MOE_EXPERT_CACHE_GATHER_PERSIST=1` | fix 2: gather into the persistent once-memset pool + redirect the op |
| `MOE_EXPERT_CACHE_GATHER_OVERLAP=1` | fix 2b: issue the gather on the copy stream to overlap compute |
| `MOE_EXPERT_CACHE_GATHER_NOOP=1` | measurement only: skip the gather (compute-floor probe) |

No-`MIB` gather is **the old r30 one-time-zero path and is corrupt across ubatches/aborts** — do not
use it.  fix 2 is only safe with the cache armed.

---

## 2. The model geometry that drives everything

qwen4exp / Qwen3.8-Flash-Next (IQ4_NL, ~93 GiB): **48 MoE layers, 512 experts, top-10, ≈472 MB per
expert tensor (gate/up/down), ≈1.42 GB per layer, ≈68 GB host-resident at `-ncmoe 48`.**

The 68 GB is the **aggregate streamed per ubatch**, not a resident footprint: the graph walks layers
sequentially and each layer's tensor is pulled in, used, and the destination reused.  At any instant
one layer (~450 MB, ~225 MB/device under `-sm tensor`) is live.  Test-sibling model:
Qwen3.6-35B-A3B Q8_0 (≈272 MiB tables, 256 experts) — a second "big table" data point.

---

## 3. The core discovery: prefill is transfer-bound

Measured with `MOE_EXPERT_CACHE_GATHER_NOOP=1` (gather kernel skipped; the op reads the zeroed pool →
pure compute + host bookkeeping).  2× R9700, `-sm tensor`, `pp16384 -b 8192 -r 1`, warm:

**qwen4exp IQ4_NL** (`-ncmoe 48 MIB=12288 -ctk q8_0 -ctv q8_0`):

| ub | staging | fix 2 | fix 2b (overlap) | **compute floor** |
|---:|---:|---:|---:|---:|
| 1024 | 550.5 | 530.8 | — | 2753 |
| 2048 | 656.2 | **853.5** | 886.6 | 3137 |
| 4096 | 1276.4 | 1295.3 | — | 3269 |
| 8192 | **2073.4** | 1787.1 | 1836.9 | 3348 |

**Qwen3.6-35B-A3B Q8_0** (`-ncmoe 99 MIB=8192`):

| ub | staging | fix 2 | fix 2b (overlap) | **compute floor** |
|---:|---:|---:|---:|---:|
| 1024 | 606.1 | **775.9** | — | 6240 |
| 2048 | 1047.8 | **1318.4** | — | 6995 |
| 4096 | 2067.2 | **2173.2** | — | 7175 |
| 8192 | **3905.8** | 3124.9 | 3296.3 | 6542 |

Single R9700, `-sm layer`, qwen4exp IQ4_NL (`-p 8192 -ub ...`): ub2048 staging 654 → fix 2 683
(+4 %); ub8192 staging 1396 → fix 2 1527 (+9 %).  (Single-GPU staging is a contiguous ring DMA with no
CPU strided memcpy, so the gather's edge there is mostly the ~6 % byte saving.)

**Consequence:** the achieved prefill is 3–12× below the compute floor.  The bottleneck is the
host→device expert transfer, so the only ways to gain are **(a) move fewer bytes** (residency /
`-ncmoe`) or **(b) hide the transfer better.**  The compute floor is the ceiling for (b).

---

## 4. Why the gather wins mid-band and loses wide, and why overlap doesn't fix it

* **Staging** uploads the whole shard, **routing-independent**, on the **copy/aux stream** → overlaps
  compute.  Under `-sm tensor` it runs through a CPU **strided memcpy** splice (`stage_gather`), which
  is its throughput cap.
* **Gather** uploads only the routed experts (~90 % at ub1024 → ~94 % at ub8192), **routing-dependent**,
  and ran on the **compute stream** → serialized with compute.

At **ub1024–4096** the compute per layer is short, staging is transfer-bound and exposed, and the
gather's smaller, faster transfer wins (up to +30 % at ub2048).  At **ub8192** compute is long enough to
hide staging's copy-engine transfer, so staging ≈ its floor; the gather's transfer is still serialized
and it loses 16–25 %.

**Why overlap (fix 2b) only buys +2–5 %:** the split inventory is `ffn_moe_gate-L`, `up-L`,
`down-L` (~135–215 nodes) — i.e. gate/up/down are **separate splits**, so the pipeline is
architecturally possible.  But the only compute between the routing and the expert MMQ is the two
**small** gate/up MMQs; the **big** compute (attention + the large down split) happens *before* the
routing, and the next layer's routing depends on it.  So no gather that waits for the routing can ever
overlap the big compute, and the gate gather is fully exposed.  **The compute floor is unreachable by
any routing-dependent gather** — only speculative prefetch (≈ "copy the whole table" = staging at
prefill widths) or fewer bytes (residency) can reach it.

---

## 5. Correctness evidence

* fix 2 removes the multi-ubatch / abort stale-NaN corruption: the device gather's one-time head zero
  does not survive a reused `input_cpy`; fix 2 gives the gather a **persistent, never-reused, once-
  memset** destination and redirects the op to it via the cache consumer seam.
* Corrupt control reproduced: single GPU ub2048, one-time-zero gather **2659.7 t/s** vs fix 2 **682.8**
  (the high number is NaN routing skipping work).
* Abort-repro (`HANDOVER.md` §1: abort a streaming request, then probe `"Say hi."`): single-GPU WebUI
  session clean; 2-GPU `-sm tensor` server **4/4 rounds, max `/` run = 0**, coherent.
* fix 2b is ordering-only: same-seed greedy text **bit-identical** (`sha=359ff4337837`) with overlap
  on vs off (35B-A3B Q8_0, single GPU).  (Full purity / width-purity / MTP gates were **not** re-run.)

---

## 6. The options (pick one later)

**A. Width-banded gather (cache-armed only).**  Gather for `ub <= ~4096`, staging above.
*Pros:* simple, captures every measured win; only concedes the qwen4exp ub1024 edge (−3.6 %).
*Cons / work needed:* the existing gate **can't express this as-is** — `sched_input_gatherable`
currently gathers for `big_table >= 224 MiB` at *every* width, and the same `sched_stage_min_tokens` is
the host-copy-vs-whole-shard-staging crossover (~1536), so raising it globally would regress the
gather-off path.  The gather needs its **own** crossover knob (e.g. `GGML_SCHED_STAGE_GATHER_MIN_TOKENS`)
and the `big_table` override must be dropped/bounded.  Plus the cache-armed condition.

**B. Runtime probe (`GGML_SCHED_STAGE_AUTO`, already implemented as a dormant opt-in in the campaign).**
Sample staging vs gather on real passes and latch the winner.
*Pros:* robust to the model- and link-dependence (ub1024 flips sign between the two models: gather
+28 % for 35B-A3B, staging +3.6 % for qwen4exp); no hardcoded number.
*Cons:* more moving parts (gather-first ordering, per-pass synchronize, hysteresis); the campaign
closed it as a no-op on r28 because staging always won *then* — with fix 2 the gather wins the middle
band, so it would now latch differently and needs re-validation.

**C. Keep staging as the default; leave the gather opt-in.**
*Pros:* zero risk; current r34 behaviour; no cache dependency.
*Cons:* forfeits the +30 % at the ub2048 config that is actually deployed.

**D. Reduce bytes instead of hiding them.**  The only lever that reaches the wide end: lower `-ncmoe`
(more resident layers), a larger expert arena used for prefill, or a prefill-capable expert cache.
*Pros:* attacks the real bottleneck. *Cons:* VRAM-bound; competes with the KV cache and the decode
arena; a prefill arena is bounded by the ~full working set (≈everything is routed), so the gain is
capacity-limited.

**Non-optional if A/B are pursued:** the full purity gates (byte-identity / width purity / MTP /
`MUL_MAT_ID`), the cache-armed safety condition, and `--fit`/memory accounting for the persistent pool
(it is outside the arena sizing today — same class as issue #33).

---

## 7. What to test on different hardware (the deferred part)

The 2026-10-03 `RESOLUTION.md` follow-up: two R9700s will be removed so the remaining card runs at
**PCIe ×16 instead of ×4**.  This matters because the gather's win over `-sm tensor` staging comes
partly from avoiding the CPU strided splice, which is link-speed-sensitive.

Worth measuring on the new config, in this order:

1. **Re-run the 2-GPU tensor matrix** (staging / fix2 / fix2b / noop) for qwen4exp and 35B-A3B at
   ub 1024/2048/4096/8192.  Confirm the crossover and whether the gather's *rate* advantage shrinks on
   a faster link (the compute floor also rises with compute, so the ratio may shift).
2. **Single-card ×16 `-sm layer`**: is fix 2 still the win it was on the ×4 single GPU (+4/+9 %)?
3. **`-sm layer` vs `-sm tensor`** at the same offload, on the new link.
4. **A model whose table is below the 224 MiB `big_table` threshold** (e.g. 35B-A3B Q4_K_M, 144 MiB)
   to confirm the existing width gate already does the right thing there.
5. **The deployed server config** (`-ub 2048`, cache armed): fix 2 ± fix 2b end-to-end, plus the
   WebUI abort-repro.
6. If a probe/band is chosen: the **purity gates** and a real-workload check.

---

## 8. How to reproduce the build and measurements

```bash
# build (fork branch wip-moe-gather-persistent tip 6a209412a)
cd ~/llama.cpp && cmake --build build-rocm --target llama-bench llama-server llama-cli -j 16

IQ4=/llm/models/Qwen3.8/Flash-Next/IQ4_NL/Qwen3.8-Flash-Next-IQ4_NL-PROJFIX-00001-of-00009.gguf
M=/llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf
export LD_LIBRARY_PATH=/opt/rocm-7.14-gfx1201/lib MOE_EXPERT_CACHE_DEVMAP=1

# matrix arm helper (staging = no extra env; fix2 / fix2b / noop add the env)
HIP_VISIBLE_DEVICES=0,1 MOE_EXPERT_CACHE_MIB=12288 \
GGML_SCHED_DEVGATHER=1 MOE_EXPERT_CACHE_GATHER_PERSIST=1 \
  ./build-rocm/bin/llama-bench -m "$IQ4" -ngl 99 -sm tensor -ncmoe 48 -fa 1 -lzm off -lm none \
  -t 7 -ctk q8_0 -ctv q8_0 -p 16384 -n 0 -b 8192 -ub 1024,2048,4096,8192 -r 1
# add MOE_EXPERT_CACHE_GATHER_OVERLAP=1 for fix2b; add ..._NOOP=1 for the compute floor
# 35B-A3B: HIP_VISIBLE_DEVICES=0,1 MOE_EXPERT_CACHE_MIB=8192 ... -ncmoe 99 (no -ctk/-ctv)
```

Notes: llama-bench accepts a comma list for `-ub`; `-r 2+` for variance; the qwen4exp ub8192 row is
occasionally dropped from a multi-config run (re-run standalone).  Pin `-t 8` (single GPU) / `-t 7`
(two GPU) so the GPU-IRQ cores stay free.  **Never bench with the server running** (it holds the GPUs).

Server launchers used: `/tmp/fix2-server.sh` (single GPU) and `/tmp/fix2-tensor-server.sh` (2-GPU
tensor, `:8033`) — both set `GGML_SCHED_DEVGATHER=1 MOE_EXPERT_CACHE_GATHER_PERSIST=1`; recreate from
the command above if `/tmp` is wiped.

---

## 9. Bottom line for the future reader

* Prefill here is **transfer-bound**; the compute floor is a red herring for staging, but it *is* the
  ceiling a hypothetical perfectly-overlapped gather could reach.
* **fix 2** is a genuine correctness fix for the gather (and the enabler for any of this).
* **fix 2b** is a correct but small (+2–5 %) overlap; it does **not** make the gather dominant.
* The gather is a **middle-band** win; staging wins wide; ub1024 is model-dependent.  A fixed 4096
  cutoff is the best simple rule, a probe is the robust one, and staging stays the safe default.
* The wide-end bottleneck is **bytes**, so `-ncmoe` residency remains the real lever.
