# Fix 2 — persistent gather destination (2026-10-02, r34 base)

Status: **candidate validated (correct + faster on the server's ub2048/tensor config)**.  Lives on
delivery branch `wip/moe-gather-persistent` (patch
`wip/moe-mmq-overread/fix2-persistent-gather-destination.patch`) and fork branch
`wip-moe-gather-persistent` (tip `2ad76e7fb`, based on r34 `f6577af57`).  **Not part of the delivery**;
env-gated off by default.

> This is the "runner-up" fix from `HANDOVER.md` §5: a cache-owned, never-reused gather destination
> that is zeroed once at allocation, instead of relying on the graph allocator's reused `input_cpy`.
> Unlike fix 3 (in-gather tail pad) and fix 1 (kernel clamp), the destination itself is what changes,
> so the MMQ tail over-read can never see stale NaN across ubatches **or** across the abort/WebUI
> scenario.

## The corruption this fixes

`moe_cache_gather_host` writes only the routed experts into the op's `input_cpy`.  The quantized MMQ
speculatively reads past the last routed expert into the **next expert slot's head`.  Upstream's host
path keeps that head finite by never reusing the destination; the gather destination is the graph
allocator's `input_cpy`, which **is** reused between ubatches and after an aborted stream.  The r30
guard zeroes the heads once, keyed on `(input_cpy->data, expert_bytes)`, and never re-arms — so after
the first clobber the over-read sees NaN, `NaN * 0 = NaN` poisons the tile, and the model degenerates
to a run of `/`.

## The fix (patch contents)

* **`table_t::gather_dst`** — the pool slot the gather wrote for this table.
* **A per-device pool** (`moe_cache_gather_pool_get`): slots are `n_experts * expert_bytes + 1 MiB`,
  `cudaMemsetAsync`-zeroed **once** on allocation, and round-robined across gather calls (lazily
  allocated, so only the tables live within one split materialise — not the whole shard).  The slot is
  never handed to the graph allocator, so the zero survives ubatches and aborts; the old slot is leaked
  on growth rather than freed (growth is rare and freeing could race an in-flight copy).
* **`moe_cache_gather_host`** — with `MOE_EXPERT_CACHE_GATHER_PERSIST=1` it writes into the pool slot,
  records `gather_dst`, and refreshes `g_alias_to_id[weight_cpy]` for the consumer; the per-ubatch head
  zero is skipped.
* **`moe_cache_get_table`** — returns `gather_dst` for a prefill op (`op->ne[2] > 8`), full-table layout
  with the raw routing ids (identity, no remap).
* **`ggml-cuda.cu`** — the redirect keeps the real `buffer` for the prefill gather (the MMQ dispatch
  reads `ggml_backend_buffer_get_usage(src0->buffer)`; the compact decode arena still nulls it), plus an
  explicit `g_mul_mat_id_redirect_depth` recursion guard (the null `buffer` was what stopped the
  re-dispatch from recursing; keeping it needs the explicit flag).

Three bring-up bugs are worth recording for the next person:

1. Blindly keeping `buffer` non-null without the recursion guard → **infinite recursion** and a
   segfault inside `ggml_cuda_mul_mat_id`.
2. The pool must over-allocate: the MMQ path clears `get_alloc_size - ggml_nbytes` padding bytes at
   `src0->data + ggml_nbytes` when the source rides a COMPUTE buffer → **HIP error / OOB** without the
   +1 MiB margin.
3. The r34 `GGML_SCHED_DEVGATHER` default is **off**; the persistent destination is only exercised with
   both `GGML_SCHED_DEVGATHER=1` and `MOE_EXPERT_CACHE_GATHER_PERSIST=1` (and `MOE_EXPERT_CACHE_MIB`
   set, because the consumer seam is gated on `g_enabled`).

## Measurements (qwen4exp IQ4_NL, `--lazy-mode off --load-mode none`, warm)

Single R9700, `-sm layer -ncmoe 48 MIB=12288 -t 8 -fa 1`:

| width | staging (default) | gather, one-time zero (persist=0) | **fix 2 (persist=1)** |
|---|---:|---:|---:|
| `pp8192 -ub 2048` | 654.16 | **2659.72** (corrupt: NaN skips work) | **682.77** (+4.4 %) |
| `pp8192 -ub 8192` | 1396.12 | — | **1527.33** (+9.4 %) |

2× R9700, `-sm tensor -ncmoe 48 MIB=8192 -t 7 -ctk q8_0 -ctv q8_0`:

| width | staging (default) | **fix 2 (persist=1)** |
|---|---:|---:|
| `pp8192 -ub 2048` | 656.95 | **861.98** (+31 %) |
| `pp16384 -ub 8192` | **2065.87** | 1790.95 (−13 %) |

**The gain is width- and split-dependent.**  The server's config (`-ub 2048`, tensor) is the big win;
at `-ub 8192` under tensor staging still wins (the prefill is then close to PCIe-bound either way and
staging's contiguous D2D path edges the gather).  Any promotion needs the width gate moved (gather
below, staging above) or a runtime probe.

### Full dominance picture (2-GPU `-sm tensor`, pp16384, `-r 1`, warm)

`MOE_EXPERT_CACHE_GATHER_NOOP=1` (measurement-only: the op reads the zeroed pool, no gather kernel and
no transfer) gives the **compute floor** — the ceiling of *any* gather/overlap scheme.

qwen4exp IQ4_NL (`MIB=12288 -ncmoe 48 -ctk q8_0 -ctv q8_0`):

| ub | staging | fix2 | **compute floor** | fix2 vs staging |
|---:|---:|---:|---:|---:|
| 1024 | 550.5 | 530.8 | 2753 | −3.6 % |
| 2048 | 656.2 | **853.5** | 3137 | **+30 %** |
| 4096 | 1276.4 | 1295.3 | 3269 | +1.5 % |
| 8192 | **2073.4** | 1787.1 | **3348** | −16 % |

Qwen3.6-35B-A3B Q8_0 (`MIB=8192 -ncmoe 99`):

| ub | staging | fix2 | **compute floor** | fix2 vs staging |
|---:|---:|---:|---:|---:|
| 1024 | 606.1 | **775.9** | 6240 | **+28 %** |
| 2048 | 1047.8 | **1318.4** | 6995 | **+26 %** |
| 4096 | 2067.2 | **2173.2** | 7175 | +5 % |
| 8192 | **3905.8** | 3115.9 | **6542** | −25 % |

**The compute floor is 3–12× the achieved prefill.**  So the prefill is **expert-transfer bound, not
compute bound** — staging is *not* near the floor.  The consequence reframes the whole question:

* The gather is **not** dominant today: staging wins the wide end by 16 % (qwen4exp) / 25 %
  (35B-A3B), because the gather kernel is serialized with compute while staging overlaps it on the
  copy engine.
* But the gather moves bytes at a **higher rate** than the `-sm tensor` staging path (the staging
  splice is CPU-strided-memcpy bound; the gather is a GPU UVA read), so if the gather's transfer were
  overlapped with compute it would approach a **much** higher ceiling than staging can reach.  At
  ub8192 the gather's exposed transfer is ~2 s/ubatch on qwen4exp against a ~2.5 s/ubatch compute
  floor, so hiding it would take the gather from 1787 to ~3300 t/s.
* Hence the earlier "gather can at best tie staging at the wide end" is **wrong**: it can tie/beat
  only if overlapped, and there is large headroom above staging to capture.

## Correctness

* Abort-repro (`HANDOVER.md` §1): an aborted streaming request, then a `"Say hi."` probe — **4/4 rounds,
  max `/` run = 0**, coherent output, on the 2-GPU `-sm tensor` server (the split the campaign record
  says the persistent destination was previously broken on).
* Single-GPU WebUI session: no corruption observed by the maintainer.
* The corrupt control reproduces exactly (`persist=0`: 2659.72 single GPU), so the fix-2 number is the
  correct gather, not a hidden corruption.

## Running the server

`/tmp/fix2-server.sh` (single GPU) and `/tmp/fix2-tensor-server.sh` (2 GPU tensor) are the launchers;
the tensor one was left running on `:8033` with:

```
HIP_VISIBLE_DEVICES=0,1 MOE_EXPERT_CACHE_MIB=8192 MOE_EXPERT_CACHE_DEVMAP=1
GGML_SCHED_DEVGATHER=1 MOE_EXPERT_CACHE_GATHER_PERSIST=1 LD_LIBRARY_PATH=/opt/rocm-7.14-gfx1201/lib
llama-server … -ncmoe 48 -sm tensor -ub 2048 -ctk q8_0 -ctv q8_0 … (see the script)
```

## Open items before any promotion

0. **Overlap the gather.**  The decisive follow-up (see the full picture above): issue the MoE gathers
   on the copy/second stream and overlap them with the MMQs.  The layer is strictly sequential, so the
   only available overlap is intra-layer (the routing is produced by the same layer's top-k): the
   `gate`/`up` gathers feed the fused gate+up MMQ, so at minimum the `down` gather can overlap the
   fused MMQ, and unfusing would expose more.  Even 1/3 hiding moves the gather above staging at every
   measured cell.  This is now the highest-value item, not the width gate.
1. **Width gate.**  Gather wins at ub2048, staging at ub8192 under tensor.  Decide the arm per width
   (the existing `sched_stage_min_tokens` gate is the natural place, but it currently always gathers a
   `>= 224 MiB` table regardless of width).
2. **Memory accounting.**  The pool is outside the decode arena's sizing; it competes with the arena
   and `--fit` does not know about it (same class as issue #33).  Size it or count it.
3. **`-sm tensor` validation.**  Byte-identity / width-purity / MTP gates were not re-run; only the
   abort-repro and prefill throughput were measured.
4. **Non-cache gather.**  The persistent destination currently needs `MOE_EXPERT_CACHE_MIB`; a
   gather-only deployment (no cache) still uses the allocator destination.  Either require the cache or
   make the pool independent of `g_enabled`.
5. **`g_alias_to_id` keyed on the raw pointer.**  The gather refreshes it each call, but the
   `-sm tensor` meta rebuild is the known fragile part; the `g_sem_to_id` fallback covers it today.
