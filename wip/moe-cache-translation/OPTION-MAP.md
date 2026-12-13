# The option map: upstream's MoE-cache surface and this delivery's cache

Companion to [`README.md`](README.md).  This file is the *translation*: what each option means, which engine it
drives, what the delivery's equivalent is (or why there is none), and the precedence rules a translation would have
to define.  It is written to be copied into `ENVIRONMENT.md` when the surface is decided.

Measured facts and the crash are in [`DIAGNOSIS.md`](DIAGNOSIS.md); the steps are in [`PLAN.md`](PLAN.md).
All line references are the r501 tree (`release.json.tree` = `eb4c8f3b2`).

---

## 1. The four surfaces, in one table

| surface | form | who owns it | selects / does |
|---|---|---|---|
| expert placement | `-cmoe` / `--cpu-moe`, `-ncmoe N` / `--n-cpu-moe N` | upstream (delivery keeps it) | which layers' expert weights live in host memory.  Both caches serve this tier and neither exists without it |
| host-tier budget | `-lme [auto\|mirror\|N]` / `--limit-host-experts` (and the deprecated `--host-experts pinned\|pool`) | **the delivery** | how the host experts are backed: a pinned per-expert pool, a whole-tensor master, or the model mapping behind a bounded pool.  Orthogonal to which cache runs |
| device cache | `--moe-cache-mib N` (`LLAMA_ARG_MOE_CACHE_MIB`) | **upstream** `llama_moe_cache`; **translated (DECIDED 2026-12-13)** | upstream: a total cache size split among GPUs like the layers, `0` = off.  Here: a WARN + the same option sizing **this delivery's** cache as a total divided by the split; `0` = the arena off |
| device cache | `MOE_EXPERT_CACHE_MIB` (**env only**) | **the delivery** `moe-expert-cache.{cu,h}` | a per-device arena; unset = `auto`, `0` = off |
| CPU share of misses | `--moe-cache-cpu-share F` (`LLAMA_ARG_MOE_CACHE_CPU_SHARE`) | **upstream** only; **accepted and IGNORED here (DECIDED 2026-12-13)** | upstream: the share of *upstream's cache* misses computed on the CPU.  Here: a WARN for any value above `0`, naming `GGML_OP_OFFLOAD_MIN_BATCH` and printing its value |

Two engines, one name.  The delivery's `MOE_EXPERT_CACHE_MIB` is the one every delivery gate pins and the one that is
on by default; upstream's is off by default and documented as "works, not recommended" (`ENVIRONMENT.md` §1.2).

---

## 2. What each option actually does

### 2.1 `-cmoe` / `--cpu-moe` and `-ncmoe N`

Both push a tensor-buffer override (`exps=CPU` for every MoE layer, or for the last N trunk layers) into
`tensor_buft_overrides` (`common/arg.cpp`, the `llm_ffn_exps_cpu_override()` / `llm_add_n_cpu_ffn_overrides` calls).
The delivery's loader then places those tensors in its host-expert tier.  `LLAMA_HOST_EXPERTS_FROM_END=0` restores
upstream's first-N placement; both count **weight** layers, not cache slots (issue #420).

**No translation needed.**  This is the one thing in the reporter's command that was already right, and a cache of
either engine is meaningless without it (a fully device-resident model registers no host experts and no table).

### 2.2 `-lme` / `--limit-host-experts`

The delivery's host-tier placement.  `auto` (the default) resolves at load: pin the whole set if it fits
`MOE_HOST_LIMIT_FRAC` (80 %) of `MemAvailable`, otherwise a bounded pinned per-expert pool over the model mapping.
`N` is a budget in GiB, `mirror` states the whole set.  The deprecated `--host-experts pinned|pool` spellings map
onto it.  This decides the tier the arena fills from, not the cache size.

### 2.3 `--moe-cache-mib N`

`params.moe_cache_size = N MiB`; `llama_context` constructs `llama_moe_cache` when it is above zero
(`src/llama-context.cpp:1175-1176`).  Its help text: *"GPU cache size in MiB for the MoE experts kept in the CPU.
with multiple GPUs, it is split among them like the layers (--tensor-split) (default: 0, disabled)"*.

Three consequences that matter to a translation:

* **It is a TOTAL that is split, not a per-device value.**  On one GPU the two numbers coincide; on a 2-device run
  `--moe-cache-mib 5000` is 2500 MiB per card (like the layers), while `MOE_EXPERT_CACHE_MIB=5000` is 5000 MiB
  *per card*.  A translation that keeps the user's intent has to divide by the split's device count (and say so),
  or deliberately keep the per-device meaning and document the difference.
* **It refuses a tensor-like split.**  `llama_moe_cache` throws *"MoE cache does not support tensor parallelism"*
  (`src/llama-moe-cache.cpp:821-822`; the delivery's adaptation is `llm_split_mode_is_tensor_like`, D202, so
  `-sm relaxed-tensor` is refused too).  The delivery's arena serves `layer`, `tensor` and `relaxed-tensor`.
* **When it is on, it owns the tables.**  Measured: the delivery's exit census then reads `tables=0, slots=0,
  resident=0.0 MiB` while upstream reports its own size and residency.  "Both engines on" is one engine owning the
  bytes, not two cooperating caches, and **no delivery gate covers that state**.

### 2.4 `--moe-cache-cpu-share F`

Upstream's CPU-compute arm.  Two facts decide its meaning, both from `src/llama-moe-cache.cpp`:

* It only applies **once the cache is full**: `share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0`
  (`:1358`), with a fractional carry (`cpu_acc`, `:1360-1364`).  Below full, misses are uploaded.
* It makes the engine build a **second** routed op per layer, whose ids are `GET_ROWS(cpu_map, ids)` (`:1508-1516`)
  where `cpu_map[e] = -1` for every expert that arm does not compute (`:1369-1375`).  With a share on, the layer also
  reserves `n_zero = min(n_expert_used, 64)` extra zero slots so the device arm computes those misses as zero, and the
  two chains are added (`:1524-1530`).  The kernel contract for `-1` is real (`ggml/src/ggml-cuda/mmid.cu:336,355`
  buckets it as a skipped slot; `mmvq-moe.cu:96` returns before any expert read).

That second op is the crash (issue #494, [`DIAGNOSIS.md`](DIAGNOSIS.md)).  There is **no delivery equivalent**: the
delivery's cache never computes an expert on the CPU, a miss is filled or gathered to the device.  Its two real arms
are `MOE_EXPERT_CACHE_MIB` (the cache: on, `auto`) and `MOE_EXPERT_CACHE_MIB=0` (every expert on the CPU).

**Why no equivalent, precisely.**  The delivery *does* have a CPU arm for a routed op, but it chooses it by **workload
size**: the generic `get_op_batch_size(op) >= GGML_OP_OFFLOAD_MIN_BATCH` rule in
`ggml_backend_cuda_device_offload_op` (32 rows by default), plus the cache-band and #323 clauses above it.  A batch
below the threshold runs on the CPU; nothing in the delivery selects *which experts* a device computes.  Upstream's
`--moe-cache-cpu-share` is exactly that per-expert selection, so a mapping would be fiction regardless of the number.
And while the arena is enabled the CPU arm is not even built: upstream's `get_cpu_map()` probe is answered `true` by
the cache-band clause (`DIAGNOSIS.md` §4), which is why both share values read one text.

There is one configuration where the option *is* honoured today, and it is not a supported one to recommend: the
arena off (`MOE_EXPERT_CACHE_MIB=0`) **and** `GGML_MOE_HOST_OFFLOAD=0`, which stands the #323 relaxation down so the
CPU arm keeps the CPU placement upstream intends -- measured `431` misses computed on the CPU and still one greedy
text (`DIAGNOSIS.md` §3.4).

### 2.5 `MOE_EXPERT_CACHE_MIB` (delivery, env only)

Per-device arena.  Unset = `auto` (sized from each device's free VRAM against the host-expert bytes, with
`MOE_EXPERT_CACHE_MIN_RES_PCT` = 18 % as the floor below which the cache declines), `0` = off (the CPU expert path),
`N` = explicit MiB.  There is **no CLI spelling**: a translation of `--moe-cache-mib` would be the first CLI way to
size the delivery's arena, which is why the surface decision is a user-facing one and not a refactor.

---

## 3. The mapping table (the consumer-facing answer)

| upstream option | meaning | delivery equivalent | notes |
|---|---|---|---|
| `-cmoe` / `--cpu-moe` | all MoE expert weights in host memory | **same flag, same meaning** | the host tier both caches serve |
| `-ncmoe N` | the last N trunk layers' experts in host memory | **same flag, same meaning** | counts weight layers (#420) |
| `--moe-cache-mib N` | upstream's device cache, `N` total, split across GPUs | **this delivery's arena** | **translated**: `N` is a total, divided across the devices that hold expert weights in proportion to the split; a WARN says so; `N` below `2048 x devices` is refused with the minimum printed; `0` = the arena off; an explicit `MOE_EXPERT_CACHE_MIB` (per device) wins, with a WARN |
| `--moe-cache-cpu-share F` | share of upstream's **misses** computed on the CPU, once its cache is full | **none, and the option is ignored** | the delivery's CPU arm is by **workload size** (`GGML_OP_OFFLOAD_MIN_BATCH`, per device, default 32): that is what the WARN points at; the in-between per-expert arm was measured negative (`wip/moe-cpu-overlap/`) |
| `LLAMA_ARG_MOE_CACHE_MIB` | the env form of the above | `MOE_EXPERT_CACHE_MIB` (and the env form of `--moe-cache-mib` is translated identically) | different variable names; both spellings translated, an explicit `MOE_EXPERT_CACHE_MIB` wins |
| `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | the env form of the above | **none** | accepted and ignored, same WARN as the flag |
| `--host-experts pool` / `pinned` | deprecated host-tier spellings | `-lme N` / `-lme auto` / `-lme mirror` | delivery only; already documented |

---

## 4. Precedence rules a translation must define (do not leave these implied)

1. **An explicit delivery variable wins over a translated upstream option.**  If `MOE_EXPERT_CACHE_MIB` is set in the
   environment, `--moe-cache-mib N` must not override it.  Otherwise a service unit's env silently loses to a
   compose file's flag.
2. **`MOE_EXPERT_CACHE_MIB=0` is a request for "off"** and must never be overridden by an alias.  A translation that
   turns `--moe-cache-mib N` into "set the arena" must check for an explicit `0` first.
3. **`--moe-cache-mib 0` is not a request.**  Zero is upstream's default, so passing it means "no cache" there but
   must not disable the delivery's arena here: it should be treated as absent (or refused with a message), because
   silently turning a default value into the slow path is the worst of both.
4. **`--moe-cache-cpu-share 0` is not a request** either; only `> 0` is.  A refusal triggered by `0` would break
   anyone who carries the option with its default.
5. **Both spellings, both engines.**  A translation must decide what `LLAMA_ARG_MOE_CACHE_MIB` does alongside
   `MOE_EXPERT_CACHE_MIB` (same rule as 1), and what happens when the upstream engine is also reachable (see §5).
6. **The total is divided by the SPLIT, not by the device count.**  `--moe-cache-mib N` is distributed across the
   devices that actually hold host-expert bytes, in proportion to those bytes (the split's outcome).  Equal division
   would over-size a device that holds few expert layers and under-size the one that holds many, which is exactly the
   weakness upstream's "like the layers" wording exists to avoid.
7. **Below the floor is an abort, with the arithmetic in the message.**  `MOE_EXPERT_CACHE_MIB` refuses less than
   2048 MiB per device, so a translated total that gives any device less than that is refused: the message names the
   total requested, the device count, each device's share and the minimum total for this split.  Never clamp: a silent
   clamp turns the user's total into a number they did not ask for.
8. **`--moe-cache-mib 0` is the disable mapping**, i.e. it means what `MOE_EXPERT_CACHE_MIB=0` means, because that is
   what it means upstream (no cache).  It is not an abort and not "treat as absent" (this is the one place the
   campaign's original rule 3 was changed by the maintainer's decision).
9. **Say it once, at load.**  Whichever way it resolves, one `-lv 4` line must name the engine that is active and
   the bytes per device, so a consumer can tell what they got without reading the source.  The delivery's auto sizing
   already prints such a line (`MoE expert cache (auto): arena ... (N% residency)`); a translation must not make it
   ambiguous.

---

## 5. Does upstream's engine stay reachable? -- **DECIDED (2026-12-13): not from the command line**

The maintainer's direction: this delivery's cache is the only supported engine, and upstream's must be **dormant at all
times** in a delivery run, meaning **no viable run-time path to it**.  It stays compiled and present, and the C API
(`llama_context_params.moe_cache_size`, driven by `tests/test-llama-archs.cpp`) is what keeps it present rather than dead
code.  So the question below is answered by "the CLI never sets `cparams.moe_cache_size`": no translate-and-say-so
escape option is added, and there is no `--moe-cache-engine` flag.  The three answers that were on the table are kept
below as the record of the decision's alternatives.



Today the CLI is the only way to upstream's engine (`--moe-cache-mib`); the C API reaches it directly
(`llama_context_params.moe_cache_size`), and `tests/test-llama-archs.cpp` exercises it (the `device_config`
`moe_cache_size` field, `:1057,1069-1071`, and the `LLM_ARCH_QWEN4EXP ? 256 << 10` roundtrip at `:1722`).
`common/speculative.cpp:3886` and `examples/speculative/speculative.cpp:107` zero it explicitly.

So a translation that leaves `cparams.moe_cache_size == 0` does **not** leave the engine untested: the fixture still
drives it.  What it removes is the *consumer* path to it.  Three answers are defensible and the campaign must pick
one (README §6):

* **Translate it and say so.**  Upstream's engine becomes C-API/fixture-only.  Simplest surface, fastest default
  path, and D202's "upstream never the default" holds trivially.
* **Add an explicit escape** (`--moe-cache-engine upstream|delivery`, or `--moe-cache-mib-engine upstream`).  Keeps
  the choice, adds an option (and a default-on-policy question: the delivery's engine is the default).
* **Leave the flag alone and only WARN** when both are requested.  Nothing changes for existing users; the name
  clash stays.

---

## 6. The corrected recipes (what a consumer should actually run)

### 6.1 The reporter's box (issue #494)

RX 7900 XTX 24 GiB, Ryzen 9 9950X, 62 GiB RAM, Qwen4-35B-A3B UD-Q6_K_XL + BF16 engram, `-c 65536`.

Their log, minus the two upstream flags and the `=0` override, is the whole fix:

```yaml
environment:
  HIP_VISIBLE_DEVICES: 0
  # MOE_EXPERT_CACHE_MIB: 0   <- remove; unset means auto
command: >-
  --host 0.0.0.0 --port 8080 --offline --fit off --log-verbosity 4 --parallel 1
  --hf-repo unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL
  --ple <path>/Qwen4-35B-A3B-engram-BF16.gguf_file
  --no-mmproj --ctx-size 65536 --load-mode none --cpu-moe
```

Why `auto` is the right first value on that shape: their own log shows what is *outside* the arena (ROCm0 2441.78
MiB dense, KV 1280 + indexer 160 MiB at 64k f16, RS 63 MiB, ~700 MiB compute, and the slab headroom), i.e. roughly
6 GiB of a 24560 MiB card, so ~18 GiB is available to the arena.  Upstream's `--moe-cache-mib 5000` was taking
5 GiB and reporting 19.7 % residency against 25200 MiB of host experts; the delivery's `auto` on the same class of
shape (Qwen3.6-35B-A3B, Q4_K_M, 18662 MiB of host experts) sized 18662 MiB, i.e. 100 %.  A conservative explicit
first value if they want a number: `MOE_EXPERT_CACHE_MIB=12000`, raised while the run is healthy.

### 6.2 The generic recipe

```
# the cache, default configuration: nothing to set
--cpu-moe            (or -ncmoe N)

# an explicit arena
MOE_EXPERT_CACHE_MIB=12000 --cpu-moe

# no VRAM for an arena: the pure CPU expert path
MOE_EXPERT_CACHE_MIB=0 --cpu-moe

# keep some MoE layers' experts on the card instead of the arena
-ncmoe 8
```

### 6.3 What to look for at `-lv 4` (the proof the right engine is serving)

```
MoE expert cache (auto): arena <A> MiB of <H> MiB host experts (<R>% residency).  ...      (WARN, no -lv needed)
...: MoE expert cache: h=<h> (hits/reaches), fills=<f> evictions=<e>, tables=<t>, slots=<s>, resident=<m> MiB
...: takeover=<n> decline_all=<d> get_ok=<g> cold=<mode> cold_reaches=<r>
...: expert access: hits=<h> fills=<f> colds=<c> (hit=..% fill=..% cold=..%)
```

With upstream's engine on, the delivery's lines read `tables=0 slots=0 resident=0.0 MiB` and upstream prints its own
`impl: ROCm0 MoE cache size = ... MiB for ... MiB of host experts, N% of the misses on the CPU`.  A run that shows
neither is a cache-off run, and that is the state issue #494 crashed in.
