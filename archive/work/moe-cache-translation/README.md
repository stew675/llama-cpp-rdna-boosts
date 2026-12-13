# `moe-cache-translation`: make upstream's MoE-cache options mean what this delivery's cache does

**Status: OPEN; P1 done (2026-12-13), scoping otherwise (2026-12-12).**  Nothing in `patches/`, no block proposed, no
code written, no `TODO.md` handle filed (that is the maintainer's call; `AGENTS.md`, *TODO items need approval*).  The
only external artifact so far is the reply on issue #494.  **P1 is answered**: there is no masking early-out -- the
CPU arm is never *built* while the delivery's arena is enabled, because upstream's `get_cpu_map()` probe is answered by
the delivery's cache-band offload clause.  The defect is the probe and the real op being answered by two clauses of one
predicate.  That makes the crash reachable on a **supported** configuration (`MOE_EXPERT_CACHE_MIB=0`), so the fix is
owed whatever the surface decision.  **P1b is answered too** ([`COEXISTENCE.md`](COEXISTENCE.md)): upstream's
engine is functional here **only** with the delivery's arena off, and then it is 2.3x slower on one card and 3.3x
on two, refuses `-sm tensor` outright, and costs the delivery's fused decode chain its in-place arm -- while with
both requested the delivery's arena registers, fills and pins everything and serves **0-117** ops against 1234.
**P0 is DECIDED (2026-12-13, `PLAN.md` P0):** this delivery's cache is the only supported engine, upstream's is
dormant with no CLI path, `--moe-cache-mib N` is translated into the delivery's cache as a total divided across the
devices by the split (WARN, floor abort, `0` = off, env wins), and `--moe-cache-cpu-share F` is accepted and ignored
with a WARN naming `GGML_OP_OFFLOAD_MIN_BATCH`.  Implementation is P2/P3's merged step list; issue #494 is answered
after the campaign completes (`ISSUE-494-REPLY.md`, drafted).

**Branch:** `campaign/moe-cache-translation`, merged to `main` at r504.  The campaign is not a delivery source:
nothing here is in `patches/` and nothing is applied to a fork checkout.

**Origin:** issue #494 (`@geekyjackson`, RX 7900 XTX / gfx1100, 24 GiB).  `--moe-cache-cpu-share > 0` aborts during
warmup, reproduced on this box's gfx1201.  The maintainer's reply named the two engines and asked for the
translation, the explanation and a campaign.

**One sentence:** upstream's `--moe-cache-mib` / `--moe-cache-cpu-share` and this delivery's `MOE_EXPERT_CACHE_MIB`
are unrelated engines with unrelated semantics that share a name, and a consumer currently has to know which one
they are reaching for.  This campaign decides what the upstream surface should mean here, translates it where the
meaning survives, refuses it where it does not, and fixes the one crash the overlap produces.

---

## 0. The problem, in three paragraphs

**Two engines.**  The delivery implemented a device-side MoE expert cache (block `0008`: a slab arena, per-device
slots, a heat prior, a take-over promise, a coalesced fill/gather transport) about a month before upstream added its
own host-side one (`src/llama-moe-cache.cpp`: a host slot map, plan-and-upload, an SLRU).  Both are in the binary,
both are called "the MoE cache", and both are switched on by a different variable.  The delivery's is on by default;
upstream's is off by default and documented as "works, not recommended".

**The option names collide, and the semantics do not.**  `--moe-cache-mib N` sizes **upstream's** engine, as a
total split across GPUs; `MOE_EXPERT_CACHE_MIB` sizes **the delivery's** arena, per device; `--cpu-moe` and
`-ncmoe N` choose the host tier that either engine serves, and are unchanged.  `--moe-cache-cpu-share` has **no**
delivery equivalent at all.  `OPTION-MAP.md` is the full map.

**One combination crashes, and it is a real defect.**  Upstream's CPU share builds a second routed op per layer
whose routing ids carry `-1` for the experts that arm does not own.  The delivery's scheduler readback asserts ids
are inside the table, and the delivery's host-expert offload relaxation is what puts that arm on the GPU.  Result:
`GGML_ASSERT(id >= 0 && id < n_expert)` at warmup.  It needs the delivery's cache to be **off** to be reachable, and
it falsifies the premise D208 was accepted on.  `DIAGNOSIS.md` has the mechanism, the 2x2 reproduction and what is
still unnamed.

---

## 1. The two engines, side by side

| | upstream's `llama_moe_cache` | the delivery's expert cache |
|---|---|---|
| code | `src/llama-moe-cache.cpp` (host, generic) | `ggml/src/ggml-cuda/moe-expert-cache.{cu,h}` (device, HIP) |
| selected by | `cparams.moe_cache_size > 0`, i.e. `--moe-cache-mib` | `MOE_EXPERT_CACHE_MIB` (`auto` when unset) |
| default | off | on |
| size semantics | one total, split among GPUs like the layers | per device, against that device's free VRAM |
| admission | 50/50 SLRU over a host slot map, planned per layer per pass | LFRU with a heat prior, a device policy, a slab arena |
| miss transport | host-side upload (pipelined direct I/O) | fill / gather / one-launch staging, coalesced |
| CPU compute of misses | optional share (`--moe-cache-cpu-share`) | none; `MOE_EXPERT_CACHE_MIB=0` is the all-CPU arm |
| split modes | refuses tensor-like splits | serves `layer`, `tensor`, `relaxed-tensor` |
| the `-1` contract | its CPU arm emits `-1` by design | its own paths never emit it (D208); the scheduler asserts it |

---

## 2. What this campaign delivers

A target state, not a feature:

1. **One meaning per option.**  `--moe-cache-mib` either sizes the delivery's arena (translated) or says why it
   cannot be used here (refused); `--moe-cache-cpu-share` is refused with a message naming the two real arms, because
   it has no equivalent.  Both env spellings are handled, and the precedence is stated, not implied
   (`OPTION-MAP.md` §4).
2. **No abort.**  A foreign graph that carries `-1` ids must not take the process down, and the semantic half must
   keep upstream's CPU arm where upstream intends it, not silently move it to the GPU.
3. **A gate that can see it.**  `scripts/gate-moe-cache-cli.sh`, with a pre-fix arm that must FAIL, because this
   class is invisible to a text hash when the engine masks the option (`PLAN.md` P4).
4. **Docs a consumer can act on.**  `ENVIRONMENT.md` §1.2's two rows, a pointer in `DIAGNOSTIC.md`, and the
   corrected recipes in `OPTION-MAP.md` §6, so the next reporter does not have to find issue #494.

---

## 3. The decisions this campaign is blocked on

`PLAN.md` P0 has the detail; this is the list.

1. **The surface shape:** translate `--moe-cache-mib` (A), refuse the upstream options (B), warn and document only
   (C), or keep both surfaces and only fix the crash (D)?  Recommendation: **D, then A + B, with C's WARN.**
2. **Does upstream's engine stay CLI-reachable** after a translation?  (The C API and `tests/test-llama-archs.cpp`
   still exercise it either way; what a translation removes is the consumer path.)
3. **One block or two** for the crash fix (`0000` alone, or `0000` + `0007` with a re-cut).
4. **A `TODO.md` handle**, if this is to be tracked there.
5. **The issue's `not-a-bug` label**: the config is unsupported, the abort is ours.

---

## 4. The crash, in one page

`--moe-cache-cpu-share > 0` makes upstream build, per layer, a second `MUL_MAT_ID` chain whose ids are
`GET_ROWS(cpu_map, ids)` with `cpu_map[e] = -1` for every expert that arm does not compute.  The delivery's `#323`
offload relaxation keeps a host-expert routed op on the GPU at any width, and the delivery's scheduler readback then
asserts every id is inside `[0, n_expert)`.  `-1` is not, so the process aborts in the warmup decode.

Reproduced here (gfx1201, one R9700, Qwen3.6-35B-A3B Q4_K_M) with a 2x2 that isolates the trigger to the delivery's
cache being **off**:

| `MOE_EXPERT_CACHE_MIB` | `--cpu-moe` | `-ncmoe 40` |
|---|---|---|
| `0` | abort | abort |
| unset (`auto`) | runs | runs |

With the arena on, `--moe-cache-cpu-share 1.0` and `0.0` read one greedy text (`461ca8cd0e88`): the option is
absorbed, not honoured.  **P1 named it, and it is not a copy-path early-out:** with the arena enabled upstream never
builds the CPU chain at all -- its `get_cpu_map()` asks every device `ggml_backend_offload_op()` with a bare
`MUL_MAT_ID` probe (no `src[0]`), and the cache-band clause answers `true` for it, so the map is `nullptr` and no `-1`
id ever exists.  With the arena off the same probe falls to the generic workload-size rule (32 rows) and answers
`false`, the chain is built -- and the real op, which carries its `src[0]` host-expert weight, is offloaded at any
width by the #323 clause.  That disagreement is the defect; `(0 on the CPU)` in upstream's own census is the proof the
chain was absent.  The trigger is `moe_cache_enabled() == false`, which also covers an unparseable budget such as
`MOE_EXPERT_CACHE_MIB=auto` (`atoll` reads it as `0`), i.e. a supported configuration.

Full evidence, the log lines, the graph counts, the honoured `GGML_MOE_HOST_OFFLOAD=0` arm and the commands:
[`DIAGNOSIS.md`](DIAGNOSIS.md) §3.4 and §4.

---

## 5. Reading order and how to resume

**Resuming?  Read [`HANDOVER.md`](HANDOVER.md) first**: state, the decided surface, the ordered implementation steps with
file/line anchors, and the traps.

0. [`COEXISTENCE.md`](COEXISTENCE.md): what actually works -- the measured matrix of the two engines (who serves,
   what it costs, which delivery features break), which is the evidence P0 needs.
1. [`DIAGNOSIS.md`](DIAGNOSIS.md): the report, the mechanism, the reproduction, the named mask (§4), the constraints
   any fix must respect.
2. [`OPTION-MAP.md`](OPTION-MAP.md): what each option means, the mapping table, the precedence rules a translation
   must define, the corrected recipes.
3. [`PLAN.md`](PLAN.md): P0 (decisions) through P6 (the cut), the gate specification, the risk register, the
   definition of done, and the status table.

A session resuming this campaign starts at `PLAN.md` **P0** unless the decisions are already recorded there.  If they
are, start at the first step whose status is not done, and read `DIAGNOSIS.md` §4 first: P1's answer changes how P2
is written.

Read before touching anything: `AGENTS.md` (*WIP and promotion rules*, *Report findings before shipping*, *Default-on
policy*), `archive/work/upstream-rebase-261206/DECISIONS.md` **D202 and its 2026-12-07 amendment** (the delivery's
engine is primary; upstream's may co-exist, dormant), `TRAPS.md` **T-62** (three names, one subject), and
`GREEDY-PURITY.md` §89 (residency selects a non-bit-identical kernel set).

---

## 6. What this campaign must not do

* **Do not make upstream's engine the default, or route the delivery's cache through its slot map.**  D202's
  amendment forbids it; a resolution that does is a delivery-arm replacement, not a merge.
* **Do not share a residency policy or a knob between the two engines.**  Same decision, same reason.
* **Do not rebuild a CPU-computes-the-misses arm** to honour `--moe-cache-cpu-share`.  It was measured negative
  (`wip/moe-cpu-overlap/`: the interleaved CPU branch costs ~8-10 ms/token of scheduler dispatch), and the delivery's
  answer to "I have no VRAM" is `MOE_EXPERT_CACHE_MIB=0`.
* **Do not remove the assert** and call it fixed.  It is the only host-side statement that an id is outside the
  table; the fix replaces it with a rule, not with silence, and keeps the upper bound.
* **Do not quote a text hash as proof that an arm ran.**  When the engine masks the option, both arms read one text.
  The `impl:` line, the delivery's `tables=`/`takeover=` census and the negative-id census are the oracles.
* **Do not treat "both engines on" as supported** because one arm passed: the delivery's census reads `tables=0` in
  that state, which is one engine owning the bytes, and no delivery gate covers it.
* **Do not bundle unrelated doc fixes.**  `COMMUNITY-CONFIG.md` still sets `MOE_EXPERT_CACHE_DEVMAP`, deleted and
  ignored since r40, and its tables were measured while that variable was real: that is a separate decision, not
  part of this cut.

---

## 7. Files in this campaign

| file | what it is |
|---|---|
| `README.md` | this overview: the problem, the target state, the decisions, the reading order, the rules |
| `DIAGNOSIS.md` | the crash: mechanism with line references, the 2x2 reproduction, the unnamed masking path, the constraints, the open questions, the evidence rules |
| `OPTION-MAP.md` | the translation: the four surfaces, what each option does, the mapping table, the precedence rules, the corrected recipes, whether upstream's engine stays reachable |
| `COEXISTENCE.md` | the measured coexistence matrix: is upstream's engine functional here, who serves when both are
  on, what it costs the delivery |
| `PLAN.md` | P0 to P6 with per-step oracles and exits, the gate specification, the risk register, the definition of done, the status table |

The docs landed with it: `ENVIRONMENT.md` §1.2 (a `--moe-cache-cpu-share` row, the amended
`--moe-cache-mib` row), `DIAGNOSTIC.md` §1.2 (the pointer), `wip/CAMPAIGNS.md` (the index row), `WORKLOG.md`
261212.025 (the day's record; written at r501 as `.018`, renumbered on merge).  None of it is a delivery change;
`scripts/validate-set.sh` is not owed.

---

## 8. References

* issue #494 (`#issuecomment-7662789414`, `#issuecomment-7662815395`): the mapping, the mechanism, the corrected
  configuration for the reporter's box, the gfx1201 reproduction.
* `ENVIRONMENT.md` §1.2 (`MOE_EXPERT_CACHE_MIB`, the `--moe-cache-mib` row), §1.2.1 (the host tier).
* `archive/work/upstream-rebase-261206/DECISIONS.md` D202 + its amendment; HOP-11's `id == -1` slot contract and
  **D208**'s premise.
* `archive/work/todo-56-moe-cache-callback/`: why upstream's slot map is driven only by the scheduler's copy
  callback, and why its engine is "correct but slower" here.
* `wip/moe-cpu-overlap/`: the measured-negative CPU-miss arm.
* `COMMUNITY-CONFIG.md`: the per-shape `-ncmoe` + arena tables a consumer should be pointed at (and the stale
  `DEVMAP` finding, which is *not* this campaign's to fix).
