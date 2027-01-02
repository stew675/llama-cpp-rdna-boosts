# config-probe + config-oracle -- decoupled RDNA fact collector and recommendation engine

Two read-only, zero-dependency Python 3 standard-library scripts for
stew675/llama-cpp-rdna-boosts, with a strict separation of responsibilities:

| script | sole responsibility | never does |
|---|---|---|
| config-probe | Read-only fact collection: host hardware + GGUF v2/v3 model metadata | Recommendation, budgeting, command generation, policy decisions |
| config-oracle | Pure recommendation algorithm: VRAM/RAM/KV/SSM/MoE budget, policy, argv/env/commands | OS probing, GGUF parsing, or statting model/attachment files from disk in injected-facts mode |

Not part of the delivery set (utilities/README.md): nothing here is in
patches/, nothing here is applied by scripts/apply-all.sh, and nothing here
is covered by a release gate. Both scripts are read-only, require no root, run
no GPU kernels, and leave the machine untouched.

## Directory contents

1. config-probe -- hardware + GGUF fact collector (executable, pure ASCII, LF)
2. config-oracle -- pure recommendation engine (executable, pure ASCII, LF)
3. selftest.py -- deterministic test suite (sparse synthetic GGUF fixtures)
4. README.md -- this document
5. EXAMPLE-REPORT.md -- anonymized pipeline and dual-GPU report examples

## Usage

~~~bash
# 1) One-shot convenience: config-oracle lazily loads the sibling config-probe
#    to collect the missing half of the facts.
utilities/config-oracle/config-oracle \
    --model /models/Model-Q4_K_M-00001-of-00002.gguf --ctx 32768 --slots 1

# 2) Explicit two-stage pipeline (recommended for scripts and terminals)
utilities/config-oracle/config-probe --model /models/Model-Q4_K_M.gguf \
    | utilities/config-oracle/config-oracle --facts - --ctx 32768 --slots 2 --json

# 3) Probe standalone: hardware only / model only / both
utilities/config-oracle/config-probe --hw-only
utilities/config-oracle/config-probe --model-only --model /models/Model.gguf
utilities/config-oracle/config-probe --model /models/Model.gguf

# 4) Pure algorithm injection (no OS probe, no GGUF file access):
utilities/config-oracle/config-oracle \
    --hw-json hw-profile.json --model-json model-facts.json \
    --ctx 32768 --slots 1 --json

# 5) Merged facts JSON from config-probe (file or stdin)
utilities/config-oracle/config-probe --model /models/Model.gguf > facts.json
utilities/config-oracle/config-oracle --facts facts.json --ctx 32768 --slots 1 --json
utilities/config-oracle/config-probe --model /models/Model.gguf \
    | utilities/config-oracle/config-oracle --facts - --ctx 32768 --slots 1

# 6) Cross-machine / dry-run with hardware overrides (works in both scripts)
utilities/config-oracle/config-oracle --model /models/MoE-120B-Q4_K_M.gguf \
    --ctx 32768 --slots 1 \
    --os windows --gpu gfx1201:32624 --gpu gfx1201:32624 \
    --ram-mib 131072 --ram-avail-mib 98304 --cpu-cores 16 --cpu-isa avx2_fma
~~~

## config-probe

Collects hardware and GGUF facts only. Hardware facts: OS, CPU physical
cores / logical threads / SIMD ISA, AMD GPU architecture(s), count, VRAM and
UMA flag, total and available system RAM. Model facts: complete GGUF v2/v3
header + tensor info table parsing (never reads tensor payload bytes),
alignment/offset/payload-bound validation, split-shard discovery and
cross-shard integrity checks (path canonicalizes to the first shard), dense /
expert / PLE bytes, per-layer routed expert bytes and quant distribution,
KV/SWA/SSM/GDN geometry.

### Options (config-probe)
- --model PATH (or positional MODEL): GGUF file. Split series
  (NAME-00001-of-0000N.gguf) are expanded from any shard. Incomplete or
  inconsistent split metadata, duplicate tensor names, truncated tables or
  payloads, illegal offsets, missing geometry, and unknown ggml_type return
  UNKNOWN (exit 3).
- --hw-only: collect hardware only; output model is null.
- --model-only: collect model only (requires --model); output hardware is null.
- --mmproj PATH, --mtp PATH, --dflash2 PATH: optional attachment GGUF paths;
  when given, config-probe stats their sizes (read-only) and emits an
  "attachments" object with mtp_path/mtp_mib, dflash2_path/dflash2_mib, and
  (when --mmproj is given) mmproj_path/mmproj_mib so config-oracle stays
  filesystem-free in pure facts mode.
- Default (no mode flag): with --model collect both hardware and model; without
  --model collect hardware only and emit model: null.
- Hardware overrides (dry-run / offline facts generation):
  --os {linux,windows}, --gpu SPEC (repeatable or comma-separated
  <arch>:<vram_mib>[:uma]), --ram-mib N, --ram-avail-mib N, --cpu-cores N,
  --cpu-threads N, --cpu-isa {avx512,avx2_fma,avx2,scalar}.

### Output JSON (schema_version 1)
Success:
~~~json
{
  "schema_version": 1,
  "tool": "config-probe",
  "hardware": {
    "os": "windows",
    "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
    "ram": {"total_mib": 131072, "available_mib": 98304},
    "gpus": [
      {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": false, "name": "gfx1201"}
    ]
  },
  "model": {
    "path": "/models/MoE-Q4_K_M-00001-of-00002.gguf",
    "input_path": "/models/MoE-Q4_K_M-00002-of-00002.gguf",
    "shards": ["/models/MoE-Q4_K_M-00001-of-00002.gguf", "/models/MoE-Q4_K_M-00002-of-00002.gguf"],
    "shard_count": 2,
    "architecture": "qwen3moe",
    "block_count": 30,
    "is_moe": true,
    "dense_and_emb_bytes": 0,
    "expert_bytes": 0,
    "ple_bytes": 0,
    "per_layer_expert_bytes": {"0": 0},
    "routed_quant_bytes": {"Q4_K": 0},
    "dominant_routed_quant": "Q4_K"
  }
}
~~~
Values above are placeholders; every probe field is emitted with exact integer
byte counts and GGUF metadata geometry. Hardware-only / model-only modes set
the uncollected half to null.

Failure (corrupt GGUF or unconfirmed hardware), exit code 3:
~~~json
{
  "schema_version": 1,
  "tool": "config-probe",
  "verdict": "UNKNOWN",
  "exit_code": 3,
  "hardware": null,
  "model": null,
  "error": "..."
}
~~~

### Exit codes (config-probe)
| code | meaning |
|---|---|
| 0 | Facts collected (JSON on stdout) |
| 2 | CLI usage error, missing/unreadable input file, or conflicting mode flags |
| 3 | UNKNOWN -- corrupt/truncated/incomplete GGUF, split metadata mismatch, duplicate tensor, missing geometry, unknown ggml_type, or unconfirmed AMD GPU/RAM/CPU hardware without overrides |

## config-oracle

Pure recommendation algorithm: VRAM/RAM budget, KV/SWA/GDN/PLE accounting,
-sm tensor / -sm layer + heterogeneous -ts, exact tail-layer -ncmoe
accumulation, WDDM/Linux -lme caps, RDNA4 MOE_CPU_MISS_POOL=auto gating,
-t/-b/-ub/--kv-unified/attachments/llama-bench legal argv, bash/pwsh/cmd safe
command generation, schema v1 --json report.

This file contains no OS probing, no GGUF parsing, and no filesystem statting
of model or attachment paths. Facts enter through one of three paths:

1. --facts PATH: merged config-probe JSON (file or - for stdin). Pure mode
   supplies both hardware and model non-null (zero config-probe loading, zero
   filesystem stat, including for --mmproj/--mtp/--dflash2). Partial-facts convenience
   mode is also accepted: if model is null and --model PATH is passed on the
   CLI, config-oracle lazily loads sibling config-probe to parse only the
   missing model half. A probe payload with verdict="UNKNOWN" or external
   alias status="UNKNOWN" (case-insensitive, even when hardware/model fields
   are populated) propagates as UNKNOWN (exit 3).
2. --hw-json PATH and --model-json PATH: separately injected hardware and model
   JSON (each can be a file or - for stdin; both cannot be - at once).
   --hw-json also accepts a raw hardware object or a {"hardware": ...} wrapper.
   --model-json accepts a raw model object or a {"model": ...} wrapper
   (preserving top-level "attachments" from config-probe --model-only
   --mmproj/--mtp/--dflash2 as well as model.attachments).
   When CLI attachment paths are omitted, paths and sizes in the envelope are
   reused; passing the same path reuses its size, passing a different path
   drops the stale size (falling back to defaults without statting disk), and
   explicit --mmproj-mib/--mtp-mib/--dflash2-mib always take precedence.
   Both also honor verdict="UNKNOWN" and status="UNKNOWN" (exit 3).
   When these are supplied, config-oracle performs zero OS probing and zero
   GGUF/attachment filesystem access -- model.path, --mmproj, --mtp, and
   --dflash2 are treated as opaque strings, so fictional or remote paths work
   deterministically regardless of local disk state. Pass --mmproj-mib /
   --mtp-mib / --dflash2-mib (or include attachments.mmproj_mib /
   attachments.mtp_mib / attachments.dflash2_mib in facts/model JSON) to supply
   exact pre-probed sizes; otherwise deterministic defaults apply (320 MiB for
   mmproj when --mmproj is provided and 0 when omitted, 1024 MiB for MTP, and
   512 MiB for DFlash2).
3. CLI convenience mode: --model PATH and/or hardware overrides without
   injected facts. Only then config-oracle lazily loads the sibling config-probe
   script with importlib and calls parse_gguf_model / detect_hardware (and
   probe_attachment_mib when --mmproj/--mtp/--dflash2 is passed without explicit
   --mmproj-mib/--mtp-mib/--dflash2-mib), then feeds the result into the same pure
   recommend_config(model, hw, request).

### Options (config-oracle)
- --model PATH (or positional MODEL): GGUF path in convenience mode.
- --facts PATH: merged config-probe facts JSON ('-' for stdin).
- --hw-json PATH, --model-json PATH: split fact injection ('-' for stdin).
- --ctx N, --slots N (required): context per slot and parallel slot count.
- --kv-quant {auto,f16,fp16,q8_0,k8v8,k8v4,q4_0,k4v4,bf16,q5_1,iq4_nl,f8_e4m3}
- --kv-unified {auto,on,off}
- --goal {balanced,throughput,low-mem,latency}
- --target {server,cli,bench}
- --shell {auto,bash,pwsh,cmd}
- --bin PATH, --mmproj PATH, --mmproj-mib MIB, --mtp PATH, --mtp-mib MIB,
  --dflash2 PATH, --dflash2-mib MIB, --heatmap-dir DIR
- --host ADDR (default 127.0.0.1), --port N (default 8080)
- --json: emit a single UTF-8 schema v1 JSON object.
- Hardware overrides (applied on top of injected hardware, or passed to the
  convenience probe): --os, --gpu, --ram-mib, --ram-avail-mib, --cpu-cores,
  --cpu-threads, --cpu-isa.
- --falsify-split-mode / --falsify-wddm-cap: internal negative controls for
  invariant verification (exit 1).

### Exit codes (config-oracle)
| code | meaning |
|---|---|
| 0 | Recommendation produced (OK, WARN_TIGHT, or OOM_RISK with explicit deficit/mitigation numbers) |
| 1 | Internal policy invariant violation (exercised by --falsify-* negative controls) |
| 2 | CLI usage error, malformed input JSON / field type, unreadable file, conflicting --facts/--hw-json/--model-json, both stdin '-' sources, or --mtp + --dflash2 |
| 3 | UNKNOWN -- missing/incomplete injected facts, insufficient hardware facts (no GPU, missing RAM available, bad geometry), corrupt/incomplete GGUF via config-probe, or propagated probe UNKNOWN |

Malformed JSON syntax or wrong JSON types (for example {"ram":
{"total_mib": "bad"}} or {"block_count": "many"}) always return exit 2 with
a clear stderr message and no traceback. Valid JSON with missing key facts or
insufficient hardware returns exit 3; with --json, stdout carries the schema
v1 UNKNOWN object.

## JSON report schema v1 (config-oracle --json)

Top-level keys: schema_version (1), tool ("config-oracle"), verdict
(OK | WARN_TIGHT | OOM_RISK | UNKNOWN), exit_code, hardware, model, request,
budget, resolved_config (includes mmproj_host_weights), env, argv, commands
(bash, pwsh, cmd), decisions ([{flag, value, reason}]), warnings. model.path
and resolved_config.model_path always name the primary (first) shard;
model.input_path records the path passed to config-probe; model.shards lists
all shards.

## RDNA-Boosts-Launcher integration contract

The Launcher can skip config-probe entirely by reusing facts it already
collected and feeding them to the pure algorithm:

- Preferred split injection: --hw-json HW.json --model-json MODEL.json
- Or merged injection: --facts FACTS.json (or --facts - via stdin)
- Always pass --json for machine-readable schema v1 output and inspect the
  exit code first (0 recommendation; 1 invariant failure; 2 usage/type error;
  3 UNKNOWN).

HW.json shape (raw hardware object; {"hardware": {...}} is also accepted):
~~~json
{
  "os": "windows",
  "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
  "ram": {"total_mib": 131072, "available_mib": 98304},
  "gpus": [
    {"arch": "gfx1201", "vram_mib": 32624, "uma": false},
    {"arch": "gfx1201", "vram_mib": 32624, "uma": false}
  ]
}
~~~
MODEL.json shape: the model object from config-probe (raw object, or
{"model": {...}} wrapper; top-level "attachments" emitted by
config-probe --model-only --mmproj/--mtp/--dflash2 is preserved alongside
model.attachments). Required keys: architecture, block_count,
embedding_length, head_count_kv, key_length, value_length, is_moe,
dense_and_emb_bytes, expert_bytes, ple_bytes, per_layer_expert_bytes,
routed_quant_bytes, and path or shards. Optional keys default sensibly
(head_count, head_count_kv_per_layer, sliding_window,
sliding_window_pattern, full_attention_interval, expert_count,
expert_used_count, ssm_*, nextn_predict_layers, indexer_top_k,
dominant_routed_quant, shard_count, name, total_bytes, gguf_version).

Guarantee: when --hw-json + --model-json (or complete --facts) are supplied,
the algorithm core performs zero OS probing and zero GGUF/attachment file
reads or stat calls. It works even when config-oracle is copied to a directory
without config-probe and when model.path / --mtp / --dflash2 point to
fictional or nonexistent files (and produces identical output whether or not
an attachment path happens to exist on local disk). Formal config-probe
envelopes signal unknown state via "verdict": "UNKNOWN"; external callers may
also signal unknown facts via "status": "UNKNOWN" (case-insensitive) at the
envelope or inner object level, which always exits 3 without producing a
recommendation.

Subprocess example:
~~~python
import json
import subprocess

proc = subprocess.run(
    [
        "python3", "utilities/config-oracle/config-oracle",
        "--hw-json", hw_path, "--model-json", model_path,
        "--ctx", "32768", "--slots", "1", "--json",
    ],
    capture_output=True, text=True, check=False,
)
if proc.returncode == 0:
    report = json.loads(proc.stdout)
    launch_env = report["env"]
    launch_argv = report["argv"]
    budget = report["budget"]
    resolved = report["resolved_config"]
elif proc.returncode == 3:
    report = json.loads(proc.stdout)  # verdict == "UNKNOWN"
else:
    error_text = proc.stderr     # exit 2 usage/type error
~~~

## Library API

Both scripts are importable without third-party dependencies:

- config-probe: parse_gguf_model(path) -> model dict; detect_hardware(
  os_override, gpu_specs, ram_mib, ram_avail_mib, cpu_cores, cpu_threads,
  cpu_isa, hw_json_path=None) -> hardware dict; probe_attachment_mib(path) ->
  float or None; collect_facts(...) -> schema v1 envelope.
- config-oracle: recommend_config(model, hardware, request) -> report dict;
  validate_facts(hardware, model) -> (hardware, model) normalized tuple
  (also accepts a single merged facts dict); verify_invariants(report) ->
  list of violations; format_human_report(report) -> text.

~~~python
import importlib.machinery
import importlib.util

def load(path, name):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

probe = load("utilities/config-oracle/config-probe", "config_probe_mod")
oracle = load("utilities/config-oracle/config-oracle", "config_oracle_mod")

model = probe.parse_gguf_model("/models/MoE-Q4_K_M.gguf")
hw = probe.detect_hardware(
    os_override="windows",
    gpu_specs=["gfx1201:32624", "gfx1201:32624"],
    ram_mib=131072,
    cpu_cores=16,
    cpu_isa="avx2_fma",
)
report = oracle.recommend_config(model, hw, {"ctx": 32768, "slots": 1})
print(report["commands"]["pwsh"])
~~~

## Key policy summary (snapshot of the delivery's runtime semantics; re-verified at r741)

**Policy snapshot.**  The numbers above and below are a SNAPSHOT of the delivery's runtime
semantics as of release `v20-2836c22f3-r741` (the r735 policy the tool was written against,
re-verified against the r740 tree; the r741 polish added the GPU-arch/active-set fix and the
Q6_K/Q8_0 note below).  `utilities/` is not covered by a release gate -- if the delivery's
placement, WDDM, cache-floor or pool policy moves, re-check the constants here against the
tree before quoting a recommendation.

- Split mode: 1 GPU -> none; multi-GPU dense or multi-GPU MoE full_vram ->
  -sm tensor; 2+ GPU Windows moe_spill -> -sm layer; 2+ GPU Linux moe_spill ->
  -sm tensor. Heterogeneous arch/VRAM emits proportional -ts (llama-bench uses
  '/' inside one -ts group instead of ','). -sm layer placement matches r735
  (act_gpu_layers = block_count + 1 including output layer, upper_bound on
  normalized cumulative weights) for both static experts and cache shares.
- Device set: an integrated (UMA) device whose arch the delivery does not validate as a split rank
  (only gfx1151 is validated, `src/llama.cpp` `llama_igpu_arch_validated`) is NOT served by the
  per-arch HIP libraries on a box with discrete cards (`ggml_cuda_device_served` skips an unserved
  arch: measured `creating a Meta device for tensor parallelism from 3 devices` on a 3xR9700 +
  gfx1036 box).  config-probe reports it (true arch + `uma`), config-oracle keeps it in the
  reported hardware list and excludes it from the active set with a decision/warning; an
  all-integrated box keeps its only device.
- UMA / IGPU: when any ACTIVE device is UMA/IGPU (full UMA or mixed dGPU+gfx1151), r735 refuses
  host-side MoE expert offload (-cmoe/-ncmoe); models that fit stay full_vram and oversized MoE
  models degrade to OOM_RISK without emitting -cmoe/-ncmoe/--moe-cache-mib/-lme or MoE offload
  env vars.
- MoE spill: -cmoe only when host RAM clears spill + PLE + mmproj_host + 4096
  MiB and all per-device static/cache budgets hold; otherwise per-device-safe
  tail-placement -ncmoe N only when spill + PLE + mmproj_host <= available RAM;
  otherwise graceful OOM_RISK with host_ram_overflow=True (no -cmoe/-ncmoe/
  -lme/MOE_EXPERT_HEATMAP/MOE_CPU_MISS_POOL). Positive --moe-cache-mib enforces
  the r735 floor of >= 64 MiB per participating device; smaller positive values
  clamp to 0 (cache disabled) and count full offloaded bytes as host spill.
- -lme caps: Windows WDDM <= min(0.45*RAM, 0.50*RAM-13312,
  avail-mmproj_host-6144, spill) and hard <= 0.65*RAM; Linux <=
  min(0.70*(avail-mmproj_host), spill). When Windows WDDM cap < 1024 MiB,
  -lme is omitted and MOE_HOST_POOL_PIN=0 is emitted explicitly (omitting -lme
  alone would fall back to r735 default auto at 80% available RAM). When
  Windows WDDM cap >= 1024 MiB and spill < 1024 MiB, -lme is omitted and left
  to r735 default auto.
- MOE_CPU_MISS_POOL=auto only for moe_spill + all RDNA4 + avx2_fma/avx512 +
  >= 4 physical cores + spill >= 20% + dominant routed quant in
  {Q4_K, IQ3_S, IQ2_S}. Q6_K/Q8_0 are kept OFF by this tool's policy (the r735
  parity set above): note they ARE bit-identical on gfx1200/gfx1201 since r739
  (`ENVIRONMENT.md` §69) -- opt in with MOE_CPU_MISS_POOL=1 if you accept it.
- llama-bench target: only -m, -ngl, -fa, -sm, -ts ('/' groups), -ncmoe,
  -ctk/-ctv, -b/-ub, -t, -p/-n, --lazy-mode. -cmoe maps to
  -ncmoe <trunk layers>; cache/host caps map to env MOE_EXPERT_CACHE_MIB_TOTAL
  and MOE_HOST_POOL_MIB. Attachments are excluded with warnings.
- Draft attachments: --spec-draft-model PATH + --spec-type draft-mtp |
  draft-dflash2 (never --mtp/--dflash2); mutually exclusive.
- SWA/GDN: sliding_window applied only with a valid sliding_window_pattern
  list or muse-glimmer (3:1); otherwise conservative full-context KV with a
  warning. GDN conv state uses ssm.group_count channels.
- CMD safety: commands.cmd is left empty with a warning when any argv/env value
  contains %, !, double quote, CR/LF, or NUL; bash/pwsh remain available.

## Self-test

~~~bash
PYTHONDONTWRITEBYTECODE=1 python -B utilities/config-oracle/selftest.py
PYTHONDONTWRITEBYTECODE=1 python -B utilities/config-oracle/selftest.py --real-models
~~~

selftest.py generates temporary sparse GGUF v2/v3 fixtures with complete,
alignment-correct payload lengths (no committed binaries, zero network). It
runs 578 checks: the original suite plus dedicated split-architecture tests
config-probe standalone modes and UNKNOWN exit 3, config-probe |
config-oracle --facts - pipe parity, pure --hw-json + --model-json injection
with fictional model paths (and an isolated config-oracle copy with no
config-probe sibling), malformed fact type handling (RC=2 no traceback),
source-level physical isolation checks, and the r741 GPU-arch / active-device
regression group (rocminfo GPU-agent parsing, rocm-smi PCI map, APU UMA facts,
unvalidated-APU exclusion on a mixed box, gfx1151 retention).

