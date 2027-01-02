# Example reports and pipeline usage

Illustrative anonymized outputs generated verbatim by the current
config-oracle binary from synthetic schema-v1 facts:

    config-probe --model ...    (facts only, JSON)
    config-oracle --facts - ... (pure algorithm, report JSON or human text)

Both examples use 2x gfx1201 (32,624 MiB VRAM per card) hardware facts so the
outputs are reproducible without owning the hardware. Models and paths in
Examples 1 and 2 are illustrative fictional placeholders (replay parameters are
guarded by selftest.py). Note that --lazy-mode off is emitted only when a model
has Per-Layer Embeddings (ple_bytes > 0) and host RAM fits PLE + spill + 6144
MiB headroom (shown in Example 2; omitted in Example 1 where ple_bytes == 0).

## 1. Pipeline: dual-GPU MoE overflow on Windows WDDM (ple_bytes = 0)

The probe collects both facts from the second split shard (auto-expanding the
series and canonicalizing path to shard 1); the oracle consumes the merged
JSON from stdin. Synthetic per-layer input is explicitly even-split across all
30 layers (`per_layer_expert_bytes`: 30 x 3456 MiB = 103680 MiB).

~~~text
$ utilities/config-oracle/config-probe \
    --model /models/MoE-120B/MoE-120B-Q4_K_M-00002-of-00002.gguf \
    --os windows --gpu gfx1201:32624 --gpu gfx1201:32624 \
    --ram-mib 131072 --ram-avail-mib 98304 --cpu-cores 16 --cpu-threads 32 --cpu-isa avx2_fma \
  | utilities/config-oracle/config-oracle \
    --facts - --ctx 32768 --slots 1

config-oracle -- /models/MoE-120B/MoE-120B-Q4_K_M-00001-of-00002.gguf
verdict: WARN_TIGHT  fit_mode: moe_spill

Hardware:
  os: windows
  cpu: 16 physical cores / 32 threads (isa=avx2_fma)
  ram: 131072 MiB total, 98304 MiB available
  gpus (2): gfx1201 (32624 MiB), gfx1201 (32624 MiB)

Model:
  name: MoE-120B-Q4_K_M  arch: qwen3moe  shards: 2  is_moe: True
  geometry: layers=30  n_embd=4096  heads=32  kv_heads=4  k_dim=128  v_dim=128
  moe: experts=128  active=8  dominant_routed_quant=Q4_K
  tensors: dense+emb=4096.0 MiB  experts=103680.0 MiB  ple_host=0.0 MiB  total=107776.0 MiB

Memory budget (MiB):
  vram: total=65248.0  per_card_reserve=1280.0  usable=62688.0
  weights(vram_target)=107776.0  kv_cache=1020.0  recurrent_ssm=0.0  scratch=1792.0
  estimated_total=110588.0  headroom=-47900.0
  host_spill=59639.0 MiB  host_ram_avail=98304.0 MiB  recommended_lme=51 GiB  wddm_shared_risk=True

Decisions:
  -ctk / -ctv                  q8_0 / q8_0        -- KV cache 1020.0 MiB across 30 KV layers (ctx=32768, slots=1, kv_unified=false).
  -sm                          layer              -- Windows WDDM multi-GPU MoE spill: -sm layer is silicon-verified +27%..+43% over tensor on 2x R9700 Q4_K_M overflow.
  -cmoe / --moe-cache-mib      44041 MiB          -- Experts (103680.0 MiB: trunk 103680.0 + non-offloadable 0.0) exceed remaining VRAM (55780.0 MiB); -cmoe hosts all trunk experts with split-aware cache floor 138 MiB and static+cache 44041.0 <= WDDM expert budget (47413.0 MiB); spill 59639.0 MiB (58%).
  -lme                         51                 -- Windows WDDM conservative pinned host cap <= min(0.45*RAM=58982, 0.50*RAM-13312=52224, avail-6144=92160, spill=59639) MiB to prevent WDDM commit exhaustion / 51-85 GiB host-arena trap.
  MOE_EXPERT_HEATMAP           1                  -- Enable expert residency/miss telemetry during MoE spill.
  MOE_CPU_MISS_POOL            auto               -- Eligible RDNA4 MoE spill (quant=Q4_K in exact-parity set r728 #712, cpu_isa=avx2_fma, cores=16, spill=58% >= 20%): enables r731 #716 zero-overhead v7.1b pregate.
  -t                           8                  -- Reserves top physical cores for GPU IRQs (16 physical cores detected).
  -b / -ub                     4096 / 2048        -- Goal=balanced; compute scratch 1792.0 MiB.

Warnings:
  ! WDDM shared-memory risk: host spill (59639 MiB) approaches or exceeds conservative Windows WDDM cap (52224 MiB); -lme is capped to avoid commit exhaustion.

Runnable command (pwsh, target=server, ctx=32768, slots=1, goal=balanced):
  $env:MOE_EXPERT_HEATMAP = '1'; $env:MOE_CPU_MISS_POOL = 'auto'; llama-server.exe -m /models/MoE-120B/MoE-120B-Q4_K_M-00001-of-00002.gguf -c 32768 -np 1 -ngl 99 -fa 1 -sm layer -cmoe --moe-cache-mib 44041 -lme 51 -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 -t 8 --host 127.0.0.1 --port 8080
~~~

## 2. Pipeline: dual-GPU full-VRAM MoE with PLE on Linux (ple_bytes = 2048 MiB)

Synthetic per-layer input is explicitly even-split across all 10 layers
(`per_layer_expert_bytes`: 10 x 3456 MiB = 34560 MiB).

~~~text
$ utilities/config-oracle/config-probe \
    --model /models/MoE-35B-PLE/MoE-35B-PLE-Q4_K_M.gguf \
    --os linux --gpu gfx1201:32624,gfx1201:32624 \
    --ram-mib 131072 --ram-avail-mib 98304 --cpu-cores 16 --cpu-threads 32 --cpu-isa avx2_fma \
  | utilities/config-oracle/config-oracle \
    --facts - --ctx 32768 --slots 1 --shell bash

config-oracle -- /models/MoE-35B-PLE/MoE-35B-PLE-Q4_K_M.gguf
verdict: OK  fit_mode: full_vram

Hardware:
  os: linux
  cpu: 16 physical cores / 32 threads (isa=avx2_fma)
  ram: 131072 MiB total, 98304 MiB available
  gpus (2): gfx1201 (32624 MiB), gfx1201 (32624 MiB)

Model:
  name: MoE-35B-PLE-Q4_K_M  arch: qwen3moe  shards: 1  is_moe: True
  geometry: layers=10  n_embd=4096  heads=32  kv_heads=4  k_dim=128  v_dim=128
  moe: experts=128  active=8  dominant_routed_quant=Q4_K
  tensors: dense+emb=4096.0 MiB  experts=34560.0 MiB  ple_host=2048.0 MiB  total=40704.0 MiB

Memory budget (MiB):
  vram: total=65248.0  per_card_reserve=1024.0  usable=63200.0
  weights(vram_target)=38656.0  kv_cache=340.0  recurrent_ssm=0.0  scratch=3584.0
  estimated_total=42580.0  headroom=20620.0

Decisions:
  -ctk / -ctv                  q8_0 / q8_0        -- KV cache 340.0 MiB across 10 KV layers (ctx=32768, slots=1, kv_unified=false).
  -sm                          tensor             -- Multi-GPU MoE fits fully in VRAM: -sm tensor is silicon-verified +35%..+62.5% TG and 2.2x c=4 on 2x R9700.
  -t                           8                  -- Reserves top physical cores for GPU IRQs (16 physical cores detected).
  --lazy-mode                  off                -- PLE (2048.0 MiB) + spill (0.0 MiB) + 6144 MiB headroom fits in available host RAM (98304 MiB): disabling lazy-mode avoids cold page faults.
  -b / -ub                     4096 / 2048        -- Goal=balanced; compute scratch 3584.0 MiB.

Runnable command (bash, target=server, ctx=32768, slots=1, goal=balanced):
  llama-server -m /models/MoE-35B-PLE/MoE-35B-PLE-Q4_K_M.gguf -c 32768 -np 1 -ngl 99 -fa 1 -sm tensor -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048 -t 8 --lazy-mode off --host 127.0.0.1 --port 8080
~~~

## 3. Launcher-style pure JSON injection (no probe, no GGUF or attachment stat)

A launcher that already holds hardware and model facts skips config-probe:

~~~bash
$ utilities/config-oracle/config-oracle \
    --hw-json hw-profile.json --model-json model-facts.json \
    --ctx 32768 --slots 1 --json | head -n 6
{
  "schema_version": 1,
  "tool": "config-oracle",
  "verdict": "OK",
  "exit_code": 0,
  "hardware": {
~~~

The model-facts JSON and any --mmproj / --mtp / --dflash2 paths may name
fictional or remote paths; config-oracle never opens or stats them when
complete facts are injected (pass --mmproj-mib / --mtp-mib / --dflash2-mib or
facts/model-json attachments.*_mib for exact pre-probed attachment sizes).
Malformed JSON types return exit 2 with a clear stderr message; missing facts,
insufficient hardware, or verdict/status=UNKNOWN return exit 3 with a schema v1
UNKNOWN object on stdout (with --json).
