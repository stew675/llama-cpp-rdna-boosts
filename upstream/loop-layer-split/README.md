# upstream/loop-layer-split/ — the layer split must place a cache slot with the weights it reads

**GitHub issue:** [stew675/llama-cpp-rdna-boosts#420](https://github.com/stew675/llama-cpp-rdna-boosts/issues/420)
(diagnosed by @mjohanning99).  **Cut against upstream `81a22ceb7`.**  **In the delivery:** block `0012` (r427).

```
loop-layer-split/
└── UPSTREAM-PR-loop-layer-split.patch   sha256 c51071c308ca89392c9257d9a364317284e9d343cedc513745d0eb7c3c64c2c2
```

## What it is

`hparams.n_layer_all` is a **cache-slot** count.  A model whose architecture runs some layers more than once
gives every pass its own KV cache slot over **shared** weights, so it has more slots than weight layers:

| arch | mapping | slots vs weight layers |
|---|---|---|
| `llama_model_inkling2_loop` | `layer_phys(il)` — the core `[loop.start, loop.end)` repeats per pass | Inkling 2 Mini: 24 blocks, layers 6-17 run 3 times → **48 slots, 24 weight layers** |
| `llama_model_nanbeige` | `il % n_layer_phys` — every physical layer repeats | `n_layer_phys * n_loops` slots |
| `llama_model_metis16` | `il % n_layer_phys` — the virtual layers of later passes | `n_layer_phys * n_pass` slots |

`llama_model_base::load_tensors()` divided the **slots** over the devices, so on a two-card layer split the
first card received slots 0-23 (every weight layer, then the output layer) and the second only slots 24-47:
the repeated passes' KV/conv state, whose weights live on the first card.  One card then ran the whole model
and read the other's cache over the link.  Measured on gfx1201 x2 (Inkling-2-Mini Q8_0, q8_0 KV, llama-bench
`pp2048`/`tg128` at depth 0): **940 / 18.7 t/s against 1718 / 39.4 on ONE card**, and a 6.4 GiB compute buffer
that failed to allocate.  The same slot-space count also made `-ngl` and `tensor-split` divide 48 instead of 24
(`-ngl 13` read `offloaded 13/49`, and the offloaded set was the wrong layers).

The patch adds a hook that names the layer whose weights a slot uses:

```cpp
// src/llama-model.h, llama_model
virtual int layer_weights(int il) const { return il; }
int n_layer_weights() const;   // the placement units: the layers that carry weights
```

`load_tensors()` resolves one device per **placement unit** (the layers that carry weights, then the output
layer) and maps each cache slot onto the unit whose weights it reads; `-ngl`, `tensor-split` and the
`offloaded N/M` line count weight layers, and `llama_model_n_layer_weights()` reports the same count to
`common/fit.cpp` (`--fit`).  Every other architecture keeps `layer_weights(il) == il`, so its placement is
bit-for-bit what it was.

## Validation (on the delivery, which carries this change plus a kill switch)

- Placement: `-lv 5` prints one `layer N assigned to device D` line per placement unit and
  `slot N reads weights layer M on device D` per repeated slot; all 24 looped slots read their weights'
  device.  Model buffers 13861 + 12190 MiB (pre-fix 25581 + 469).
- The attention device: the pre-fix placement makes `resolve_fused_ops` print
  `layer N is assigned to device ROCm1 but Flash Attention is assigned to device ROCm0` and stand the FA down
  (1 warning); the fixed one prints none and reports `Flash Attention enabled`.
- Text: 1 device, 2 devices with the default split, and the same partition spelled `-ts 13,12` all read
  283 chars `1cf69424a03a` on `prompts/prose-rdna-boosts.txt` (2 repeats each, heat map pinned).
- Rate: 1580 / 35.5 t/s on the pair against 1718 / 39.4 on one card.  A layer split cannot make one sequence
  faster than one card (a serial chain plus a copy and a synchronize per boundary); the win is that any split
  behaves sensibly and that a file too big for one card fits two.
- Regression (2 GPUs, models with NO repeated layers, previous build vs this one): Qwen3.5-9B Q8_0 `-sm layer`
  and `-sm tensor` both `bd53993610fc`; Qwen3.6-35B-A3B UD-Q4_K_M `-sm tensor` `b68f9d767515` / `-sm layer`
  `227f7a044de0` on both builds.
- `scripts/gate-loop-layer-split.sh` (delivery gate 55) is the standing gate; it fails 6 checks on the pre-fix
  build.

## Not validated here

- **No `nanbeige` or `metis16` model was run.**  Their overrides are the same one-line mapping as
  `inkling2_loop`'s and share the loader path, and the tree compiles with them, but "the file loads and the
  slots land right" is a model-level claim that has no file on this box.  A PR should say so.
- **`-ncmoe`'s tail bound has the same class of defect and this patch does NOT carry it.**  In
  `llama_model_loader::create_tensor()` the `-ncmoe N` tail is `[hparams.n_layer() - N, hparams.n_layer())`,
  i.e. also in slot space, so on a 24-block loop model `-ncmoe 4` asks for `blk.44..47`, matches nothing, and
  hosts **nothing** — silently.  The delivery fixes it by recording the trunk's weight-layer count on the
  loader (which is delivery code: the host-expert plan is a delivery feature); an upstream PR would need its
  own arrangement for the same number, so it is left out rather than guessed at.
- `-sm tensor` is refused for `inkling2_loop` upstream (`llm_arch_supports_sm_tensor()`), so only the layer
  split reaches this code on that arch.

## Filing it

Re-create the branch from current upstream `master`, re-run the validation above there, and keep the
"Not validated here" section.  If a hunk is accepted upstream, drop it from the delivery at the next
regeneration.
