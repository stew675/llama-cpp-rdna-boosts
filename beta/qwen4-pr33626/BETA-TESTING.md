# `qwen4-pr33626` — tester's checklist

What this tests: **the Qwen4 model family as temporary block `0301`**, i.e. a build that can load a Qwen4 GGUF at
all.  Nothing here is a performance claim; the overlay adds upstream capability, it does not tune anything.

Everything below is run from a llama.cpp checkout with the patch applied and built; `<REPO>` is this delivery repo.

## 1. Apply

The patch is cut against the **r419** tree (`release.json.tree` = `d8332fad33…`).  It applies **only** on top of
that tree; after a release it must be re-cut.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout "$(jq -r .base <REPO>/release.json)"
bash <REPO>/scripts/apply-all.sh --include-beta .
```

`--include-beta` applies every `beta/*/*.patch` after the verified 19-block default set, one commit each, and then
prints the resulting tree — it must be `687f847924a6ea567880d453f2229f2da0c7a06f`.  Without the flag nothing in
`beta/` is applied and the checkout is the normal release tree.

## 2. Build

```bash
cmake -B build -DGGML_HIP=ON -DGGML_HIP_RCCL=1 -DGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## 3. The arms

**The pre-fix state is a load failure, so the first arm is the whole point.**

```bash
M=/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf   # resolve under /llm/models/

# (a) the release tip WITHOUT the patch (expected: it cannot load)
HIP_VISIBLE_DEVICES=0 build/bin/llama-cli -m "$M" -ngl 99 -ncmoe 40 -p x -n 4 --temp 0 --single-turn
#     expected: "error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"

# (b) WITH the patch, and the text arm run twice (expected: identical)
for i in 1 2; do
  HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 build/bin/llama-cli -m "$M" \
    -ngl 99 -ncmoe 40 -p "The capital of France is" -n 48 \
    --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/qwen4-$i.log 2>&1
  <REPO>/scripts/extract-generated.py /tmp/qwen4-$i.log
done
#     expected here: 226 chars sha=51c2fa2b7338, twice.  A different hash on other hardware/ROCm is fine --
#     what matters is the TWO RUNS AGREE and the run loads at all.

# (c) the MTP draft head
HIP_VISIBLE_DEVICES=0 build/bin/llama-cli -m "$M" -md /llm/models/Qwen4/35B-A3B/Q8_0/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  -ngl 99 -ncmoe 40 -p "The capital of France is" -n 48 --seed 42 --temp 0 --no-display-prompt --single-turn
#     expected: loads, generates, no assert

# (d) the chat template / parser (no GPU, no model needed)
build/bin/test-chat        # expected: "[chat] All tests passed!"
```

`-ncmoe 40` is what puts the routed experts in host memory so the 35B-A3B fits one 32 GB card; without it the load
fails on VRAM, which looks like a defect and is not one.

## 4. Neutrality — the arm that catches a regression in the other 99 % of models

The patch touches `llama-vocab.cpp`'s pre-type dispatch, the Qwen3-Coder chat parser, and the server's OAI field
parsing, all of which every model walks.  So run any **other** model on both builds:

```bash
# same seed, same prompt, both builds, and ROCBLAS_USE_HIPBLASLT=0 on both (a fresh-process comparison)
build/bin/llama-cli -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf -ngl 99 \
  -p "The capital of France is" -n 32 --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/neutral.log 2>&1
<REPO>/scripts/extract-generated.py /tmp/neutral.log
```

Expected: **byte-identical** text against the unpatched release build (here: 147 chars, `sha=b065f37593b3`).

## 5. The fault check

```bash
<REPO>/scripts/check-gpu-faults.sh --since "1 hour ago" --log /tmp/qwen4-1.log --log /tmp/neutral.log
```

Expected: `OK: no GPU faults detected`.

## Reporting back

Text hashes (`chars` + the 12-hex `sha`), the ROCm line, the device/split, whether the two greedy runs agreed, and
anything that looks like a defect — with the `-lv 4` log if a mechanism is in question (no `-lv` on any text arm:
it pollutes the stream the hash is taken from).
