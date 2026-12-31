# rdna3-residuals harness (R7b)

`baseline-census.sh` records, for one model pack on the box it runs on:

* the box/arch/served-device count, build id, release/tree, model path/size;
* the pinned prompt (`prompts/prose-rdna-boosts.txt`) sha256 and the pins
  (`HIP_VISIBLE_DEVICES`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`);
* the **greedy text anchor** (`-f prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`, q8_0 KV,
  `-b 2048 -ub 512`, no `-lv`) through `scripts/extract-generated.py`;
* a **mechanism census** arm (`-p "The capital of France is" -n 4 -lv 4` with `GGML_CUDA_MMB_LOG=1`,
  `GGML_CUDA_CONV_DEBUG=1`, `GGML_CUDA_Q4KW_CENSUS=1`, grep-listed to the known census lines);
* a short **llama-bench** baseline (`-p 512 -n 64 -r 2`), exclusive (never beside another benchmark).

Usage (per pack, per box):

```bash
archive/work/rdna3-residuals/harness/baseline-census.sh \
  --name "Qwen4 GSQ-RCO-IQ3_S" \
  --model "$HOME/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --extra "" --out results/r7b-baselines-<box>.txt
```

Model-specific extras used for the four packs:
* **Qwen4-35B-A3B GSQ-RCO-IQ3_S**: `""` (the scratch shard pair; the second shard is the shared PLE file).
* **Glimmer 1.5 30B UD-Q4_K_XL**: `""` (`/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`).
* **Flash-Next GSQ-IQ3_XXS**: halo `-ot per_layer_token_embd.*=CPU`; fingon
  `-ncmoe 48 -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on` (the r697 I9 load shape).
* **NemoChonk Nano-95B-A7B Preview MXFP4 / GSQ-RCO-IQ3_S**: halo `""` (GPU-resident); fingon
  `-ncmoe 40 --host-experts auto -lm dio` (`/llm/models/Qwen4/35B-A3B/MXFP4/...` or the halo path).

This harness lives in the campaign (not in `scripts/`, not in `patches/`).  At campaign close it moves with
the campaign archive; if it should become repo tooling, that is a maintainer decision.
