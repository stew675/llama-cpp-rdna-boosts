#!/usr/bin/env python3
"""measure.py -- the patch-restructure campaign's inventory generator (T2).

Everything T2's layer map is built on comes from this file, so it is a *measurement*, not an opinion:

  inventory.tsv   one row per file the delivery touches: status, the blocks that touch it,
                  the block that CREATED it (for `A`), and the layer assignment (from LAYERS below)
  symbols.tsv     one row per delivery symbol: class (FUNC/DEFINE/FIELD/ENV/OPTION/TYPE), the file that
                  defines it, the block that introduced it, and the layer that owns it
  summary.txt     the counts a reviewer checks the map against (files/layers/symbols)
  closure.txt     `check-block-closure.py`'s report on the current `patches/` (32 violations on r382; 49 was the
                  uncorrected figure -- see the checker's docstring, corrected 2026-11-29)

Assignment is rule-based (`LAYERS`) with explicit per-path overrides (`PATH_LAYER`) and per-block splits
(`BLOCK_SPLIT`) -- a file created by one block is that block's business; a file touched by several blocks is
assigned by its *content*, which is why the contended files carry an override and a note.

Usage:  ./measure.py [--tree ~/llama-r382-ref] [--patches DIR] [--out .] [--relocate]
        (defaults: the reference tree, this directory)

  `--relocate` follows a DEFINITION MOVE: a symbol's file -- and therefore its layer -- is taken from
  `--tree` when the file the patch records no longer defines it.  Without it the index is the r382
  measurement (the committed baseline); with it, a RESTRUCTURED tree can be measured before the re-cut.
  It writes `relocations.tsv` (symbol, was, now, block) so every move it followed is reviewable, and it
  never guesses: a symbol defined in more than one candidate file is reported as AMBIGUOUS and left alone.
  Measured on the T4 tree: 84 relocations, 0 ambiguous.
"""
import argparse, collections, os, re, subprocess, sys

# ----------------------------------------------------------------------------- the layer model
# F0..F7 as in FOUNDATIONS.md.  A file's `owner_layer` is the layer that OWNS it; `seam_layers` are the layers
# that legitimately touch it (they own no part of the file, only a seam line in it).
LAYERS = {
    "F0": "ggml core plumbing (iface slots, scheduler hooks, alloc/optimize params, shared defines)",
    "F1": "CUDA backend scaffolding (context/pool/slab/arena, graph optimize, one dispatcher extension point)",
    "F2": "quantize / dispatch API (type_src1, n_chunks, glu/swiglu, mmq/mmvq/mmvf signatures)",
    "F3": "kernel families (FA, GDN, MoE/MMB, norm, unary, ple-conv, expert cache, TQ, hc, ...)",
    "F4": "the fusion extension (arms only; one delivery TU + seam lines in upstream's fusion code)",
    "F5": "model / loader / graph / context (llama-*)",
    "F6": "runtime features (streamed KV, UTT/GTT store, server, speculator, CLI/args)",
    "F7": "docs + the env catalogues + generated tool docs",
}

# A block's *default* layer for content it creates (used when a file has no explicit override).  A block that
# splits across layers names its files individually -- see PATH_LAYER.
BLOCK_DEFAULT_LAYER = {
    "0000": "F1",   # foundation: band uniformity + Meta + split axes -> backend scaffolding
    "0001": "F1",   # hybrid HIP all-reduce (transport)
    "0002": "F5",   # adaptive MTP draft depth (model/graph/context + args)
    "0003": "F3",   # chunked GDN prefill
    "0004": "F3",   # BF16 KV + native BF16 tile FA (kernel families; F1/F2 halves overridden below)
    "0005": "F3",   # FA band / native quant K/V / kq mask / GQA-6 fold
    "0006": "F3",   # MMB
    "0007": "F3",   # k-quant boosts (the API half overridden to F2)
    "0008": "F3",   # fused kernels (the arm half overridden to F4)
    "0009": "F3",   # host-resident MoE (iface/scheduler/Meta halves overridden)
    "0010": "F1",   # slab + dispatcher + async (the dispatcher half overridden to F4)
    "0011": "F3",   # qwen4exp hyper-connection (model half overridden to F5)
    "0012": "F3",   # campaign remainder (a grab-bag: per-file overrides do the work)
    "0013": "F5",   # MTP draft vocabulary subset
    "0014": "F6",   # streamed KV
    "0015": "F3",   # UMA GTT expert store (the store engine; the F1/F6 halves overridden)
    "0016": "F6",   # server prompt admission
    "0017": "F3",   # TQ ternary
    "0300": "F0",   # relaxed-tensor split mode (temporary; F0/F1)
}

# ----------------------------------------------------------------------------- explicit assignments
# PATH_LAYER: an exact path -> (owner_layer, seam_layers, note).  `seam_layers` are the layers that touch a
# file they do not own (they contribute seam lines only).  PREFIX_LAYER: the same, by path prefix, FIRST MATCH
# WINS -- so a bucket must be listed before the bucket that contains it.
PATH_LAYER = {
    # ---- F0: ggml core plumbing ---------------------------------------------------------------
    "ggml/include/ggml.h":                        ("F0", "F1 F3 F5 F6", "iface/subtype slots, op enum, split axes"),
    "ggml/include/ggml-backend.h":                ("F0", "F1 F3 F6", "the delivery's iface slots + slab/dev hooks"),
    "ggml/include/ggml-alloc.h":                  ("F0", "F1", "alloc-dep registration surface"),
    "ggml/include/ggml-cuda.h":                   ("F1", "F0", "the CUDA backend's public header (declares F1 entry points)"),
    "ggml/include/ggml-rpc.h":                    ("F0", "", "rpc surface the transport reuses"),
    "ggml/src/ggml-backend-impl.h":               ("F0", "F1 F3", "backend-impl struct fields"),
    "ggml/src/ggml-backend.cpp":                  ("F0", "F1 F3 F6", "scheduler transport hooks; the copy-input seam"),
    "ggml/src/ggml-backend-meta.cpp":             ("F0", "F1 F3 F5 F6", "Meta split-state + per-device axis"),
    "ggml/src/ggml-alloc.c":                      ("F0", "", "alloc-dep / optimize params"),
    "ggml/src/ggml.c":                            ("F0", "F2 F3 F5", "op registration + graph-op hooks"),
    "ggml/CMakeLists.txt":                        ("F0", "", "the FA-quant instance contract lives here (GGML_CUDA_FA_QUANTS)"),
    "ggml/cmake/common.cmake":                    ("F0", "", "instance-list helper"),

    # ---- F1: CUDA backend scaffolding -----------------------------------------------------------
    "ggml/src/ggml-cuda/ggml-cuda.cu":            ("F1", "F2 F3 F4 F6", "the dispatcher host file: context/pool + op dispatch; arms are F4"),
    "ggml/src/ggml-cuda/common.cuh":              ("F1", "F2 F3", "delivery helpers: DPP-XOR reduce, typed loaders, band helpers"),
    "ggml/src/ggml-cuda/graph.cuh":               ("F1", "", "graph capture/replay"),
    "ggml/src/ggml-cuda/ggml-cuda-arena.cu":      ("F1", "", "arena accounting"),
    "ggml/src/ggml-cuda/ggml-cuda-arena.cuh":     ("F1", "", ""),
    "ggml/src/ggml-cuda/ggml-cuda-slab.cu":       ("F1", "F3", "slab: the staging foundation every family calls down into"),
    "ggml/src/ggml-cuda/fusion-predicates.cuh":  ("F2", "F3", "shared host-side graph-shape predicates: read by the|dispatch TUs, asked by the family TUs (T4)"),
    "ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu": ("F1", "", "VMM region/pool"),
    "ggml/src/ggml-cuda/ggml-cuda-vmm-region.h":  ("F1", "", ""),
    "ggml/src/ggml-cuda/ggml-cuda-vmm.h":         ("F1", "", ""),
    "ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu":  ("F1", "F3", "the h2d-gbps + cache hook surface"),
    "ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cuh": ("F1", "F3", ""),
    "ggml/src/ggml-cuda/kv-pool.cu":              ("F1", "", "the per-context KV/arena pool"),
    "ggml/src/ggml-cuda/kv-pool.cuh":             ("F1", "", ""),
    "ggml/src/ggml-cuda/allreduce-hip.cu":        ("F1", "", "the hybrid all-reduce (transport)"),
    "ggml/src/ggml-cuda/allreduce.cu":            ("F1", "", "upstream's AR file: the delivery's arm selection lives here"),
    "ggml/src/ggml-cuda/allreduce.cuh":           ("F1", "", ""),
    "ggml/src/ggml-cuda/cpy-batch.cu":            ("F1", "", "batched copy"),
    "ggml/src/ggml-cuda/cpy-batch.cuh":           ("F1", "", ""),
    "ggml/src/ggml-cuda/cpy.cu":                  ("F1", "", "copy kernels (duplication/park moves)"),
    "ggml/src/ggml-cuda/cpy.cuh":                 ("F1", "", ""),
    "ggml/src/ggml-cuda/fwht.cu":                 ("F1", "", "the copy-engine AR quantizer's transform"),
    "ggml/src/ggml-cuda/fwht.cuh":                ("F1", "", ""),
    "ggml/src/ggml-cuda/wddm-mem.cu":             ("F1", "", "Windows memory accounting"),
    "ggml/src/ggml-cuda/CMakeLists.txt":          ("F1", "", "the instance-source lists"),
    "ggml/src/ggml-hip/CMakeLists.txt":           ("F1", "", ""),

    # ---- F2: quantize / dispatch API -------------------------------------------------------------
    "ggml/src/ggml-cuda/quantize.cu":             ("F2", "F3", "type_src1 / n_chunks / glu-swish quantizers"),
    "ggml/src/ggml-cuda/quantize.cuh":            ("F2", "F3", ""),
    "ggml/src/ggml-cuda/mmq.cuh":                 ("F2", "F3", "signatures + the q8_1/bf16 src1 contract"),
    "ggml/src/ggml-cuda/mmvq.cuh":                ("F2", "F3", ""),
    "ggml/src/ggml-cuda/mmvf.cuh":                ("F2", "F3", ""),
    "ggml/src/ggml-cuda/mmq.cu":                  ("F2", "F3 F4", "dispatch host half"),
    "ggml/src/ggml-cuda/mmvq.cu":                 ("F2", "F3 F4", ""),
    "ggml/src/ggml-cuda/mmvf.cu":                 ("F2", "F3 F4", ""),
    "ggml/src/ggml-cuda/mmf.cu":                  ("F2", "F3", "the mul_mat_f dispatch"),
    "ggml/src/ggml-cuda/mmf.cuh":                 ("F2", "", ""),
    "ggml/src/ggml-cuda/mmid.cu":                 ("F2", "F3", "the mul_mat_id dispatch (the MUL_MAT_ID oracle's target)"),
    "ggml/src/ggml-cuda/mmid.cuh":                ("F2", "", ""),
    "ggml/src/ggml-cuda/mmq-load-tiles.cuh":      ("F2", "", "the k-quant tile-loading contract"),
    "ggml/src/ggml-cuda/mmq-vec-dot.cuh":         ("F2", "", "the k-quant vec-dot contract"),
    "ggml/src/ggml-cuda/vecdotq.cuh":             ("F2", "", "the vec-dot contract"),
    "ggml/src/ggml-cuda/dequantize.cuh":          ("F2", "", "the dequantise rows (MUL_MAT/GET_ROWS/src1)"),
    "ggml/src/ggml-cuda/mmvq-rdna.cuh":           ("F2", "", "the MODEL SEAM (RDNA policy, returns 0)"),
    "ggml/src/ggml-cuda/mmvq-rdna-params.cuh":    ("F2", "", ""),
    "ggml/src/ggml-cuda/mmvq-vecdot.cuh":         ("F2", "", ""),
    "ggml/src/ggml-cuda/mmvq-wmma.cu":            ("F2", "F3", "the opt-in MMVQ WMMA arm"),
    "ggml/src/ggml-cuda/mmvq-wmma.cuh":           ("F2", "", ""),
    "ggml/src/ggml-cuda/mmf32.cu":                ("F2", "F3", "the F32 GEMM that claims hipBLASLt's shapes"),
    "ggml/src/ggml-cuda/mmf32.cuh":               ("F2", "", ""),

    # ---- F3: kernel families ---------------------------------------------------------------------
    "ggml/src/ggml-cuda/fattn-qsa.cu":            ("F3", "", "the QSA attention family"),
    "ggml/src/ggml-cuda/fattn-qsa.cuh":           ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-qsa3.cu":           ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-rdna.cuh":          ("F3", "", "the RDNA tile/mma policy header"),
    "ggml/src/ggml-cuda/fattn-tile-gqa6-fold.cuh":("F3", "", "the padded GQA-6 fold (block 05)"),
    "ggml/src/ggml-cuda/fattn.cu":                ("F3", "", "the FA dispatch/kernels the delivery widens"),
    "ggml/src/ggml-cuda/fattn.cuh":               ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-common.cuh":        ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-mma-f16.cuh":       ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-tile.cu":           ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-tile.cuh":          ("F3", "", ""),
    "ggml/src/ggml-cuda/fattn-vec.cuh":           ("F3", "", ""),
    "ggml/src/ggml-cuda/gated_delta_net.cu":      ("F3", "", "the GDN family"),
    "ggml/src/ggml-cuda/gated_delta_net.cuh":     ("F3", "", ""),
    "ggml/src/ggml-cuda/gated_delta_net_chunked.cu":      ("F3", "", "GDN chunked prefill"),
    "ggml/src/ggml-cuda/gated_delta_net_chunked.cuh":     ("F3", "", ""),
    "ggml/src/ggml-cuda/gated_delta_net_chunked_bf16.cu": ("F3", "", ""),
    "ggml/src/ggml-cuda/gated_delta_net_chunked_bf16_gfx11.cu": ("F3", "", ""),
    "ggml/src/ggml-cuda/gdn-conv.cu":             ("F3", "", "GDN conv (with the vendored radiance kernels)"),
    "ggml/src/ggml-cuda/gdn-conv.cuh":            ("F3", "", ""),
    "ggml/src/ggml-cuda/gdn-conv-store.cu":       ("F3", "", ""),
    "ggml/src/ggml-cuda/gdn-conv-store.cuh":      ("F3", "", ""),
    "ggml/src/ggml-cuda/mmb.cu":                  ("F3", "F2", "the MMB quantized prefill GEMM family"),
    "ggml/src/ggml-cuda/mmb.cuh":                 ("F3", "", ""),
    "ggml/src/ggml-cuda/mmvq-moe.cu":             ("F3", "", "the routed decode family"),
    "ggml/src/ggml-cuda/mmvq-moe.cuh":            ("F3", "", ""),
    "ggml/src/ggml-cuda/mmvq-ksplit-body.inc":    ("F3", "", "the GDN ksplit epilogue body"),
    "ggml/src/ggml-cuda/moe-expert-cache.cu":     ("F3", "F1 F6", "the expert-cache engine (host-resident MoE)"),
    "ggml/src/ggml-cuda/moe-expert-cache.h":      ("F3", "", ""),
    "ggml/src/ggml-cuda/moe-weighted-reduction.cu":  ("F3", "", "the MoE weighted reduction + its fold"),
    "ggml/src/ggml-cuda/moe-weighted-reduction.cuh": ("F3", "", ""),
    "ggml/src/ggml-cuda/gtt-expert-store.cu":     ("F3", "F1 F6", "the UMA GTT store/arena"),
    "ggml/src/ggml-cuda/gtt-expert-store.cuh":    ("F3", "", ""),
    "ggml/src/ggml-cuda/topk-moe.cu":             ("F3", "", "top-k MoE routing"),
    "ggml/src/ggml-cuda/topk-moe.cuh":            ("F3", "", ""),
    "ggml/src/ggml-cuda/top-k.cu":                ("F3", "", ""),
    "ggml/src/ggml-cuda/norm.cu":                 ("F3", "", ""),
    "ggml/src/ggml-cuda/norm.cuh":                ("F3", "", ""),
    "ggml/src/ggml-cuda/norm-gated.cu":           ("F3", "", ""),
    "ggml/src/ggml-cuda/norm-gated.cuh":          ("F3", "", ""),
    "ggml/src/ggml-cuda/unary.cu":                ("F3", "", ""),
    "ggml/src/ggml-cuda/unary.cuh":               ("F3", "", ""),
    "ggml/src/ggml-cuda/ple-conv.cu":             ("F3", "", ""),
    "ggml/src/ggml-cuda/ple-conv.cuh":            ("F3", "", ""),
    "ggml/src/ggml-cuda/set-rows.cu":             ("F3", "", ""),
    "ggml/src/ggml-cuda/set-rows.cuh":            ("F3", "", ""),
    "ggml/src/ggml-cuda/getrows.cu":              ("F3", "", ""),
    "ggml/src/ggml-cuda/argsort.cu":              ("F3", "", ""),
    "ggml/src/ggml-cuda/concat.cu":               ("F3", "F4", "the concat reorder's GDN epilogue branch is a fusion (F4)"),
    "ggml/src/ggml-cuda/convert.cu":              ("F3", "", ""),
    "ggml/src/ggml-cuda/rope.cu":                 ("F3", "", ""),
    "ggml/src/ggml-cuda/rope.cuh":                ("F3", "", ""),
    "ggml/src/ggml-cuda/ssm-scan.cu":             ("F3", "", ""),
    "ggml/src/ggml-cuda/ssm-scan.cuh":            ("F3", "", ""),
    "ggml/src/ggml-cuda/tq.cu":                   ("F3", "F2", "TQ1_0/TQ2_0 ternary + its fusor"),
    "ggml/src/ggml-cuda/tq.cuh":                  ("F3", "", ""),
    "ggml/src/ggml-cuda/hyperconn.cu":            ("F3", "", "qwen4exp hyper-connection kernels"),
    "ggml/src/ggml-cuda/hyperconn.cuh":           ("F3", "", ""),
    "ggml/src/ggml-cuda/hc-mix.cu":               ("F3", "", ""),
    "ggml/src/ggml-cuda/hc-mix.cuh":              ("F3", "", ""),
    "ggml/src/ggml-cuda/dsv4-hc.cu":              ("F3", "", ""),
    "ggml/src/ggml-cuda/lightning-indexer.cu":    ("F3", "", "the lightning indexer family"),
    "ggml/src/ggml-cuda/indexer-score.cu":        ("F3", "", ""),
    "ggml/src/ggml-cuda/indexer-score.cuh":       ("F3", "", ""),
    "ggml/src/ggml-cuda/indexer-topk.cu":         ("F3", "", ""),
    "ggml/src/ggml-cuda/indexer-topk.cuh":        ("F3", "", ""),
    "ggml/src/ggml-moe-weighted-reduction.h":     ("F3", "", "the MoE weighted-reduction contract"),

    # ---- F4: the fusion extension ----------------------------------------------------------------
    "ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu":   ("F4", "F1 F3", "the ordering TU (decision D-A: the arms live with their families, not here)"),
    "ggml/src/ggml-cuda/ggml-cuda-try-fuse.cuh":  ("F4", "", ""),
    "ggml/src/ggml-cuda/fusion.cu":               ("F4", "F1 F3", "NOT in the r382 tree: the r383 base moves upstream's dispatcher here -- the T3 target for the two anchors"),

    # ---- F5: model / loader / graph / context -----------------------------------------------------
    "src/llama-context.cpp":                      ("F5", "F0 F1 F3 F6", "the most contended source file (11 blocks)"),
    "src/llama-context.h":                        ("F5", "F0 F1 F3 F6", ""),
    "src/llama-model.cpp":                        ("F5", "F1 F3 F6", ""),
    "src/llama-model.h":                          ("F5", "F1 F3 F6", ""),
    "src/llama-model-loader.cpp":                 ("F5", "F0 F6", ""),
    "src/llama-model-loader.h":                   ("F5", "F0 F6", ""),
    "src/llama-graph.cpp":                        ("F5", "F1 F3 F4 F6", ""),
    "src/llama-graph.h":                          ("F5", "F1 F3 F4 F6", ""),
    "src/llama-cparams.h":                        ("F5", "F6", ""),
    "src/llama-ext.h":                            ("F5", "", ""),
    "src/llama-kv-cache.cpp":                     ("F5", "F1 F6", ""),
    "src/llama-kv-cache.h":                       ("F5", "F1 F6", ""),
    "src/llama-kv-cache-dsv4.cpp":                ("F5", "", ""),
    "src/llama-kv-cache-iswa.cpp":                ("F5", "", ""),
    "src/llama-kv-cache-iswa.h":                  ("F5", "", ""),
    "src/llama-kv-cells.h":                       ("F5", "", ""),
    "src/llama-hparams.h":                        ("F5", "", ""),
    "src/llama-memory.cpp":                       ("F5", "F6", ""),
    "src/llama-memory.h":                         ("F5", "F6", ""),
    "src/llama-memory-hybrid.cpp":                ("F5", "F6", ""),
    "src/llama-memory-hybrid.h":                  ("F5", "F6", ""),
    "src/llama-memory-hybrid-idx.cpp":            ("F5", "", ""),
    "src/llama-memory-hybrid-idx.h":              ("F5", "", ""),
    "src/llama-memory-hybrid-iswa.cpp":           ("F5", "", ""),
    "src/llama-memory-hybrid-iswa.h":             ("F5", "", ""),
    "src/llama-memory-recurrent.cpp":             ("F5", "F6", ""),
    "src/llama-memory-recurrent.h":               ("F5", "F6", ""),
    "src/llama-arch.cpp":                         ("F5", "", ""),
    "src/llama-arch.h":                           ("F5", "", ""),
    "src/llama-vocab.cpp":                        ("F5", "", ""),
    "src/llama-sampler.cpp":                      ("F5", "F6", ""),
    "src/llama-impl.h":                           ("F5", "", ""),
    "src/llama-batch.cpp":                        ("F5", "", ""),
    "src/llama-batch.h":                          ("F5", "", ""),
    "src/llama-grammar.cpp":                      ("F5", "", ""),
    "src/llama-quant.cpp":                        ("F5", "", ""),
    "src/llama.cpp":                              ("F5", "", ""),
    "src/CMakeLists.txt":                         ("F5", "", ""),
    "src/llama-lazy-reader.cpp":                  ("F5", "", "the lazy loader (block 11)"),
    "src/llama-lazy-reader.h":                    ("F5", "", ""),
    "src/llama-moe-cache.cpp":                    ("F3", "F5", "the llama-side half of the expert cache (F3 owns the engine)"),
    # ---- the seam TUs the restructure created (T5/T7).  They did not exist when the r382 map was measured, so
    # they are listed here explicitly: their LAYER comes from what they contain, not from their path.
    "src/llama-kv-region.cpp":                    ("F6", "F5 F1", "streamed KV: the region provider + window + attendance pool (block 14's body)"),
    "src/llama-kv-region.h":                      ("F6", "F5", "the cache-side provider interface"),
    "src/llama-kv-mask.cpp":                      ("F3", "F5 F6", "the derived kq mask: block 05's attention-shape work"),
    "src/llama-kv-park.cpp":                      ("F5", "F6", "sequence parking: the cache's own mechanism (the server POLICY is F6)"),
    "src/llama-expert-tier.cpp":                  ("F6", "F5", "the host-expert tier's loader side: the -lme placement + its census"),
    "src/llama-expert-gtt.cpp":                   ("F6", "F5 F3", "the UMA GTT expert store's loader side"),
    "src/llama-loader-mlock.cpp":                 ("F1", "F5", "`lazy_read::mlock_ranges`: the --load-mode pin, a load/transport concern"),
    "src/llama-context-seams.cpp":                ("F5", "F1", "the second scheduler + the verify width"),
    "src/llama-context-mask.cpp":                 ("F3", "F5", "which caches the derived kq mask reads"),
    "src/llama-state-pipe.cpp":                   ("F5", "F1", "the staged state transport (upstream's state_* keep their definitions)"),
    "include/llama.h":                            ("F5", "F0 F6", "the public API: additive fields only"),

    # ---- F6: runtime features --------------------------------------------------------------------
    "common/arg.cpp":                             ("F6", "", "every delivery option is ONE add_opt() line here"),
    "common/common.cpp":                          ("F6", "", "fit advisories + option plumbing"),
    "common/common.h":                            ("F6", "", ""),
    "common/speculative.cpp":                     ("F6", "", "the speculator"),
    "common/speculative.h":                       ("F6", "", ""),
    "common/speculative-adaptive.h":              ("F6", "", ""),
    "common/draft-reserve.cpp":                   ("F6", "", "the draft-reserve split"),
    "common/draft-reserve.h":                     ("F6", "", ""),
    "common/fit.cpp":                             ("F6", "", "the fit-params advisories"),
    "common/fit.h":                               ("F6", "", ""),
    "common/sampling.cpp":                        ("F6", "", "the fast top-k sampler"),
    "common/CMakeLists.txt":                      ("F6", "", ""),
    "tools/server/server-context.cpp":            ("F6", "", "admission / KV full stop / parking"),
    "tools/server/server-slot-sched.cpp":         ("F6", "", ""),
    "tools/server/server-slot-sched.h":           ("F6", "", ""),
    "tools/server/server-queue.cpp":              ("F6", "", ""),
    "tools/server/server-queue.h":                ("F6", "", ""),
    "tools/server/server-common.cpp":             ("F6", "", ""),
    "tools/server/server-common.h":               ("F6", "", ""),
    "tools/server/tests/unit/test_kv_keep_only_active.py": ("F6", "", "the server's own test"),
    "tools/llama-bench/llama-bench.cpp":          ("F6", "", "the delivery's bench columns"),
    "tools/cli/cli.cpp":                          ("F6", "", ""),

    # ---- F7: docs + generated docs ----------------------------------------------------------------
    "tools/cli/README.md":                        ("F7", "F6", "GENERATED from common/arg.cpp (llama-gen-docs)"),
    "tools/completion/README.md":                 ("F7", "F6", "GENERATED"),
    "tools/server/README.md":                     ("F7", "F6", "GENERATED"),
    "docs/build.md":                              ("F7", "", ""),
    "docs/multi-gpu.md":                          ("F7", "", ""),
    "docs/speculative.md":                        ("F7", "", ""),
    "ENVIRONMENT.md":                             ("F7", "", ""),
    "DIAGNOSTIC.md":                              ("F7", "", ""),

    # ---- the gate instruments (a test belongs to the layer of the code it gates) ------------------
    "tests/CMakeLists.txt":                       ("F0", "", "build glue: each target is assigned with the layer it gates"),
    "tests/test-backend-ops.cpp":                 ("F3", "F2", "the FA / MUL_MAT_ID oracle (ACCEPTANCE arm 9)"),
    "tests/test-logits-width-probe.cpp":          ("F3", "", "the width-purity oracle (ACCEPTANCE arm 8)"),
    "tests/test-recurrent-state-depth.cpp":       ("F3", "", "the GDN state-depth oracle"),
    "tests/test-fusion-gate-beta-multiseq.cpp":   ("F4", "", "the beta-chain fusion gate (F4's own)"),
    "tests/test-fp8.cpp":                         ("F2", "", "the fp8 conversion surface"),
    "tests/test-alloc.cpp":                       ("F0", "", "alloc-dep / GLU-inplace oracle"),
    "tests/test-backend-meta-plan.cpp":           ("F0", "", "Meta split-state plan oracle"),
    "tests/test-backend-tensor.cpp":              ("F0", "", "the backend tensor/iface surface"),
    "tests/test-arg-parser.cpp":                  ("F6", "", "the option surface (every delivery option parses)"),
    "tests/test-kv-cache.cpp":                    ("F5", "", ""),
    "tests/test-lazy-reader.cpp":                 ("F5", "", ""),
    "tests/test-llama-archs.cpp":                 ("F5", "", ""),
    "tests/test-mtp-draft-vocab.cpp":             ("F5", "", ""),
    "tests/test-spec-type-exclusion.cpp":         ("F6", "", ""),
    "tests/test-speculative-adaptive.cpp":        ("F6", "", ""),
}
PREFIX_LAYER = [
    # FIRST MATCH WINS: the specific buckets come before the broad ones.
    ("ggml/src/ggml-cuda/template-instances/", ("F3", "", "FA/MMQ/MMF instantiations: instances, not families")),
    ("ggml/src/ggml-cuda/vendors/",            ("F1", "", "vendor shims")),
    ("ggml/src/ggml-cuda/",                    ("F3", "F1 F2", "unlisted CUDA TU -> a kernel family unless mapped above")),
    ("ggml/src/ggml-cpu/",                     ("F1", "", "the CPU wins of block 12 (helpers, no CUDA)")),
    ("ggml/src/ggml-cann/",                    ("F0", "", "cross-backend consistency of the new iface slots")),
    ("ggml/src/ggml-sycl/",                    ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-vulkan/",                  ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-metal/",                   ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-opencl/",                  ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-musa/",                    ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-webgpu/",                  ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-blas/",                    ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-et/",                      ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-hexagon/",                 ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-openvino/",                ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-rpc/",                     ("F0", "F1", "the rpc backend's stage hooks")),
    ("ggml/src/ggml-virtgpu/",                 ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-zdnn/",                    ("F0", "", "cross-backend consistency")),
    ("ggml/src/ggml-zendnn/",                  ("F0", "", "cross-backend consistency")),
    ("ggml/",                                  ("F0", "", "ggml core")),
    ("src/models/",                            ("F5", "F3 F4 F6", "per-arch model files (qwen4exp and friends)")),
    ("src/",                                   ("F5", "F6", "")),
    ("common/",                                ("F6", "", "")),
    ("include/",                               ("F5", "F0 F6", "")),
    ("tools/",                                 ("F6", "", "")),
    ("tests/",                                 ("F5", "", "")),
    ("examples/",                              ("F6", "", "the speculative example the delivery repoints")),
    ("docs/",                                  ("F7", "", "")),
]

# ----------------------------------------------------------------------------- patch parsing
TOKEN_PRE = re.compile(r'[A-Za-z_]\w{3,}')
DEF_RE = re.compile(
    r'^(?:static\s+|inline\s+|constexpr\s+|extern\s+|__device__\s+|__host__\s+|__global__\s+|'
    r'__forceinline__\s+)*[A-Za-z_][\w:<>,\s\*&]*?\b([A-Za-z_]\w{4,})\s*\([^;]*\)\s*[{;]')
DEFINE_RE = re.compile(r'^\s*#\s*define\s+([A-Za-z_]\w{4,})')
FIELD_RE = re.compile(r'^\s*(?:[A-Za-z_][\w:<>,\*&\s]*?)\b([A-Za-z_]\w{3,})\s*(?:\[[^\]]*\])?\s*(?:=[^;]*)?;')
ENV_RE = re.compile(r'(?:getenv|GGML_ENV_STR|GGML_ENV_I32)\s*\(\s*"([A-Za-z_]\w{3,})"')
OPT_RE = re.compile(r'"(--[a-z0-9][a-z0-9-]{2,})"')
PLATFORM_NOISE = {"WIN32_LEAN_AND_MEAN", "NOMINMAX", "GGML_COMMON_IMPL_CPP"}
NOT_DELIVERY = {"size_t", "uint32_t", "uint64_t", "int32_t", "int64_t", "int8_t", "uint8_t", "int16_t",
                "uint16_t", "bool", "char", "float", "double", "void", "unsigned", "signed", "long", "short",
                "auto", "const", "static", "inline", "struct", "class", "union", "enum", "namespace",
                "template", "typename", "constexpr", "nullptr_t", "ptrdiff_t", "ssize_t"}


ORDER_OF = {"F0": 0, "F1": 1, "F2": 2, "F3": 3, "F4": 4, "F5": 5, "F6": 6, "F7": 7}


def load_rules(path):
    rules = []
    if not os.path.exists(path):
        return rules
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if f[0] == "file":
            continue
        while len(f) < 5:
            f.append("")
        path_pat, blocks, rx, layer, note = f[:5]
        try:
            compiled = re.compile(rx) if rx not in (".", "") else None
        except re.error as e:
            print(f"measure.py: bad regex {rx!r}: {e}", file=sys.stderr)
            raise SystemExit(2)
        rules.append((path_pat, blocks, compiled, rx, layer, note))
    return rules


def rule_layer(rules, path, block, name):
    """first matching rule wins; the fallback is the file's own layer"""
    for path_pat, blocks, compiled, rx, layer, note in rules:
        if path_pat != "*":
            if path_pat.endswith("/"):
                if not path.startswith(path_pat):
                    continue
            elif path_pat != path:
                continue
        if blocks != "*" and block not in blocks.split(","):
            continue
        if compiled is not None and not compiled.search(name):
            continue
        return layer, (rx if rx not in (".", "") else "*")
    return None, None


def parse_patch(path):
    block = os.path.basename(path)[:4]
    txt = open(path, encoding="utf-8", errors="replace").read()
    parts = re.split(r'^diff --git a/(\S+) b/(\S+)\s*$', txt, flags=re.M)
    out = []
    for i in range(1, len(parts), 3):
        bpath, body = parts[i + 1], parts[i + 2]
        is_new = "new file mode" in body[:400]
        added = [l[1:] for l in body.split("\n") if l.startswith("+") and not l.startswith("+++")]
        out.append((bpath, is_new, added))
    return block, out


def layer_for(path):
    if path in PATH_LAYER:
        return PATH_LAYER[path]
    for pref, val in PREFIX_LAYER:
        if path.startswith(pref):
            return val
    return ("?", "", "UNASSIGNED")


def _defines(tree, path, name, cls):
    """Does `path` (in `tree`) DEFINE `name`?  A prototype (`;`) is not a definition; a body (`{`) is."""
    full = os.path.join(tree, path)
    try:
        lines = open(full, encoding="utf-8", errors="replace").read().split("\n")
    except OSError:
        return False
    for i, l in enumerate(lines):
        if cls == "DEFINE":
            m = DEFINE_RE.match(l)
            if m and m.group(1) == name:
                return True
            continue
        m = DEF_RE.match(l)
        if not m or m.group(1) != name:
            continue
        if l.rstrip().endswith("{"):
            return True
        nxt = next((x for x in lines[i + 1:i + 4] if x.strip()), "")
        if nxt.lstrip().startswith("{"):
            return True
    return False


def relocate(tree, symbols, owned):
    """Follow a DEFINITION MOVE: the patch records where a symbol was *authored*, the tree is the authority on where
    it is now.  Only a symbol whose recorded file no longer defines it is relocated, and only when exactly one file
    in the tree does -- anything ambiguous is left alone and reported.  Returns [(name, was, now, cls, block)]).
    """
    # one pass: which files define anything at all (contents are read once, ~600 files)
    cand = []
    for root in ("ggml/src", "src"):
        for dirpath, _dirs, files in os.walk(os.path.join(tree, root)):
            for fn in files:
                if fn.endswith((".cu", ".cuh", ".h", ".cpp")):
                    cand.append(os.path.relpath(os.path.join(dirpath, fn), tree))
    cand.sort()
    out, ambiguous = [], []
    for nm, (cls, path, block) in list(symbols.items()):
        if _defines(tree, path, nm, cls):
            continue
        hits = [c for c in cand if c != path and _defines(tree, c, nm, cls)]
        if len(hits) == 1:
            out.append((nm, path, hits[0], cls, block))
            symbols[nm] = (cls, hits[0], block)
        elif hits:
            ambiguous.append((nm, path, hits))
    return out, ambiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.expanduser("~/llama-r382-ref"))
    ap.add_argument("--patches", default=None)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--relocate", action="store_true",
                    help="follow a DEFINITION MOVE: take a symbol's file (and so its layer) from the tree\n                         when the patch-recorded file no longer defines it.  Off by default, because the\n                         committed index is the r382 measurement; use it on a restructured tree.",
                    default=False)
    a = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    patches = a.patches or os.path.join(repo, "patches")

    # ---- files + the blocks that touch them (from the reference chain) -----------------
    fb = collections.defaultdict(set)
    status = {}
    for line in os.popen(f'git -C {a.tree} diff --name-status 919794500..HEAD').read().split("\n"):
        if not line.strip():
            continue
        f = line.split("\t")
        st = f[0][0]
        path = f[2] if st == "R" else f[1]
        status[path] = st
    # block attribution: one `git show --name-only` per block commit (19 calls, ~1 s)
    shas = os.popen(f'git -C {a.tree} rev-list --reverse 919794500..HEAD').read().split()
    for sha in shas:
        subj = os.popen(f'git -C {a.tree} log -1 --format=%s {sha}').read().strip()
        m = re.match(r'rdna-boosts: block ([0-9A-Za-z]+):', subj)
        blk = m.group(1) if m else "?"
        for path in os.popen(f'git -C {a.tree} show --name-only --format= {sha}').read().split("\n"):
            if path.strip():
                fb[path.strip()].add(blk)

    # ---- the symbol index (from the patches, so the *defining block* is exact) --------
    upstream_names = set()
    files = sorted(__import__("glob").glob(os.path.join(patches, "0*.patch")))
    for f in files:
        for line in open(f, encoding="utf-8", errors="replace"):
            if line.startswith(" ") and not line.startswith("+++ "):
                upstream_names.update(TOKEN_PRE.findall(line))
    symbols = {}   # name -> (cls, path, block)
    for f in files:
        block, items = parse_patch(f)
        for path, is_new, added in items:
            for l in added:
                for rx, cls, minlen in ((DEFINE_RE, "DEFINE", 4), (DEF_RE, "FUNC", 4)):
                    m = rx.match(l)
                    if not m:
                        continue
                    nm = m.group(1)
                    if cls == "FUNC":
                        if ("_" not in nm or len(nm) < 6 or nm in NOT_DELIVERY or nm.isupper()
                                or nm.endswith("_t") or nm in upstream_names):
                            continue
                    else:
                        # a DEFINE that upstream already knows, or platform boilerplate (NOMINMAX, SPLIT),
                        # is not a delivery symbol -- measured: unfiltered it invents F0->F1 "violations"
                        if "_" not in nm or nm in upstream_names:
                            continue
                    if nm in PLATFORM_NOISE:
                        continue
                    if nm not in symbols:
                        symbols[nm] = (cls, path, block)
                m = ENV_RE.search(l)
                if m and "_" in m.group(1) and m.group(1) not in upstream_names and m.group(1) not in PLATFORM_NOISE:
                    symbols.setdefault(m.group(1), ("ENV", path, block))
                m = OPT_RE.search(l)
                if m and m.group(1) not in upstream_names:
                    symbols.setdefault(m.group(1), ("OPTION", path, block))

    # ---- follow DEFINITION MOVES (opt-in: the committed index is the r382 measurement) ---------------
    # A restructure moves code, and a moved DEFINITION changes a symbol's layer.  The patch records where a symbol
    # was authored; `--relocate` lets the tree correct that, so a restructured tree can be measured without waiting
    # for the re-cut.  Ambiguous cases are reported, never guessed.
    relocs, ambiguous = ([], [])
    if a.relocate:
        relocs, ambiguous = relocate(a.tree, symbols, fb)
        for nm, was, now, cls, block in relocs:
            fb.setdefault(now, set()).add(block)
            status.setdefault(now, "A")
        with open(os.path.join(a.out, "relocations.tsv"), "w") as fh:
            fh.write("symbol\tclass\tpatch_file\ttree_file\tblock\n")
            for nm, was, now, cls, block in sorted(relocs):
                fh.write(f"{nm}\t{cls}\t{was}\t{now}\t{block}\n")
        print(f"relocations: {len(relocs)} definition move(s) followed, {len(ambiguous)} ambiguous (reported, not moved)")
        for nm, was, hits in ambiguous:
            print(f"  AMBIGUOUS {nm}: recorded {was}, defined in {hits[:3]}")

    # ---- write inventory.tsv ---------------------------------------------------------
    inv_path = os.path.join(a.out, "inventory.tsv")
    unassigned = []
    with open(inv_path, "w") as fh:
        fh.write("path\tstatus\tblocks\towner_layer\tseam_layers\tnote\n")
        for path in sorted(fb):
            owner, seams, note = layer_for(path)
            if owner == "?":
                unassigned.append(path)
            fh.write(f"{path}\t{status.get(path,'?')}\t{','.join(sorted(fb[path]))}\t{owner}\t"
                     f"{','.join(seams.split())}\t{note}\n")

    ENV_OWNER = {}
    RULES = load_rules(os.path.join(a.out, "LAYER-RULES.tsv"))
    # ---- ENV/OPTION ownership: a knob belongs to the layer whose code READS it, lowest layer wins, so that
    #      a feature's switch is owned by the implementation and F6 only registers/doc's the spelling.  One
    #      tokenising pass over the touched files; measured, not guessed.
    readers = collections.defaultdict(set)
    tok_all = re.compile(r'[A-Za-z_]\w{3,}')
    for path in fb:
        full = os.path.join(a.tree, path)
        if not os.path.isfile(full):
            continue
        try:
            txt = open(full, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lay = layer_for(path)[0]
        if lay not in ORDER_OF:
            continue
        for t in set(tok_all.findall(txt)):
            readers[t].add(lay)
    for nm, (cls, path, block) in list(symbols.items()):
        if cls not in ("ENV", "OPTION"):
            continue
        r = readers.get(nm)
        if not r:
            continue
        best = min(r, key=lambda L: ORDER_OF[L])
        # compare against what the symbol would otherwise be assigned: its rule (checked below) else its file
        cur = (rule_layer(RULES, path, block, nm)[0] or layer_for(path)[0])
        if ORDER_OF[best] < ORDER_OF.get(cur, 99):
            ENV_OWNER[nm] = best

    # ---- write symbols.tsv -----------------------------------------------------------
    sym_path = os.path.join(a.out, "symbols.tsv")
    by_layer = collections.Counter()
    by_via = collections.Counter()
    with open(sym_path, "w") as fh:
        fh.write("symbol\tclass\tfile\tblock\tlayer\tassigned_by\n")
        for nm, (cls, path, block) in sorted(symbols.items()):
            owner, _, _ = layer_for(path)
            ruled, rule_rx = rule_layer(RULES, path, block, nm)
            # a symbol defined in a file the delivery does not own belongs to the layer of the code that
            # defines it -- the file's OWNER is still the seam target, so this is the layer, not the file
            layer = ENV_OWNER.get(nm) or ruled or (owner if owner != "?" else BLOCK_DEFAULT_LAYER.get(block, "?"))
            via = ("rule:" + rule_rx) if ruled else "file-owner"
            if nm in ENV_OWNER:
                via = "env/option:lowest-reading-layer"
            by_via[via] += 1
            by_layer[layer] += 1
            fh.write(f"{nm}\t{cls}\t{path}\t{block}\t{layer}\t{via}\n")

    # ---- summary ---------------------------------------------------------------------
    own = collections.Counter()
    for path in fb:
        own[layer_for(path)[0]] += 1
    with open(os.path.join(a.out, "summary.txt"), "w") as fh:
        fh.write(f"files touched by the delivery: {len(fb)}\n")
        fh.write(f"  status: " + ", ".join(f"{k}={v}" for k, v in sorted(collections.Counter(status.values()).items())) + "\n")
        for L in sorted(LAYERS):
            fh.write(f"  {L}  files={own[L]:4d}  symbols={by_layer[L]:5d}   {LAYERS[L]}\n")
        fh.write(f"UNASSIGNED files: {len(unassigned)}\n")
        for p in unassigned:
            fh.write(f"  {p}\n")
        fh.write(f"symbols: {len(symbols)}\n")
        for via, n in sorted(by_via.items()):
            fh.write(f"  assigned by {via:44s} {n}\n")
        fh.write(f"contended (>1 block): {sum(1 for p in fb if len(fb[p])>1)}\n")
    print(open(os.path.join(a.out, "summary.txt")).read())

    # ---- closure report (the checker is the authority; this just captures it) ---------
    cbc = os.path.join(repo, "wip/patch-restructure/check-block-closure.py")
    rep = subprocess.run([sys.executable, cbc, "--patches", patches], capture_output=True, text=True)
    open(os.path.join(a.out, "closure.txt"), "w").write(rep.stdout + rep.stderr)
    print(f"closure report -> {os.path.join(a.out,'closure.txt')} (exit {rep.returncode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
