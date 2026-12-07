#!/usr/bin/env python3
"""Build a `d2t` fixture GGUF from a stock Qwen3.5-4B Q8_0, for the --spec-draft-mtp-vocab arms A/B.

WHY a fixture: no GGUF on this box carries a `d2t` tensor (D207's measured honest cost), and both d2t arms of
the acceptance matrix are unreachable without one.  The fixture is a DRAFT-side file: it keeps the source's
tokenizer/vocab (so the speculator's vocab-compatibility check passes), appends an `output.weight` trimmed to
`--rows` (the LM head the MTP graph scores with on a d2t file) and a `d2t` I64 table naming the target token id of
every head row.  Use it as `-md <fixture> --spec-type draft-mtp` with the stock model as the target.

The mapping is deliberately NOT the identity: head row j is token id `j + --offset`, so a consumer that scatters
with the ROW index instead of the mapped id lands every logit on the wrong token and the text/greedy oracle sees it.

Everything else is byte-copied (tensor data included) with the tensor offsets shifted by the (padded) growth of
the info block, so the fixture is a faithful copy apart from the two added tensors.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/home/stew675/llama.cpp/gguf-py")

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--rows", type=int, default=65536, help="rows in the trimmed head (= d2t length)")
    ap.add_argument("--offset", type=int, default=1000, help="head row j is token id j + offset")
    ap.add_argument("--trunk-tensor", default="token_embd.weight", help="tensor the head rows are copied from")
    ap.add_argument("--full", action="store_true",
                    help="copy every tensor.  DEFAULT is an MTP-ONLY draft file, which is the shape upstream's d2t "
                         "trim supports: qwen35 applies it only when `nextn_flags().trunk != 0`, i.e. when the file "
                         "has no trunk layer 0, so the trimmed head cannot be the target graph's head")
    args = ap.parse_args()

    r = GGUFReader(args.src)
    arch = r.get_field("general.architecture").contents()
    print(f"source {args.src}: arch={arch} n_tensors={len(r.tensors)}", flush=True)

    by_name = {t.name: t for t in r.tensors}
    trunk = by_name.get(args.trunk_tensor)
    if trunk is None:
        print(f"ERROR: no {args.trunk_tensor}", file=sys.stderr)
        return 2
    if len(trunk.shape) != 2:
        print(f"ERROR: {args.trunk_tensor} is not 2-D: {trunk.shape}", file=sys.stderr)
        return 2
    n_embd = int(trunk.shape[0])
    n_src  = int(trunk.shape[1])
    n_rows = args.rows
    if n_rows + args.offset > n_src:
        print(f"ERROR: rows+offset {n_rows + args.offset} > {n_src}", file=sys.stderr)
        return 2
    row_bytes = trunk.data.nbytes // n_src
    if trunk.data.nbytes % n_src != 0:
        print("ERROR: trunk data is not row-contiguous", file=sys.stderr)
        return 2
    print(f"trunk {args.trunk_tensor} [{n_embd}, {n_src}] {trunk.tensor_type.name} row_bytes={row_bytes}", flush=True)

    w = GGUFWriter(args.dst, arch, use_temp_file=False)
    # the writer owns these three (it writes the magic/version and counts the tensors/KVs itself)
    skip = {"general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    for name, field in r.fields.items():
        if name in skip:
            continue
        vtype = field.types[0]
        sub   = field.types[1] if vtype.name == "ARRAY" else None
        w.add_key_value(name, field.contents(), vtype, sub)

    # the tensors an MTP-only qwen35 draft file needs: the metadata carries the tokenizer/hparams, the MTP block is
    # the nextn layer's, and `output.weight` is the (trimmed) head the MTP graph scores with
    keep = {"token_embd.weight", "output_norm.weight"}
    # the whole NextN LAYER (its attn/ffn tensors are required even in an MTP-only file), not just `nextn.*`
    layer_prefix = ""
    for t in r.tensors:
        if t.name.endswith(".nextn.eh_proj.weight"):
            layer_prefix = t.name[: -len("nextn.eh_proj.weight")]
    if layer_prefix:
        for t in r.tensors:
            if t.name.startswith(layer_prefix):
                keep.add(t.name)
        print(f"nextn layer prefix: {layer_prefix}", flush=True)
    tensors = r.tensors if args.full else [t for t in r.tensors if t.name in keep]
    print(f"copying {len(tensors)}/{len(r.tensors)} tensor(s)"
          + ("" if args.full else f": {sorted(t.name for t in tensors)}"), flush=True)

    for t in tensors:
        # the writer emits `shape` reversed (file order is ne[0] first), so hand it numpy order
        w.add_tensor_info(t.name, [int(x) for x in reversed(t.shape)], np.uint32, t.data.nbytes, raw_dtype=t.tensor_type)
    # the trimmed head: rows [offset, offset + rows) of the trunk tensor
    head_bytes = n_rows * row_bytes
    w.add_tensor_info("output.weight", [n_rows, n_embd], np.uint32, head_bytes, raw_dtype=trunk.tensor_type)
    # d2t: head row j is token id j + offset
    d2t = np.arange(args.offset, args.offset + n_rows, dtype=np.int64)
    w.add_tensor_info("d2t", [n_rows], np.uint32, d2t.nbytes, raw_dtype=GGMLQuantizationType.I64)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    for i, t in enumerate(tensors):
        w.write_tensor_data(np.frombuffer(t.data, dtype=np.uint8))
        print(f"  copied {i + 1}/{len(tensors)} {t.name}", flush=True)
    w.write_tensor_data(np.frombuffer(trunk.data, dtype=np.uint8)[args.offset * row_bytes : (args.offset + n_rows) * row_bytes])
    w.write_tensor_data(np.frombuffer(d2t.tobytes(), dtype=np.uint8))
    w.close()
    print("wrote", args.dst, flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
