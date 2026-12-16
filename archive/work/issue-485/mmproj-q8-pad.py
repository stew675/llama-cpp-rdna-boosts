# python3 mmproj-q8-pad.py mmproj-F16.gguf mmproj-Q8_0-pad.gguf
# Needs the gguf package: pip install gguf, or PYTHONPATH=<llama.cpp>/gguf-py.
# The image reader with its f16 matrices as q8_0. A ViT whose FFN width is not a multiple of 32 (4304 here) gets
# ffn_up (and its bias) 16 zero rows and ffn_down 16 zero columns: GELU(0) = 0, so the output is the same, and
# ffn_down can be q8_0 too instead of an f16 matrix that needs BLAS. Left as they are: patch/position embeddings.
import re
import sys

import numpy as np

import gguf

src, dst = sys.argv[1], sys.argv[2]
reader = gguf.GGUFReader(src)
Q8 = gguf.GGMLQuantizationType.Q8_0
F16 = gguf.GGMLQuantizationType.F16
n_ff = int(reader.fields['clip.vision.feed_forward_length'].contents())
n_ff_pad = (n_ff + 31) // 32 * 32


def data(t) -> np.ndarray:
    d = t.data
    if t.name.endswith('ffn_up.weight') and d.shape[0] == n_ff:
        d = np.concatenate([d, np.zeros((n_ff_pad - n_ff, d.shape[1]), d.dtype)], axis=0)
    elif t.name.endswith('ffn_up.bias') and d.shape[0] == n_ff:
        d = np.concatenate([d, np.zeros(n_ff_pad - n_ff, d.dtype)])
    elif t.name.endswith('ffn_down.weight') and d.shape[1] == n_ff:
        d = np.concatenate([d, np.zeros((d.shape[0], n_ff_pad - n_ff), d.dtype)], axis=1)
    return d


def convert(t) -> bool:
    return (t.tensor_type == F16 and len(t.shape) == 2 and data(t).shape[1] % 32 == 0
            and not re.search(r'patch|position|pos_embd', t.name))


arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    val = n_ff_pad if field.name == 'clip.vision.feed_forward_length' else field.contents()
    writer.add_key_value(field.name, val, val_type, sub_type=sub_type)

out = []
for t in reader.tensors:
    d = data(t)
    if convert(t):
        q = gguf.quants.quantize(d.astype(np.float32), Q8)
        writer.add_tensor_info(t.name, q.shape, np.dtype(np.uint8), q.nbytes, Q8)
        out.append(q)
    else:
        writer.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, t.tensor_type)
        out.append(d)
print(f'{sum(1 for t in reader.tensors if convert(t))} matrices to q8_0, ffn width {n_ff} -> {n_ff_pad}')

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t, d in zip(reader.tensors, out):
    writer.write_tensor_data(d, tensor_endianess=reader.endianess)
writer.close()
