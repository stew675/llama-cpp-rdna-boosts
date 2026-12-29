#!/usr/bin/env python3
"""Compare two raw float32 logits dumps (from logits-dump.cpp): KLD(base||cand), same top1, maxabs."""
import sys
import numpy as np

base = np.fromfile(sys.argv[1], dtype=np.float32)
cand = np.fromfile(sys.argv[2], dtype=np.float32)
if base.shape != cand.shape:
    raise SystemExit(f"shape mismatch {base.shape} vs {cand.shape}")

def log_softmax(x):
    m = np.max(x)
    y = x.astype(np.float64) - float(m)
    return y - np.log(np.sum(np.exp(y)))

lb = log_softmax(base)
lc = log_softmax(cand)
pb = np.exp(lb)
kld = float(np.sum(pb * (lb - lc)))
top_b = int(np.argmax(base))
top_c = int(np.argmax(cand))
print(f"n={base.size} mean_KLD={kld:.6f} same_top1={top_b == top_c} "
      f"maxabs={float(np.max(np.abs(base - cand))):.6f} "
      f"p_base(top_b)={float(pb[top_b]):.6f} p_cand(top_b)={float(np.exp(lc[top_b])):.6f}")
