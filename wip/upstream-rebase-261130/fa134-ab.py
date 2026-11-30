#!/usr/bin/env python3
"""fa134-ab.py -- compare two `test-backend-ops perf -o FLASH_ATTN_EXT` runs shape by shape (D104's gate).

    ./fa134-ab.py BASE.txt CANDIDATE.txt            # ratio table + summary
    ./fa134-ab.py BASE.txt CANDIDATE.txt --top 20   # just the worst shapes

The matrix is the campaign's own: ansi-stripped console output of

    HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops perf -o FLASH_ATTN_EXT -b ROCm0 \
        -p 'hsk=(128|256),hsv=(128|256),nh=(8|2)'

which prints exactly 134 result lines.  Two of them are the same shape (the hsk=128, nh=8, kv=16384,
nb=1, f16 case is listed twice by test-backend-ops), so the loader keys 133 shapes -- expected, not a
truncated file.  The comparison rule is TRAPS.md T-30's: an end-to-end number and every gate
are blind to a loader-boundary change, this is not.  Report the shapes that moved >2 %, and judge:
`delivery` beats `upstream` where the ratio is < 1 (candidate faster) -- a materially slower shape needs the
port looked at, not explained away (PROCEDURE.md section 0).
"""
import re, sys

RE = re.compile(r'FLASH_ATTN_EXT\((.*?)\):\s+\d+ runs -\s+([0-9.]+) (us|ms)/run')

def load(path):
    out = {}
    for line in open(path, errors='replace'):
        m = RE.search(line)
        if m:
            v = float(m.group(2)) * (1000.0 if m.group(3) == 'ms' else 1.0)
            out[m.group(1)] = v
    return out

def short(params):
    keep = ('hsk=', 'hsv=', 'nh=', 'nr23=', 'kv=', 'nb=', 'type_K=', 'type_V=')
    parts = [p for p in params.split(',') if p.startswith(keep)]
    return ' '.join(parts)

def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    top = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 15
    common = sorted(set(a) & set(b))
    if not common:
        sys.exit('no shapes in common -- are both files the 134-shape matrix?')
    rows = sorted(((b[k] / a[k], k) for k in common))
    faster = [r for r in rows if r[0] < 0.98]
    same   = [r for r in rows if 0.98 <= r[0] <= 1.02]
    slower = [r for r in rows if r[0] > 1.02]
    print(f'shapes: base={len(a)} candidate={len(b)} compared={len(common)}')
    print(f'candidate faster >2%: {len(faster)}   within +-2%: {len(same)}   slower >2%: {len(slower)}')
    print(f'best {rows[0][0]:.3f}x, worst {rows[-1][0]:.3f}x   (ratio < 1 = candidate faster)')
    print('\nthe shapes that moved the most:')
    for r, k in rows[:top // 2] + rows[-(top // 2):]:
        print(f'  {r:6.3f}x  {short(k)}')

if __name__ == '__main__':
    main()
