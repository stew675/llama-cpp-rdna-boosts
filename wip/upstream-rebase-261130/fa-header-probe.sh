#!/usr/bin/env bash
# fa-header-probe.sh -- compile ONE FlashAttention header (or source) on its own, with this build's own
# flags, to check the port of a single file before the whole set can build.
#
#   ./fa-header-probe.sh fattn-common.cuh      # parses the header
#   ./fa-header-probe.sh fattn-vec.cuh         # parses it AND instantiates launch_fattn<...>
#
# Why: `no conflict markers left` is not `the resolution is complete` (INVARIANTS.md r385 item 1).  This
# probe caught a duplicate `launch_params` that a 3-way had left behind.  It compiles a throwaway TU that
# `#include`s the file with the compile command of an existing template instance (so every -D and -I is
# the build's own), CCACHE_DISABLE=1 so the timing and the diagnostics are real.
set -euo pipefail
f=${1:?usage: fa-header-probe.sh <fattn-*.cuh|.cu>}
root=$(git rev-parse --show-toplevel)
build=$root/build-rocm
probe=/tmp/d104/probe-$(echo "$f" | tr '.' '-').cu
printf '// probe: parse %s\n#include "%s"\n' "$f" "$f" > "$probe"
cmd=$(python3 - "$build/compile_commands.json" "$f" "$probe" "$root" <<'PY'
import json, re, sys
cc = json.load(open(sys.argv[1]))
want, probe = sys.argv[2], sys.argv[3]
base = None
for e in cc:
    if '/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq256-dv256' in e['file']:
        base = e['command']
        break
assert base, 'no template-instance compile command found -- has the tree been configured?'
cmd = re.sub(r'[^ ]*template-instances/[^ ]*\.cu', probe, base)
cmd = re.sub(r'-o [^ ]+\.o', '-o ' + probe[:-3] + '.o', cmd)
# the probe lives outside the CUDA source dir, so make the FA headers findable
cmd = cmd.replace('-I', '-I' + sys.argv[4] + '/ggml/src/ggml-cuda -I', 1) if '-I' in cmd else cmd
print(cmd)
PY
)
cd "$build/ggml/src/ggml-hip" && CCACHE_DISABLE=1 bash -c "$cmd" 2>&1 | head -40
rc=${PIPESTATUS[0]}
if [ "$rc" = 0 ]; then echo "PROBE PASS: $f compiles clean"; else echo "PROBE FAIL: $f"; exit 1; fi
