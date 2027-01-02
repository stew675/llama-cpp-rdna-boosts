#!/usr/bin/env bash
# Hyper-connection fusion-equivalence gate for qwen4exp / Flash-Next (issue #228, r148).
#
# WHY THIS EXISTS
#   The qwen4exp residual stream is carried by `hc` parallel streams and steered by a
#   per-stream SCATTER LOGIT: build_hc_mix computes it (the hc_inject LoRA product) and
#   build_hc_combine turns it into `w = 2*sigmoid(logit)` for the residual add.  Both halves
#   exist twice -- as a plain ggml chain (upstream's model definition) and as a fused op
#   (GGML_OP_HC_MIX / GGML_OP_HC_COMBINE) -- and each half can be selected independently:
#
#       mix = fused  iff cparams.fused_hc_mix     (LLAMA_FUSED_HC_MIX)
#       comb = fused iff cparams.fused_hc_combine (LLAMA_FUSED_HC_COMBINE)
#
#   through r147 the fused MIXER published the RAW dot product as its inject tail while the
#   fused COMBINE divided that tail by hc again, so the two halves were only consistent with
#   EACH OTHER.  The model's own chain scales the logit by 1/hc exactly once (build_hc_mix's
#   SCALE), which made two of the four combinations wrong:
#
#     fused mix + fused comb (Q8_0/BF16 hc weights)  correct  -- the combination every
#                                                              dense/GSQ validation ran
#     chain mix + fused comb (any other hc quant)    /hc TWICE -> the model degenerates
#     fused mix + chain comb                          /hc MISSING -> the model degenerates
#     chain mix + chain comb                          correct  -- the reference chain
#
#   The first real-GGUF victim was a Q5_K_M Flash-Next requant (issue #228: hc_attn_down is
#   Q5_K, so the mixer takes the chain while the combine stayed fused): greedy repetition
#   collapse and a kl ~15 logit drift vs v14.  The second was Flash-Next IQ4_NL -- the model
#   most of the delivery's own qwen4exp measurements used.  `LLAMA_FUSED_HC_COMBINE=0` (the
#   documented A/B kill switch) was the only rescue, and on a BF16-hc model that same switch
#   produced an EMPTY generation.
#
#   test-backend-ops cannot see this class: HC_MIX and HC_COMBINE are checked against a CPU
#   reference that encoded the same (self-consistent, chain-inconsistent) convention, so the
#   pair passed while the fused arms disagreed with the chain.  This gate is the oracle that
#   compares the ARMS against each other on a real GGUF.
#
# ONE SWITCH AT A TIME (r309, `TODO` #341).  Until r309 the arms did NOT isolate the switch they
# named: they left the two DSV4 HC switches at their defaults, and those defaults are not benign.
#   * `LLAMA_FUSED_DSV4_HC_PRE`/`_POST` select GGML_OP_DSV4_HC_PRE / _POST, which own the HC16 bf16
#     producer slots -- a DOCUMENTED numeric re-baseline, not an alias (see NUMERIC below).
#   * `fused_dsv4_hc_post` DEFAULTS TO `meta_split_active` (src/llama-context.cpp), i.e. ON whenever a
#     tensor split puts a Meta device in the graph, and the DSV4 ops are MUTUALLY EXCLUSIVE with the
#     mix/combine ops: build_hc_mix/build_hc_combine take the DSV4 branch only on their CHAIN path.
#   So on a `-sm tensor` run the old `chain_chain` arm was not the chain at all -- it was "chain mixer +
#   DSV4_HC_POST", and every `LLAMA_FUSED_HC_COMBINE=1` arm bypassed that op and ran GGML_OP_HC_COMBINE
#   instead.  The gate then compared TWO numeric fusions and reported the difference as a combine
#   disagreement: Flash-Next IQ4_NL read 446 `a5d0ec7b809d` (every combine-op arm) vs 459 `9f8819c4c2c5`
#   (`chain_chain`) at r303, and the same pair on the r302 build, which is why it looked pre-existing.
#   It was: the DSV4_HC_POST default became split-dependent in the r242 era, and the gate kept a
#   reference arm that silently changed meaning.
#   Fix: every arm below PINS ALL FOUR switches (the table is checked at startup), the reference arm is
#   the true chain (all four off), and the states that differ by design are NUMERIC arms.
#   Measured 2026-11-17 (r308 build) on IQ4_NL, 3 devices `-sm tensor`: true chain 450 `bc46095cf4c6`;
#   mix_op / comb_op / both_ops / cuda_fuse_off all 450, i.e. on THAT class both ops and the CUDA
#   matchers ARE byte-identical to the chain; the DSV4 pre op 444 `7ea23f309705`, the post op 454
#   `9b4b033b33f7`, all four on 446 `a5d0ec7b809d`.  So `TODO` #341 is a gate defect, not a numerics
#   defect -- and `446`/`a5d0ec7b809d` is what the shipping default of that class reads.
#
# WHAT IT CHECKS
#   HARD: the reference arm is the TRUE unfused chain (`LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0
#         LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0`), it must not be degenerate
#         (>= MIN_CHARS and no `////` run), and the hard arms must produce the same text byte for byte:
#           comb_op       -- the combine op, with both DSV4 ops off, vs the chain
#           both_ops      -- vs `mix_op`, so the combine op is still exact with the mixer fused
#           cuda_fuse_off -- the CUDA chain matchers vs the chain
#           mix_op        -- on a CHAIN-mixer class only, where the switch is inert (`LLAMA_FUSED_HC_MIX`
#                            selects a mixer this model never builds; the verdict says so instead of
#                            implying coverage)
#         A mismatch names the arm.
#   HARD, DSV4 pre/post (r566, correctness audit A3): `dsv4_pre_op` and `dsv4_post_op` (chain
#         mixer/combine, one DSV4 op on) are byte-identical to the true chain too.  The ops used to
#         be reported numeric arms (r236: BF16-hc class 0.013217 / 96.392 % pre and 0.013198 /
#         96.186 % post against their chain; IQ4_NL r156: 0.027936 / 96.471 % at 10 chunks and
#         0.021542 / 95.814 % at 40 chunks) because their collapse contracted MUL+ADD into an FMA
#         where the chain (and r566's ops) round each MUL before the ADD.  `dsv4-hc.cu` and the
#         `DSV4_HC_POST -> RMS_NORM -> MUL` fused kernel now use explicit RN mul/add, the
#         `hc_gate_mix` lowering of `DSV4_HC_PRE` uses its non-FMA collapse, and the fused hc
#         mixer collapse matches the same non-contracted chain, so both ops and the defaults that
#         include them are exact on every reaching class and split.  The HC16 producer-slot arm
#         (`GGML_CUDA_MMB_HC16=1`, opt-in and off here) is a separate documented BF16-rounding
#         numerics change and is not mixed into this gate.
#         The two SHIPPING states that include the *mixer/combine* ops remain numeric arms on a
#         fused-mixer class because the Q8_0-up mixer is still its own arithmetic (audit A2):
#         `all_ops` (the default on a Meta/tensor-split run, where `fused_dsv4_hc_post` auto-enables)
#         and `ops_no_post` (the default on one device, where it auto-disables).  The `defaults` arm
#         runs with NO env at all and must equal one of them -- which is also what proves WHICH auto
#         state the run took, so a flip in that default is a FAIL instead of a silently different
#         arm set.
#   NUMERIC, mixer (r309): on a FUSED-mixer class `mix_op` is a numeric arm as well, and it is the one
#         finding that came out of isolating the switches.  The fused mixer's *inject* half is the fused
#         band dot kernel (`hc_mix_down_dots`), where the chain's is `build_lora_mm(w_inject, xn)` plus a
#         SCALE, so the two do not reduce in the same order: measured against the true chain on
#         GSQ-IQ3_XXS, 3 devices `-sm tensor`, wikitext 20 x 512, `llama-perplexity --kl-divergence`:
#         **mean KLD 0.000000 +- 0.000000 / same-top-p 100.000 %** -- rounding level, NOT a defect, and
#         it does not move PPL.  It can still flip a greedy near-tie (that class reads 449
#         `d62340fbf566` through the chain and 449 `6a102dbc62d6` through the mixer under `-sm tensor`,
#         while under `-sm layer` the two coincide), which is why the arm is anchored instead of hard.
#         The `LLAMA_FUSED_HC_MIX` convention itself (the /hc that issue #228 was about) is a LARGE
#         drift and still fails here: an arm that moved by /hc cannot land on its anchor.
#   The arms cover both halves independently and the CUDA-side chain fusions.
#
#   The hc weight TYPE decides which mixer runs, so run this once per class:
#     * a Q8_0 or BF16 hc_attn_down GGUF  -> the fused BF16/Q8_0 mixer (fused mix arm is real); a Q6_K up
#       weight (r514, UD-IQ4_XS) is also fused (exact default-on since r564, audit A1) and takes the rows8
#       Q6_K arm, stood down by LLAMA_HC_MIX_Q6K=0 (the chain kill-switch)
#     * a post-#31028 MERGED hc_*_down_inject GGUF -> ALSO fused-capable since r303 (the op takes two
#       row views of the merged tensor), so its class line says so instead of "chain"
#     * any other quant (Q5_K, IQ4_NL, ...) -> the chain mixer (`mix_op` is INERT: the model never
#       builds GGML_OP_HC_MIX for it, so that arm passes without exercising the mixer fusion -- the
#       gate says so in its class line and the arm's verdict instead of implying coverage)
#   `scripts/gate-hc-fusions.sh --types MODEL.gguf` prints the class of a model (and its
#   blk.0 hc_attn_* tensor types) without running anything.
#
# ANCHORS ARE PER (class, split state, 3 devices).  A generated text is a per-split, per-device-count
# reference, so the built-in anchor sets cover the two states of the normal 3-device invocation.  The
# anchor class also separates the two fused-mixer weight classes (`Q8_0` hc_attn_down -> `fusedmixer`,
# `BF16` -> `fusedmixer_bf16`): the built-in `fusedmixer` rows belong to the Q8_0 default file
# (STEW675-IQ4_NL), and a BF16-hc file (Flash-Next GSQ/GSQ-RCO) must not inherit them -- its arms were
# measured byte-identical to the chain (r697 I9, 10/10 arms 4c3e25f4ca2b on both gfx11 boxes) and grade
# against the chain directly; a diverging numeric arm on another BF16 file reports unless SOFT_EXPECT pins it:
# `meta` (a tensor split, where `fused_dsv4_hc_post` auto-enables) and `local` (one device or
# `-sm layer`), both at CTX 8192 / NGEN 96 / `EXTRA_ARGS` as the gate defaults it.  Since r566 the
# DSV4 ops are exact, so both explicit states are text-identical and the split state is read from the
# resolve log (`fused DeepSeek V4 HC post enabled` at -lv 4), not from a hash; the `defaults` arm
# must still equal the expected explicit state.  A `-sm tensor` and a `-sm layer` run are both
# anchored out of the box; another device count, model or `EXTRA_ARGS` needs its own anchors via
# `SOFT_EXPECT` (or prints `reported`), and the HARD arms must agree in every case.
#
# Usage:
#   ./gate-hc-fusions.sh [--no-faults] [MODEL.gguf]
#   ./gate-hc-fusions.sh --types MODEL.gguf
# Environment:
#   MODEL        GGUF path          (default: $MODEL_ROOT/STEW675-IQ4_NL/... -- Q8_0 hc weights, so the
#                                     fused-mixer class; repointed 2026-12-01, `TODO` #369)
#   MODEL_ROOT   qwen4exp model root (default: /llm/models/Qwen3.8/Flash-Next)
#   LLAMA_CLI    llama-cli          (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   LLAMA_PPL    llama-perplexity   (default: llama-perplexity beside LLAMA_CLI; used by the
#                                     prefill-width DSV4_HC_PRE/_POST KLD arms, r734)
#   KLD_CTX      KLD arm context     (default: 128; must be >= 32 to reach the vector paths)
#   KLD_CHUNKS   KLD arm chunks      (default: 2)
#   KLD_BASE_DIR disk dir for the KLD base (default: ~/.cache/rdna-boosts/gates)
#   NGEN         generated tokens    (default: 96)
#   CTX          context size        (default: 8192)
#   MIN_CHARS    reference-arm floor (default: 64)
#   EXTRA_ARGS   extra llama-cli args (e.g. "-ngl 99 -sm tensor -ncmoe 40")
#   KEEPOUT      dir for the per-arm logs (default: mktemp -d)
#   TIME_LIMIT   per-arm timeout, seconds (default: 3000)
#   --no-faults  skip the kernel-journal fault check (a box with no readable kernel log)
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/Qwen3.8/Flash-Next}"
NGEN="${NGEN:-96}"
CTX="${CTX:-8192}"
MIN_CHARS="${MIN_CHARS:-64}"
EXTRA_ARGS="${EXTRA_ARGS:--ngl 99 -fa on}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-3000}"

# A short, fixed prompt: the collapse this gate exists for is unmistakable at this length
# (the r147 Q5_K arm looped "The user is asking for a short paragraph about the Eiffel Tower").
PROMPT='Write a short paragraph about the Eiffel Tower.'

types_of() { # print the blk.0 hc_attn_* tensor types of a GGUF (no llama build needed)
    python3 - "$1" <<'PY'
import glob, os, re, struct, sys
TN = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',
      12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',
      20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',
      29:'IQ1_M',30:'BF16'}
def s(f):
    n = struct.unpack('<Q', f.read(8))[0]; return f.read(n).decode('utf-8', 'replace')
def v(f, t):
    if t in (0, 1, 7):  return f.read(1)[0]
    if t == 2:  return struct.unpack('<H', f.read(2))[0]
    if t == 3:  return struct.unpack('<h', f.read(2))[0]
    if t == 4:  return struct.unpack('<I', f.read(4))[0]
    if t == 5:  return struct.unpack('<i', f.read(4))[0]
    if t == 6:  return struct.unpack('<f', f.read(4))[0]
    if t == 8:  return s(f)
    if t == 9:
        at = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        return [v(f, at) for _ in range(n)]
    if t == 10: return struct.unpack('<Q', f.read(8))[0]
    if t == 11: return struct.unpack('<q', f.read(8))[0]
    if t == 12: return struct.unpack('<d', f.read(8))[0]
    raise SystemExit('unknown gguf value type %d' % t)

def scan(path):
    """(arch, {tensor: type}) for one GGUF shard."""
    f = open(path, 'rb')
    if f.read(4) != b'GGUF':
        return None, {}, None
    struct.unpack('<I', f.read(4))[0]
    nt, nkv = struct.unpack('<Q', f.read(8))[0], struct.unpack('<Q', f.read(8))[0]
    arch = None
    for _ in range(nkv):
        k = s(f); t = struct.unpack('<I', f.read(4))[0]; val = v(f, t)
        if k == 'general.architecture': arch = val
    found = {}
    up_ne0 = None   # the LOW RANK: hc_attn_up is [hc_lr, hc_dim], so its ne[0] is the mixer's low rank
    for _ in range(nt):
        name = s(f); nd = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<%dQ' % nd, f.read(8*nd))
        tt = struct.unpack('<I', f.read(4))[0]; struct.unpack('<Q', f.read(8))[0]
        if name == 'blk.0.hc_attn_up.weight' and nd >= 1:
            up_ne0 = dims[0]
        if name.startswith('blk.0.hc_attn_') and name.endswith('.weight'):
            found[name] = TN.get(tt, str(tt))
    return arch, found, up_ne0

arch, found, up_ne0 = scan(sys.argv[1])
if arch != 'qwen4exp':
    print('arch=%s (not qwen4exp -- this gate does not apply)' % arch); sys.exit(0)
if not found:
    # a split GGUF whose shard 0 carries only metadata: scan the sibling shards for blk.0
    d, base = os.path.split(os.path.abspath(sys.argv[1]))
    m = re.match(r'^(.*?)-\d{5}-of-\d{5}\.gguf$', base)
    if m:
        for cand in sorted(glob.glob(os.path.join(d, m.group(1) + '-*.gguf'))):
            if cand == sys.argv[1]:
                continue
            a2, f2, u2 = scan(cand)
            if f2:
                found = f2
                up_ne0 = u2 if u2 is not None else up_ne0
                print('(blk.0 tensors read from %s)' % os.path.basename(cand))
                break
for k in sorted(found):
    print('%-34s %s' % (k, found[k]))
dn = found.get('blk.0.hc_attn_down.weight')
di = found.get('blk.0.hc_attn_down_inject.weight')
# which ARM the mixer takes: `bf16` = ggml_cuda_op_hc_mix_bf16 (BF16 hc weights), `q8` = the Q8_0 arm, `chain`
# = the model's unfused chain (any other quant).  The census section grades against this, because the two fused
# arms have their own up kernels and their own stand-down switches.
if dn is not None:
    print('mixer: %s' % ('bf16' if dn == 'BF16' else 'q8' if dn == 'Q8_0' else 'chain'))
elif di is not None:
    print('mixer: %s' % ('bf16' if di == 'BF16' else 'q8' if di == 'Q8_0' else 'chain'))
else:
    print('mixer: unknown')
if dn is not None:
    print('class: %s mixer (%s hc_attn_down)' %
          ('FUSED' if dn in ('Q8_0', 'BF16') else 'CHAIN', dn))
elif di is not None:
    # post-#31028 converter layout: the down and inject products share ONE tensor.  Since r303 that is
    # no longer a chain-only shape -- build_hc_mix hands the fused op two row views of the merged tensor
    # (the kernel addresses every weight row packed at ggml_row_size(ne[0]), and ne[0] is unchanged), so
    # the mixed layout keeps the fused decode band.  Name the layout AND say the mixer is reachable,
    # because reading this line as "chain" is how the shape went unexercised for six releases.
    print('class: FUSED-capable mixer (merged hc_attn_down_inject %s, post-#31028 layout)' % di)
else:
    print('class: unknown (no blk.0 hc_attn_down / hc_attn_down_inject tensor)')
if up_ne0 is not None:
    # the mixer's low rank, i.e. what decides WHICH up kernel serves it (r432): 320 = Flash-Next, 256 =
    # Qwen4-35B-A3B.  The census section below grades against this.
    print('lowrank: %d' % up_ne0)
PY
}

if [ "${1:-}" = "--types" ]; then
    [ -n "${2:-}" ] || { echo "usage: $0 --types MODEL.gguf" >&2; exit 2; }
    types_of "$2"
    exit $?
fi

FAULTS=1
MODEL_ARG=""
for a in "$@"; do
    case "$a" in
        --no-faults) FAULTS=0 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        -*) echo "usage: $0 [--no-faults] [MODEL.gguf]" >&2; exit 2 ;;
        *) MODEL_ARG="$a" ;;
    esac
done

MODEL="${MODEL_ARG:-${MODEL:-$MODEL_ROOT/STEW675-IQ4_NL/Qwen3.8-Flash-Next-MTP4-IQ4_NL-00001-of-00002.gguf}}"

[ -x "$LLAMA_CLI" ] || { echo "FAIL: llama-cli not executable: $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ]     || { echo "FAIL: model not found: $MODEL" >&2; exit 2; }
command -v python3 >/dev/null || { echo "FAIL: python3 required" >&2; exit 2; }
[ -f "$REPO_DIR/scripts/extract-generated.py" ] || { echo "FAIL: extractor not found" >&2; exit 2; }

mkdir -p "$KEEPOUT"
# The kernel journal is shared between runs, so the fault window starts here, before the first arm (#294).
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
PROMPT_SHA="$(printf '%s' "$PROMPT" | sha256sum | awk '{print $1}')"

# A fresh-process comparison needs the library pinned (`INVARIANTS.md`, r302 §44): hipBLASLt's
# per-process selection reorders the prefill GEMMs, so ONE unpinned arm in the set reads different
# text -- measured 2026-11-17 on GSQ-IQ3_XXS all-VRAM `-sm tensor`: 449 `6a102dbc62d6` on the two
# chain-mixer arms and 459 `7c5e5463fd6a` on the other five, identical to the arm set with every
# other env pinned, i.e. a library artefact, not a fusion disagreement.  With the pin the whole
# (then seven-arm) set is byte-identical to the chain.
export ROCBLAS_USE_HIPBLASLT="${ROCBLAS_USE_HIPBLASLT:-0}"
# The MoE residency prior is an INPUT (`GREEDY-PURITY.md` §89): a learned heat-map selects a
# different expert kernel set, and the sets are not bit-identical.
export MOE_EXPERT_HEATMAP="${MOE_EXPERT_HEATMAP:-load}"
# The HC BF16-stream marks are INPUTS too (they change the combine's producer/consumer precision),
# and a model directory's own `runme` sets them, so an inherited value must not silently re-baseline
# every arm (the anchors below assume them at their defaults).
export LLAMA_HC_BLK16="${LLAMA_HC_BLK16:-0}"
export LLAMA_HC_RES16="${LLAMA_HC_RES16:-0}"
export GGML_CUDA_MMB_DOWN16="${GGML_CUDA_MMB_DOWN16:-0}"

echo "==> qwen4exp hyper-connection fusion-equivalence gate"
echo "    cli=$LLAMA_CLI"
echo "    model=$MODEL"
types_of "$MODEL" | sed 's/^/    /'
echo "    ctx=$CTX ngen=$NGEN extra='$EXTRA_ARGS'"
echo "    ROCBLAS_USE_HIPBLASLT=$ROCBLAS_USE_HIPBLASLT MOE_EXPERT_HEATMAP=$MOE_EXPERT_HEATMAP"
echo "    LLAMA_HC_BLK16=$LLAMA_HC_BLK16 LLAMA_HC_RES16=$LLAMA_HC_RES16 GGML_CUDA_MMB_DOWN16=$GGML_CUDA_MMB_DOWN16"
echo "    prompt sha256=$PROMPT_SHA  (extractor: scripts/extract-generated.py)"
echo "    logs: $KEEPOUT"
echo

# The DSV4_HC_PRE/_POST ops are HARD arms since r566 (correctness audit A3): their collapse now
# reproduces the chain's separate MUL and ADD roundings (non-contracted), the gated post+rms+mul
# matcher is reached and uses the same arithmetic, and the hc_gate_mix lowering uses its non-FMA
# collapse, so `dsv4_pre_op`/`dsv4_post_op` are byte-identical to the chain on every reaching class
# and split.  The opt-in HC16 producer-slot arm (`GGML_CUDA_MMB_HC16=1`, off here) is a separate
# BF16-rounding numerics change and is not mixed into this gate; the old reported-arm records
# (BF16-hc 0.013217/96.392 % pre, 0.013198/96.186 % post; IQ4_NL 0.027936/96.471 % at 10 chunks,
# 0.021542/95.814 % at 40 chunks) are kept in the header as history.
# EVERY PINNED ARM NAMES ALL FOUR SWITCHES, in the order MIX COMBINE PRE POST (r309, `TODO` #341).
# An arm that leaves one at its default is not the arm it claims to be: `fused_dsv4_hc_post` defaults
# to `meta_split_active`, and the DSV4 ops are unreachable from a mix/combine-op graph, so a
# "combine on" arm that leaves the DSV4 switches alone is also a "DSV4 post op OFF" arm.
HARD_ARMS=(
    "chain_chain   :LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"
    "mix_op        :LLAMA_FUSED_HC_MIX=1 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"
    "comb_op       :LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=1 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"
    "both_ops      :LLAMA_FUSED_HC_MIX=1 LLAMA_FUSED_HC_COMBINE=1 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0"
    "cuda_fuse_off :LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0 GGML_CUDA_DISABLE_HC_FUSION=1"
    "dsv4_pre_op   :LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=1 LLAMA_FUSED_DSV4_HC_POST=0"
    "dsv4_post_op  :LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=1"
)
SOFT_ARMS=(
    "all_ops       :LLAMA_FUSED_HC_MIX=1 LLAMA_FUSED_HC_COMBINE=1 LLAMA_FUSED_DSV4_HC_PRE=1 LLAMA_FUSED_DSV4_HC_POST=1"
    "ops_no_post   :LLAMA_FUSED_HC_MIX=1 LLAMA_FUSED_HC_COMBINE=1 LLAMA_FUSED_DSV4_HC_PRE=1 LLAMA_FUSED_DSV4_HC_POST=0"
)
# the shipping state itself: no env prefix at all.  It must equal one of the two explicit states
# (`all_ops` on a Meta/tensor-split run, `ops_no_post` on one device), which is also what reports
# WHICH side of the split-dependent `fused_dsv4_hc_post` default this run took.
DEFAULT_ARM="defaults:-"
ARMS=("${HARD_ARMS[@]}" "${SOFT_ARMS[@]}" "$DEFAULT_ARM")

# Every pinned arm must name all four switches, with a 0/1 value: a typo or a dropped variable would
# silently turn that arm into the default run (the `env -` class of mistake, r303).
for arm in "${HARD_ARMS[@]}" "${SOFT_ARMS[@]}"; do
    n=0
    for sw in LLAMA_FUSED_HC_MIX LLAMA_FUSED_HC_COMBINE LLAMA_FUSED_DSV4_HC_PRE LLAMA_FUSED_DSV4_HC_POST; do
        if printf '%s' "${arm#*:}" | grep -Eq "(^|[[:space:]])$sw=[01]([[:space:]]|$)"; then
            n=$((n+1))
        fi
    done
    if [ "$n" -ne 4 ]; then
        echo "FAIL: arm '${arm%%:*}' pins $n of the 4 LLAMA_FUSED_* switches (all four are required)" >&2
        exit 2
    fi
done
unset n sw arm

# NUMERIC-ARM ANCHORS (see the header).  They are recorded per (hc-down class, split state), because
# a generated text is a per-split, per-device-count reference (INVARIANTS: a tensor-split text is a
# reference for ITS device count).  `meta` is the state a TENSOR split takes -- a Meta device in the
# graph, which is also what turns `fused_dsv4_hc_post` on -- and `local` is one device or `-sm layer`.
# The resolve-log state probe (below) decides which state this run is in; every built-in set below is
# a 3-device measurement, re-derived together on the r566 tree (2026-12-18; the r308/r400/r537 rows
# remain as history):
#   fused-mixer class (BF16/Q8_0 hc_attn_down), **Flash-Next STEW675-IQ4_NL** -- the gate's default MODEL since
#   2026-12-01, after r400 (`TODO` #369: the rows above used to be the GSQ-IQ3_XXS file's, which is retired; its values stay in the
#   history below).  Re-derived 2026-12-01 on the r400 tree, 3 devices:
#     `-sm tensor`: true chain 436 01e567764365 | comb_op/cuda_fuse_off 436 01e567764365
#                   mix_op/both_ops 441 ea0ee188bd5e | dsv4_pre_op/all_ops/ops_no_post 435 24065b62aaa1
#                   dsv4_post_op 436 01e567764365 (coincides with the chain on this file)
#     `-sm layer` : true chain 436 01e567764365 | mix_op/comb_op/both_ops/cuda_fuse_off/ops_no_post all 436
#                   01e567764365 (the mixer is exact here) | dsv4_pre_op 435 24065b62aaa1
#                   dsv4_post_op 436 5fa243ee997e | all_ops 438 f346d80be400
#   **These rows belong to THAT FILE.**  An anchor set is keyed by (class, split state) and the class does not name
#   the weights, so a run on another fused-mixer file (the GSQ-IQ3_XXS one included) needs its own set via
#   `SOFT_EXPECT` -- its r328-era values are kept in the history block below so nothing was lost in the repoint.
#   The `iq4nl` rows below are the SEPARATE Flash-Next IQ4_NL-PROJFIX file (IQ4_NL hc weights, a chain mixer); they
#   are r308-era and were not re-derived, so a run on that file owes its own re-record too.
#   chain-mixer class (any other hc quant), Flash-Next IQ4_NL -- the `TODO` #341 file
#     `-sm tensor`: true chain 450 bc46095cf4c6 | the four hard arms all 450 (identical)
#                   dsv4_pre_op 444 7ea23f309705 | dsv4_post_op 454 9b4b033b33f7
#                   all_ops 446 a5d0ec7b809d | ops_no_post 444 7ea23f309705
#     `-sm layer` : true chain 453 f242246a382b | the four hard arms all 453 (identical)
#                   dsv4_pre_op 453 f242246a382b | dsv4_post_op 444 7ea23f309705
#                   all_ops 459 9f8819c4c2c5 | ops_no_post 453 f242246a382b
# RE-ANCHORED 2026-12-23 (r604 tree, TODO #474 follow-up): the local row was re-derived after the
# anchor had been stale since r566 (all nine local arms read `446 2913056a7b48`, while the recorded
# `01e567764365` was the r566 value; the meta run on the same tree still matches its
# `f346d80be400` row and the meta row is unchanged).  Re-derived with the gate's default model and
# the memory-cap `EXTRA_ARGS` (`--lazy-size 2048 -ncmoe 48 ...`) only to stop the 100 GB file OOMing
# the single-device arms; that text is the same hash as the default arm without the caps.  Both
# states were exercised together (local and `-sm tensor` meta), and every arm including the true
# chain reads the current local hash.
# RE-ANCHORED 2026-12-15 (r537): the Q8_1 block-sum correction (`ds.y = d * sum(q)`, upstream #31247)
# repair restored every delivery Q8_1 writer to quantize_q8_1's arithmetic, which moves the fused-mixer
# class's text (the Q8_1 consumers read the corrected sum).  Both states were re-derived together from a
# full `SOFT_EXPECT=""` run per state on the r537 tree:
#   `-sm tensor`: chain/mix/comb/both_ops/cuda_fuse_off 438 f346d80be400 | dsv4_pre 435 24065b62aaa1
#                 dsv4_post 443 613e8584cff1 | all_ops 436 01e567764365 | ops_no_post 447 67c702f37641
#   `-sm layer` : chain/comb_op/cuda_fuse_off 436 01e567764365 | mix_op/both_ops 438 f346d80be400
#                 dsv4_pre 443 d9198ab910b6 | dsv4_post 443 613e8584cff1 | all_ops 436 5fa243ee997e
#                 ops_no_post 438 f346d80be400
# RE-ANCHORED 2026-12-01 (after r400) for the `fusedmixer` rows: the default MODEL moved to the STEW675-IQ4_NL file
# (`TODO` #369), and an anchor set is per (class, split state), not per file -- so the class's rows had to be
# re-derived for the file the gate now runs.  Both states were re-derived TOGETHER from a full `SOFT_EXPECT=""` run
# per state (every arm unanchored, one table), which is the r328 lesson below applied: never move one arm at a time.
# A "re-point the model" change is a re-anchor even when the class does not change.
#
# RE-ANCHORED 2026-11-21 (r328) -- read this before re-anchoring anything again.
# The two `fusedmixer` rows above were recorded on r308 and had gone stale underneath a r290..r319 change, so
# this gate was RED on the RELEASED r327 already: r327's own binaries read exactly the r328 numbers
#   local: chain 444 a512ee68c4b3 | mix 447 3f049f67781c | pre 443 c8db61d5dcc8 | post 449 6a102dbc62d6
#   meta : chain 449 6a102dbc62d6 | mix 449 6a102dbc62d6   | pre 444 a512ee68c4b3 | post 447 3f049f67781c
# (measured with `LLAMA_CLI=~/llama.cpp/build-rocm/bin-r327/llama-cli`; the whole gate run against that build
# reproduces the same three FAILs), i.e. the r328 re-base moved NOTHING here and there is no HC-purity defect
# to fix.  What moved is the class's TEXT: every arm (chain included) shifted inside r290..r319 -- `bin-r289`
# still reads the r308 row, `bin-r320` already reads the current one -- so the rows above are re-derived from
# the shipped behaviour and a further move still fails.
# The lesson, and the reason this note exists: an HC-class generated text is NOT portable across a numerics
# change, and this gate used to leave the REFERENCE arm unanchored.  With no anchor on the chain, a moved
# chain silently turns every other arm's anchor into a statement about a text nobody re-measured, and the only
# visible symptom is "numeric arms left their anchors" -- which is exactly how the r328 re-base came to be
# blamed for it (`RUNGS.md` R18.4).  `chain_chain` is anchored from here on, and a moved reference arm fails
# as a moved reference arm.  Re-derive a row TOGETHER, never one arm at a time.
#
# `SOFT_EXPECT="arm=sha ..."` replaces the selected set (another model, another device count); an empty
# value disables anchoring for a class that has none recorded.
HC_TYPE="$(types_of "$MODEL" | sed -n 's/^blk\.0\.hc_attn_down\.weight[[:space:]]*//p' | head -1)"
# which mixer the MODEL builds is a property of the class line, not of the anchor key (a Q5_K file is a
# chain mixer with no anchors, a merged file is fused-capable, an unknown file could be either -- treat
# an unknown as fused so `mix_op` is never waved through as "inert")
case "$(types_of "$MODEL" | sed -n 's/^class: //p' | head -1)" in
    FUSED*)   mixer_builds=fused ;;
    *merged*) mixer_builds=fused ;;
    CHAIN*)   mixer_builds=chain ;;
    *)        mixer_builds=unknown ;;
esac
case "$HC_TYPE" in
    Q8_0)   HC_CLASS=fusedmixer ;;
    BF16)   HC_CLASS=fusedmixer_bf16 ;;
    IQ4_NL) HC_CLASS=iq4nl ;;
    *)      HC_CLASS=none ;;
esac
anchors_for() { # $1 = hc class, $2 = split state (meta|local)
    case "$1/$2" in
        # RE-ANCHORED 2026-12-18 (r566, correctness audit A3 + A2): DSV4_HC_PRE/_POST are exact to the chain
        # (r566), and the Q8_0-up fused mixer is exact to the chain too (A2), so `mix_op` is a HARD arm on the
        # fused-mixer class (when the up weight is Q8_0 or Q6_K; a BF16 mixer keeps its rounding-level soft arm)
        # and every row is re-derived together on the r566+A2 tree, 3 devices, both split states (SOFT_EXPECT=""
        # run per state).  Old pre/post/anchor history: meta pre 24065b62aaa1 / post 613e8584cff1 / all_ops
        # 01e567764365 / ops_no_post 67c702f37641; local pre d9198ab910b6 / post 613e8584cff1 / all_ops
        # 5fa243ee997e / ops_no_post f346d80be400; local mix_op was f346d80be400 before A2.
        fusedmixer/meta)  echo "chain_chain=f346d80be400 mix_op=f346d80be400 all_ops=f346d80be400 ops_no_post=f346d80be400" ;;
        fusedmixer/local) echo "chain_chain=2913056a7b48 mix_op=2913056a7b48 all_ops=2913056a7b48 ops_no_post=2913056a7b48" ;;
        # BF16-hc fused-mixer class (Flash-Next GSQ / GSQ-RCO files): the `fusedmixer` rows above belong to
        # the Q8_0 file the gate defaults to and must not grade this class.  Every arm on this class was
        # measured byte-identical to the true chain (r697 I9, both gfx11 boxes, 10/10 arms `4c3e25f4ca2b`),
        # so the soft arms coincide with the chain and need no anchor; a numeric arm that actually differs
        # on another BF16 file reports instead of inheriting the Q8_0 anchors.  Pass SOFT_EXPECT=... to pin
        # a BF16 file's row.
        fusedmixer_bf16/meta)  echo "" ;;
        fusedmixer_bf16/local) echo "" ;;
        # Chain-mixer class: the mixer switch is inert and both DSV4 ops are now exact, so every soft arm
        # coincides with the chain and needs no anchor (the hard arms compare against the chain directly).
        iq4nl/meta)       echo "" ;;
        iq4nl/local)      echo "" ;;
        *)                echo "" ;;
    esac
}
mixer_class="$mixer_builds"
[ "$mixer_class" = "chain" ]   && echo "    mixer: chain (this class never builds GGML_OP_HC_MIX: the mix_op arm is inert)"
[ "$mixer_class" = "fused" ]   && echo "    mixer: fused (the model builds GGML_OP_HC_MIX in the decode band)"
[ "$mixer_class" = "unknown" ] && echo "    mixer: UNKNOWN (no hc_attn_down type line; mix_op is graded as numeric, never as inert)"
LOWRANK="$(types_of "$MODEL" | sed -n 's/^lowrank: //p' | head -1)"
MIXER="$(types_of "$MODEL" | sed -n 's/^mixer: //p' | head -1)"
UP_TYPE="$(types_of "$MODEL" | sed -n 's/^blk\.0\.hc_attn_up\.weight[[:space:]]*//p' | head -1)"
HC_DOWN_TYPE="$(types_of "$MODEL" | awk '/^blk\.0\.hc_attn_(down|down_inject)\.weight/{print $2; exit}')"
# The Q8_0-up fused mixer (A2) and the Q6_K-up fused mixer (A1) both replay the unfused chain bit for bit
# since r564/r566+A2, so `mix_op` is a HARD arm on those classes.  A BF16 mixer (GSQ-RCO) stays the
# rounding-level numeric arm it has always been (the BF16 chain's inject/up is a different kernel family).
mix_op_exact=0
if [ "$mixer_class" != "chain" ] && [ "$HC_DOWN_TYPE" = "Q8_0" ] &&
   { [ "$UP_TYPE" = "Q8_0" ] || [ "$UP_TYPE" = "Q6_K" ]; }; then
    mix_op_exact=1
fi

declare -A RC_OF=()
declare -A SHA_OF=()
declare -A CHARS_OF=()
for arm in "${ARMS[@]}"; do
    name="${arm%%:*}"
    envs="${arm#*:}"
    [ "$envs" = "-" ] && envs=""          # the default arm: no env prefix at all (see below)
    name="$(echo "$name" | tr -d ' ')"
    log="$KEEPOUT/$name.log"
    # The default arm carries no env prefix, so it must run WITHOUT `env`: GNU `env -`
    # (which `env $envs` with envs="-" expands to) is `env -i` and wipes the caller's
    # environment -- HIP_VISIBLE_DEVICES included -- so the baseline arm would enumerate
    # the iGPU under `-sm tensor` and die with `ROCm error: invalid kernel file` while
    # every other arm ran.  (#321's session found this; the arm had been silently failing
    # on any pinned multi-device run.)
    # shellcheck disable=SC2086
    ${envs:+env $envs} timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" \
        $EXTRA_ARGS -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 \
        --no-display-prompt --single-turn > "$log" 2>&1
    rc=$?
    read -r chars sha < <(python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null |
        sed -n 's/^\([0-9]*\) chars sha=\([0-9a-f]*\)$/\1 \2/p' | head -1)
    RC_OF[$name]="$rc"
    SHA_OF[$name]="${sha:-none}"
    CHARS_OF[$name]="${chars:-0}"
done

# ---- verdicts.  Two passes, because the `defaults` arm is what decides the split state, and the
# state picks the anchor set for the numeric arms: the arms all run first, then are graded.
# r566: the POST op is bit-identical to the chain, so `all_ops` and `ops_no_post` now produce the
# same text and the hashes cannot say which side of the performance-based split default ran.  Ask
# the resolve log (INFO: "fused DeepSeek V4 HC post enabled" at -lv 4; the local default leaves
# fused_dsv4_hc_post false and resolve() returns without printing).
STATE=""
state_probe_log="$KEEPOUT/state_probe.log"
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" \
    $EXTRA_ARGS -p "$PROMPT" -n 1 --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 \
    > "$state_probe_log" 2>&1
state_probe_rc=$?
if [ "$state_probe_rc" -ne 0 ]; then
    echo "FAIL: split-state probe exited $state_probe_rc" >&2
elif grep -q "fused DeepSeek V4 HC post enabled" "$state_probe_log"; then
    STATE=meta
else
    STATE=local
fi
ANCHOR_SET="${SOFT_EXPECT-$(anchors_for "$HC_CLASS" "$STATE")}"
declare -A ANCHOR_MAP=()
for kv in $ANCHOR_SET; do ANCHOR_MAP["${kv%%=*}"]="${kv#*=}"; done
if [ -n "$STATE" ]; then
    echo "    split state: $STATE (dsv4_hc_post auto=$([ "$STATE" = meta ] && echo ON || echo OFF))"
else
    echo "    split state: UNKNOWN (the 'defaults' arm matched neither explicit state)"
fi
if [ -n "$ANCHOR_SET" ]; then
    echo "    numeric-arm anchors ($HC_CLASS/$STATE): $ANCHOR_SET"
else
    echo "    numeric-arm anchors ($HC_CLASS/$STATE): none (no built-in row for this class/state; pass SOFT_EXPECT=... to anchor it)"
fi

ref_sha="${SHA_OF[chain_chain]:-}"
ref_chars="${CHARS_OF[chain_chain]:-0}"
fails=0
warns=0
echo
printf '%-14s %-6s %8s %14s  %s\n' arm rc chars sha verdict
for arm in "${ARMS[@]}"; do
    name="$(echo "${arm%%:*}" | tr -d ' ')"
    rc="${RC_OF[$name]:-1}"; chars="${CHARS_OF[$name]:-0}"; sha="${SHA_OF[$name]:-none}"
    soft=0
    for s in "${SOFT_ARMS[@]}"; do [ "${s%%:*}" = "${arm%%:*}" ] && soft=1; done
    # on a class that BUILDS the fused mixer, mix_op is HARD when the class's fused mixer is exact (Q8_0
    # up since A2, Q6_K up since A1) and numeric only for the BF16 mixer family (rounding-level vs the
    # BF16 chain, a greedy near-tie can flip).  On a chain-mixer class the switch is inert and stays hard.
    if [ "$name" = "mix_op" ] && [ "$mixer_class" != "chain" ] && [ "$mix_op_exact" != 1 ]; then soft=1; fi
    log="$KEEPOUT/$name.log"
    verdict=""
    if [ "$rc" -ne 0 ]; then
        verdict="FAIL (exit $rc)"
    elif [ "$name" = "chain_chain" ]; then
        # THE REFERENCE ARM IS ANCHORED TOO (r328, 2026-11-21).  It was not, and that hole is exactly what
        # made the r328 re-base mis-read a PRE-EXISTING chain move as "the numeric arms left their
        # anchors": with no anchor on the chain, every other arm's anchor silently became a statement about
        # a text nobody re-measured.  A moved reference arm must fail HERE and say so, because it makes
        # every other anchor stale at once -- re-derive the whole row together, never one arm at a time.
        exp="${ANCHOR_MAP[chain_chain]:-}"
        if [ "$chars" -lt "$MIN_CHARS" ]; then
            verdict="FAIL (reference arm generated $chars < $MIN_CHARS chars)"
        elif grep -q '////' "$log"; then
            verdict="FAIL (reference arm shows the '////' corruption)"
        elif [ -n "$exp" ] && [ "$sha" != "$exp" ]; then
            verdict="FAIL (the REFERENCE arm moved: $chars chars $sha, anchor $exp -- every anchor in this row is stale; re-derive them together, see the header)"
        else
            verdict="reference (true chain)"
        fi
    elif [ "$name" = "defaults" ]; then
        # the shipping state must equal its explicit state; the state itself comes from the resolve
        # log probe above (both explicit states are now text-identical after r566, so the hash alone
        # would not say which side of the split-dependent `fused_dsv4_hc_post` default ran)
        if [ -n "$STATE" ]; then
            best=$([ "$STATE" = meta ] && echo all_ops || echo ops_no_post)
            if [ "$sha" = "${SHA_OF[$best]:-x}" ] && [ "$chars" = "${CHARS_OF[$best]:-y}" ]; then
                verdict="ok (== $best: dsv4_hc_post auto=$([ "$STATE" = meta ] && echo ON || echo OFF))"
            else
                verdict="FAIL (probe state $STATE expects == $best, got $chars chars $sha)"
            fi
        else
            verdict="FAIL (split state unknown: $chars chars $sha)"
        fi
    elif [ "$name" = "both_ops" ] && [ "$mixer_class" != "chain" ]; then
        # the mixer op is on here AND in mix_op, so this pair isolates the COMBINE op with the
        # mixer fused -- the combine must still be byte-identical (it is pure elementwise)
        if [ "$sha" = "${SHA_OF[mix_op]:-x}" ] && [ "$chars" = "${CHARS_OF[mix_op]:-y}" ]; then
            verdict="ok (== mix_op: the combine op is exact with the fused mixer on)"
        else
            verdict="FAIL (differs from mix_op: $chars chars $sha)"
        fi
    elif [ "$sha" = "$ref_sha" ] && [ "$chars" = "$ref_chars" ]; then
        if [ "$name" = "mix_op" ] && [ "$mixer_class" = "chain" ]; then
            verdict="ok (inert: this class has no fused mixer)"
        elif [ "$soft" -eq 1 ]; then
            # a numeric arm may coincide with the chain on a class where its bf16 slots do not engage;
            # that is the documented state for that (class, split), so it is a pass, not "reported"
            verdict="ok (numeric arm coincides with the chain on this class/state)"
        else
            verdict="ok"
        fi
    elif [ "$soft" -eq 1 ]; then
        # a numeric arm: it is not expected to match the chain, but its own text is deterministic per
        # (class, split state), so a recorded anchor turns "the op's numerics moved" into a FAIL
        exp="${ANCHOR_MAP[$name]:-}"
        if [ -z "$exp" ]; then
            verdict="reported (numeric arm, differs -- no anchor recorded for this class/state)"
        elif [ "$sha" = "$exp" ]; then
            verdict="reported (numeric arm, anchor $exp)"
        else
            verdict="FAIL (numeric arm moved: $chars chars $sha, anchor $exp; for another model/split shape pass SOFT_EXPECT)"
        fi
    else
        verdict="FAIL (differs from chain_chain)"
    fi
    case "$verdict" in
        FAIL*) fails=$((fails+1));;
        reported*) warns=$((warns+1));;
    esac
    printf '%-14s %-6s %8s %14s  %s\n' "$name" "$rc" "$chars" "$sha" "$verdict"
done

# ---- the up kernel's own census (r432, GitHub issue #433; BF16 arm r441) ---------------------------
# Every up kernel this op can pick is BIT-IDENTICAL to the generic silu-dot it replaces -- that is the
# change's claim -- so no text arm (here, or in the contributor's own 32-case matrix) can see WHICH one
# ran, and an admission that silently stops matching reads the same text.  These arms are the oracle
# for the DECISION, not for the numbers, and they make no text claim: the census is `LLAMA_LOG_INFO`,
# i.e. one notch above common's -lv 3, so the run is `-lv 4` and its stream is not a text stream.
#   census      GGML_CUDA_HC_UP_CENSUS=1                   the class's own kernel must be named
#   census_off  Q8_0: + GGML_CUDA_HC_UP_PRELOAD=0          the kill switch must stand it down
#               BF16: + LLAMA_HC_MIX_BF16=0                the model builds the CHAIN instead -> no line at all
#   pipe_off    (r475) + GGML_CUDA_HC_MIX_PIPE=0          the RDNA3_0/RDNA4 launch pipelining must stand
#                                                        down (pipe/kn/pfc/bpr/pf/qv all 0) and keep the
#                                                        shipping default's text; the `census` line above is
#                                                        the ON side of the same pair
# The second arm is the non-vacuity control (it proves the line tracks the decision, not a constant).
# A model whose up rows are neither 256 nor 320 has no expectation here and reports instead.
# The BF16 arm (ggml_cuda_op_hc_mix_bf16, r441) prints `bf16-lowrank256` / `bf16-band320`; its stand-down
# is the model switch, because no env var of the op's own declines to the chain.
# A Q6_K up weight (r514, contributor PR #516: Qwen4 UD-IQ4_XS; exact default-on since r564, correctness audit A1)
# always takes the rows8 kernel -- the Q8_0 A/B knobs do not apply to it -- so its stand-down is
# `LLAMA_HC_MIX_Q6K=0` (the chain), not UP_PRELOAD; the model's Q8_0 head mixer (output_hc_up) may still print its
# own line beside it.  The default fused Q6_K path is bit-identical to the chain on all three arches.
census_case() { # $1 = arm name, $2 = env prefix
    local clog="$KEEPOUT/$1.log"
    # shellcheck disable=SC2086
    env $2 HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" \
        $EXTRA_ARGS -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 -lv 4 \
        --no-display-prompt --single-turn > "$clog" 2>&1
    echo "$?" > "$KEEPOUT/$1.rc"
}
if [ "$MIXER" = bf16 ]; then
    CENSUS_OFF="GGML_CUDA_HC_UP_CENSUS=1 LLAMA_HC_MIX_BF16=0"
elif [ "$UP_TYPE" = Q6_K ]; then
    CENSUS_OFF="GGML_CUDA_HC_UP_CENSUS=1 LLAMA_HC_MIX_Q6K=0"
else
    CENSUS_OFF="GGML_CUDA_HC_UP_CENSUS=1 GGML_CUDA_HC_UP_PRELOAD=0"
fi
echo
echo "up kernel census (mixer ${MIXER:-unknown}, lowrank ${LOWRANK:-unknown}):"
census_case census     "GGML_CUDA_HC_UP_CENSUS=1 GGML_CUDA_HC_SHEXP_LOG=1"
census_case census_off "$CENSUS_OFF"
for cname in census census_off; do
    clog="$KEEPOUT/$cname.log"
    crc="$(cat "$KEEPOUT/$cname.rc" 2>/dev/null || echo 1)"
    kinds="$(sed -n 's/.*hc up: up=\([a-z0-9-]*\) nt=.*/\1/p' "$clog" | sort -u | tr '\n' ' ')"
    q6k_kinds="$(sed -n 's/.*hc up: up=\([a-z0-9-]*\).*w_up=q6_K.*/\1/p' "$clog" | sort -u | tr '\n' ' ')"
    # what the class owes: 256 = the low-rank-256 admission (rows8 / the BF16 rank-256 replay, or the
    # reference-block emulation on a -DGGML_HIP_WARP_REDUCE_UPSTREAM build), 320 = the band path.  The
    # BF16 arm has its own two names; a chain-class model builds no GGML_OP_HC_MIX at all and reports.
    if [ "$cname" = census ]; then
        case "$MIXER:$LOWRANK" in
            bf16:256) want="bf16-lowrank256" ;;
            bf16:320) want="bf16-band320"    ;;
            q8:256)   want="lowrank256-"     ;;
            q8:320)   want="band320-rows-exact" ;;
            *)        want=""                ;;
        esac
        verdict="ok"
        if [ "$crc" -ne 0 ]; then verdict="FAIL (exit $crc)"
        elif [ -z "$kinds" ]; then verdict="FAIL (no 'hc up:' line: the census is not reachable)"
        elif [ "$UP_TYPE" = Q6_K ] && [ -z "$q6k_kinds" ]; then
            verdict="FAIL (no 'hc up:' line for w_up=q6_K: the Q6_K admission stopped matching)"
        elif [ -n "$want" ] && ! printf '%s' "$kinds" | grep -q "$want"; then
            verdict="FAIL (reads '${kinds% }', expected '$want' for mixer $MIXER lowrank $LOWRANK: the admission stopped matching)"
        elif [ -z "$want" ]; then
            verdict="reported (no expectation for mixer ${MIXER:-unknown} lowrank ${LOWRANK:-unknown})"
        fi
    elif [ "$MIXER" = bf16 ]; then
        # BF16: the stand-down is the model-level switch, so the arm takes the chain and must print NOTHING
        verdict="ok"
        if [ "$crc" -ne 0 ]; then verdict="FAIL (exit $crc)"
        elif printf '%s' "$kinds" | grep -q 'bf16-'; then
            verdict="FAIL (reads '${kinds% }' with LLAMA_HC_MIX_BF16=0: the census is not tracking the decision)"
        fi
    elif [ "$UP_TYPE" = Q6_K ]; then
        # Q6_K up rows: the stand-down is the model switch (the chain); the Q8_0 head (if any) may still print
        verdict="ok"
        if [ "$crc" -ne 0 ]; then verdict="FAIL (exit $crc)"
        elif [ -n "$q6k_kinds" ]; then
            verdict="FAIL (reads '${q6k_kinds% }' for w_up=q6_K with LLAMA_HC_MIX_Q6K=0: the census is not tracking the decision)"
        fi
    else
        # the kill switch: the fused shape must be gone.  256 falls to the generic per-token kernel,
        # 320 to the band kernel without the preloaded rows (both are bit-identical to what they replace)
        case "$LOWRANK" in
            256) want="silu-dot-generic" ;;
            320) want="band320-unfused" ;;
            *)   want="" ;;
        esac
        verdict="ok"
        if [ "$crc" -ne 0 ]; then verdict="FAIL (exit $crc)"
        elif [ -z "$kinds" ]; then verdict="FAIL (no 'hc up:' line in the kill-switch arm)"
        elif printf '%s' "$kinds" | grep -Eq 'lowrank256-|band320-fused|band320-rows-exact'; then
            verdict="FAIL (reads '${kinds% }' with GGML_CUDA_HC_UP_PRELOAD=0: the census is not tracking the decision)"
        elif [ -n "$want" ] && ! printf '%s' "$kinds" | grep -q "$want"; then
            verdict="FAIL (reads '${kinds% }', expected '$want')"
        fi
    fi
    case "$verdict" in FAIL*) fails=$((fails+1));; reported*) warns=$((warns+1));; esac
    printf '%-14s %-6s %8s  %s  %s\n' "$cname" "$crc" "-" "$verdict" "[${kinds% }]"
done

# ---- the launch-pipelining census (r475, PR #462) ------------------------------------------------
# The combine's loads-first instantiation (kn) and its w_down L2 prefetch (pfc), the down dots' compile-time
# K loop (bpr) and their w_up prefetch (pf), and v = silu(lo/hc) + its Q8_1 moved into the rows8 up launch
# (qv) are all BIT-IDENTICAL to the kernels they replace -- so no text arm and no op matrix can see them, and
# a shape gate that silently stops matching reads the same text.  The census line carries the decision set;
# this section is its oracle.  On RDNA3_0/RDNA4 at a q8 lowrank-256 shape (n_embd 2048, hc 4, hc_dim 8192)
# the shipping default must report the full set, and the kill switch must report every field stood down
# WITH the shipping default's text.  Anywhere else the decision must not fire: another arch reads pipe=0, and
# a qwen4exp class whose shape does not match (low rank 320, n_embd 2560) reads pipe=1 with every field 0.
# Both directions fail, so the arm cannot pass by never running.
pipe_fields() { # $1 = census log, $2 = the n_tokens whose line to read -> "pipe kn pfc bpr pf qv"
    awk -v want="nt=$2 " 'index($0, "hc up: ") {
        if (!index($0, want)) next
        n = split($0, f, " "); p=kn=pfc=bpr=pf=qv="-"
        for (i = 1; i <= n; ++i) {
            if (f[i] ~ /^pipe=/) p   = substr(f[i], 6)
            if (f[i] ~ /^kn=/)   kn  = substr(f[i], 4)
            if (f[i] ~ /^pfc=/)  pfc = substr(f[i], 5)
            if (f[i] ~ /^bpr=/)  bpr = substr(f[i], 5)
            if (f[i] ~ /^pf=/)   pf  = substr(f[i], 4)
            if (f[i] ~ /^qv=/)   qv  = substr(f[i], 4)
        }
        print p, kn, pfc, bpr, pf, qv; exit
    }' "$1"
}
census_case pipe_off "GGML_CUDA_HC_UP_CENSUS=1 GGML_CUDA_HC_MIX_PIPE=0"
pipe_off_text() { HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" \
    -c "$CTX" $EXTRA_ARGS -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn "$@"; }
GGML_CUDA_HC_MIX_PIPE=0 pipe_off_text > "$KEEPOUT/pipe_off_text.log" 2>&1
PIPE_TEXT_RC=$?
read -r on_pipe  on_kn  on_pfc  on_bpr  on_pf  on_qv  < <(pipe_fields "$KEEPOUT/census.log" 1)
read -r off_pipe off_kn off_pfc off_bpr off_pf off_qv < <(pipe_fields "$KEEPOUT/pipe_off.log" 1)
pipe_arch_dev="$(HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" "$LLAMA_CLI" --list-devices 2>/dev/null | grep -o 'gfx[0-9]*' | head -1)"
case "$pipe_arch_dev" in
    gfx1100|gfx1101|gfx1102|gfx120[0-9]) pipe_arch=1 ;;
    *)                                   pipe_arch=0 ;;
esac
echo
# Does the `census` line carry the pipelining decision at all?  The `pipe=/kn=/pfc=/bpr=/pf=/qv=` fields are
# printed only by the Q8_0/IQ4_NL fused HC_MIX up kernel (`hc-mix.cu`); the BF16 mixer's up census line
# (`bf16-lowrank256` / `bf16-band320`) carries no pipe fields, and a chain-class model prints no `hc up:`
# line at all.  There is no pipelining decision on those classes, so grading it (or its stand-down switch)
# there is a gate-calibration error, not a delivery defect (r697 I9 finding; campaign R6a).
echo "launch pipelining census (device ${pipe_arch_dev:-unknown}, mixer ${MIXER:-unknown}, lowrank ${LOWRANK:-unknown}):"
on_set="${on_pipe:-?} ${on_kn:-?} ${on_pfc:-?} ${on_bpr:-?} ${on_pf:-?} ${on_qv:-?}"
off_set="${off_pipe:-?} ${off_kn:-?} ${off_pfc:-?} ${off_bpr:-?} ${off_pf:-?} ${off_qv:-?}"
census_has_up_line=0
grep -q 'hc up:' "$KEEPOUT/census.log" 2>/dev/null && census_has_up_line=1
pipe_decision=0
[ "${on_pipe:--}" != "-" ] && pipe_decision=1
if [ "$pipe_decision" = 0 ]; then
    if [ "$census_has_up_line" = 1 ]; then
        verdict="reported (mixer ${MIXER:-unknown}: the up-census line has no pipe= fields -- the launch-pipelining decision exists only on the Q8_0/IQ4_NL fused HC_MIX class)"
    else
        verdict="reported (no 'hc up:' line: this class builds no GGML_OP_HC_MIX to census)"
    fi
elif [ "$pipe_arch" = 1 ] && [ "$MIXER" = q8 ] && [ "$LOWRANK" = 256 ]; then
    if [ "$on_set" = "1 2 1 256 1 1" ]; then
        verdict="ok [pipe=$on_set]"
    elif [ "$on_kn" = "-" ]; then
        verdict="FAIL (no 'hc up:' line at nt=1 on a q8 lowrank-256 class: the census is not reachable)"
    else
        verdict="FAIL (pipe=$on_set, expected 1 2 1 256 1 1: the pipelining stopped matching its own shape)"
    fi
elif [ "$pipe_arch" = 1 ]; then
    if [ "$on_set" = "1 0 0 0 0 0" ]; then
        verdict="ok (no shape here matches: pipe=1, every sub-path 0)"
    else
        verdict="FAIL (pipe=$on_set on a shape the gates do not cover: nothing may fire here)"
    fi
elif [ "$on_set" = "0 0 0 0 0 0" ]; then
    verdict="ok (not RDNA3_0/RDNA4: the decision is off)"
else
    verdict="FAIL (pipe=$on_set off RDNA3_0/RDNA4: the arch gate is not holding)"
fi
case "$verdict" in FAIL*) fails=$((fails+1));; reported*) warns=$((warns+1));; esac
printf '%-14s %-6s %8s  %s\n' "pipe" "$(cat "$KEEPOUT/census.rc" 2>/dev/null || echo 1)" "-" "$verdict"
if [ "$(cat "$KEEPOUT/census.rc" 2>/dev/null || echo 1)" -ne 0 ] || [ "$(cat "$KEEPOUT/pipe_off.rc" 2>/dev/null || echo 1)" -ne 0 ] || [ "$PIPE_TEXT_RC" -ne 0 ]; then
    echo "FAIL: a pipelining arm exited $( [ "$(cat "$KEEPOUT/census.rc" 2>/dev/null || echo 1)" -ne 0 ] && cat "$KEEPOUT/census.rc" || { [ "$(cat "$KEEPOUT/pipe_off.rc" 2>/dev/null || echo 1)" -ne 0 ] && cat "$KEEPOUT/pipe_off.rc" || echo "$PIPE_TEXT_RC"; } )"; fails=$((fails+1))
elif [ "$pipe_decision" = 0 ]; then
    if [ "$off_set" != "$on_set" ]; then
        echo "FAIL: GGML_CUDA_HC_MIX_PIPE=0 changed the field set from '$on_set' to '$off_set' on a class with no pipe decision"; fails=$((fails+1))
    else
        echo "  pipe_off: inert (no pipe decision on this class; switch arms read '$off_set' either way)"
    fi
elif [ "$off_set" != "0 0 0 0 0 0" ]; then
    echo "FAIL: GGML_CUDA_HC_MIX_PIPE=0 reads pipe=$off_set -- the switch does not stand the decision down"; fails=$((fails+1))
else
    echo "  pipe_off: pipe=$off_set (the switch stands every sub-path down)"
fi
read -r pipe_off_chars pipe_off_sha < <(python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/pipe_off_text.log" 2>/dev/null |
    sed -n 's/^\([0-9]*\) chars sha=\([0-9a-f]*\)$/\1 \2/p' | head -1)
if [ -n "$pipe_off_sha" ] && { [ "$pipe_off_sha" != "${SHA_OF[defaults]:-}" ] || [ "$pipe_off_chars" != "${CHARS_OF[defaults]:-}" ]; }; then
    echo "FAIL: GGML_CUDA_HC_MIX_PIPE=0 moved the text ($pipe_off_chars chars $pipe_off_sha) off the shipping default (${CHARS_OF[defaults]:-?} chars ${SHA_OF[defaults]:-?}) -- the pipelining is not bit-identical"; fails=$((fails+1))
else
    echo "  pipe off text: ${pipe_off_chars:-?} chars ${pipe_off_sha:-none} == the shipping default"
fi

# ---- the qwen4exp shared-expert gate fold (r441) ------------------------------------------------
# `ggml_cuda_hc_shexp_fold_try_fuse` DELETES the shared-expert gate's `mul_mat_vec_f` launch and recomputes
# it inside the combine that reads its ADD, so its whole claim is bit-identity -- and a fold that silently
# stops matching runs the launch again and reads the SAME text, which is why the census is the other half.
# It fires only on a model whose shared-expert gate ADD is the block_out of a fused combine+mix, so a class
# without that chain reports (both arms silent) instead of failing; a switch that does not silence it fails.
# The `defaults` arm above already ran with the fold ON (no env), so its text is the ON side of the pair.
SHEXP_ON_LOG="$KEEPOUT/census.log"   # the up-census arm carries GGML_CUDA_HC_SHEXP_LOG=1 too
echo
shexp_off_text() { HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS \
    -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn "$@"; }
GGML_CUDA_FUSE_HC_SHEXP_GATE=0 shexp_off_text   > "$KEEPOUT/shexp_off_text.log"   2>&1
SHEXP_TEXT_RC=$?
GGML_CUDA_HC_SHEXP_LOG=1 GGML_CUDA_FUSE_HC_SHEXP_GATE=0 shexp_off_text -lv 4 > "$KEEPOUT/shexp_off_census.log" 2>&1
SHEXP_CEN_RC=$?
shexp_on_kinds="$(sed -n 's/.*hc_shexp_fold: \([^ ]*\) .*/\1/p' "$SHEXP_ON_LOG" 2>/dev/null | sort -u | tr '\n' ' ')"
shexp_off_kinds="$(sed -n 's/.*hc_shexp_fold: \([^ ]*\) .*/\1/p' "$KEEPOUT/shexp_off_census.log" 2>/dev/null | sort -u | tr '\n' ' ')"
read -r sh_off_chars sh_off_sha < <(python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/shexp_off_text.log" 2>/dev/null |
    sed -n 's/^\([0-9]*\) chars sha=\([0-9a-f]*\)$/\1 \2/p' | head -1)
if [ "$SHEXP_TEXT_RC" -ne 0 ] || [ "$SHEXP_CEN_RC" -ne 0 ]; then
    echo "FAIL: a shared-expert fold arm exited $( [ "$SHEXP_TEXT_RC" -ne 0 ] && echo $SHEXP_TEXT_RC || echo $SHEXP_CEN_RC )"; fails=$((fails+1))
elif [ -n "$sh_off_sha" ] && { [ "$sh_off_sha" != "${SHA_OF[defaults]:-}" ] || [ "$sh_off_chars" != "${CHARS_OF[defaults]:-}" ]; }; then
    echo "FAIL: GGML_CUDA_FUSE_HC_SHEXP_GATE=0 moved the text ($sh_off_chars chars $sh_off_sha) off the shipping default (${CHARS_OF[defaults]:-?} chars ${SHA_OF[defaults]:-?}) -- the fold is not bit-identical"; fails=$((fails+1))
else
    echo "  shexp fold off text: ${sh_off_chars:-?} chars ${sh_off_sha:-none} == the shipping default"
fi
if [ -n "$shexp_off_kinds" ]; then
    echo "FAIL: GGML_CUDA_FUSE_HC_SHEXP_GATE=0 still logged 'hc_shexp_fold' [${shexp_off_kinds% }] -- the switch does not disable its fold"; fails=$((fails+1))
elif [ -z "$shexp_on_kinds" ]; then
    echo "  shexp fold census: reported (no 'hc_shexp_fold' line: this class has no shared-expert gate feeding a fused combine)"; warns=$((warns+1))
else
    echo "  shexp fold census: ok [${shexp_on_kinds% }] (silent with the switch off)"
fi

# ---- the long-prompt hc_gate_mix prefill census (T >= 256 RDNA4 / >= 512 RDNA3) ---------------
# The short 13-token PROMPT above never crosses the hc_gate_mix prefill threshold.
# Drive a deterministic ~700-token prompt (-ub 512, -n 1, -lv 4) across three explicit modes:
#   mode=1 (default) : IQ4_NL/Q8_0 hc_*_up must fire via the exact INT8-WMMA path on RDNA4 AND RDNA3/3.5
#                      (`i8_exact > 0` on both, r604); BF16 hc_*_up stays silent (opt-in only).
#   mode=2 (opt-in)  : must emit `hc_gate_mix:` for IQ4_NL/Q8_0/BF16 hc_*_up on RDNA3/3.5/4.
#   mode=0 (off)     : must stay completely silent (zero `hc_gate_mix:` lines).
echo
GM_PROMPT_FILE="$KEEPOUT/gatemix_prompt.txt"
python3 - "$GM_PROMPT_FILE" << 'PY'
import sys
line = "The quick brown fox jumps over the lazy dog while testing prefill hyperconnection gating. "
open(sys.argv[1], "w", encoding="utf-8").write(line * 40 + "\n")
PY
gatemix_run() {
    HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" \
        -c "$CTX" -ub 512 $EXTRA_ARGS -f "$GM_PROMPT_FILE" -n 1 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4 "$@"
}
LLAMA_HC_GATEMIX=2 gatemix_run > "$KEEPOUT/gatemix_m2.log" 2>&1; GM_M2_RC=$?
LLAMA_HC_GATEMIX=1 gatemix_run > "$KEEPOUT/gatemix_m1.log" 2>&1; GM_M1_RC=$?
LLAMA_HC_GATEMIX=0 gatemix_run > "$KEEPOUT/gatemix_m0.log" 2>&1; GM_M0_RC=$?
gm_m2_line="$(grep -m1 'hc_gate_mix:' "$KEEPOUT/gatemix_m2.log" 2>/dev/null || true)"
gm_m1_line="$(grep -m1 'hc_gate_mix:' "$KEEPOUT/gatemix_m1.log" 2>/dev/null || true)"
gm_m0_line="$(grep -m1 'hc_gate_mix:' "$KEEPOUT/gatemix_m0.log" 2>/dev/null || true)"
gm_arch=0
case "$pipe_arch_dev" in
    gfx110[0-2]|gfx115[0-9]|gfx120[0-9]) gm_arch=1 ;;
esac
gm_rdna4=0
case "$pipe_arch_dev" in
    gfx120[0-9]) gm_rdna4=1 ;;
esac
gm_up_type="$(types_of "$MODEL" 2>/dev/null | awk '/blk\.0\.hc_attn_up\.weight/{print $2; exit}')"
gm_wtype_ok=0
gm_exact_type=0
case "$gm_up_type" in
    IQ4_NL|Q8_0) gm_wtype_ok=1; gm_exact_type=1 ;;
    BF16)        gm_wtype_ok=1 ;;
esac
echo "long-prompt hc_gate_mix census (device ${pipe_arch_dev:-unknown}, blk.0 hc_attn_up=${gm_up_type:-unknown}):"
if [ "$GM_M2_RC" -ne 0 ] || [ "$GM_M1_RC" -ne 0 ] || [ "$GM_M0_RC" -ne 0 ]; then
    echo "FAIL: a long-prompt hc_gate_mix arm exited (m2=$GM_M2_RC m1=$GM_M1_RC m0=$GM_M0_RC)"; fails=$((fails+1))
else
    if [ -n "$gm_m0_line" ]; then
        echo "FAIL: LLAMA_HC_GATEMIX=0 still logged '$gm_m0_line' -- kill switch did not silence hc_gate_mix"; fails=$((fails+1))
    else
        echo "  mode=0 (off): silent"
    fi
    if [ "$gm_arch" = 1 ] && [ "$gm_exact_type" = 1 ]; then
        if [ -z "$gm_m1_line" ]; then
            echo "FAIL: default LLAMA_HC_GATEMIX=1 logged no 'hc_gate_mix:' line on ${pipe_arch_dev} (${gm_up_type}) -- the default-on generalized path did not fire"; fails=$((fails+1))
        elif ! printf '%s' "$gm_m1_line" | grep -q 'i8_exact=[1-9]'; then
            echo "FAIL: default LLAMA_HC_GATEMIX=1 on ${pipe_arch_dev} did not report i8_exact>0 ('$gm_m1_line') -- exact IQ4_NL/Q8_0 path must serve both RDNA4 and RDNA3/3.5"; fails=$((fails+1))
        else
            echo "  mode=1 (default): ok [$gm_m1_line]"
        fi
    elif [ "$gm_arch" = 1 ] && [ "$gm_up_type" = BF16 ]; then
        if [ -n "$gm_m1_line" ]; then
            echo "FAIL: default LLAMA_HC_GATEMIX=1 admitted BF16 hc_*_up ('$gm_m1_line') -- BF16 is opt-in (mode=2) under shipping hipBLASLt"; fails=$((fails+1))
        else
            echo "  mode=1 (default): silent (BF16 hc_*_up is opt-in via mode=2)"
        fi
    else
        echo "  mode=1 (default): ${gm_m1_line:-silent (arch/wtype not in the default set)}"
    fi
    if [ "$gm_arch" = 1 ] && [ "$gm_wtype_ok" = 1 ]; then
        if [ -z "$gm_m2_line" ]; then
            echo "FAIL: LLAMA_HC_GATEMIX=2 logged no 'hc_gate_mix:' line on ${pipe_arch_dev} (${gm_up_type})"; fails=$((fails+1))
        else
            echo "  mode=2 (opt-in): ok [$gm_m2_line]"
        fi
    elif [ -n "$gm_m2_line" ]; then
        echo "  mode=2 (opt-in): ok [$gm_m2_line]"
    else
        echo "  mode=2 (opt-in): reported (arch=${pipe_arch_dev:-unknown} wtype=${gm_up_type:-unknown} not in IQ4_NL/Q8_0/BF16 RDNA3/4 set)"; warns=$((warns+1))
    fi
fi

echo
# ---- the DSV4_HC_POST -> RMS_NORM -> MUL fusion census (r566) ------------------------------------
# The post op and the post+rms+mul window are bit-identical to the chain (r566).  Force the post op on
# a long-prompt prefill graph and prove the HC_POST_RMS matcher is reached (`fused=1`), and that its
# kill switch silences it -- the post op's gated folding would otherwise pre-empt the three-op window.
post_rms_run() {
    HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" \
        -c "$CTX" -ub 512 $EXTRA_ARGS -f "$GM_PROMPT_FILE" -n 1 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4 "$@"
}
LLAMA_FUSED_DSV4_HC_POST=1 GGML_CUDA_HC_POST_RMS_DEBUG=1 post_rms_run > "$KEEPOUT/postrms_on.log" 2>&1; PR_ON_RC=$?
LLAMA_FUSED_DSV4_HC_POST=1 GGML_CUDA_HC_POST_RMS_DEBUG=1 GGML_CUDA_HC_POST_RMS=0 post_rms_run > "$KEEPOUT/postrms_off.log" 2>&1; PR_OFF_RC=$?
pr_on="$(grep -c 'hc-post-rms:.*fused=1' "$KEEPOUT/postrms_on.log" 2>/dev/null || true)"
pr_off="$(grep -c 'hc-post-rms:' "$KEEPOUT/postrms_off.log" 2>/dev/null || true)"
echo "DSV4_HC_POST -> RMS_NORM -> MUL fusion census:"
if [ "$PR_ON_RC" -ne 0 ] || [ "$PR_OFF_RC" -ne 0 ]; then
    echo "FAIL: a post+rms census arm exited (on=$PR_ON_RC off=$PR_OFF_RC)"; fails=$((fails+1))
else
    if [ "${pr_on:-0}" -lt 1 ]; then
        echo "FAIL: GGML_CUDA_HC_POST_RMS_DEBUG=1 logged no 'hc-post-rms: ... fused=1' line -- the post+rms matcher is not reachable on this prefill graph"; fails=$((fails+1))
    else
        echo "  on: ok [${pr_on} fused=1 line(s)]"
    fi
    if [ "${pr_off:-0}" -ne 0 ]; then
        echo "FAIL: GGML_CUDA_HC_POST_RMS=0 still logged 'hc-post-rms:' -- the switch did not silence the matcher"; fails=$((fails+1))
    else
        echo "  off (GGML_CUDA_HC_POST_RMS=0): silent"
    fi
fi

echo
# ---- prefill-width DSV4_HC_PRE/_POST exactness (r734, contributor PR #717) -----------------------
# The text arms above run a ~13-token prompt, so they never reach the vectorized pre/post kernels in
# dsv4-hc.cu (`dsv4_hc_pre_vec` / `dsv4_hc_post_vec`, n_tokens >= 32).  r566's exactness claim (both
# ops == the unfused chain) held only for the scalar path until those kernels got the same explicit
# RN mul/add helpers and the 16-byte pre path stopped taking the BF16 side-copy cases.  Compare full
# logits at a prefill-width ubatch: the op arms (pre op, post op with its default fused path, and the
# standalone post_vec arm) must be bit-identical to the true chain (<= 0.000005 mean KLD, >= 99.99 %
# same-top-p).  The KLD base is large, so it lives on disk, never /tmp.
KLD_CTX="${KLD_CTX:-128}"
KLD_CHUNKS="${KLD_CHUNKS:-2}"
KLD_BASE_DIR="${KLD_BASE_DIR:-$HOME/.cache/rdna-boosts/gates}"
LLAMA_PPL="${LLAMA_PPL:-$(dirname "$LLAMA_CLI")/llama-perplexity}"
echo "prefill-width DSV4_HC_PRE/_POST exactness (ctx=$KLD_CTX ub=$KLD_CTX chunks=$KLD_CHUNKS):"
if [ ! -x "$LLAMA_PPL" ]; then
    echo "FAIL: llama-perplexity not executable: $LLAMA_PPL" >&2; fails=$((fails+1))
elif ! mkdir -p "$KLD_BASE_DIR"; then
    echo "FAIL: cannot create KLD base dir: $KLD_BASE_DIR" >&2; fails=$((fails+1))
else
    KLD_RUN_DIR="$(mktemp -d "$KLD_BASE_DIR/hc-prefill-XXXXXX" 2>/dev/null)" || KLD_RUN_DIR=""
    if [ -z "$KLD_RUN_DIR" ]; then
        echo "FAIL: cannot create a temp dir under $KLD_BASE_DIR" >&2; fails=$((fails+1))
    else
        KLD_BASE="$KLD_RUN_DIR/chain.kld"
        KLD_CHAIN_ENV="LLAMA_FUSED_HC_MIX=0 LLAMA_FUSED_HC_COMBINE=0 LLAMA_FUSED_DSV4_HC_PRE=0 LLAMA_FUSED_DSV4_HC_POST=0 GGML_CUDA_HC_POST_RMS=0"
        # shellcheck disable=SC2086
        env $KLD_CHAIN_ENV HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" timeout "$TIME_LIMIT" "$LLAMA_PPL" \
            -m "$MODEL" -f "$GM_PROMPT_FILE" -c "$KLD_CTX" --chunks "$KLD_CHUNKS" \
            $EXTRA_ARGS -b "$KLD_CTX" -ub "$KLD_CTX" --kl-divergence-base "$KLD_BASE" \
            > "$KEEPOUT/kld_chain.log" 2>&1
        kld_chain_rc=$?
        if [ "$kld_chain_rc" -ne 0 ] || [ ! -s "$KLD_BASE" ]; then
            echo "FAIL: chain KLD base arm exited $kld_chain_rc (base missing/empty)" >&2; fails=$((fails+1))
        else
            for arm in \
                "pre_op:LLAMA_FUSED_DSV4_HC_PRE=1" \
                "post_op:LLAMA_FUSED_DSV4_HC_POST=1" \
                "post_vec:LLAMA_FUSED_DSV4_HC_POST=1 GGML_CUDA_HC_POST_RMS=0"; do
                kname="${arm%%:*}"
                kenvs="${arm#*:}"
                klog="$KEEPOUT/kld_${kname}.log"
                # shellcheck disable=SC2086
                env $KLD_CHAIN_ENV $kenvs HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
                    timeout "$TIME_LIMIT" "$LLAMA_PPL" -m "$MODEL" -f "$GM_PROMPT_FILE" \
                    -c "$KLD_CTX" --chunks "$KLD_CHUNKS" $EXTRA_ARGS -b "$KLD_CTX" -ub "$KLD_CTX" \
                    --kl-divergence-base "$KLD_BASE" --kl-divergence > "$klog" 2>&1
                krc=$?
                mean_kld="$(sed -n 's/^Mean    KLD:[[:space:]]*\([^[:space:]]*\).*/\1/p' "$klog" | head -1)"
                top_p="$(sed -n 's/^Same top p:[[:space:]]*\([^[:space:]]*\).*/\1/p' "$klog" | head -1)"
                if [ "$krc" -ne 0 ] || [ -z "$mean_kld" ] || [ -z "$top_p" ]; then
                    echo "  $kname: FAIL (rc=$krc, no KLD verdict in log)"
                    fails=$((fails+1))
                elif awk -v k="$mean_kld" -v p="$top_p" 'BEGIN {
                        kk = k + 0; pp = p + 0;
                        lk = tolower(k); lp = tolower(p);
                        if (lk ~ /nan|inf/ || lp ~ /nan|inf/) exit 1;
                        if (kk < 0) kk = -kk;
                        exit !((kk <= 0.000005) && (pp >= 99.99)) }'; then
                    echo "  $kname: ok (mean KLD $mean_kld / same-top-p $top_p %) -- bit-identical to chain"
                else
                    echo "  $kname: FAIL (mean KLD $mean_kld / same-top-p $top_p % vs chain; expected <= 0.000005 / >= 99.99 %) -- vector path rounds differently"
                    fails=$((fails+1))
                fi
            done
        fi
        rm -rf "$KLD_RUN_DIR"
    fi
fi

echo
# the kernel journal, scoped to this gate's own window (#294)
if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    since_args=()
    [ -n "$GATE_SINCE_TS" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    if out="$("$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" 2>&1)"; then
        echo "PASS: no GPU fault in the kernel journal (since ${GATE_SINCE_TS:-start}) or the arm logs"
    else
        echo "FAIL: a GPU fault was recorded during the arms (since ${GATE_SINCE_TS:-the journal start}):"
        echo "$out" | sed 's/^/      /'
        fails=$((fails + 1))
    fi
fi

if [ "$fails" -ne 0 ]; then
    echo "FAIL: $fails arm(s) failed their grading -- a hard arm moved, a numeric arm left its anchor," \
         "or the shipping default matched neither explicit state (see $KEEPOUT)"
    exit 1
fi
echo "PASS: every hard arm is byte-identical to the arm it is graded against (true chain: $ref_chars" \
     "chars, sha $ref_sha), the shipping default matches an explicit state, and $warns numeric arm(s)" \
     "differ from the chain as documented and match their anchors"
