#!/usr/bin/env bash
# MTMD CPU-projector file mapping gate (`MTMD_MMAP`, block `0018`, contributor PR #511, r534).
#
# WHY THIS EXISTS
#   With the multimodal projector on the CPU (`--no-mmproj-offload`) the mtmd loader READS the projector's
#   weights into an anonymous heap buffer, so a BF16/F16 mmproj's ~600-900 MiB can never be reclaimed by the
#   kernel and counts as RssAnon for the life of the server.  Block `0018` maps the file instead (`mmap`
#   PROT_READ|PROT_WRITE, MAP_PRIVATE, via `ggml_backend_dev_buffer_from_host_ptr`) and points the projector's
#   tensors into it, so the pages are file-backed and reclaimable.  Default ON where it applies; `MTMD_MMAP=0`
#   restores the read path.
#   No text arm can see this class: the mapped and read paths hold the same bytes, so the greedy text is
#   IDENTICAL whether the mapping engaged or not.  The oracles are the mapping census, the process's own
#   RssAnon/RssFile, and the fallback path -- which is what this gate asserts.
#
# WHAT IT CHECKS
#   HARD  * DEFAULT arm (`-lv 4`): the log prints `mtmd_map_cpu_weights: ... <N> MiB of CPU weights mapped
#           from the file` with N > 0, and no crash/OOM marker.  A build with NO mapping line is the
#           pre-amendment binary and FAILS (this gate's negative control)
#   HARD  * KILL-SWITCH arm (`MTMD_MMAP=0`, `-lv 4`): no mapping line, exit 0, no crash marker
#   HARD  * TEXT identity: the same-seed greedy text (no `-lv` on a text arm) is byte-identical between the
#           default and `MTMD_MMAP=0` arms, and non-empty (two arms that captured nothing hash equal)
#   HARD  * MEMORY: the default arm's peak RssAnon is lower than the `MTMD_MMAP=0` arm's by at least 80 % of
#           the MiB the mapping line reports (and at least MIN_SAVING_MIB), and its peak RssFile is higher by
#           the same amount -- the file-backed pages really moved from anonymous memory to the page cache.
#           This is the non-vacuity check: two arms that take the same memory prove nothing
#   HARD  * MISALIGNED FALLBACK: a legal GGUF whose `general.alignment` is 16 and whose data section starts
#           16 mod 32 (so NO tensor offset is 32-aligned) must LOAD via the read path (no mapping line, exit 0,
#           the same greedy text) -- NOT abort.  The CPU host-pointer buffer asserts a 32-byte-aligned pointer
#           (`ggml_backend_cpu_buffer_from_ptr`), so an alignment check that runs AFTER the buffer is created
#           turns this legal file into a SIGABRT; the fixture is built here from the configured mmproj (a copy
#           under --work, never /tmp)
#   HARD  * the GPU journal is clean over the gate's own window (`scripts/check-gpu-faults.sh`; `--no-faults`
#           opts out on a box with no readable journal)
#   INFO  * per-arm peak RssAnon/RssFile, the mapped MiB and the parsed text hash
#   OPTIONAL  `BUGGY_CLI` (a llama-mtmd-cli built from the submitted pre-correction patch): on the misaligned
#           fixture it must FAIL (exit != 0, the abort this gate exists to prevent).  When unset the negative
#           control is reported as not supplied, never silently passed.
#
# Usage:
#   ./gate-mtmd-mmap.sh [--model GGUF] [--mmproj FILE] [--image PNG] [--bin DIR] [--buggy CLI]
#                       [--work DIR] [--devices IDS] [--keep] [--no-faults]
#
# Environment:
#   MTMD_CLI     llama-mtmd-cli binary (default: ~/llama.cpp/build-rocm/bin/llama-mtmd-cli)
#   MODEL        the multimodal text model (default: Qwen3.5-4B Q8_0 on this box)
#   MMPROJ       its CPU-resident projector (default: mmproj-F16.gguf beside MODEL)
#   IMAGE        one image file (default: $REPO_DIR/prompts/gate/cublas-residency-page.png)
#   DEVICES      HIP_VISIBLE_DEVICES (default: 0)
#   NGEN         generated tokens per text arm (default: 48)
#   CTX          -c for every arm (default: 4096)
#   WORK         fixture/gate scratch dir (default: ~/.cache/rdna-boosts/gates/mtmd-mmap; never /tmp --
#                the misaligned fixture is a full copy of the mmproj and would eat tmpfs)
#   EXTRA        extra args for every llama-mtmd-cli arm
#   MIN_SAVING_MIB  floor for the RssAnon drop (default: 64)
#   BUGGY_CLI    optional pre-correction llama-mtmd-cli for the all-fallback negative control
#
# Exit: 0 = PASS, 1 = FAIL (gate), 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MTMD_CLI="${MTMD_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-mtmd-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
MMPROJ="${MMPROJ:-$(dirname "$MODEL")/mmproj-F16.gguf}"
IMAGE="${IMAGE:-$REPO_DIR/prompts/gate/cublas-residency-page.png}"
DEVICES="${DEVICES:-0}"
NGEN="${NGEN:-48}"
CTX="${CTX:-4096}"
WORK="${WORK:-$HOME/.cache/rdna-boosts/gates/mtmd-mmap}"
EXTRA="${EXTRA:-}"
MIN_SAVING_MIB="${MIN_SAVING_MIB:-64}"
BUGGY_CLI="${BUGGY_CLI:-}"
KEEP=0
FAULTS=1

while [ $# -gt 0 ]; do
    case "$1" in
        --keep)      KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        --model)     MODEL="$2"; shift ;;
        --mmproj)    MMPROJ="$2"; shift ;;
        --image)     IMAGE="$2"; shift ;;
        --bin)       MTMD_CLI="$2/llama-mtmd-cli"; shift ;;
        --buggy)     BUGGY_CLI="$2"; shift ;;
        --work)      WORK="$2"; shift ;;
        --devices)   DEVICES="$2"; shift ;;
        -h|--help)   sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

[ -x "$MTMD_CLI" ] || { echo "ERROR: no llama-mtmd-cli at $MTMD_CLI (--bin DIR or MTMD_CLI=...)" >&2; exit 2; }
[ -f "$MODEL" ]    || { echo "ERROR: no model at $MODEL (--model FILE)" >&2; exit 2; }
[ -f "$MMPROJ" ]   || { echo "ERROR: no mmproj at $MMPROJ (--mmproj FILE): the projector must be CPU-resident" >&2; exit 2; }
[ -f "$IMAGE" ]    || { echo "ERROR: no image at $IMAGE (--image FILE)" >&2; exit 2; }
command -v python3 >/dev/null || { echo "ERROR: python3 is required to build the misaligned fixture" >&2; exit 2; }
mkdir -p "$WORK" || exit 2

TMP="$(mktemp -d "${WORK}/run.XXXXXX")" || exit 2
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT

FAILS=0
say()  { printf '%s\n' "$*"; }
ok()   { printf '  PASS  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '  INFO  %s\n' "$*"; }

# ---------------------------------------------------------------- fault window
FAULT_SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
check_faults() {
    [ "$FAULTS" = 1 ] || return 0
    if ! "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$FAULT_SINCE" >"$TMP/faults.log" 2>&1; then
        bad "a real GPU fault was logged during the gate's window (see $TMP/faults.log)"
    fi
}

# ---------------------------------------------------------------- arm runner
# Common arm arguments (the mmproj is added per call so the fallback arm can point at the fixture).  The
# projector is pinned to the CPU (--no-mmproj-offload) because the mapping only applies there; a
# GPU-offloaded projector uses a different buffer type and is not this gate's subject.
COMMON_ARGS=(-m "$MODEL" --no-mmproj-offload --image "$IMAGE"
             -p "Describe the image in one sentence." -n "$NGEN" --seed 42 --temp 0
             -ngl 99 -c "$CTX")
[ -n "$EXTRA" ] && COMMON_ARGS+=($EXTRA)

crash_marker() {
    grep -qiE 'GGML_ASSERT|terminate called|segmentation|Aborted|ROCm error|out of memory|hipErrorOutOfMemory' "$1"
}

# Peak RssAnon / RssFile of one run, sampled from /proc/<pid>/status while llama-mtmd-cli runs (the run takes
# seconds to tens of seconds; the plateau between model load and image encode is what dominates, so a 100 ms
# poll catches the peak).  No `timeout` wrapper: `timeout` forks, so /proc/$! would be timeout's pid, not the
# binary's.  A deadline is enforced in the poll loop instead.
declare -A ANON_KB FILE_KB RC
MAX_ANON=0; MAX_FILE=0
run_measured() {   # run_measured <tag> [ENV=VAL ...]
    local tag="$1"; shift
    local log="$TMP/$tag.log"
    local args=("${COMMON_ARGS[@]}" --mmproj "$MMPROJ")
    MAX_ANON=0; MAX_FILE=0
    if [ "$#" -gt 0 ]; then
        env "$@" HIP_VISIBLE_DEVICES="$DEVICES" "$MTMD_CLI" "${args[@]}" >"$log" 2>&1 &
    else
        env HIP_VISIBLE_DEVICES="$DEVICES" "$MTMD_CLI" "${args[@]}" >"$log" 2>&1 &
    fi
    local pid=$!
    local deadline=$(( $(date +%s) + 900 ))
    while kill -0 "$pid" 2>/dev/null; do
        if [ -r "/proc/$pid/status" ]; then
            local k v
            while IFS=: read -r k v; do
                case "$k" in
                    RssAnon) v="${v% *}"; v="${v//[[:space:]]/}"; [ -n "$v" ] && [ "$v" -gt "$MAX_ANON" ] 2>/dev/null && MAX_ANON="$v" ;;
                    RssFile) v="${v% *}"; v="${v//[[:space:]]/}"; [ -n "$v" ] && [ "$v" -gt "$MAX_FILE" ] 2>/dev/null && MAX_FILE="$v" ;;
                esac
            done < "/proc/$pid/status"
        fi
        if [ "$(date +%s)" -gt "$deadline" ]; then
            kill -TERM "$pid" 2>/dev/null || true
            sleep 1
            kill -KILL "$pid" 2>/dev/null || true
            bad "$tag: llama-mtmd-cli exceeded the 900 s deadline"
            break
        fi
        sleep 0.1
    done
    wait "$pid" 2>/dev/null
    RC[$tag]=$?
    ANON_KB[$tag]="$MAX_ANON"
    FILE_KB[$tag]="$MAX_FILE"
    info "$tag: exit ${RC[$tag]:-?}, peak RssAnon ${MAX_ANON} kB, peak RssFile ${MAX_FILE} kB"
}

# Census arm: needs `-lv 4` for the mtmd INFO line (llama's library INFO is one level above -lv 3).
CENSUS=0
run_census() {   # run_census <tag> [ENV=VAL ...]
    local tag="$1"; shift
    local log="$TMP/$tag.log"
    local args=("${COMMON_ARGS[@]}" --mmproj "$MMPROJ")
    local envs=("$@")
    if [ "${#envs[@]}" -gt 0 ]; then
        env "${envs[@]}" HIP_VISIBLE_DEVICES="$DEVICES" timeout 900 "$MTMD_CLI" "${args[@]}" -lv 4 >"$log" 2>&1
    else
        env HIP_VISIBLE_DEVICES="$DEVICES" timeout 900 "$MTMD_CLI" "${args[@]}" -lv 4 >"$log" 2>&1
    fi
    RC[$tag]=$?
    info "$tag: exit ${RC[$tag]:-?} (census log $(basename "$log"))"
}

# The generated text of a clean (no -lv) arm: drop the logger's `H.MM.SSS.mmm LEVEL` lines and the timing
# footer, keep everything else; refuse an EMPTY stream (two arms that captured nothing hash equal).
text_hash() {
    local n
    sed -E '/^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [IWED] /d; /^\[ Prompt:/d' "$1" \
        | grep -v '^[[:space:]]*$' >"$1.text"
    n=$(wc -c <"$1.text")
    if [ "$n" -lt 200 ]; then
        echo "EMPTY($n)"
        return
    fi
    sha256sum <"$1.text" | cut -c1-12
}

say "== MTMD CPU-projector mapping gate (block 0018, PR #511): default map vs MTMD_MMAP=0 vs misaligned fallback"
say "   binary: $MTMD_CLI"
say "   model:  $MODEL"
say "   mmproj: $MMPROJ  image: $IMAGE"

# ---------------------------------------------------------------- 1. census: default and kill-switch
run_census census_default
if crash_marker "$TMP/census_default.log" || [ "${RC[census_default]:-1}" -ne 0 ]; then
    bad "census_default: exit ${RC[census_default]:-?} or a crash/OOM marker in the log"
fi
MAPPED_MIB="$(sed -n 's/.*mtmd_map_cpu_weights: .*: \([0-9][0-9]*\.[0-9][0-9]*\) MiB of CPU weights mapped from the file.*/\1/p' "$TMP/census_default.log" | head -1)"
if [ -n "${MAPPED_MIB:-}" ]; then
    ok "the default arm maps the CPU projector weights from the file (${MAPPED_MIB} MiB)"
else
    bad "the default arm printed NO \`mtmd_map_cpu_weights: ... mapped from the file\` line -- the build predates the mapping or it did not engage (negative control)"
fi

run_census census_killsw MTMD_MMAP=0
if crash_marker "$TMP/census_killsw.log" || [ "${RC[census_killsw]:-1}" -ne 0 ]; then
    bad "census_killsw (MTMD_MMAP=0): exit ${RC[census_killsw]:-?} or a crash/OOM marker in the log"
fi
if grep -q 'of CPU weights mapped from the file' "$TMP/census_killsw.log"; then
    bad "MTMD_MMAP=0 still printed the mapping line -- the kill switch did not restore the read path"
else
    ok "MTMD_MMAP=0 restores the read path (no mapping line)"
fi

# ---------------------------------------------------------------- 2. memory: peak RssAnon / RssFile
run_measured text_default
run_measured text_killsw MTMD_MMAP=0
if [ "${RC[text_default]:-1}" -ne 0 ] || crash_marker "$TMP/text_default.log"; then
    bad "text_default: exit ${RC[text_default]:-?} or a crash marker"
fi
if [ "${RC[text_killsw]:-1}" -ne 0 ] || crash_marker "$TMP/text_killsw.log"; then
    bad "text_killsw: exit ${RC[text_killsw]:-?} or a crash marker"
fi

# ---------------------------------------------------------------- 3. text identity
HASH_DEFAULT="$(text_hash "$TMP/text_default.log")"
HASH_KILLSW="$(text_hash "$TMP/text_killsw.log")"
info "text default ${HASH_DEFAULT}, MTMD_MMAP=0 ${HASH_KILLSW}"
if [ "$HASH_DEFAULT" != EMPTY* ] && [ "$HASH_DEFAULT" = "${HASH_KILLSW:-?}" ]; then
    ok "one greedy text across the default and kill-switch arms (${HASH_DEFAULT})"
else
    bad "the greedy text MOVED or was empty (default ${HASH_DEFAULT}, MTMD_MMAP=0 ${HASH_KILLSW}) -- the mapping changed the weights"
fi

# Memory accounting, only meaningful when the census parsed a mapped size
if [ -n "${MAPPED_MIB:-}" ]; then
    EXPECT_KB="$(awk -v m="$MAPPED_MIB" 'BEGIN{printf "%.0f", m * 1024}')"
    DROP_KB=$(( ${ANON_KB[text_killsw]:-0} - ${ANON_KB[text_default]:-0} ))
    RISE_KB=$(( ${FILE_KB[text_default]:-0} - ${FILE_KB[text_killsw]:-0} ))
    info "RssAnon drop ${DROP_KB} kB, RssFile rise ${RISE_KB} kB (mapped ${EXPECT_KB} kB, floor ${MIN_SAVING_MIB} MiB)"
    awk -v d="$DROP_KB" -v e="$EXPECT_KB" 'BEGIN{exit !(e > 0 && d >= 0.8 * e)}' \
        && ok "RssAnon drops by >= 80 % of the mapped size (non-vacuity)" \
        || bad "RssAnon dropped only ${DROP_KB} kB against ${EXPECT_KB} kB mapped -- the weights stayed anonymous"
    awk -v d="$DROP_KB" -v m="$((MIN_SAVING_MIB * 1024))" 'BEGIN{exit !(d >= m)}' \
        && ok "RssAnon drop clears the ${MIN_SAVING_MIB} MiB floor" \
        || bad "RssAnon drop (${DROP_KB} kB) is below the ${MIN_SAVING_MIB} MiB floor -- mapping a tiny file proves nothing"
    awk -v r="$RISE_KB" -v e="$EXPECT_KB" 'BEGIN{exit !(r >= 0.8 * e)}' \
        && ok "RssFile rises by >= 80 % of the mapped size (the pages are file-backed)" \
        || bad "RssFile rose only ${RISE_KB} kB against ${EXPECT_KB} kB mapped -- the pages are not file-backed"
fi

# ---------------------------------------------------------------- 4. the misaligned fallback
FIXTURE="$WORK/misaligned-16.gguf"
MISALIGN_MARK="$WORK/.misaligned-16.src"
if [ ! -s "$FIXTURE" ] || [ ! -f "$MISALIGN_MARK" ] || [ "$MMPROJ" -nt "$FIXTURE" ] \
        || [ "$(cat "$MISALIGN_MARK" 2>/dev/null || true)" != "$MMPROJ" ]; then
    info "building the misaligned fixture from $MMPROJ (general.alignment=16, data section 16 mod 32)"
    if python3 - "$MMPROJ" "$FIXTURE" <<'PY'
import struct, sys

src, dst = sys.argv[1], sys.argv[2]
NEW_ALIGN = 16

def die(msg):
    sys.stderr.write("fixture: %s\n" % msg)
    sys.exit(1)

b = open(src, 'rb').read()
if b[:4] != b'GGUF':
    die("not a GGUF file")
ver = struct.unpack_from('<I', b, 4)[0]
if ver not in (2, 3):
    die("unsupported GGUF version %d" % ver)
nt, nkv = struct.unpack_from('<QQ', b, 8)

def rstr(o):
    n = struct.unpack_from('<Q', b, o)[0]
    o2 = o + 8
    if o2 + n > len(b):
        die("truncated string")
    return b[o2:o2 + n], o2 + n

def skip_val(t, o):
    if t in (0, 1, 7): return o + 1
    if t in (2, 3): return o + 2
    if t in (4, 5, 6): return o + 4
    if t in (10, 11, 12): return o + 8
    if t == 8:
        n = struct.unpack_from('<Q', b, o)[0]
        return o + 8 + n
    if t == 9:
        et, o2 = struct.unpack_from('<I', b, o)[0], o + 4
        n, o3 = struct.unpack_from('<Q', b, o2)[0], o2 + 8
        for _ in range(n):
            o3 = skip_val(et, o3)
        return o3
    die("bad value type %d" % t)

# ---- KV section: keep every raw entry, patch/add general.alignment, add a length-tuned dummy string key
o = 24
kvs = []          # (key, type, raw_bytes, value_abs_offset_within_raw_or_None)
old_align = 32
for _ in range(nkv):
    start = o
    key, o = rstr(o)
    t, o = struct.unpack_from('<I', b, o)[0], o + 4
    voff = o - start
    o = skip_val(t, o)
    raw = b[start:o]
    if key == b'general.alignment':
        if t != 4:
            die("general.alignment is not uint32")
        old_align = struct.unpack_from('<I', raw, voff)[0]
        raw = raw[:voff] + struct.pack('<I', NEW_ALIGN) + raw[voff + 4:]
    kvs.append([key, t, raw])
ti_start = o
if not any(k == b'general.alignment' for k, _, _ in kvs):
    kvs.append([b'general.alignment', 4, struct.pack('<Q', 17) + b'general.alignment' + struct.pack('<I', 4) + struct.pack('<I', NEW_ALIGN)])
if old_align == 0:
    die("bad old alignment")

# ---- tensor infos + data blocks
tensors = []
for _ in range(nt):
    name, o = rstr(o)
    nd, o = struct.unpack_from('<I', b, o)[0], o + 4
    dims = []
    for _ in range(nd):
        dims.append(struct.unpack_from('<Q', b, o)[0]); o += 8
    tt, o = struct.unpack_from('<I', b, o)[0], o + 4
    off, o = struct.unpack_from('<Q', b, o)[0], o + 8
    tensors.append([name, nd, dims, tt, off])
hdr_end = o
old_data_off = (hdr_end + old_align - 1) // old_align * old_align
blocks = []
for i, (name, nd, dims, tt, off) in enumerate(tensors):
    if i + 1 < nt:
        size = tensors[i + 1][4] - off
    else:
        size = len(b) - (old_data_off + off)
    if size < 0:
        die("bad tensor offset for %s" % name.decode('utf-8', 'replace'))
    blocks.append((old_data_off + off, size))

# ---- choose a dummy string key length so the new data offset lands 16 mod 32 (not 32-aligned)
def build(k):
    dk = b'x'; dv = b'x' * k
    dummy = [dk, 8, struct.pack('<Q', len(dk)) + dk + struct.pack('<I', 8) + struct.pack('<Q', len(dv)) + dv]
    all_kv = kvs + [dummy]
    kv_bytes = b''.join(e[2] for e in all_kv)
    new_tis = bytearray()
    rel = 0
    for i, (name, nd, dims, tt, off) in enumerate(tensors):
        new_tis += struct.pack('<Q', len(name)) + name + struct.pack('<I', nd)
        for d in dims:
            new_tis += struct.pack('<Q', d)
        new_tis += struct.pack('<I', tt) + struct.pack('<Q', rel)
        rel = (rel + blocks[i][1] + NEW_ALIGN - 1) // NEW_ALIGN * NEW_ALIGN
    n_kv_end = 24 + len(kv_bytes)
    new_hdr_end = n_kv_end + len(new_tis)
    new_data_off = (new_hdr_end + NEW_ALIGN - 1) // NEW_ALIGN * NEW_ALIGN
    return all_kv, kv_bytes, new_tis, new_hdr_end, new_data_off

chosen = None
for k in range(0, 64):
    all_kv, kv_bytes, new_tis, new_hdr_end, new_data_off = build(k)
    if new_data_off % 32 != 0:
        chosen = (k, all_kv, kv_bytes, new_tis, new_hdr_end, new_data_off)
        break
if chosen is None:
    die("could not make the data offset land off the 32-byte boundary")
k, all_kv, kv_bytes, new_tis, new_hdr_end, new_data_off = chosen

head = bytearray(b[:8])
head += struct.pack('<QQ', nt, len(all_kv))
with open(dst, 'wb') as f:
    f.write(head)
    f.write(kv_bytes)
    f.write(new_tis)
    f.write(b'\x00' * (new_data_off - new_hdr_end))
    for off, size in blocks:
        f.write(b[off:off + size])
        f.write(b'\x00' * ((NEW_ALIGN - size % NEW_ALIGN) % NEW_ALIGN))

# ---- validate the artifact: alignment 16, data offset off the 32-byte boundary, no tensor 32-aligned
v = open(dst, 'rb').read()
b = v   # rstr/skip_val read the global buffer: point it at the fixture for the validation pass
vt, vnkv = struct.unpack_from('<QQ', v, 8)
o = 24
align = 32
for _ in range(vnkv):
    key, o = rstr(o)
    t, o = struct.unpack_from('<I', v, o)[0], o + 4
    if key == b'general.alignment':
        align = struct.unpack_from('<I', v, o)[0]
    o = skip_val(t, o)
vti = o
abs_min = None
rel = None
for _ in range(vt):
    name, o = rstr(o)
    nd, o = struct.unpack_from('<I', v, o)[0], o + 4
    o += 8 * nd
    tt, o = struct.unpack_from('<I', v, o)[0], o + 4
    off, o = struct.unpack_from('<Q', v, o)[0], o + 8
    if abs_min is None or off < abs_min:
        abs_min = off
v_data_off = (o + align - 1) // align * align
if align != NEW_ALIGN or v_data_off % 32 == 0 or (v_data_off + (abs_min or 0)) % 32 == 0:
    die("assembled fixture is not misaligned as claimed (align=%d data_off=%d mod32=%d)" % (align, v_data_off, v_data_off % 32))
print("fixture: align=%d data_off=%d mod32=%d tensors=%d first_abs_offset_mod32=%d old_align=%d" %
      (align, v_data_off, v_data_off % 32, vt, (v_data_off + (abs_min or 0)) % 32, old_align))
PY
    then
        printf '%s\n' "$MMPROJ" > "$MISALIGN_MARK"
        ok "misaligned fixture built (general.alignment=16, data offset 16 mod 32)"
    else
        bad "could not build the misaligned fixture from $MMPROJ (python3 rewriter failed)"
    fi
else
    ok "misaligned fixture reused ($FIXTURE)"
fi

if [ -s "$FIXTURE" ]; then
    # census arm on the fixture: it must fall back to the read path -- NO mapping line, exit 0, no crash
    MMPROJ_SAVED="$MMPROJ"
    MMPROJ="$FIXTURE"
    run_census census_fixture
    if [ "${RC[census_fixture]:-1}" -ne 0 ] || crash_marker "$TMP/census_fixture.log"; then
        bad "misaligned fixture: llama-mtmd-cli exited ${RC[census_fixture]:-?} or a crash marker is in the log -- a legal GGUF aborted instead of falling back to the read path"
    fi
    if grep -q 'of CPU weights mapped from the file' "$TMP/census_fixture.log"; then
        bad "misaligned fixture: the build MAPPED a file whose tensors are not 32-byte aligned (the alignment check is missing or too late)"
    else
        ok "misaligned fixture: falls back to the read path (no mapping line)"
    fi
    run_measured text_fixture
    MMPROJ="$MMPROJ_SAVED"
    HASH_FIX="$(text_hash "$TMP/text_fixture.log")"
    info "text misaligned-fallback ${HASH_FIX}"
    if [ "${RC[text_fixture]:-1}" -eq 0 ] && ! crash_marker "$TMP/text_fixture.log" \
            && [ "$HASH_FIX" != EMPTY* ] && [ "$HASH_FIX" = "${HASH_DEFAULT:-?}" ]; then
        ok "misaligned fixture loads with the same greedy text (${HASH_FIX})"
    else
        bad "misaligned fixture text arm failed or moved (exit ${RC[text_fixture]:-?}, hash ${HASH_FIX}, default ${HASH_DEFAULT:-?})"
    fi

    # optional negative control: the pre-correction build must FAIL on the fixture (it asserts in
    # ggml_backend_cpu_buffer_from_ptr), which is what proves this arm is not vacuous
    if [ -n "${BUGGY_CLI:-}" ]; then
        if [ ! -x "$BUGGY_CLI" ]; then
            bad "BUGGY_CLI=$BUGGY_CLI is not executable"
        else
            # the inner bash exits with the CLI's status normally (no signal notice from the outer shell)
            bash -c '
                dev=$1; cli=$2; model=$3; fix=$4; img=$5; ctx=$6; log=$7; shift 7
                HIP_VISIBLE_DEVICES="$dev" timeout 900 "$cli" -m "$model" --mmproj "$fix" \
                    --no-mmproj-offload --image "$img" -c "$ctx" "$@" >"$log" 2>&1
            ' _ "$DEVICES" "$BUGGY_CLI" "$MODEL" "$FIXTURE" "$IMAGE" "$CTX" "$TMP/buggy_fixture.log" \
                -p "Describe the image in one sentence." -n 4 --seed 42 --temp 0 -ngl 99 2>/dev/null
            BRC=$?
            if [ "$BRC" -eq 0 ]; then
                bad "the pre-correction build (BUGGY_CLI) PASSED the misaligned fixture -- the fallback arm is vacuous"
            else
                ok "the pre-correction build fails the misaligned fixture (exit $BRC), as the defect predicts"
            fi
        fi
    else
        info "BUGGY_CLI not supplied: pre-correction negative control skipped (not graded)"
    fi
fi

check_faults

say ""
if [ "$FAILS" -eq 0 ]; then
    say "== PASS: mmproj mapped on the CPU, one greedy text across arms, RssAnon drops by the mapped size, misaligned GGUF falls back"
    [ "$KEEP" = 1 ] || echo "   (logs in $TMP; --keep to inspect)"
    exit 0
fi
say "== FAIL: $FAILS check(s) failed (logs in $TMP)"
[ "$KEEP" = 1 ] || echo "   (re-run with --keep to inspect them)"
exit 1
