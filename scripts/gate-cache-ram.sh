#!/usr/bin/env bash
# Prompt-cache footprint gate (issue #482): `--cache-ram` must bound what the cache RESERVES, not only the
# lengths of the states it holds.
#
# WHY THIS EXISTS
#   With LLAMA_SERVER_CACHE_REUSE (default on) a restored or evicted state's buffer goes back to a spare pool
#   and the next save reuses it, resizing it down for the new state.  A `std::vector` resized down keeps its
#   capacity, so a 35 MiB state could live in the multi-GiB buffer a long context left behind: the limit was
#   enforced on `size()` (the LENGTHS), the spare pool's cap summed lengths and capacities inconsistently, and
#   the cache could hold several times `--cache-ram` in resident buffers.  The reporter met it with two
#   ~195k-token slots on a 262144-cell unified cache, `--cache-ram 24576`: 32.3 GiB of anonymous memory in 36
#   large mmap'd regions (11 >= 1 GiB, all carrying the `hg` flag of take()'s MADV_HUGEPAGE), then OOM.
#
#   The fix accounts CAPACITY (the bytes a buffer reserves) and refuses a spare that is much larger than the
#   state it would hold, and it exposes the figure in a `-lv 4` census:
#     - cache footprint: X MiB reserved = Y MiB in N state(s) + Z MiB spare in M buffer(s), limit L MiB
#     - prompt <p>: T tokens, checkpoints: C, S MiB of state, R MiB reserved
#   Neither line exists before r488 -- the cache was invisible at every verbosity -- so a build without them
#   cannot run this gate's oracle at all (that is the pre-fix failure).
#
#   Lazy idle slots (LLAMA_SERVER_LAZY_IDLE_SLOTS, on by default) park resident slots in the KV cache and only
#   fall back to saving a state when parking fails, so this gate runs with the EAGER save (`=0`): every new
#   task publishes the idle slots to the prompt cache, which is what makes the pool's history deterministic.
#
# WHAT IT CHECKS
#   HARD  * the census exists (a build without capacity accounting cannot pass: it cannot bound the pool)
#   HARD  * at EVERY update, `reserved <= limit` (states' reserved bytes plus the spare pool's)
#   HARD  * every cached entry's reserved bytes are at most 2x its state bytes + 32 MiB - the slack take()
#           allows itself.  This is the property issue #482 broke: a small state pinning a large buffer
#   HARD  * the pool really ran (a spare buffer was observed, more than one restore happened) and, in the
#           evict arm, the make-room path really fired - otherwise the accounting checks are vacuous
#   HARD  * the reuse-off arm (LLAMA_SERVER_CACHE_REUSE=0, the reporter's workaround) satisfies the same
#           invariant with no spare buffer at all, so a failure localises to the pool
#   HARD  * every request answered, and no arm aborted (GGML_ASSERT / segfault in its log)
#   HARD  * the keep arms: a restored prompt stays in the cache while its slot runs (LLAMA_SERVER_CACHE_KEEP,
#           default on), so a second request on the same conversation that arrives while the first is still
#           running restores the cached prefix (`cache_n >= prompt tokens - 1`) and the `-lv 4` line says
#           `(entry kept)`; `LLAMA_SERVER_CACHE_KEEP=0` restores the old consume-on-restore behaviour
#           (`cache_n == 0`, no kept line).  Without the kept entry the second request re-processes every token.
#   HARD  * the `keepfull` arm: the same restore with the cache FULL when the restore's `update()` runs.  The kept
#           entry must be last in the eviction order (`states.end()`), so the limit drop evicts an older
#           conversation rather than the entry that just served the restore; the second request must still
#           restore the prefix.  A kept entry spliced to the front passes `keep` (cache had room) and fails this
#           arm, which is the r665 full-cache defect (contributor PR #670).
#   INFO  each arm's resident growth (RSS) and AnonHugePages beside the cache's own figures
#
# Usage:
#   ./gate-cache-ram.sh [--quick] [--keep] [--no-faults]
#
# Environment:
#   LLAMA_SERVER  llama-server binary  (default: ~/llama.cpp/build-rocm/bin/llama-server)
#   MODEL         target GGUF          (default: Qwen3.5-4B Q8_0 -- dense, so host anon memory is the cache's)
#   NGPU          GPUs                 (default: 1 -> HIP_VISIBLE_DEVICES=0)
#   CTX           context              (default: 65536)
#   CYCLES        long/short cycles    (default: 8; --quick halves it)
#   PORT          server port          (default: 18082)
#   KEEPOUT       dir for the per-arm logs (default: mktemp -d)
#
# Exit: 0 = pass, 1 = fail, 2 = usage/startup error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/rocmlib.sh"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
P="$REPO_DIR/prompts"
NGPU="${NGPU:-1}"
CTX="${CTX:-65536}"
CYCLES="${CYCLES:-8}"
PORT="${PORT:-18082}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$KEEPOUT"

QUICK=0
KEEP=0
FAULTS=1
for a in "$@"; do
    case "$a" in
        --quick) QUICK=1 ;;
        --keep) KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        -h|--help) sed -n '2,56p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "usage: $0 [--quick] [--keep] [--no-faults]" >&2; exit 2 ;;
    esac
done
[ "$QUICK" -eq 1 ] && CYCLES=$(( (CYCLES + 1) / 2 ))

case "$NGPU" in
  1) DEVS=0 ;;
  2) DEVS=0,1 ;;
  3) DEVS=0,1,2 ;;
  4) DEVS=0,1,2,3 ;;
  *) DEVS="$NGPU" ;;
esac

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

[ -x "$LLAMA_SERVER" ] || { echo "ERROR: no llama-server at $LLAMA_SERVER" >&2; exit 2; }
[ -f "$MODEL" ]        || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required" >&2; exit 2; }
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ERROR: something is already listening on port $PORT (set PORT=...)" >&2
    exit 2
fi

SRV_PID=""
stop_arm() {
    if [ -n "${SRV_PID:-}" ]; then
        kill "$SRV_PID" 2>/dev/null
        for _ in $(seq 1 60); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -9 "$SRV_PID" 2>/dev/null
        wait "$SRV_PID" 2>/dev/null
        SRV_PID=""
    fi
}
trap stop_arm EXIT

# run_arm <name> <cache-ram MiB> <cycles> [env assignments...]
# Writes $KEEPOUT/<name>/{log.txt,probe.json}; echoes the arm's summary lines.
run_arm() {
    local arm="$1" ram="$2" cycles="$3"; shift 3
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"

    env LD_LIBRARY_PATH="$(rocm_ld_library_path)" \
        HIP_VISIBLE_DEVICES="$DEVS" \
        LLAMA_SERVER_LAZY_IDLE_SLOTS=0 \
        "$@" \
        "$LLAMA_SERVER" -m "$MODEL" \
        -ngl 99 -c "$CTX" -np 2 --kv-unified --cache-ram "$ram" \
        -ub 512 -b 1024 -t 8 --temp 0 --seed 42 --no-webui \
        --host 127.0.0.1 --port "$PORT" -lv 4 > "$dir/log.txt" 2>&1 &
    SRV_PID=$!

    local up=0
    for _ in $(seq 1 600); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { up=1; break; }
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" -ne 1 ]; then
        echo "FAIL  $arm: the server did not come up (see $dir/log.txt)"
        tail -5 "$dir/log.txt" | sed 's/^/      /'
        stop_arm
        return 1
    fi

    python3 - "$PORT" "$cycles" "$dir/probe.json" "$P" "$SRV_PID" <<'PY'
import json, os, sys, urllib.request

port, cycles, out_file, pdir, pid = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]

def slab(path):
    return open(os.path.join(pdir, path), encoding="utf-8").read()

prose = slab("prose-rdna-boosts.txt")
shorts = ["reasoning.txt", "recall.txt", "code-python.txt", "code-reasoning-mixed.txt"]

def vm(key):
    try:
        for line in open("/proc/%s/smaps_rollup" % pid, encoding="utf-8"):
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None

def ask(text, slot):
    body = json.dumps({"prompt": text, "n_predict": 4, "temperature": 0, "cache_prompt": True,
                       "id_slot": slot}).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return r.status

def long_prompt(i):
    return "Summarise this text.\n\n" + prose * 3 + "\n\nLong context variant %d.\n" % i

def short_prompt(i):
    return "Short side request %d.\n\n" % i + "\n".join(slab(shorts[i % len(shorts)]).splitlines()[:20])

samples = {"base": {"rss": vm("Rss"), "huge": vm("AnonHugePages")}, "steps": [], "errors": []}
for c in range(1, cycles + 1):
    for name, text, slot in (("L", long_prompt(c), 1), ("S", short_prompt(c), 0)):
        try:
            ask(text, slot)
        except Exception as e:
            samples["errors"].append("%s%d: %s" % (name, c, e))
        samples["steps"].append({"name": "%s%d" % (name, c), "rss": vm("Rss"), "huge": vm("AnonHugePages")})
        if samples["errors"]:
            break
    if samples["errors"]:
        break
samples["end"] = {"rss": vm("Rss"), "huge": vm("AnonHugePages")}
json.dump(samples, open(out_file, "w"), indent=1)
PY

    stop_arm
    return 0
}

# run_keep_arm <name> <keep-env: default|0>
# Two requests on one cached conversation: the second arrives while the slot that restored the entry is still
# running.  Writes $KEEPOUT/<name>/{log.txt,probe.json}.
run_keep_arm() {
    local arm="$1" keep="$2"
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"

    local keep_env=()
    [ "$keep" = "default" ] || keep_env=("LLAMA_SERVER_CACHE_KEEP=$keep")
    env LD_LIBRARY_PATH="$(rocm_ld_library_path)" \
        HIP_VISIBLE_DEVICES="$DEVS" \
        "${keep_env[@]}" \
        "$LLAMA_SERVER" -m "$MODEL" \
        -ngl 99 -c "$CTX" -np 2 --kv-unified --cache-ram 512 \
        -ub 512 -b 1024 -t 8 --temp 0 --seed 42 --no-webui \
        --host 127.0.0.1 --port "$PORT" -lv 4 > "$dir/log.txt" 2>&1 &
    SRV_PID=$!

    local up=0
    for _ in $(seq 1 600); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { up=1; break; }
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" -ne 1 ]; then
        echo "FAIL  $arm: the server did not come up (see $dir/log.txt)"
        tail -5 "$dir/log.txt" | sed 's/^/      /'
        stop_arm
        return 1
    fi

    python3 - "$PORT" "$dir/probe.json" <<'PY'
import json, sys, urllib.request

port, out_file = sys.argv[1], sys.argv[2]
prompt_a = [10 + i % 200 for i in range(600)]
prompt_b = [300 + i % 200 for i in range(600)]

def post(data, timeout=3600):
    body = json.dumps(data).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.load(r)

res = {"errors": [], "statuses": [], "second_cache_n": None, "second_prompt_n": None,
       "stream_cache_n": None}
try:
    # B takes slot 0 after A, so A is saved to the prompt cache
    for pr in (prompt_a, prompt_b):
        st, d = post({"prompt": pr, "n_predict": 1, "temperature": 0, "cache_prompt": True, "id_slot": 0})
        res["statuses"].append(st)

    body = json.dumps({
        "prompt": prompt_a + [20, 21, 22], "n_predict": 256, "temperature": 0, "ignore_eos": True,
        "cache_prompt": True, "id_slot": 0, "stream": True,
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=3600)
    first = resp.readline()
    if not first:
        raise RuntimeError("empty streaming response")

    st, second = post({"prompt": prompt_a + [30, 31, 32], "n_predict": 1, "temperature": 0,
                       "cache_prompt": True, "id_slot": 1})
    res["statuses"].append(st)
    res["second_cache_n"] = second["timings"]["cache_n"]
    res["second_prompt_n"] = second["timings"]["prompt_n"]

    last_timings = None
    while True:
        line = resp.readline()
        if not line:
            break
        if line.startswith(b"data: "):
            try:
                j = json.loads(line[6:])
            except Exception:
                continue
            if "timings" in j:
                last_timings = j["timings"]
    if last_timings:
        res["stream_cache_n"] = last_timings.get("cache_n")
    resp.close()
except Exception as e:
    res["errors"].append(str(e))

json.dump(res, open(out_file, "w"), indent=1)
PY

    stop_arm
    return 0
}

# run_keep_full_arm <name>
# Same conversation two-request shape as run_keep_arm, but sized so the cache is FULL at the update() that
# follows the restore: on the default dense 4B model at -c 8192 a 600-token state reserves ~170 MiB, so
# --cache-ram 400 holds two entries and not three.  Three sequential prompts leave A and B cached; the
# request continuing A saves C (with A held out, two states fit) and restores A kept; the following
# update() then sees three states and must evict the oldest OTHER entry, not A.  Writes
# $KEEPOUT/<name>/{log.txt,probe.json}.
run_keep_full_arm() {
    local arm="$1"
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"

    env LD_LIBRARY_PATH="$(rocm_ld_library_path)" \
        HIP_VISIBLE_DEVICES="$DEVS" \
        "$LLAMA_SERVER" -m "$MODEL" \
        -ngl 99 -c 8192 -np 2 --kv-unified --cache-ram 400 \
        -ub 512 -b 1024 -t 8 --temp 0 --seed 42 --no-webui \
        --host 127.0.0.1 --port "$PORT" -lv 4 > "$dir/log.txt" 2>&1 &
    SRV_PID=$!

    local up=0
    for _ in $(seq 1 600); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { up=1; break; }
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" -ne 1 ]; then
        echo "FAIL  $arm: the server did not come up (see $dir/log.txt)"
        tail -5 "$dir/log.txt" | sed 's/^/      /'
        stop_arm
        return 1
    fi

    python3 - "$PORT" "$dir/probe.json" <<'PY'
import json, sys, urllib.request

port, out_file = sys.argv[1], sys.argv[2]
prompt_a = [10 + i % 200 for i in range(600)]
prompt_b = [300 + i % 200 for i in range(600)]
prompt_c = [50 + i % 150 for i in range(600)]

def post(data, timeout=3600):
    body = json.dumps(data).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.load(r)

res = {"errors": [], "statuses": [], "second_cache_n": None, "second_prompt_n": None,
       "stream_cache_n": None}
try:
    # A, then B, then C on one slot: A and B end up in the prompt cache, C is the slot's live prompt
    for pr in (prompt_a, prompt_b, prompt_c):
        st, d = post({"prompt": pr, "n_predict": 1, "temperature": 0, "cache_prompt": True, "id_slot": 0})
        res["statuses"].append(st)

    body = json.dumps({
        "prompt": prompt_a + [20, 21, 22], "n_predict": 256, "temperature": 0, "ignore_eos": True,
        "cache_prompt": True, "id_slot": 0, "stream": True,
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=3600)
    first = resp.readline()
    if not first:
        raise RuntimeError("empty streaming response")

    st, second = post({"prompt": prompt_a + [30, 31, 32], "n_predict": 1, "temperature": 0,
                       "cache_prompt": True, "id_slot": 1})
    res["statuses"].append(st)
    res["second_cache_n"] = second["timings"]["cache_n"]
    res["second_prompt_n"] = second["timings"]["prompt_n"]

    last_timings = None
    while True:
        line = resp.readline()
        if not line:
            break
        if line.startswith(b"data: "):
            try:
                j = json.loads(line[6:])
            except Exception:
                continue
            if "timings" in j:
                last_timings = j["timings"]
    if last_timings:
        res["stream_cache_n"] = last_timings.get("cache_n")
    resp.close()
except Exception as e:
    res["errors"].append(str(e))

json.dump(res, open(out_file, "w"), indent=1)
PY

    stop_arm
    return 0
}

# check_keep_full_arm <name>
check_keep_full_arm() {
    local arm="$1"
    local dir="$KEEPOUT/$arm"
    python3 - "$dir/log.txt" "$dir/probe.json" "$arm" <<'PY'
import json, sys

log_file, probe_file, arm = sys.argv[1], sys.argv[2], sys.argv[3]
log = open(log_file, encoding="utf-8", errors="replace").read()
probe = json.load(open(probe_file))
fails = []

if probe.get("errors"):
    fails.append("%s: request failed: %s" % (arm, probe["errors"][0]))
if any(st != 200 for st in probe.get("statuses", [])):
    fails.append("%s: a request did not return 200: %s" % (arm, probe.get("statuses")))
for bad in ("GGML_ASSERT", "Segmentation fault", "what():"):
    if bad in log:
        fails.append("%s: the server log has `%s`" % (arm, bad))
        break

n_restore = log.count("prompt cache restore took")
n_kept = log.count("entry kept")
n_full = log.count("cache size limit reached")
if n_full < 1:
    fails.append("%s: no `cache size limit reached` eviction -- the cache was not full at the update after restore, "
                 "so this arm is vacuous (check --cache-ram 400 against the model's state size)" % arm)
if n_restore < 1:
    fails.append("%s: no prompt cache restore was logged -- the first request did not restore the cached prompt" % arm)
if n_kept < 1:
    fails.append("%s: no `(entry kept)` restore -- LLAMA_SERVER_CACHE_KEEP did not keep the entry" % arm)
if probe.get("second_cache_n") is None or probe["second_cache_n"] < 599:
    fails.append("%s: the second request restored only %s of 600 cached tokens -- the full-cache update evicted "
                 "the kept entry instead of an older conversation" % (arm, probe.get("second_cache_n")))

print("INFO  %s: %d restore(s), %d kept, %d full-cache eviction(s), second request cache_n=%s prompt_n=%s"
      % (arm, n_restore, n_kept, n_full, probe.get("second_cache_n"), probe.get("second_prompt_n")))
if fails:
    for f in fails:
        print("FAIL  " + f)
    sys.exit(1)
print("PASS  " + arm)
PY
}

# check_keep_arm <name> <0|1 keep expected>
check_keep_arm() {
    local arm="$1" keep="$2"
    local dir="$KEEPOUT/$arm"
    python3 - "$dir/log.txt" "$dir/probe.json" "$arm" "$keep" <<'PY'
import json, sys

log_file, probe_file, arm, keep = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
log = open(log_file, encoding="utf-8", errors="replace").read()
probe = json.load(open(probe_file))
fails = []

if probe.get("errors"):
    fails.append("%s: request failed: %s" % (arm, probe["errors"][0]))
if any(st != 200 for st in probe.get("statuses", [])):
    fails.append("%s: a request did not return 200: %s" % (arm, probe["statuses"]))
for bad in ("GGML_ASSERT", "Segmentation fault", "what():"):
    if bad in log:
        fails.append("%s: the server log has `%s`" % (arm, bad))
        break

n_restore = log.count("prompt cache restore took")
n_kept = log.count("entry kept")
if n_restore < 1:
    fails.append("%s: no prompt cache restore was logged -- the first request did not restore the cached prompt" % arm)
if keep:
    if n_kept < 1:
        fails.append("%s: no `(entry kept)` restore -- LLAMA_SERVER_CACHE_KEEP did not keep the entry" % arm)
    if probe.get("second_cache_n") is None or probe["second_cache_n"] < 599:
        fails.append("%s: the second request restored only %s of 600 cached tokens -- the kept entry did not serve it"
                     % (arm, probe.get("second_cache_n")))
else:
    if n_kept != 0:
        fails.append("%s: %d kept restore(s) with LLAMA_SERVER_CACHE_KEEP=0" % (arm, n_kept))
    if probe.get("second_cache_n") != 0:
        fails.append("%s: the second request restored %s cached tokens with LLAMA_SERVER_CACHE_KEEP=0, wanted 0"
                     % (arm, probe.get("second_cache_n")))

print("INFO  %s: %d restore(s), %d kept, second request cache_n=%s prompt_n=%s"
      % (arm, n_restore, n_kept, probe.get("second_cache_n"), probe.get("second_prompt_n")))
if fails:
    for f in fails:
        print("FAIL  " + f)
    sys.exit(1)
print("PASS  " + arm)
PY
}

# check_arm <name> <limit MiB> <min spares> <min restores> <min evictions> [max spares]
check_arm() {
    local arm="$1" limit="$2" min_spare="$3" min_restore="$4" min_evict="$5" max_spare="${6:-}"
    local dir="$KEEPOUT/$arm"
    python3 - "$dir/log.txt" "$dir/probe.json" "$arm" "$limit" "$min_spare" "$min_restore" "$min_evict" "$max_spare" <<'PY'
import json, re, sys

log_file, probe_file, arm, limit, min_spare, min_restore, min_evict, max_spare = sys.argv[1:9]
limit = float(limit); min_spare = int(min_spare); min_restore = int(min_restore); min_evict = int(min_evict)
max_spare = None if max_spare == "" else int(max_spare)
log = open(log_file, encoding="utf-8", errors="replace").read()
probe = json.load(open(probe_file))
fails = []

# --- the census ---
foot = re.findall(r"cache footprint: ([\d.]+) MiB reserved = ([\d.]+) MiB in (\d+) state\(s\) \+ "
                  r"([\d.]+) MiB spare in (\d+) buffer\(s\), limit ([0-9.]+ MiB|none)", log)
entries = re.findall(r"- prompt 0x[0-9a-f]+: +(\d+) tokens, checkpoints: +(\d+), "
                     r"+([\d.]+) MiB of state, +([\d.]+) MiB reserved", log)

worst_res = 0.0
over = []
for res, states, n, spare, nb, lim in foot:
    res = float(res); limit_line = None if lim == "none" else float(lim.split()[0])
    worst_res = max(worst_res, res)
    if limit_line is not None and res > limit_line + 0.01:
        over.append((res, limit_line))
if over:
    fails.append("%s: %d update(s) reserved more than the limit, e.g. %.1f MiB against %.1f MiB"
                 % (arm, len(over), over[0][0], over[0][1]))

worst_pin = 0.0
for tokens, ck, size, res in entries:
    size = float(size); res = float(res)
    if res > 2.0 * size + 32.0:
        worst_pin = max(worst_pin, res - size)
if worst_pin > 0:
    fails.append("%s: a cached state reserves %.1f MiB more than it holds (take() must refuse a spare more than 2x "
                 "the state)" % (arm, worst_pin))

# --- non-vacuity: the pool and the eviction path really ran ---
spares = max([int(nb) for _, _, _, _, nb, _ in foot] + [0])
spare_mib = max([float(s) for _, _, _, s, _, _ in foot] + [0.0])
n_restore = log.count("prompt cache restore took")
n_reuse = log.count("prompt cache spare buffer reused")
n_evict = log.count("making room for prompt cache entry") + log.count("cache size limit reached") + \
          log.count("cache token limit")
if min_restore and n_restore < min_restore:
    fails.append("%s: only %d prompt-cache restore(s), wanted >= %d -- the pool was not exercised"
                 % (arm, n_restore, min_restore))
# with LLAMA_SERVER_CACHE_KEEP (default on) a restored entry's buffer stays in the cache instead of returning to
# the pool, so a spare is normally recycled and handed out inside one save and never visible in a footprint line;
# the `prompt cache spare buffer reused` TRC line is the direct census that the pool served a save
if min_spare and spares < min_spare and n_reuse < min_spare:
    fails.append("%s: no spare buffer was observed or reused (max %d, reused %d) -- the reuse pool did not run"
                 % (arm, spares, n_reuse))
if min_evict and n_evict < min_evict:
    fails.append("%s: %d eviction(s), wanted >= %d -- the make-room path did not run" % (arm, n_evict, min_evict))
if max_spare is not None and spares > max_spare:
    fails.append("%s: %d spare buffer(s) with the reuse pool off -- the pool must be empty" % (arm, spares))

# --- health ---
if probe.get("errors"):
    fails.append("%s: a request failed: %s" % (arm, probe["errors"][0]))
for bad in ("GGML_ASSERT", "Segmentation fault", "what():"):
    if bad in log:
        fails.append("%s: the server log has `%s`" % (arm, bad))
        break

base = probe["base"]; end = probe["end"]
grow = max([s["rss"] or 0 for s in probe["steps"]] + [end["rss"] or 0]) - (base["rss"] or 0)
huge = (end["huge"] or 0) - (base["huge"] or 0)
print("INFO  %s: %d footprint line(s), worst reserved %.1f MiB of %.1f, %d state line(s), worst entry excess over "
      "2x its state %.1f MiB, max spare %d buffer(s)/%.1f MiB, %d reuse(s), %d restore(s), %d eviction(s), RSS +%.1f MiB, "
      "AnonHugePages +%.1f MiB"
      % (arm, len(foot), worst_res, limit, len(entries), worst_pin, spares, spare_mib,
         n_reuse, n_restore, n_evict, grow, huge))

# a build without the capacity census cannot pass: the accounting that --cache-ram bounds IS the census
if not foot:
    fails.insert(0, "%s: no capacity census (`cache footprint:`) -- this build does not account the bytes the prompt "
                 "cache reserves, so --cache-ram bounds nothing (issue #482)" % arm)
elif not entries:
    fails.insert(0, "%s: no per-entry census (`MiB of state, ... MiB reserved`)" % arm)

if fails:
    for f in fails:
        print("FAIL  " + f)
    sys.exit(1)
print("PASS  " + arm)
PY
}

rc=0
echo "== arm limit: --cache-ram 2048, the pool exercised ($CYCLES cycles, eager save)"
run_arm limit 2048 "$CYCLES" || rc=1
check_arm limit 2048 1 2 0 || rc=1

# a smaller limit than two long-context states, so the make-room loop has to fire
echo "== arm evict: --cache-ram 1024, the make-room path must fire ($((CYCLES * 2)) cycles)"
run_arm evict 1024 "$((CYCLES * 2))" || rc=1
check_arm evict 1024 0 1 1 || rc=1

echo "== arm reuse-off: LLAMA_SERVER_CACHE_REUSE=0 (the reporter's workaround, no pool at all)"
run_arm reuseoff 2048 "$(( (CYCLES + 1) / 2 ))" LLAMA_SERVER_CACHE_REUSE=0 || rc=1
check_arm reuseoff 2048 0 1 0 0 || rc=1

echo "== arm keep: default LLAMA_SERVER_CACHE_KEEP (a restored prompt stays in the cache while its slot runs)"
run_keep_arm keep default || rc=1
check_keep_arm keep 1 || rc=1

echo "== arm keepoff: LLAMA_SERVER_CACHE_KEEP=0 (the kill switch restores consume-on-restore)"
run_keep_arm keepoff 0 || rc=1
check_keep_arm keepoff 0 || rc=1

echo "== arm keepfull: default keep with the cache FULL at the restore's update() (evicts an older entry, not the kept one)"
run_keep_full_arm keepfull || rc=1
check_keep_full_arm keepfull || rc=1

if [ "$rc" -eq 0 ] && [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo "== GPU fault scan"
    local_logs=()
    for f in "$KEEPOUT"/*/log.txt; do [ -f "$f" ] && local_logs+=(--log "$f"); done
    if ! "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" "${local_logs[@]}" >/dev/null 2>&1; then
        echo "FAIL  GPU faults recorded during the gate (run scripts/check-gpu-faults.sh --since \"$GATE_SINCE_TS\" "
        echo "      ${local_logs[*]} for the detail)"
        rc=1
    fi
fi

echo
if [ "$rc" -eq 0 ]; then
    echo "RESULT: PASS (logs: $KEEPOUT)"
else
    echo "RESULT: FAIL (logs: $KEEPOUT)"
fi
[ "$KEEP" -eq 1 ] || echo "(keep the logs with --keep or by naming KEEPOUT=...)"
exit "$rc"
