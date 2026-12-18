#!/usr/bin/env bash
# Prompt-cache disk persistence & hardening gate (reworked onto upstream server_prompt_cache_disk):
# verifies that `--cache-disk DIR` / `--cache-disk-max-size` / `--cache-disk-min-tokens`
# persists and restores prompt states across server restarts and `--sleep-idle-seconds`
# sleep/wake (with L1 RAM release during sleep) with exact greedy parity, preserves the
# stock `scripts/gate-cache-ram.sh` census format, rejects compat-ID mismatches (KV layout,
# ubatch geometry, and runtime environment namespaces), detects 1-bit payload corruption
# fail-soft (warns, removes corrupted file, recomputes cleanly), handles multi-prompt
# shared prefix reuse across restarts, and enforces `--cache-disk-max-size` eviction + metrics.
#
# Gate 73 (block 0016), contributor PR #559 (@zhq445078388).
#
# Usage:
#   ./gate-cache-disk.sh [--quick] [--keep]
#
# Environment:
#   LLAMA_SERVER    llama-server binary (default: ~/llama.cpp/build-rocm/bin/llama-server)
#   MODEL           primary target GGUF (default: /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf)
#   MODEL_QWEN4EXP  optional qwen4exp GGUF for live LLAMA_QSA_KEYS_ONLY 1->0 compat arm
#   NGPU            GPUs for primary model (default: 1 -> HIP_VISIBLE_DEVICES=0)
#   NGPU_QWEN4EXP   GPUs for MODEL_QWEN4EXP (default: 2 -> HIP_VISIBLE_DEVICES=0,1)
#   CTX             context size (default: 8192)
#   PORT            server port (default: 18083)
#   KEEPOUT         dir for per-arm logs & cache dirs (default: mktemp -d)
#
# Exit: 0 = pass, 1 = fail, 2 = usage/startup error.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/rocmlib.sh" ]; then
    . "$SCRIPT_DIR/rocmlib.sh"
    ROCM_LD="$(rocm_ld_library_path)"
elif [ -f "$SCRIPT_DIR/../../scripts/rocmlib.sh" ]; then
    . "$SCRIPT_DIR/../../scripts/rocmlib.sh"
    ROCM_LD="$(rocm_ld_library_path)"
else
    ROCM_LD="${LD_LIBRARY_PATH:-}"
fi

LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
MODEL_QWEN4EXP="${MODEL_QWEN4EXP:-/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf}"
NGPU="${NGPU:-1}"
NGPU_QWEN4EXP="${NGPU_QWEN4EXP:-2}"
CTX="${CTX:-8192}"
PORT="${PORT:-18083}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$KEEPOUT"

QUICK=0
KEEP=0
for a in "$@"; do
    case "$a" in
        --quick) QUICK=1 ;;
        --keep) KEEP=1 ;;
        -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "usage: $0 [--quick] [--keep]" >&2; exit 2 ;;
    esac
done

devs_for_ngpu() {
    case "$1" in
        1) echo "0" ;;
        2) echo "0,1" ;;
        3) echo "0,1,2" ;;
        4) echo "0,1,2,3" ;;
        *) echo "$1" ;;
    esac
}

DEVS="$(devs_for_ngpu "$NGPU")"
DEVS_Q4E="$(devs_for_ngpu "$NGPU_QWEN4EXP")"

PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1 && python3 -c "import sys" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1 && python -c "import sys" >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "ERROR: python3/python is required" >&2
    exit 2
fi

[ -x "$LLAMA_SERVER" ] || { echo "ERROR: no llama-server at $LLAMA_SERVER" >&2; exit 2; }
[ -f "$MODEL" ]        || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ERROR: something is already listening on port $PORT (set PORT=...)" >&2
    exit 2
fi

cleanup() {
    if [ "$KEEP" -eq 0 ] && [ -n "${KEEPOUT:-}" ] && [ -d "$KEEPOUT" ]; then
        rm -rf "$KEEPOUT"
    fi
}
trap cleanup EXIT

LLAMA_SERVER="$LLAMA_SERVER" \
MODEL="$MODEL" \
MODEL_QWEN4EXP="$MODEL_QWEN4EXP" \
DEVS="$DEVS" \
DEVS_Q4E="$DEVS_Q4E" \
ROCM_LD="$ROCM_LD" \
CTX="$CTX" \
PORT="$PORT" \
KEEPOUT="$KEEPOUT" \
QUICK="$QUICK" \
"$PYTHON_BIN" - <<'PY'
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

SRV = os.environ["LLAMA_SERVER"]
MODEL = os.environ["MODEL"]
MODEL_Q4E = os.environ.get("MODEL_QWEN4EXP", "")
DEVS = os.environ["DEVS"]
DEVS_Q4E = os.environ["DEVS_Q4E"]
ROCM_LD = os.environ["ROCM_LD"]
CTX = os.environ["CTX"]
PORT = int(os.environ["PORT"])
WORK = os.environ["KEEPOUT"]
QUICK = os.environ.get("QUICK", "0") == "1"

# Stock scripts/gate-cache-ram.sh census regexes (must remain unbroken)
RE_FOOT = re.compile(
    r"cache footprint:\s*([\d.]+)\s+MiB reserved\s*=\s*([\d.]+)\s+MiB in\s+(\d+)\s+state\(s\)\s*\+\s*([\d.]+)\s+MiB spare in\s+(\d+)\s+buffer\(s\),\s*limit\s+([0-9.]+ MiB|none)"
)
RE_ENTRY = re.compile(
    r"-\s*prompt\s+(?:0x)?[0-9a-fA-F]+:\s+(\d+)\s+tokens,\s+checkpoints:\s+(\d+),\s+([\d.]+)\s+MiB of state,\s+([\d.]+)\s+MiB reserved"
)
# Upstream server_prompt_cache_disk log lines
RE_DISK_SCAN = re.compile(
    r"disk prompt cache '.*':\s*(\d+)\s+prompts,\s*(\d+)\s+other files,\s*([\d.]+)\s+MiB"
)
RE_DISK_SAVE = re.compile(
    r"saved prompt with\s+(\d+)\s+tokens to disk,\s*([\d.]+)\s+MiB,\s*'([0-9a-f]{16}-[0-9a-f]{32}\.cache)'"
)
RE_DISK_LOAD = re.compile(
    r"loaded prompt with\s+(\d+)\s+tokens from disk,\s*([\d.]+)\s+MiB,\s*'([0-9a-f]{16}-[0-9a-f]{32}\.cache)'"
)
RE_CACHE_NAME = re.compile(r"^([0-9a-f]{16})-[0-9a-f]{32}\.cache$")
RE_ABORT = re.compile(r"GGML_ASSERT|Segmentation fault|Assertion .* failed|terminate called", re.I)

BASE_PROSE = " ".join(
    f"Paragraph {i}: The RDNA4 execution pipeline schedules matrix tiles across waves while preserving deterministic accumulation order across prompt prefill chunks."
    for i in range(1, 55)
)
PROMPT_A = "Topic Alpha:\n" + BASE_PROSE + "\nQuestion: Summarize Alpha in one sentence.\nAnswer:"
PROMPT_B = "Topic Beta:\n" + BASE_PROSE + "\nQuestion: Summarize Beta in one sentence.\nAnswer:"
PROMPT_C = "Topic Gamma:\n" + BASE_PROSE + "\nQuestion: Summarize Gamma in one sentence.\nAnswer:"
PROMPT_SHORT = "Quick check: 2 + 2 = "

def make_env(devs, extra=None):
    e = os.environ.copy()
    if ROCM_LD:
        e["LD_LIBRARY_PATH"] = ROCM_LD
    e["HIP_VISIBLE_DEVICES"] = devs
    e["LLAMA_SERVER_LAZY_IDLE_SLOTS"] = "0"
    if extra:
        e.update(extra)
    return e

def start_srv(args, env, log_path):
    lf = open(log_path, "wb")
    popen_kwargs = dict(stdout=lf, stderr=subprocess.STDOUT, env=env)
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen(
        [SRV, "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "--metrics", "-lv", "4"] + args,
        **popen_kwargs
    )
    t0 = time.time()
    while time.time() - t0 < 240:
        if p.poll() is not None:
            lf.close()
            tail = open(log_path, "r", errors="replace").read()[-1500:]
            raise RuntimeError(f"server exited early rc={p.returncode}\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return p, lf
        except Exception:
            time.sleep(0.4)
    stop_srv(p, lf)
    raise RuntimeError("server health timeout")

def stop_srv(p, lf):
    if p and p.poll() is None:
        # On Windows, Popen.terminate() calls TerminateProcess() and skips server.cpp's
        # console handler (destroy() -> flush_prompt_cache()); send CTRL_BREAK_EVENT first.
        if sys.platform == "win32":
            try:
                p.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                p.terminate()
        else:
            p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if lf:
        lf.close()

def comp(prompt, n_predict=24, id_slot=0, cache_prompt=True):
    body = json.dumps({
        "prompt": prompt, "n_predict": n_predict,
        "temperature": 0.0, "seed": 42, "cache_prompt": cache_prompt, "id_slot": id_slot
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion", data=body,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode("utf-8", errors="replace"))
    return d.get("content", ""), d.get("timings") or {}

def get_metrics():
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as r:
        text = r.read().decode("utf-8", errors="replace")
    out = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:prompt_cache_disk_"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out

def get_rss_mib(pid):
    status_path = f"/proc/{pid}/status"
    if os.path.isfile(status_path):
        with open(status_path, "r", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).WorkingSet64"],
                stderr=subprocess.DEVNULL, text=True, timeout=10
            ).strip()
            return int(out) / (1024.0 * 1024.0)
        except Exception:
            return None
    return None

def read_log(p):
    return open(p, "r", errors="replace").read()

def cache_files(d):
    return sorted(
        os.path.join(d, f) for f in os.listdir(d)
        if RE_CACHE_NAME.match(f)
    )

def compat_ids_in_dir(d):
    ids = set()
    for f in os.listdir(d):
        m = RE_CACHE_NAME.match(f)
        if m:
            ids.add(m.group(1))
    return ids

def tmp_files(d):
    return [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".tmp")]

failures = []
def check(arm, cond, msg):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {arm}: {msg}", flush=True)
    if not cond:
        failures.append(f"{arm}: {msg}")

common_model_args = [
    "-m", MODEL, "-ngl", "99", "-c", CTX, "--kv-unified",
    "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "512"
]

# ARM 1: default-OFF gate-cache-ram.sh regex compatibility & measure state size
log1 = os.path.join(WORK, "arm1.log")
p, lf = start_srv(common_model_args + ["-np", "2", "--cache-ram", "1024"], make_env(DEVS), log1)
try:
    tA0, _ = comp(PROMPT_A, 20, id_slot=1)
    comp(PROMPT_SHORT, 8, id_slot=0)
    comp(PROMPT_B, 20, id_slot=1)
    tA1, _ = comp(PROMPT_A, 20, id_slot=1)
finally:
    stop_srv(p, lf)
s1 = read_log(log1)
foots1 = RE_FOOT.findall(s1)
entries1 = RE_ENTRY.findall(s1)
max_state_mib = max((float(e[2]) for e in entries1), default=32.0)
tight_ram_mib = max(4, int(max_state_mib * 1.25) + 1)
check("arm1_default_off",
      len(foots1) > 0 and len(entries1) > 0 and not RE_DISK_SCAN.search(s1)
      and tA0 == tA1 and not RE_ABORT.search(s1),
      f"foots={len(foots1)} entries={len(entries1)} max_state={max_state_mib:.1f}MiB disk_scan={bool(RE_DISK_SCAN.search(s1))} eq={tA0 == tA1}")

# ARM 2: Upstream --cache-disk spill -> restart -> warm disk restore + greedy parity
d2 = os.path.join(WORK, "arm2_disk")
os.makedirs(d2, exist_ok=True)
log2a, log2b = os.path.join(WORK, "arm2a.log"), os.path.join(WORK, "arm2b.log")
disk_args = common_model_args + [
    "-np", "2", "--cache-ram", str(tight_ram_mib),
    "--cache-disk", d2,
    "--cache-disk-max-size", str(max(2048, tight_ram_mib * 8)),
    "--cache-disk-min-tokens", "0",
]
p, lf = start_srv(disk_args, make_env(DEVS), log2a)
try:
    t2_cold, tm2_cold = comp(PROMPT_A, 24, id_slot=0)
    comp(PROMPT_B, 24, id_slot=1)
    comp("Flush trigger C", 4, id_slot=0)
finally:
    stop_srv(p, lf)
bins2 = cache_files(d2)
tmps2 = tmp_files(d2)
cids2 = compat_ids_in_dir(d2)
fp_base = next(iter(cids2), "")
p, lf = start_srv(disk_args, make_env(DEVS), log2b)
try:
    t2_warm, tm2_warm = comp(PROMPT_A, 24, id_slot=0)
    metrics2 = get_metrics()
finally:
    stop_srv(p, lf)
s2a, s2b = read_log(log2a), read_log(log2b)
m2 = RE_DISK_SCAN.search(s2b)
check("arm2_disk_restart",
      len(bins2) >= 1 and len(tmps2) == 0 and len(cids2) == 1
      and m2 is not None and int(m2.group(1)) >= 1 and int(m2.group(2)) == 0
      and bool(RE_DISK_LOAD.search(s2b))
      and t2_cold == t2_warm
      and tm2_warm.get("prompt_n", 999999) < tm2_cold.get("prompt_n", 0)
      and metrics2.get("llamacpp:prompt_cache_disk_loads_total", 0) >= 1
      and metrics2.get("llamacpp:prompt_cache_disk_load_bytes_total", 0) > 0
      and metrics2.get("llamacpp:prompt_cache_disk_files", 0) >= 1
      and bool(RE_FOOT.search(s2a)) and bool(RE_ENTRY.search(s2a))
      and not RE_ABORT.search(s2a + s2b),
      f"files={len(bins2)} compat={fp_base} scan={m2.groups() if m2 else None} cold_pn={tm2_cold.get('prompt_n')} warm_pn={tm2_warm.get('prompt_n')} loads={metrics2.get('llamacpp:prompt_cache_disk_loads_total')} eq={t2_cold == t2_warm}")

# ARM 3: --sleep-idle-seconds sleep -> L1 RAM RSS release -> wake -> warm disk restore
d3 = os.path.join(WORK, "arm3_disk")
os.makedirs(d3, exist_ok=True)
log3 = os.path.join(WORK, "arm3.log")
arm3_args = common_model_args + [
    "-np", "1", "--cache-ram", str(max(512, tight_ram_mib * 4)),
    "--cache-disk", d3,
    "--cache-disk-max-size", str(max(2048, tight_ram_mib * 8)),
    "--cache-disk-min-tokens", "0",
    "--sleep-idle-seconds", "3",
]
p, lf = start_srv(arm3_args, make_env(DEVS, {"LLAMA_SERVER_LAZY_IDLE_SLOTS": "1"}), log3)
rss_awake = None
rss_sleep = None
slept = False
try:
    t3_pre, _ = comp(PROMPT_A, 24, id_slot=0)
    comp(PROMPT_B, 8, id_slot=0)
    rss_awake = get_rss_mib(p.pid)
    for _ in range(40):
        if "server is entering sleeping state" in read_log(log3):
            slept = True
            break
        time.sleep(0.5)
    time.sleep(1.5)
    rss_sleep = get_rss_mib(p.pid)
    t3_wake, tm3_wake = comp(PROMPT_A, 24, id_slot=0)
finally:
    stop_srv(p, lf)
s3 = read_log(log3)
rss_ok = (rss_awake is not None and rss_sleep is not None and rss_sleep < rss_awake)
rss_msg = f"rss_awake={rss_awake:.1f}MiB rss_sleep={rss_sleep:.1f}MiB" if (rss_awake is not None and rss_sleep is not None) else "rss=n/a"
check("arm3_sleep_wake_rss",
      slept and "server is exiting sleeping state" in s3
      and bool(RE_DISK_LOAD.search(s3)) and rss_ok
      and t3_pre == t3_wake == t2_cold
      and tm3_wake.get("prompt_n", 999999) < tm2_cold.get("prompt_n", 0)
      and not RE_ABORT.search(s3),
      f"slept={slept} {rss_msg} wake_pn={tm3_wake.get('prompt_n')} eq={t3_pre == t3_wake == t2_cold}")

# ARM 4: Compat-ID rejection arms (-ctk/-ctv, -ub, audited delivery env vars, optional qwen4exp)
def replace_flag(args, flag, new_val):
    out = list(args)
    for i in range(len(out) - 1):
        if out[i] == flag:
            out[i + 1] = new_val
            return out
    return out + [flag, new_val]

compat_arms = [
    ("ctkv_f16", [("-ctk", "f16"), ("-ctv", "f16")], None),
    ("ub_256",   [("-ub", "256")], None),
    ("env_disable_fusion", [], {"GGML_CUDA_DISABLE_FUSION": "1"}),
    ("env_qsa_off", [], {"LLAMA_QSA_OFF": "1"}),
    ("env_qsa_derived_vis", [], {"GGML_QSA_DERIVED_VIS": "0"}),
    ("env_moe_kq_f16_glu", [], {"GGML_CUDA_MOE_KQ_F16_GLU": "0"}),
    ("env_pp_attn", [], {"GGML_CUDA_PP_ATTN": "0"}),
    ("env_gdn_hilo", [], {"GGML_CUDA_GDN_HILO": "1"}),
    ("env_moe_cache_mib", [], {"MOE_EXPERT_CACHE_MIB": "8192"}),
    ("env_moe_heatmap", [], {"MOE_EXPERT_HEATMAP": "0"}),
    ("env_gqa6_fold", [], {"GGML_HIP_FA_TILE_GQA6_FOLD": "0"}),
]
for tag, edits, extra_env in compat_arms:
    dc4 = os.path.join(WORK, f"arm4_{tag}_disk")
    shutil.copytree(d2, dc4)
    mod_args = [dc4 if x == d2 else x for x in disk_args]
    for flag, repl_new in edits:
        mod_args = replace_flag(mod_args, flag, repl_new)
    log4 = os.path.join(WORK, f"arm4_{tag}.log")
    p, lf = start_srv(mod_args, make_env(DEVS, extra_env), log4)
    try:
        comp(PROMPT_A, 8, id_slot=0)
    finally:
        stop_srv(p, lf)
    s4 = read_log(log4)
    m4 = RE_DISK_SCAN.search(s4)
    new_cids = compat_ids_in_dir(dc4) - {fp_base}
    check(f"arm4_compat_{tag}",
          m4 is not None and int(m4.group(1)) == 0 and int(m4.group(2)) >= 1
          and not RE_DISK_LOAD.search(s4) and len(new_cids) >= 1
          and not RE_ABORT.search(s4),
          f"scan={m4.groups() if m4 else None} new_compat={sorted(new_cids)} disk_load={bool(RE_DISK_LOAD.search(s4))}")

if not MODEL_Q4E or not os.path.isfile(MODEL_Q4E):
    print(f"[SKIP] arm4_qsa_keys_only: MODEL_QWEN4EXP not found ({MODEL_Q4E})", flush=True)
if MODEL_Q4E and os.path.isfile(MODEL_Q4E):
    d4q = os.path.join(WORK, "arm4_q4e_disk")
    os.makedirs(d4q, exist_ok=True)
    q4e_args = [
        "-m", MODEL_Q4E, "-sm", "layer", "-ncmoe", "12", "-ngl", "99",
        "-c", CTX, "-np", "1", "--kv-unified", "--cache-ram", "2048",
        "--cache-disk", d4q, "--cache-disk-max-size", "4096", "--cache-disk-min-tokens", "0",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "512"
    ]
    log4qa, log4qb = os.path.join(WORK, "arm4_q4e_1.log"), os.path.join(WORK, "arm4_q4e_0.log")
    p, lf = start_srv(q4e_args, make_env(DEVS_Q4E, {"LLAMA_QSA_KEYS_ONLY": "1"}), log4qa)
    try:
        comp(PROMPT_A, 16, id_slot=0)
    finally:
        stop_srv(p, lf)
    cids_q1 = compat_ids_in_dir(d4q)
    p, lf = start_srv(q4e_args, make_env(DEVS_Q4E, {"LLAMA_QSA_KEYS_ONLY": "0"}), log4qb)
    try:
        comp(PROMPT_A, 16, id_slot=0)
    finally:
        stop_srv(p, lf)
    s4qb = read_log(log4qb)
    mqb = RE_DISK_SCAN.search(s4qb)
    cids_q2 = compat_ids_in_dir(d4q) - cids_q1
    check("arm4_qsa_keys_only",
          mqb is not None and int(mqb.group(1)) == 0 and int(mqb.group(2)) >= 1
          and len(cids_q1) == 1 and len(cids_q2) == 1
          and not RE_DISK_LOAD.search(s4qb) and not RE_ABORT.search(s4qb),
          f"compat1={sorted(cids_q1)} compat2={sorted(cids_q2)} scan={mqb.groups() if mqb else None}")

# ARM 5: 1-bit payload corruption -> checksum mismatch -> warn, remove file, recompute cleanly
dc5 = os.path.join(WORK, "arm5_corrupt_disk")
shutil.copytree(d2, dc5)
targets5 = cache_files(dc5)
assert targets5, "no .cache files to corrupt"
for fp in targets5:
    data = bytearray(open(fp, "rb").read())
    data[len(data) // 2] ^= 0x01
    open(fp, "wb").write(data)
log5 = os.path.join(WORK, "arm5_corrupt.log")
p, lf = start_srv([dc5 if x == d2 else x for x in disk_args], make_env(DEVS), log5)
try:
    t5, tm5 = comp(PROMPT_A, 24, id_slot=0)
finally:
    stop_srv(p, lf)
s5 = read_log(log5)
check("arm5_corrupt_payload",
      "payload checksum mismatch" in s5 and "removing '" in s5
      and not RE_DISK_LOAD.search(s5)
      and t5 == t2_cold and not RE_ABORT.search(s5),
      f"mismatch={'payload checksum mismatch' in s5} removed={'removing ' in s5} eq={t5 == t2_cold}")

# ARM 6: Multi-prompt shared-prefix reuse across restarts
shared_hdr = "Shared Reference Document:\n" + BASE_PROSE + "\n"
SP_1 = shared_hdr + "Branch One: State the key theme in one short sentence.\nAnswer:"
SP_2 = shared_hdr + "Branch Two: List one property of the pipeline.\nAnswer:"
SP_3 = shared_hdr + "Branch Three: Name the target architecture.\nAnswer:"
d6 = os.path.join(WORK, "arm6_shared_prefix_disk")
os.makedirs(d6, exist_ok=True)
sp_args = common_model_args + [
    "-np", "1", "--cache-ram", str(tight_ram_mib),
    "--cache-disk", d6,
    "--cache-disk-max-size", str(max(2048, tight_ram_mib * 8)),
    "--cache-disk-min-tokens", "0",
]
# Cold baseline without disk cache or in-slot prefix reuse
log6_ref = os.path.join(WORK, "arm6_ref.log")
p, lf = start_srv(common_model_args + ["-np", "1", "--cache-ram", "0"], make_env(DEVS), log6_ref)
try:
    ref1, tm_ref1 = comp(SP_1, 20, id_slot=0, cache_prompt=False)
    ref2, tm_ref2 = comp(SP_2, 20, id_slot=0, cache_prompt=False)
    ref3, tm_ref3 = comp(SP_3, 20, id_slot=0, cache_prompt=False)
finally:
    stop_srv(p, lf)
# Seed disk cache with SP_1, restart, then serve SP_2 and SP_3 from shared prefix
log6a, log6b = os.path.join(WORK, "arm6a.log"), os.path.join(WORK, "arm6b.log")
p, lf = start_srv(sp_args, make_env(DEVS), log6a)
try:
    out1, _ = comp(SP_1, 20, id_slot=0)
finally:
    stop_srv(p, lf)
p, lf = start_srv(sp_args, make_env(DEVS), log6b)
try:
    out2, tm6_2 = comp(SP_2, 20, id_slot=0)
    out3, tm6_3 = comp(SP_3, 20, id_slot=0)
finally:
    stop_srv(p, lf)
s6b = read_log(log6b)
check("arm6_shared_prefix",
      out1 == ref1 and out2 == ref2 and out3 == ref3
      and bool(RE_DISK_LOAD.search(s6b))
      and tm6_2.get("prompt_n", 999999) < tm_ref2.get("prompt_n", 0)
      and tm6_3.get("prompt_n", 999999) < tm_ref3.get("prompt_n", 0)
      and not RE_ABORT.search(read_log(log6a) + s6b),
      f"eq=({out1==ref1},{out2==ref2},{out3==ref3}) ref_pn=({tm_ref2.get('prompt_n')},{tm_ref3.get('prompt_n')}) warm_pn=({tm6_2.get('prompt_n')},{tm6_3.get('prompt_n')})")

# ARM 7: Disk quota eviction (--cache-disk-max-size) + zero orphan .tmp
if not QUICK:
    d7 = os.path.join(WORK, "arm7_quota_disk")
    os.makedirs(d7, exist_ok=True)
    sz_one = max(os.path.getsize(f) for f in bins2)
    tight_disk_mib = max(1, int((sz_one * 1.4) / (1024 * 1024)) + 1)
    log7 = os.path.join(WORK, "arm7_quota.log")
    PROMPT_D = "Domain Delta Topic Four:\n" + BASE_PROSE + "\nName one constraint of the fourth topic.\nAnswer:"
    p, lf = start_srv(
        common_model_args + [
            "-np", "1", "--cache-ram", str(tight_ram_mib),
            "--cache-disk", d7,
            "--cache-disk-max-size", str(tight_disk_mib),
            "--cache-disk-min-tokens", "0",
        ],
        make_env(DEVS), log7
    )
    try:
        comp(PROMPT_A, 8, id_slot=0)
        comp(PROMPT_B, 8, id_slot=0)
        comp(PROMPT_C, 8, id_slot=0)
        comp(PROMPT_D, 8, id_slot=0)
        metrics7 = get_metrics()
    finally:
        stop_srv(p, lf)
    s7 = read_log(log7)
    tot7 = sum(os.path.getsize(f) for f in cache_files(d7))
    tmps7 = tmp_files(d7)
    check("arm7_quota_eviction",
          "making room on disk, removing oldest file" in s7
          and metrics7.get("llamacpp:prompt_cache_disk_saves_total", 0) >= 1
          and metrics7.get("llamacpp:prompt_cache_disk_evictions_total", 0) >= 1
          and tot7 <= tight_disk_mib * 1024 * 1024 + 4096
          and len(tmps7) == 0 and not RE_ABORT.search(s7),
          f"tight={tight_disk_mib}MiB after={tot7/(1024*1024):.1f}MiB evictions={metrics7.get('llamacpp:prompt_cache_disk_evictions_total')} tmps={len(tmps7)}")

if failures:
    print(f"FAILED ({len(failures)}): {failures}", file=sys.stderr)
    sys.exit(1)
print("ALL_GATE_CACHE_DISK_PASS")
PY
