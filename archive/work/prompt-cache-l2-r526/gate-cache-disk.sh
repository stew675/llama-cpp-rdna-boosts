#!/usr/bin/env bash
# Prompt-cache L2 disk/NVMe persistence gate (PR #525): verifies that `--cache-disk-path` / `-cdisk`
# spills and restores prompt-cache states across server restarts and `--sleep-idle-seconds` sleep/wake
# with exact greedy parity, preserves the stock `scripts/gate-cache-ram.sh` census format, rejects
# layout/geometry mismatches via the schema-v3 layout-derived fingerprint, handles 1-bit disk
# corruption fail-soft, enforces the `-cdisk` LRU byte cap + L1 rehydration, and coexists cleanly
# with `LLAMA_SERVER_CKPT_REUSE=1`.
#
# Usage:
#   ./gate-cache-disk.sh [--quick] [--keep]
#
# Environment:
#   LLAMA_SERVER    llama-server binary (default: ~/llama.cpp/build-rocm/bin/llama-server)
#   MODEL           primary target GGUF (default: /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf)
#   MODEL_QWEN4EXP  optional qwen4exp GGUF for live LLAMA_QSA_KEYS_ONLY 1->0 fingerprint arm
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
MODEL_QWEN4EXP="${MODEL_QWEN4EXP:-}"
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
        -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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

RE_FOOT = re.compile(
    r"cache footprint:\s*([\d.]+)\s+MiB reserved\s*=\s*([\d.]+)\s+MiB in\s+(\d+)\s+state\(s\)\s*\+\s*([\d.]+)\s+MiB spare in\s+(\d+)\s+buffer\(s\),\s*limit\s+([0-9.]+ MiB|none)"
)
RE_ENTRY = re.compile(
    r"-\s*prompt\s+(?:0x)?[0-9a-fA-F]+:\s+(\d+)\s+tokens,\s+checkpoints:\s+(\d+),\s+([\d.]+)\s+MiB of state,\s+([\d.]+)\s+MiB reserved"
)
RE_DFOOT = re.compile(
    r"cache disk footprint:\s*([\d.]+)\s+MiB in\s+(\d+)\s+disk state\(s\)\s*\(total prompts=(\d+)\),\s*limit\s+([0-9.]+ MiB|none|unlimited)"
)
RE_INDEX = re.compile(
    r"prompt_cache_l2: path=.*scanned=(\d+)\s+loaded=(\d+)\s+skipped=(\d+).*fp=([0-9a-f]+)"
)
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
    p = subprocess.Popen(
        [SRV, "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "4"] + args,
        stdout=lf, stderr=subprocess.STDOUT, env=env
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
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if lf:
        lf.close()

def comp(prompt, n_predict=24, id_slot=0):
    body = json.dumps({
        "prompt": prompt, "n_predict": n_predict,
        "temperature": 0.0, "seed": 42, "cache_prompt": True, "id_slot": id_slot
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion", data=body,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode("utf-8", errors="replace"))
    return d.get("content", ""), d.get("timings") or {}

def read_log(p):
    return open(p, "r", errors="replace").read()

def kv_files(d):
    return [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".kvcache")]

def tmp_files(d):
    return [os.path.join(d, f) for f in os.listdir(d) if ".tmp" in f]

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
      len(foots1) > 0 and len(entries1) > 0 and not RE_DFOOT.search(s1) and tA0 == tA1 and not RE_ABORT.search(s1),
      f"foots={len(foots1)} entries={len(entries1)} max_state={max_state_mib:.1f}MiB disk_line={bool(RE_DFOOT.search(s1))} eq={tA0 == tA1}")

# ARM 2: L2 spill -> restart -> warm L2 restore
d2 = os.path.join(WORK, "arm2_disk")
os.makedirs(d2, exist_ok=True)
log2a, log2b = os.path.join(WORK, "arm2a.log"), os.path.join(WORK, "arm2b.log")
l2_args = common_model_args + [
    "-np", "2", "--cache-ram", str(tight_ram_mib),
    "--cache-disk-path", d2, "--cache-disk", str(max(2048, tight_ram_mib * 8))
]
p, lf = start_srv(l2_args, make_env(DEVS), log2a)
try:
    t2_cold, tm2_cold = comp(PROMPT_A, 24, id_slot=0)
    comp(PROMPT_B, 24, id_slot=1)
    comp("Flush trigger C", 4, id_slot=0)
finally:
    stop_srv(p, lf)
bins2 = kv_files(d2)
tmps2 = tmp_files(d2)
p, lf = start_srv(l2_args, make_env(DEVS), log2b)
try:
    t2_warm, tm2_warm = comp(PROMPT_A, 24, id_slot=0)
finally:
    stop_srv(p, lf)
s2a, s2b = read_log(log2a), read_log(log2b)
m2 = RE_INDEX.search(s2b)
fp_base = m2.group(4) if m2 else ""
check("arm2_l2_restart",
      len(bins2) >= 1 and len(tmps2) == 0 and m2 is not None and int(m2.group(2)) >= 1
      and "prompt_cache_l2 restore hit" in s2b
      and t2_cold == t2_warm
      and tm2_warm.get("prompt_n", 999999) < tm2_cold.get("prompt_n", 0)
      and bool(RE_FOOT.search(s2a)) and bool(RE_ENTRY.search(s2a)) and bool(RE_DFOOT.search(s2a))
      and not RE_ABORT.search(s2a + s2b),
      f"files={len(bins2)} loaded={m2.group(2) if m2 else None} fp={fp_base} cold_pn={tm2_cold.get('prompt_n')} warm_pn={tm2_warm.get('prompt_n')} eq={t2_cold == t2_warm}")

# ARM 3: --sleep-idle-seconds sleep -> wake -> warm L2 restore
d3 = os.path.join(WORK, "arm3_disk")
os.makedirs(d3, exist_ok=True)
log3 = os.path.join(WORK, "arm3.log")
arm3_args = common_model_args + [
    "-np", "1", "--cache-ram", str(max(512, tight_ram_mib * 2)),
    "--cache-disk-path", d3, "--cache-disk", str(max(2048, tight_ram_mib * 8)),
    "--sleep-idle-seconds", "3"
]
p, lf = start_srv(arm3_args, make_env(DEVS, {"LLAMA_SERVER_LAZY_IDLE_SLOTS": "1"}), log3)
try:
    t3_pre, _ = comp(PROMPT_A, 24, id_slot=0)
    slept = False
    for _ in range(30):
        if "prompt_cache_l2 (destroy)" in read_log(log3):
            slept = True
            break
        time.sleep(0.5)
    time.sleep(1.0)
    t3_wake, tm3_wake = comp(PROMPT_A, 24, id_slot=0)
finally:
    stop_srv(p, lf)
s3 = read_log(log3)
check("arm3_sleep_wake",
      slept and "prompt_cache_l2 restore hit" in s3 and t3_pre == t3_wake == t2_cold
      and tm3_wake.get("prompt_n", 999999) < tm2_cold.get("prompt_n", 0)
      and not RE_ABORT.search(s3),
      f"slept={slept} wake_pn={tm3_wake.get('prompt_n')} eq={t3_pre == t3_wake == t2_cold}")

# ARM 4: Fingerprint rejection (-ctk/-ctv f16, -ub 256, optional MODEL_QWEN4EXP LLAMA_QSA_KEYS_ONLY)
def replace_flag(args, flag, new_val):
    out = list(args)
    for i in range(len(out) - 1):
        if out[i] == flag:
            out[i + 1] = new_val
            return out
    return out + [flag, new_val]

for tag, edits in [
    ("ctkv_f16", [("-ctk", "f16"), ("-ctv", "f16")]),
    ("ub_256",   [("-ub", "256")]),
]:
    mod_args = list(l2_args)
    for flag, repl_new in edits:
        mod_args = replace_flag(mod_args, flag, repl_new)
    log4 = os.path.join(WORK, f"arm4_{tag}.log")
    p, lf = start_srv(mod_args, make_env(DEVS), log4)
    stop_srv(p, lf)
    s4 = read_log(log4)
    m4 = RE_INDEX.search(s4)
    check(f"arm4_fp_{tag}",
          m4 is not None and int(m4.group(2)) == 0 and int(m4.group(3)) >= 1
          and m4.group(4) != fp_base and not RE_ABORT.search(s4),
          f"fp={m4.group(4) if m4 else None} loaded={m4.group(2) if m4 else None} skipped={m4.group(3) if m4 else None}")

if MODEL_Q4E and os.path.isfile(MODEL_Q4E):
    d4q = os.path.join(WORK, "arm4_q4e_disk")
    os.makedirs(d4q, exist_ok=True)
    q4e_args = [
        "-m", MODEL_Q4E, "-sm", "layer", "-ncmoe", "12", "-ngl", "99",
        "-c", CTX, "-np", "1", "--kv-unified", "--cache-ram", "64",
        "--cache-disk-path", d4q, "--cache-disk", "2048",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "512"
    ]
    log4qa, log4qb = os.path.join(WORK, "arm4_q4e_1.log"), os.path.join(WORK, "arm4_q4e_0.log")
    p, lf = start_srv(q4e_args, make_env(DEVS_Q4E, {"LLAMA_QSA_KEYS_ONLY": "1"}), log4qa)
    try:
        comp(PROMPT_A, 16, id_slot=0)
        comp("Flush to L2 disk now.", 4, id_slot=0)
    finally:
        stop_srv(p, lf)
    p, lf = start_srv(q4e_args, make_env(DEVS_Q4E, {"LLAMA_QSA_KEYS_ONLY": "0"}), log4qb)
    try:
        comp(PROMPT_A, 16, id_slot=0)
    finally:
        stop_srv(p, lf)
    s4qb = read_log(log4qb)
    mqa = RE_INDEX.search(read_log(log4qa))
    mqb = RE_INDEX.search(s4qb)
    check("arm4_qsa_keys_only",
          mqa is not None and mqb is not None and mqa.group(4) != mqb.group(4)
          and int(mqb.group(2)) == 0 and int(mqb.group(3)) >= 1
          and "failed to restore" not in s4qb and not RE_ABORT.search(s4qb),
          f"fp1={mqa.group(4) if mqa else None} fp0={mqb.group(4) if mqb else None} skipped={mqb.group(3) if mqb else None}")

# ARM 5: 1-bit payload & metadata corruption fail-soft fallback
for mode, offset_fn, expected_msg in [
    ("payload", lambda n: n // 2, "payload checksum mismatch"),
    ("meta",    lambda n: min(132, n - 1), "metadata checksum mismatch"),
]:
    dc = os.path.join(WORK, f"arm5_{mode}")
    shutil.copytree(d2, dc)
    targets = kv_files(dc)
    assert targets, "no .kvcache files to corrupt"
    for fp in targets:
        data = bytearray(open(fp, "rb").read())
        data[offset_fn(len(data))] ^= 0x01
        open(fp, "wb").write(data)
    log5 = os.path.join(WORK, f"arm5_{mode}.log")
    p, lf = start_srv([dc if x == d2 else x for x in l2_args], make_env(DEVS), log5)
    try:
        t5, _ = comp(PROMPT_A, 24, id_slot=0)
    finally:
        stop_srv(p, lf)
    s5 = read_log(log5)
    check(f"arm5_corrupt_{mode}", expected_msg in s5 and t5 == t2_cold and not RE_ABORT.search(s5),
          f"mismatch={expected_msg in s5} eq={t5 == t2_cold}")

# ARM 6: Disk quota eviction (-cdisk) + L1 rehydration + zero orphan .tmp
if not QUICK:
    d6 = os.path.join(WORK, "arm6_disk")
    os.makedirs(d6, exist_ok=True)
    sz_one = max(os.path.getsize(f) for f in bins2)
    tight_disk_mib = max(4, int((sz_one * 1.4) / (1024 * 1024)) + 1)
    arm6a_ram_mib = max(1, int(max_state_mib * 0.5))
    log6a, log6b = os.path.join(WORK, "arm6a.log"), os.path.join(WORK, "arm6b.log")
    p, lf = start_srv(
        common_model_args + ["-np", "1", "--cache-ram", str(arm6a_ram_mib), "--cache-disk-path", d6, "--cache-disk", str(tight_disk_mib)],
        make_env(DEVS), log6a
    )
    try:
        comp(PROMPT_A, 8, id_slot=0)
        comp(PROMPT_B, 8, id_slot=0)
        comp(PROMPT_C, 20, id_slot=0)
        comp("Flush D", 4, id_slot=0)
    finally:
        stop_srv(p, lf)
    s6a = read_log(log6a)
    tot6 = sum(os.path.getsize(f) for f in kv_files(d6))
    tmps6 = tmp_files(d6)

    p, lf = start_srv(
        common_model_args + ["-np", "1", "--cache-ram", str(max(1024, tight_ram_mib * 4)),
                             "--cache-disk-path", d2, "--cache-disk", str(max(2048, tight_ram_mib * 8))],
        make_env(DEVS), log6b
    )
    try:
        r1, _ = comp(PROMPT_A, 24, id_slot=0)
        comp("Tiny switch", 4, id_slot=0)
        r2, _ = comp(PROMPT_A, 24, id_slot=0)
    finally:
        stop_srv(p, lf)
    s6b = read_log(log6b)
    check("arm6_quota_rehydrate",
          "evicting oldest L2 file" in s6a and tot6 <= tight_disk_mib * 1024 * 1024 + 4096
          and len(tmps6) == 0 and s6b.count("prompt_cache_l2 restore hit") == 1
          and s6b.count("prompt cache restore took") >= 1 and r1 == t2_cold and r2 == t2_cold
          and not RE_ABORT.search(s6a + s6b),
          f"tight={tight_disk_mib}MiB after={tot6/(1024*1024):.1f}MiB tmps={len(tmps6)} rehydrate_ok={s6b.count('prompt_cache_l2 restore hit') == 1}")

    # ARM 7: LLAMA_SERVER_CKPT_REUSE=1 vs =0 regression parity
    shared_hdr = "Shared Document:\n" + BASE_PROSE + "\n"
    ra1 = shared_hdr + "Branch One: Explain step 1 briefly.\nAnswer:"
    ra2 = shared_hdr + "Branch Two: Explain step 2 briefly.\nAnswer:"
    ra3 = shared_hdr + "Branch Three: Explain step 3 briefly.\nAnswer:"
    args7 = common_model_args + ["-np", "1", "--cache-ram", str(max(1024, tight_ram_mib * 4))]
    outs7 = {}
    logs7 = {}
    for mode, ckpt_val in [("on", "1"), ("off", "0")]:
        log7 = os.path.join(WORK, f"arm7_{mode}.log")
        p, lf = start_srv(args7, make_env(DEVS, {"LLAMA_SERVER_LAZY_IDLE_SLOTS": "1", "LLAMA_SERVER_CKPT_REUSE": ckpt_val}), log7)
        try:
            o1, _ = comp(ra1, 20, id_slot=0)
            o2, _ = comp(ra2, 20, id_slot=0)
            o3, _ = comp(ra3, 20, id_slot=0)
        finally:
            stop_srv(p, lf)
        outs7[mode] = (o1, o2, o3)
        logs7[mode] = read_log(log7)
    c_on = logs7["on"].count("created context checkpoint")
    c_off = logs7["off"].count("created context checkpoint")
    check("arm7_ckpt_reuse",
          outs7["on"] == outs7["off"] and logs7["on"].count("superseding") == 0 and (c_off == 0 or c_on < c_off)
          and not RE_ABORT.search(logs7["on"] + logs7["off"]),
          f"eq={outs7['on'] == outs7['off']} created_on={c_on} created_off={c_off}")

if failures:
    print(f"FAILED ({len(failures)}): {failures}", file=sys.stderr)
    sys.exit(1)
print("ALL_GATE_CACHE_DISK_PASS")
PY
