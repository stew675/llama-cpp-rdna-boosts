#!/usr/bin/env python3
"""One measurement arm for archive/work/issue-556-mmproj-speed (see README.md).

Usage:
    arm.py LABEL {mm|nomm} [KEY=VALUE ...] [--extra-server-flag ...]

  mm    add `--mmproj mmproj-F16.gguf` (projector on the GPU unless --no-mmproj-offload is appended)
  nomm  do not pass --mmproj
  KEY=VALUE   set in the server's environment (e.g. GGML_MOE_DEVREMAP=0)
  --flag      appended to the server command line (e.g. --no-mmproj-offload)

Env overrides (read from the caller's environment before the arm's own KEY=VALUE list):
  MODEL_DIR  model directory          (default /llm/models/Qwen4/35B-A3B/Q8_0)
  SERVER     llama-server binary      (default ~/llama.cpp/build-rocm/bin/llama-server)
  PORT       listen port              (default 8371 nomm / 8372 mm)
  MAXTOK     response max_tokens      (default 300)
  CTX        --ctx-size               (default 32768)
  HOLDER_MIB hold this many MiB of VRAM in a separate process after the server is
             healthy and before the request (default 0 = no holder)
  HOLDER_BIN holder binary             (default /tmp/hold)

The request is the issue #556 JavaScript-generation prompt, greedy (temperature 0, seed 42),
cache_prompt false.  One arm takes ~25 s on a warm page cache (10 s load + ~4-7 s decode).

NOTE: keep `MOE_EXPERT_HEATMAP=load` (or the same heatmap across arms) when comparing processes
across runs -- the sidecar is rewritten at teardown (GREEDY-PURITY.md §89).  The heat map is a
placement prior only, but residency feeds the MoE path on a partial arena.
"""
import json, os, subprocess, sys, time, urllib.request, threading

PROMPT = (
    "Write a complete single-file HTML page using Three.js and OrbitControls via CDN that renders an automated 3D animation sequence.\n"
    "Render a procedural 3D Earth spinning on its 23.5\u00b0 axis with a custom canvas texture or vertex colors against a starry space background\u2014strictly NO external image URLs.\n"
    "After 3 seconds, animate a glowing meteor with a fire/particle trail colliding with Earth, triggering a blinding explosive flash of light and instantly disintegrating the planet mesh into 300+ scattering flaming debris particles and space dust.\n"
    "The entire code must be self-contained, error-free, load instantly, fully responsive, and support smooth OrbitControls."
)

def main():
    if len(sys.argv) < 3 or sys.argv[2] not in ("mm", "nomm"):
        sys.exit(__doc__)
    label, mode = sys.argv[1], sys.argv[2]
    mmproj = (mode == "mm")
    model_dir = os.environ.get("MODEL_DIR", "/llm/models/Qwen4/35B-A3B/Q8_0")
    server = os.environ.get("SERVER", os.path.expanduser("~/llama.cpp/build-rocm/bin/llama-server"))
    port = int(os.environ.get("PORT", 8371 if not mmproj else 8372))
    max_tok = int(os.environ.get("MAXTOK", 300))
    ctx = os.environ.get("CTX", "32768")
    verbosity = os.environ.get("VERBOSITY", "3")
    holder_mib = int(os.environ.get("HOLDER_MIB", "0"))
    holder_bin = os.environ.get("HOLDER_BIN", "/tmp/hold")
    holder_wait = float(os.environ.get("HOLDER_WAIT_S", "0"))
    pre_sleep = float(os.environ.get("PRE_REQUEST_SLEEP_S", "0"))

    log_path = f"/tmp/arm_{label}.log"
    log = open(log_path, "w")
    cmd = [server,
           "--alias", "Qwen4-35B-A3B-Q8_0", "--model", "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
           "--fit", "off", "--top-k", "20", "--port", str(port), "--threads", "15", "--parallel", "1",
           "--top-p", "0.95", "--min-p", "0.001", "--verbosity", verbosity, "--host", "127.0.0.1",
           "--cpu-strict", "1", "--predict", "98304", "--cpu-range", "1-15", "--threads-http", "4",
           "--load-mode", "mmap", "--cache-ram", "0", "--ctx-size", ctx, "--flash-attn", "auto",
           "--temperature", "1.0", "--batch-size", "4096", "--ubatch-size", "4096",
           "--n-gpu-layers", "all", "--kv-unified", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
           "--ctx-checkpoints", "64", "--cache-idle-slots", "--reasoning-preserve",
           "--checkpoint-min-step", "4096", "--reasoning-budget", "32768", "--lazy-mode", "off",
           "-ncmoe", "48", "-lme", "mirror"]
    if mmproj:
        cmd += ["--mmproj", "mmproj-F16.gguf"]

    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = os.environ.get("HIP_VISIBLE_DEVICES", "0")
    for a in sys.argv[3:]:
        if a.startswith("-"):
            cmd.append(a)
        elif "=" in a:
            k, v = a.split("=", 1)
            env[k] = v
        else:
            sys.exit(f"bad extra argument: {a!r}")

    p = subprocess.Popen(cmd, cwd=model_dir, stdout=log, stderr=subprocess.STDOUT, env=env)

    def post(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        hdr = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=hdr)
        with urllib.request.urlopen(req, timeout=900) as f:
            return json.loads(f.read())

    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            if p.poll() is not None:
                print(f"{label}: server exited rc={p.returncode} (see {log_path})")
                return
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()
                break
            except Exception:
                time.sleep(2)
        holder = None
        if holder_mib > 0:
            henv = dict(os.environ)
            henv["HIP_VISIBLE_DEVICES"] = os.environ.get("HIP_VISIBLE_DEVICES", "0")
            holder = subprocess.Popen([holder_bin, str(holder_mib)], env=henv,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            line = holder.stdout.readline()
            if "holding" not in line:
                raise RuntimeError(f"holder failed: {line.strip()}")
            print(f"{label}: {line.strip()}", flush=True)
            if holder_wait > 0:
                time.sleep(holder_wait)
        if pre_sleep > 0:
            time.sleep(pre_sleep)
        try:
            used_mib = int(open("/sys/class/drm/card1/device/mem_info_vram_used").read()) / 1048576.0
            ahp_mib = rss_mib = -1.0
            with open(f"/proc/{p.pid}/smaps_rollup") as f:
                for line in f:
                    if line.startswith("AnonHugePages:"):
                        ahp_mib = int(line.split()[1]) / 1024.0
                    elif line.startswith("Rss:"):
                        rss_mib = int(line.split()[1]) / 1024.0
            print(f"{label}: sysfs vram_used={used_mib:.1f} MiB  rss={rss_mib:.1f} MiB  anon_huge={ahp_mib:.1f} MiB", flush=True)
        except Exception:
            pass
        t1 = time.time()
        def cpu_s():
            try:
                st = open(f"/proc/{p.pid}/stat").read().split()
                return (int(st[13]) + int(st[14])) / os.sysconf("SC_CLK_TCK")
            except Exception:
                return -1.0
        def thread_cpu():
            out = {}
            try:
                for tid in os.listdir(f"/proc/{p.pid}/task"):
                    try:
                        st = open(f"/proc/{p.pid}/task/{tid}/stat").read().split()
                        comm = open(f"/proc/{p.pid}/task/{tid}/comm").read().strip()
                        out[tid] = ((int(st[13]) + int(st[14])) / os.sysconf("SC_CLK_TCK"), comm)
                    except Exception:
                        pass
            except Exception:
                pass
            return out
        cpu0 = cpu_s()
        thr0 = thread_cpu()
        clk_samples = []
        clk_stop = threading.Event()
        def clk_poll():
            base = "/sys/class/drm/card1/device"
            while not clk_stop.is_set():
                try:
                    s = int(open(base + "/hwmon/hwmon3/freq1_input").read()) // 1000
                    m = int(open(base + "/hwmon/hwmon3/freq2_input").read()) // 1000
                    b = int(open(base + "/gpu_busy_percent").read())
                    clk_samples.append((s, m, b))
                except Exception:
                    pass
                time.sleep(0.05)
        clk_thr = None
        if os.environ.get("SAMPLE_CLOCKS"):
            clk_thr = threading.Thread(target=clk_poll, daemon=True)
            clk_thr.start()
        r = post("/v1/chat/completions", dict(
            model="Qwen4-35B-A3B-Q8_0", messages=[{"role": "user", "content": PROMPT}],
            max_tokens=max_tok, stream=False, cache_prompt=False, temperature=0.0, seed=42))
        if clk_thr is not None:
            clk_stop.set(); clk_thr.join(1)
        cpu1 = cpu_s()
        thr1 = thread_cpu()
        tm = r["timings"]
        print(f"{label:22s} pred {tm['predicted_per_second']:6.2f} t/s  "
              f"({tm['predicted_per_token_ms']:5.2f} ms/tok, n={tm['predicted_n']})  "
              f"load+prefill {time.time()-t0:0.1f}s  cpu {cpu1-cpu0:.2f}s  log {log_path}")
        td = []
        for tid, (c, comm) in thr1.items():
            c0 = thr0.get(tid, (0.0, comm))[0]
            if c - c0 > 0.05:
                td.append((c - c0, tid, comm))
        td.sort(reverse=True)
        if td:
            print("    threads: " + ", ".join(f"{comm}({tid})={c:.2f}s" for c, tid, comm in td[:8]), flush=True)
        if clk_samples:
            busy = [x for x in clk_samples if x[2] >= 50]
            if busy:
                sc = sorted(x[0] for x in busy); mc = sorted(x[1] for x in busy)
                print(f"    clocks during busy: sclk med={sc[len(sc)//2]} max={max(sc)} MHz  mclk med={mc[len(mc)//2]} max={max(mc)} MHz  n={len(busy)}", flush=True)
    finally:
        if 'holder' in locals() and holder is not None:
            holder.terminate()
            try:
                holder.wait(10)
            except Exception:
                holder.kill()
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        log.close()

if __name__ == "__main__":
    main()
