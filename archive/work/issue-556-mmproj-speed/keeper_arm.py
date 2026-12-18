#!/usr/bin/env python3
"""Arm runner with a pluggable keeper process (archive/work/issue-556-mmproj-speed, issue #556).

Same server flags/request as arm.py, but starts KEEPER_BIN after server health (or after
KEEPER_DELAY_S / KEEPER_LAUNCH_DELAY_S), waits for READY, sends REQS chat requests and
reports per-request timings plus KFD/VRAM state of both processes.

Usage:
  python3 keeper_arm.py LABEL nomm --keeper /tmp/keeper --kmode stream [--kmode-arg 1]

Env:
  KEEPER_BIN, KEEPER_MODE, KEEPER_ARG, KEEPER_DELAY_S (after health),
  KEEPER_LAUNCH_DELAY_S (after server launch, before health; implies no wait-health gate),
  KEEPER_KILL_BEFORE=1 (kill keeper right before the first request),
  MAXTOK (default 600), REQS (default 1), MODEL_DIR, SERVER, PORT, VERBOSITY.
"""
import json, os, subprocess, sys, time, urllib.request, shlex

PROMPT = (
    "Write a complete single-file HTML page using Three.js and OrbitControls via CDN that renders an automated 3D animation sequence.\n"
    "Render a procedural 3D Earth spinning on its 23.5\u00b0 axis with a custom canvas texture or vertex colors against a starry space background\u2014strictly NO external image URLs.\n"
    "After 3 seconds, animate a glowing meteor with a fire/particle trail colliding with Earth, triggering a blinding explosive flash of light and instantly disintegrating the planet mesh into 300+ scattering flaming debris particles and space dust.\n"
    "The entire code must be self-contained, error-free, load instantly, fully responsive, and support smooth OrbitControls."
)

def kfd_state(pid):
    base = f"/sys/class/kfd/kfd/proc/{pid}"
    out = []
    try:
        names = sorted(os.listdir(base))
    except Exception:
        return ["no kfd proc dir"]
    for n in names:
        p = os.path.join(base, n)
        try:
            if os.path.isdir(p):
                if n == "queues":
                    ent = sorted(os.listdir(p))
                    desc = []
                    for e in ent:
                        ep = os.path.join(p, e)
                        if os.path.isdir(ep):
                            files = {}
                            for fn in os.listdir(ep):
                                try:
                                    files[fn] = open(os.path.join(ep, fn)).read().strip()
                                except Exception:
                                    pass
                            desc.append(f"{e}:{files}")
                        else:
                            desc.append(e)
                    out.append(f"queues({len(ent)}): " + " ".join(desc))
                else:
                    for fn in sorted(os.listdir(p)):
                        try:
                            out.append(f"{n}/{fn}=" + open(os.path.join(p, fn)).read().strip().replace("\n", " "))
                        except Exception:
                            pass
            else:
                v = open(p).read().strip().replace("\n", " ")
                if n.startswith("vram_") or n.startswith("sdma_") or n == "pasid":
                    out.append(f"{n}={v}")
        except Exception:
            pass
    return out

def drm_used():
    d = {}
    for card in ("card1", "card2"):
        for what in ("vram_used", "gtt_used"):
            try:
                d[f"{card}.{what}_mib"] = round(int(open(f"/sys/class/drm/{card}/device/mem_info_{what}").read()) / 1048576.0, 1)
            except Exception:
                pass
    return d

def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    label, mode = args[0], args[1]
    keeper_bin = os.environ.get("KEEPER_BIN", "/tmp/keeper")
    kmode = os.environ.get("KEEPER_MODE", "")
    karg = os.environ.get("KEEPER_ARG", "")
    kdelay = float(os.environ.get("KEEPER_DELAY_S", "0"))
    klaunch = os.environ.get("KEEPER_LAUNCH_DELAY_S", "")
    kill_before = os.environ.get("KEEPER_KILL_BEFORE", "0") == "1"
    max_tok = int(os.environ.get("MAXTOK", "600"))
    reqs = int(os.environ.get("REQS", "1"))
    model_dir = os.environ.get("MODEL_DIR", "/llm/models/Qwen4/35B-A3B/Q8_0")
    server = os.environ.get("SERVER", os.path.expanduser("~/llama.cpp/build-rocm/bin/llama-server"))
    port = int(os.environ.get("PORT", "8371"))
    verbosity = os.environ.get("VERBOSITY", "3")
    mmproj = (mode == "mm")

    log_path = f"/tmp/karm_{label}.log"
    klog_path = f"/tmp/karm_{label}_keeper.log"
    log = open(log_path, "w")
    cmd = [server,
           "--alias", "Qwen4-35B-A3B-Q8_0", "--model", "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
           "--fit", "off", "--top-k", "20", "--port", str(port), "--threads", "15", "--parallel", "1",
           "--top-p", "0.95", "--min-p", "0.001", "--verbosity", verbosity, "--host", "127.0.0.1",
           "--cpu-strict", "1", "--predict", "98304", "--cpu-range", "1-15", "--threads-http", "4",
           "--load-mode", "mmap", "--cache-ram", "0", "--ctx-size", os.environ.get("CTX", "32768"),
           "--flash-attn", "auto", "--temperature", "1.0", "--batch-size", "4096", "--ubatch-size", "4096",
           "--n-gpu-layers", "all", "--kv-unified", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
           "--ctx-checkpoints", "64", "--cache-idle-slots", "--reasoning-preserve",
           "--checkpoint-min-step", "4096", "--reasoning-budget", "32768", "--lazy-mode", "off",
           "-ncmoe", "48", "-lme", "mirror"]
    if mmproj:
        cmd += ["--mmproj", "mmproj-F16.gguf"]
    env = dict(os.environ)
    env.setdefault("MOE_EXPERT_HEATMAP", "load")
    env["HIP_VISIBLE_DEVICES"] = os.environ.get("HIP_VISIBLE_DEVICES", "0")
    for a in args[2:]:
        if a.startswith("-"):
            cmd.append(a)
        elif "=" in a:
            k, v = a.split("=", 1)
            env[k] = v
        else:
            sys.exit(f"bad extra arg {a!r}")

    p = subprocess.Popen(cmd, cwd=model_dir, stdout=log, stderr=subprocess.STDOUT, env=env)
    keeper = None
    klog = None
    try:
        def post(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            hdr = {"Content-Type": "application/json"} if body is not None else {}
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=hdr)
            with urllib.request.urlopen(req, timeout=900) as f:
                return json.loads(f.read())

        def start_keeper():
            nonlocal keeper, klog
            kcmd = [keeper_bin, kmode] + ([karg] if karg else [])
            kenv = dict(os.environ)
            kenv.setdefault("HIP_VISIBLE_DEVICES", "0")
            klog = open(klog_path, "w")
            keeper = subprocess.Popen(kcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, env=kenv)
            line = ""
            ready = False
            while True:
                line = keeper.stdout.readline()
                if not line:
                    break
                klog.write(line); klog.flush()
                if line.strip() == "READY":
                    ready = True
                    break
            # keep draining in a thread so the pipe cannot block
            import threading
            def drain():
                for l in keeper.stdout:
                    klog.write(l); klog.flush()
            threading.Thread(target=drain, daemon=True).start()
            if not ready:
                raise RuntimeError(f"keeper not ready (log {klog_path})")
            print(f"{label}: keeper started pid={keeper.pid} mode={kmode} {karg}", flush=True)

        t0 = time.time()
        if klaunch != "":
            # start keeper at a fixed delay after server launch, no health gate
            dl = float(klaunch)
            while time.time() - t0 < 600:
                if p.poll() is not None:
                    print(f"{label}: server exited rc={p.returncode}")
                    return
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                    healthy = True
                    break
                except Exception:
                    healthy = False
                if not keeper and time.time() - t0 >= dl:
                    start_keeper()
                time.sleep(0.2)
            if not keeper:
                start_keeper()
        else:
            while time.time() - t0 < 600:
                if p.poll() is not None:
                    print(f"{label}: server exited rc={p.returncode}")
                    return
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()
                    break
                except Exception:
                    time.sleep(2)
            if kmode:
                if kdelay > 0:
                    time.sleep(kdelay)
                start_keeper()

        if kill_before and keeper is not None:
            keeper.terminate()
            keeper.wait(5)
            print(f"{label}: keeper killed before request", flush=True)

        print(f"{label}: drm before request {drm_used()}", flush=True)
        if keeper is not None:
            print(f"{label}: keeper kfd {kfd_state(keeper.pid)}", flush=True)
        print(f"{label}: server kfd {kfd_state(p.pid)}", flush=True)

        for i in range(reqs):
            t1 = time.time()
            r = post("/v1/chat/completions", dict(
                model="Qwen4-35B-A3B-Q8_0", messages=[{"role": "user", "content": PROMPT}],
                max_tokens=max_tok, stream=False, cache_prompt=False, temperature=0.0, seed=42))
            tm = r["timings"]
            print(f"{label:22s} req{i+1} pred {tm['predicted_per_second']:6.2f} t/s  "
                  f"({tm['predicted_per_token_ms']:5.2f} ms/tok, n={tm['predicted_n']})  "
                  f"wall {time.time()-t1:0.1f}s", flush=True)
            if i == 0 and keeper is not None:
                print(f"{label}: drm after req1 {drm_used()}", flush=True)
                if os.environ.get("KEEPER_KILL_AFTER_REQ") == "1":
                    keeper.terminate(); keeper.wait(5); keeper = None
                    print(f"{label}: keeper killed after req1", flush=True)
    finally:
        if keeper is not None:
            keeper.terminate()
            try:
                keeper.wait(5)
            except Exception:
                keeper.kill()
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        if klog:
            klog.close()
        log.close()

if __name__ == "__main__":
    main()
