#!/usr/bin/env python3
"""Streaming request variant: records per-token arrival times to see fast->slow transitions.

Reuses keeper_arm.py's server/keeper setup but sends stream=True and logs timestamps.

Usage: python3 stream_arm.py LABEL nomm [KEY=VALUE ...]
Env: same as keeper_arm.py, plus OUT (default /tmp/stream_<label>.csv).
"""
import json, os, subprocess, sys, time, urllib.request, threading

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
                    out.append(f"queues({len(os.listdir(p))})")
                else:
                    for fn in sorted(os.listdir(p)):
                        try:
                            out.append(f"{n}/{fn}=" + open(os.path.join(p, fn)).read().strip().replace("\n", " "))
                        except Exception:
                            pass
            elif n.startswith("vram_") or n.startswith("sdma_") or n == "pasid":
                out.append(f"{n}={open(p).read().strip()}")
        except Exception:
            pass
    return out

def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    label, mode = args[0], args[1]
    keeper_bin = os.environ.get("KEEPER_BIN", "/tmp/keeper")
    kmode = os.environ.get("KEEPER_MODE", "")
    karg = os.environ.get("KEEPER_ARG", "")
    kdelay = float(os.environ.get("KEEPER_DELAY_S", "0"))
    max_tok = int(os.environ.get("MAXTOK", "600"))
    model_dir = os.environ.get("MODEL_DIR", "/llm/models/Qwen4/35B-A3B/Q8_0")
    server = os.environ.get("SERVER", os.path.expanduser("~/llama.cpp/build-rocm/bin/llama-server"))
    port = int(os.environ.get("PORT", "8371"))
    verbosity = os.environ.get("VERBOSITY", "3")
    out_path = os.environ.get("OUT", f"/tmp/stream_{label}.csv")
    mmproj = (mode == "mm")

    log_path = f"/tmp/sarm_{label}.log"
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
    klogf = None
    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            if p.poll() is not None:
                print(f"{label}: server exited rc={p.returncode}")
                return
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()
                break
            except Exception:
                time.sleep(2)
        t_health = time.time()
        if kmode:
            if kdelay > 0:
                time.sleep(kdelay)
            kcmd = [keeper_bin, kmode] + ([karg] if karg else [])
            kenv = dict(os.environ)
            kenv.setdefault("HIP_VISIBLE_DEVICES", "0")
            klogf = open(f"/tmp/sarm_{label}_keeper.log", "w")
            keeper = subprocess.Popen(kcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, env=kenv)
            while True:
                line = keeper.stdout.readline()
                if not line:
                    break
                klogf.write(line); klogf.flush()
                if line.strip() == "READY":
                    break
            print(f"{label}: keeper pid={keeper.pid} mode={kmode} t_health={t_health - t0:.2f} t_ready={time.time() - t0:.2f}", flush=True)
            print(f"{label}: keeper kfd {kfd_state(keeper.pid)}", flush=True)
        print(f"{label}: server kfd {kfd_state(p.pid)}", flush=True)
        t_req = time.time()
        body = dict(model="Qwen4-35B-A3B-Q8_0",
                    messages=[{"role": "user", "content": PROMPT}],
                    max_tokens=max_tok, stream=True, cache_prompt=False,
                    temperature=0.0, seed=42)
        data = json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=data,
                                     headers={"Content-Type": "application/json"})
        times = []
        with urllib.request.urlopen(req, timeout=900) as f:
            for raw in f:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    j = json.loads(payload)
                except Exception:
                    continue
                ch = j.get("choices", [{}])[0]
                delta = ch.get("delta", {})
                if delta.get("content"):
                    times.append(time.time() - t_req)
                tm = j.get("timings")
                if tm:
                    print(f"{label}: server timings pred {tm.get('predicted_per_second'):.2f} t/s "
                          f"n={tm.get('predicted_n')} {tm.get('predicted_per_token_ms'):.2f} ms/tok", flush=True)
        with open(out_path, "w") as fo:
            fo.write("token_idx,t_rel_s,t_delta_ms\n")
            prev = 0.0
            for i, t in enumerate(times):
                fo.write(f"{i+1},{t:.4f},{(t-prev)*1000:.2f}\n")
                prev = t
        if len(times) >= 2:
            # report median delta in windows of 50 tokens
            deltas = [times[i] - times[i-1] for i in range(1, len(times))]
            print(f"{label}: n_times={len(times)} wall={times[-1]:.2f}s", flush=True)
            for s in range(0, len(deltas), 50):
                w = sorted(deltas[s:s+50])
                print(f"  tok {s+2:4d}-{s+1+len(w):4d}: median {w[len(w)//2]*1000:6.2f} ms  mean {sum(w)/len(w)*1000:6.2f} ms", flush=True)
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
        if klogf:
            klogf.close()
        log.close()

if __name__ == "__main__":
    main()
