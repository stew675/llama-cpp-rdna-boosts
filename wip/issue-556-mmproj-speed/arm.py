#!/usr/bin/env python3
"""One measurement arm for wip/issue-556-mmproj-speed (see README.md).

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

The request is the issue #556 JavaScript-generation prompt, greedy (temperature 0, seed 42),
cache_prompt false.  One arm takes ~25 s on a warm page cache (10 s load + ~4-7 s decode).

NOTE: keep `MOE_EXPERT_HEATMAP=load` (or the same heatmap across arms) when comparing processes
across runs -- the sidecar is rewritten at teardown (GREEDY-PURITY.md §89).  The heat map is a
placement prior only, but residency feeds the MoE path on a partial arena.
"""
import json, os, subprocess, sys, time, urllib.request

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

    log_path = f"/tmp/arm_{label}.log"
    log = open(log_path, "w")
    cmd = [server,
           "--alias", "Qwen4-35B-A3B-Q8_0", "--model", "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
           "--fit", "off", "--top-k", "20", "--port", str(port), "--threads", "15", "--parallel", "1",
           "--top-p", "0.95", "--min-p", "0.001", "--verbosity", "3", "--host", "127.0.0.1",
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
        t1 = time.time()
        r = post("/v1/chat/completions", dict(
            model="Qwen4-35B-A3B-Q8_0", messages=[{"role": "user", "content": PROMPT}],
            max_tokens=max_tok, stream=False, cache_prompt=False, temperature=0.0, seed=42))
        tm = r["timings"]
        print(f"{label:22s} pred {tm['predicted_per_second']:6.2f} t/s  "
              f"({tm['predicted_per_token_ms']:5.2f} ms/tok, n={tm['predicted_n']})  "
              f"load+prefill {time.time()-t0:0.1f}s  log {log_path}")
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        log.close()

if __name__ == "__main__":
    main()
