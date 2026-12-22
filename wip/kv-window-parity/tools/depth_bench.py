#!/usr/bin/env python3
"""Start one llama-server, run depth-growing prompts through it, record rate/VRAM JSONL.

Usage:
  depth_bench.py --name ARM --bin /path/to/bin --out results/x.jsonl --logdir results/logs
                 --longtext /tmp/kv-longtext.txt [--depths 16384,98304,...]
                 [--env KEY=VAL ...] [--round 1] [--max-tokens 256] [--question Q]
                 -- <extra llama-server args...>
The client mirrors the PR #598 eval-kit's client_depth.py: one growing prefix per depth on the
same slot, cache_prompt=True, greedy.  A fresh server is started per invocation; never run two
arms at once.
"""
import argparse, hashlib, json, os, signal, subprocess, sys, time, urllib.request

def get_vram():
    for card in ("card0", "card1"):
        total = f"/sys/class/drm/{card}/device/mem_info_vram_total"
        used = f"/sys/class/drm/{card}/device/mem_info_vram_used"
        if os.path.exists(total):
            t = int(open(total).read().strip())
            u = int(open(used).read().strip())
            if t > 1 << 30:  # the dGPU
                return round(t / 1048576), round(u / 1048576), round((t - u) / 1048576)
    return 0, 0, 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--bin", required=True, help="build bin directory containing llama-server")
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--longtext", required=True)
    ap.add_argument("--depths", default="16384,98304")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--fresh-vram-limit", type=int, default=2048)
    ap.add_argument("--vram-floor", type=int, default=1024)
    ap.add_argument("--health-timeout", type=int, default=600)
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = a.server_args
    if args and args[0] == "--":
        args = args[1:]
    os.makedirs(a.logdir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)

    # wait briefly for a previous server's VRAM to be returned by the driver
    for _ in range(60):
        tot0, used0, free0 = get_vram()
        if used0 <= a.fresh_vram_limit:
            break
        time.sleep(2)
    if used0 > a.fresh_vram_limit:
        print(f"ERROR: card already has {used0} MiB used (limit {a.fresh_vram_limit})", flush=True)
        return 1

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = os.environ.get("HIP_VISIBLE_DEVICES", "0")
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v

    log_path = os.path.join(a.logdir, f"{a.name}.log")
    logf = open(log_path, "w")
    cmd = [os.path.join(a.bin, "llama-server"), "--host", "127.0.0.1", "--port", str(a.port),
           "--no-webui", "-np", "1"]
    cmd += args
    print("== start", a.name, time.strftime("%T"), "cmd:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=a.bin,
                            preexec_fn=os.setsid)
    def stop():
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception: pass
        logf.close()
    try:
        ok = False
        t0 = time.time()
        while time.time() - t0 < a.health_timeout:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                    if r.status == 200:
                        ok = True
                        break
            except Exception:
                time.sleep(2)
        if not ok:
            print(f"ERROR: {a.name} did not start; see {log_path}", flush=True)
            return 1

        tot1, used1, free1 = get_vram()
        rec0 = {"arm": a.name, "round": a.round, "phase": "loaded", "vram_total_mib": tot1,
                "vram_used_mib": used1, "vram_free_mib": free1, "load": open("/proc/loadavg").read().split()[0],
                "cmd": cmd, "env": {k: env[k] for k in sorted(env) if k.startswith(("GGML_", "LLAMA_", "HIP_", "MOE_", "HSA_", "GPU_"))}}
        with open(a.out, "a") as fo:
            fo.write(json.dumps(rec0) + "\n"); fo.flush()
        print("   free after load:", free1, "MiB", flush=True)
        if free1 < a.vram_floor:
            print(f"   SKIP: only {free1} MiB free (floor {a.vram_floor})", flush=True)
            return 2

        text = open(a.longtext, encoding="utf-8", errors="replace").read()
        def post(path, body, timeout):
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        ratio = 400000 / len(post("/tokenize", {"content": text[:400000]}, 300)["tokens"])
        Q = ("\n\n---\nAbove is C++ source code. Without repeating it, explain in a few sentences what the last function "
             "in the text does, then write a short Python sketch of the same logic.")
        depths = [int(x) for x in a.depths.split(",") if x.strip()]
        with open(a.out, "a") as fo:
            for d in depths:
                body = {"messages": [{"role": "user", "content": text[: int(d * ratio)] + Q}],
                        "temperature": 0, "top_k": 1, "max_tokens": a.max_tokens, "seed": 1,
                        "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
                t0 = time.time()
                try:
                    r = post("/v1/chat/completions", body, 7200)
                except Exception as e:
                    rec = {"arm": a.name, "round": a.round, "depth": d, "error": str(e)[:300]}
                    fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec), flush=True)
                    break
                t = r.get("timings", {})
                tot2, used2, free2 = get_vram()
                rec = {"arm": a.name, "round": a.round, "depth": d, "wall_s": round(time.time() - t0, 1),
                       "n_ctx_used": r.get("usage", {}).get("prompt_tokens"), "n_prompt_new": t.get("prompt_n"),
                       "pp_tps": round(t.get("prompt_per_second", 0), 1), "n_gen": t.get("predicted_n"),
                       "tg_tps": round(t.get("predicted_per_second", 0), 2),
                       "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
                       "text_len": len(r["choices"][0]["message"].get("content") or ""),
                       "text_sha256": hashlib.sha256((r["choices"][0]["message"].get("content") or "").encode()).hexdigest()[:16],
                       "finish_reason": r["choices"][0].get("finish_reason"),
                       "vram_free_mib": free2}
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                print(json.dumps(rec), flush=True)
        return 0
    finally:
        stop()

if __name__ == "__main__":
    sys.exit(main())
