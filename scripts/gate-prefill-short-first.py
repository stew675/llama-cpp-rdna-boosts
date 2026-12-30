#!/usr/bin/env python3
"""Short-prompt-first recurrent prefill gate (`LLAMA_SERVER_PREFILL_SHORT_FIRST`, block 0016).

WHY THIS EXISTS
  A recurrent / hybrid model's continuing prompt takes whole ubatches only (issue #538), so a step with
  `-b == -ub` has room for exactly ONE whole ubatch.  With two prompts waiting, the max-min fair share
  rounded each share up to one whole ubatch and the lowest slot took every step: a short follow-up on a
  higher slot waited for the ENTIRE cold prompt of a lower slot.  Since r694 the ubatches go to the prompt
  with the fewest tokens left (SRPT), and a prompt that got nothing for 4 steps in a row is promoted so a
  long prompt under a continuous stream of short ones still makes progress.  The non-recurrent path is
  unaffected, and `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` restores the old fair share.

WHAT IT CHECKS  (two arms on one binary, `-np 2`, one hybrid/recurrent model, `-b/-ub 2048 --kv-unified`)
  arm `base`     LLAMA_SERVER_PREFILL_SHORT_FIRST=0   (the pre-r694 fair share)
  arm `default`  unset                                (short-first ON)
  HARD  * NON-VACUITY: in `base` the long cold prompt is still prefilling when the short prompt arrives.
  HARD  * SHORT TTFT: default's short first token arrives >= 2x sooner than base's, and the short request
          finishes before the long prompt emits its first token.
  HARD  * TEXT PURITY: the short request's greedy text is byte-identical solo vs overlapped and across
          both arms; the long request's first tokens agree across both arms.
  HARD  * NO STARVATION: on the default arm a 16k-token prompt under a continuous stream of 1.5k-token
          prompts on the other slot still finishes (within 8x its solo time) and reads one greedy hash
          with its solo run.
  HARD  * each arm's startup census states `short_first = off` / `short_first = on`.
  HARD  * no abort/assert and `scripts/check-gpu-faults.sh --since` clean (unless `--no-faults`).
  `--self-test` sets the default arm to the kill switch (the pre-r694 policy on both arms) and requires
  the short-TTFT HARD check to FAIL.

Usage:
  ./gate-prefill-short-first.sh [--server PATH] [--model PATH] [--gpu 0] [--port 18460]
                                [--ctx 65536] [--long-tokens 16384] [--short-tokens 600]
                                [--stream-tokens 1500] [--delay 0.25] [--gen 12]
                                [--no-faults] [--keep] [--self-test]
Exit: 0 = pass (or self-test correctly rejected), 1 = fail, 2 = usage/prerequisite error.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

try:
    import requests
except ImportError:
    sys.exit("gate: python 'requests' is required")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
ABORT_RE = re.compile(r"GGML_ASSERT|GGML_ABORT|terminate called|Segmentation fault|fatal error", re.I)
CENSUS_RE = re.compile(r"prefill admission: .*short_first = (on|off)")
UNIT = "The history of computing is a long and tangled story. "


class Server:
    def __init__(self, a, env_extra, log_path):
        self.a = a
        self.env_extra = env_extra
        self.log_path = log_path
        self.proc = None
        self.base = f"http://127.0.0.1:{a.port}"

    def start(self):
        env = dict(os.environ)
        env["HIP_VISIBLE_DEVICES"] = str(self.a.gpu)
        env["ROCBLAS_USE_HIPBLASLT"] = "0"
        env.update(self.env_extra)
        cmd = [self.a.server, "-m", self.a.model, "-ngl", "99", "-np", "2",
               "-c", str(self.a.ctx), "-b", "2048", "-ub", "2048",
               "-ctk", "q8_0", "-ctv", "q8_0", "-kvu", "-t", "8",
               "--no-warmup", "--host", "127.0.0.1", "--port", str(self.a.port), "-lv", "4"]
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        deadline = time.time() + self.a.load_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited during load (rc={self.proc.returncode}); see {self.log_path}")
            try:
                if requests.get(self.base + "/health", timeout=2).json().get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError(f"server not ready within {self.a.load_timeout}s; see {self.log_path}")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        try:
            self.log.close()
        except Exception:
            pass

    def text(self):
        with open(self.log_path, "r", errors="replace") as f:
            return f.read()


def req(base, prompt, n_predict, slot, out, key, delay=0.0, cache=False):
    time.sleep(delay)
    t0 = time.time()
    first = None
    content = []
    timings = {}
    body = {"prompt": prompt, "n_predict": n_predict, "id_slot": slot, "stream": True,
            "cache_prompt": cache, "temperature": 0, "seed": 42, "top_k": 1, "ignore_eos": True}
    with requests.post(base + "/completion", json=body, stream=True, timeout=900) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} from /completion: {r.text[:300]}")
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            d = json.loads(line[6:])
            if d.get("content"):
                if first is None:
                    first = time.time() - t0
                content.append(d["content"])
            if d.get("stop"):
                timings = d.get("timings") or {}
                break
    text = "".join(content)
    out[key] = {"ttft": first, "elapsed": time.time() - t0, "prompt_n": timings.get("prompt_n"),
                "predicted_n": timings.get("predicted_n"), "len": len(text),
                "hash": hashlib.sha256(text.encode()).hexdigest()[:12], "text": text}


def tok(base, s):
    r = requests.post(base + "/tokenize",
                      json={"content": s, "add_special": False, "parse_special": False}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} from /tokenize: {r.text[:300]}")
    return len(r.json()["tokens"])


def make_prompt(base, tokens, tag):
    u = f"[{tag}] " + UNIT
    n = tok(base, u)
    reps = max(1, (tokens + n - 1) // n)
    return u * reps


def run_arm(a, label, env_extra, logdir):
    log_path = os.path.join(logdir, f"server-{label}.log")
    srv = Server(a, env_extra, log_path)
    srv.start()
    try:
        long_p = make_prompt(srv.base, a.long_tokens, "LONG")
        short_p = make_prompt(srv.base, a.short_tokens, "SHORT")
        out = {}
        req(srv.base, short_p, a.gen, 1, out, "solo_short", cache=False)
        req(srv.base, long_p, 4, 0, out, "solo_long", cache=False)
        out2 = {}
        th = [threading.Thread(target=req, args=(srv.base, long_p, 4, 0, out2, "long", 0.0, False)),
              threading.Thread(target=req, args=(srv.base, short_p, a.gen, 1, out2, "short", a.delay, False))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        out.update(out2)

        # starvation arm: continuous 1.5k-token prompts on slot 1 while the long prompt is on slot 0
        stream = {"done": False, "count": 0, "bad": None}
        long_stream = {}

        def long_req():
            req(srv.base, long_p, 4, 0, long_stream, "long", 0.0, False)
            stream["done"] = True

        def short_stream():
            i = 0
            time.sleep(a.delay)
            while not stream["done"] and i < 200:
                p = make_prompt(srv.base, a.stream_tokens, f"S{i}")
                r = {}
                req(srv.base, p, 1, 1, r, "s", 0.0, False)
                if r["s"]["len"] <= 0:
                    stream["bad"] = f"empty stream reply {i}"
                    break
                stream["count"] += 1
                i += 1

        thl = threading.Thread(target=long_req)
        ths = threading.Thread(target=short_stream)
        thl.start()
        ths.start()
        thl.join()
        ths.join()
        return {"log": srv.text(), "out": out, "long_stream": long_stream.get("long"),
                "stream": stream, "log_path": log_path}
    finally:
        srv.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default=os.path.expanduser("~/llama.cpp/build-rocm/bin/llama-server"))
    ap.add_argument("--model", default="/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=18460)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--long-tokens", type=int, default=16384)
    ap.add_argument("--short-tokens", type=int, default=600)
    ap.add_argument("--stream-tokens", type=int, default=1500)
    ap.add_argument("--delay", type=float, default=0.25)
    ap.add_argument("--gen", type=int, default=12)
    ap.add_argument("--load-timeout", type=int, default=300)
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if not os.access(a.server, os.X_OK):
        sys.exit(f"gate: no executable llama-server at {a.server}")
    if not os.path.exists(a.model):
        sys.exit(f"gate: no model at {a.model}")
    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    logdir = os.path.join(HERE, "runs", "gate-prefill-short-first")
    os.makedirs(logdir, exist_ok=True)
    print("==> short-prompt-first recurrent prefill gate (block 0016, LLAMA_SERVER_PREFILL_SHORT_FIRST)")
    print(f"    server={a.server}")
    print(f"    model={a.model}  gpu={a.gpu}  -c {a.ctx} -b/-ub 2048")
    print(f"    long={a.long_tokens} tok  short={a.short_tokens} tok  stream={a.stream_tokens} tok  delay={a.delay}s")

    base = run_arm(a, "base", {"LLAMA_SERVER_PREFILL_SHORT_FIRST": "0"}, logdir)
    default_env = {"LLAMA_SERVER_PREFILL_SHORT_FIRST": "0"} if a.self_test else {}
    default = run_arm(a, "default", default_env, logdir)

    fails, warns = [], []

    def hard(ok, name, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            fails.append(name)

    b, d = base["out"], default["out"]
    for lbl, arm in (("base", base), ("default", default)):
        o = arm["out"]
        ls = arm["long_stream"]
        print(f"    {lbl}: solo_short={o['solo_short']['hash']} ({o['solo_short']['len']} chars, {o['solo_short']['prompt_n']} prompt tok)")
        print(f"    {lbl}: solo_long ={o['solo_long']['hash']} ({o['solo_long']['len']} chars, {o['solo_long']['prompt_n']} prompt tok, {o['solo_long']['elapsed']:.2f}s)")
        print(f"    {lbl}: overlapped short TTFT={o['short']['ttft']:.3f}s done={o['short']['elapsed']:.3f}s hash={o['short']['hash']}")
        print(f"    {lbl}: overlapped long  TTFT={o['long']['ttft']:.3f}s done={o['long']['elapsed']:.3f}s hash={o['long']['hash']}")
        print(f"    {lbl}: stream long TTFT={ls['ttft']:.3f}s done={ls['elapsed']:.3f}s hash={ls['hash']}; {arm['stream']['count']} short replies")

    b_short_ttft = b["short"]["ttft"] or 1e9
    d_short_ttft = d["short"]["ttft"] or 1e9
    b_long_ttft = b["long"]["ttft"] or 0.0
    d_long_ttft = d["long"]["ttft"] or 0.0
    ratio = b_short_ttft / max(d_short_ttft, 1e-6)

    hard(b_long_ttft > a.delay + 0.25,
         "base long still prefilling at short arrival",
         f"base long TTFT={b_long_ttft:.3f}s vs delay={a.delay:.2f}s")
    hard(d_short_ttft <= b_short_ttft / 2.0,
         "short TTFT >= 2x sooner",
         f"base={b_short_ttft:.3f}s default={d_short_ttft:.3f}s ratio={ratio:.2f}x")
    hard(d["short"]["elapsed"] < d_long_ttft,
         "short finishes before long first token",
         f"short done={d['short']['elapsed']:.3f}s long TTFT={d_long_ttft:.3f}s")
    hard(default["out"]["solo_short"]["hash"] == d["short"]["hash"],
         "short text solo == overlapped (default)",
         f"{default['out']['solo_short']['hash']} vs {d['short']['hash']}")
    hard(base["out"]["solo_short"]["hash"] == b["short"]["hash"],
         "short text solo == overlapped (base)",
         f"{base['out']['solo_short']['hash']} vs {b['short']['hash']}")
    hard(b["short"]["hash"] == d["short"]["hash"],
         "short text identical across arms",
         f"{b['short']['hash']} vs {d['short']['hash']}")
    hard(b["long"]["hash"] == d["long"]["hash"],
         "long text identical across arms",
         f"{b['long']['hash']} vs {d['long']['hash']}")

    stream_elapsed = default["long_stream"]["elapsed"]
    solo_elapsed = default["out"]["solo_long"]["elapsed"]
    starve_ratio = stream_elapsed / max(solo_elapsed, 1e-6)
    hard(default["stream"]["bad"] is None,
         "stream replies non-empty", default["stream"]["bad"] or f"{default['stream']['count']} replies")
    hard(default["stream"]["count"] >= 2 and default["long_stream"]["len"] > 0,
         "stream non-vacuity", f"{default['stream']['count']} short replies while long ran")
    hard(stream_elapsed <= max(8.0 * solo_elapsed, solo_elapsed + 5.0),
         "long prompt not starved",
         f"stream={stream_elapsed:.2f}s solo={solo_elapsed:.2f}s ratio={starve_ratio:.2f}x (limit 8x)")
    hard(default["long_stream"]["hash"] == default["out"]["solo_long"]["hash"],
         "long text solo == under stream",
         f"{default['out']['solo_long']['hash']} vs {default['long_stream']['hash']}")

    for lbl, arm, want in (("base", base, "off"), ("default", default, "on")):
        m = CENSUS_RE.search(arm["log"])
        hard(m is not None and m.group(1) == want,
             f"{lbl} census", f"short_first={m.group(1) if m else 'missing'} (want {want})")

    failed_aborts = [lbl for lbl, arm in (("base", base), ("default", default)) if ABORT_RE.search(arm["log"])]
    hard(not failed_aborts, "no abort", "clean" if not failed_aborts else f"abort marker in {failed_aborts}")

    if not a.no_faults:
        faults = os.path.join(REPO, "scripts", "check-gpu-faults.sh")
        if os.access(faults, os.X_OK):
            rc = subprocess.run([faults, "--quiet", "--since", t_start,
                                 "--log", base["log_path"], "--log", default["log_path"]],
                                capture_output=True, text=True).returncode
            hard(rc == 0, "GPU faults", "clean" if rc == 0 else "check-gpu-faults.sh reported a fault")
        else:
            warns.append("GPU faults")
            print(f"  [WARN] GPU faults: no {faults}; not checked")

    if a.self_test:
        rejected = "short TTFT >= 2x sooner" in fails
        print(f"\n=== self-test: gate must reject the pre-r694 policy -> {'PASS (it does)' if rejected else 'FAIL (it accepts the defect)'}")
        print(f"    rejected on: {', '.join(sorted(set(fails))) or 'nothing'}")
        if not a.keep:
            import shutil
            shutil.rmtree(logdir, ignore_errors=True)
        return 0 if rejected else 1

    print(f"\n=== {'PASS' if not fails else 'FAIL'} ({len(fails)} hard failure(s), {len(warns)} warning(s))")
    if not a.keep and not fails:
        import shutil
        shutil.rmtree(logdir, ignore_errors=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(2)
