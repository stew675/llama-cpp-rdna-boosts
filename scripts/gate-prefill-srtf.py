#!/usr/bin/env python3
"""Completion-first (SRTF) server prefill scheduler opt-in gate (`LLAMA_SERVER_PREFILL_SRTF`)."""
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
CENSUS_RE = re.compile(r"prefill admission: .*short_first = (?:on|off), srtf = (on|off), starve = (\d+), skip_tail = (on|off)")

UNIT = ("The quick brown fox jumps over the lazy dog near the river bank while the sun sets behind the distant hills. ")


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
               "--no-warmup", "--host", "127.0.0.1", "--port", str(self.a.port), "-lv", "5"]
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


def run_arm(a, label, env_extra, logdir, do_overlap=False, do_stream=False):
    log_path = os.path.join(logdir, f"server-{label}.log")
    srv = Server(a, env_extra, log_path)
    srv.start()
    try:
        long_p = make_prompt(srv.base, a.long_tokens, "LONG")
        short_p = make_prompt(srv.base, a.short_tokens, "SHORT")
        out = {}
        req(srv.base, short_p, a.gen, 1, out, "solo_short", cache=False)
        req(srv.base, long_p, 4, 0, out, "solo_long", cache=False)
        if do_overlap:
            out2 = {}
            th = [threading.Thread(target=req, args=(srv.base, long_p, 4, 0, out2, "long", 0.0, False)),
                  threading.Thread(target=req, args=(srv.base, short_p, a.gen, 1, out2, "short", a.delay, False))]
            for t in th:
                t.start()
            for t in th:
                t.join()
            out.update(out2)
        stream = {"done": False, "count": 0, "bad": None}
        long_stream = {}
        if do_stream:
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
    ap.add_argument("--port", type=int, default=18470)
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
    logdir = os.path.join(HERE, "runs", "gate-prefill-srtf")
    os.makedirs(logdir, exist_ok=True)
    print("==> completion-first (SRTF) server prefill opt-in gate (blocks 0016 + 0019, LLAMA_SERVER_PREFILL_SRTF)")
    print(f"    server={a.server}")
    print(f"    model={a.model}  gpu={a.gpu}  -c {a.ctx} -b/-ub 2048")
    print(f"    long={a.long_tokens} tok  short={a.short_tokens} tok  stream={a.stream_tokens} tok  delay={a.delay}s")

    on_env = {"LLAMA_SERVER_PREFILL_SRTF": "1"}
    if a.self_test:
        on_env = {"LLAMA_SERVER_PREFILL_SRTF": "0", "LLAMA_SERVER_PREFILL_SHORT_FIRST": "0"}
    arms = {}
    arms["default"] = run_arm(a, "default", {}, logdir, do_overlap=False, do_stream=False)
    arms["off"] = run_arm(a, "off", {"LLAMA_SERVER_PREFILL_SRTF": "0", "LLAMA_SERVER_PREFILL_SHORT_FIRST": "0"},
                          logdir, do_overlap=True, do_stream=False)
    arms["on"] = run_arm(a, "on", on_env, logdir, do_overlap=True, do_stream=True)
    arms["on_skip"] = run_arm(a, "on_skip", {
        "LLAMA_SERVER_PREFILL_SRTF": "1",
        "LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL": "1",
        "LLAMA_SERVER_PREFILL_SRTF_STARVE": "2",
    }, logdir, do_overlap=False, do_stream=False)

    fails, warns = [], []

    def hard(ok, name, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            fails.append(name)

    for lbl, arm in arms.items():
        o = arm["out"]
        print(f"    {lbl}: solo_short={o['solo_short']['hash']} ({o['solo_short']['len']} chars, {o['solo_short']['prompt_n']} prompt tok)")
        print(f"    {lbl}: solo_long ={o['solo_long']['hash']} ({o['solo_long']['len']} chars, {o['solo_long']['prompt_n']} prompt tok, {o['solo_long']['elapsed']:.2f}s)")
        if "short" in o:
            print(f"    {lbl}: overlapped short TTFT={o['short']['ttft']:.3f}s done={o['short']['elapsed']:.3f}s hash={o['short']['hash']}")
            print(f"    {lbl}: overlapped long  TTFT={o['long']['ttft']:.3f}s done={o['long']['elapsed']:.3f}s hash={o['long']['hash']}")
        if arm["long_stream"]:
            ls = arm["long_stream"]
            print(f"    {lbl}: stream long TTFT={ls['ttft']:.3f}s done={ls['elapsed']:.3f}s hash={ls['hash']}; {arm['stream']['count']} short replies")

    d, off, on = arms["default"], arms["off"], arms["on"]
    hard(d["out"]["solo_short"]["hash"] == off["out"]["solo_short"]["hash"] and
         d["out"]["solo_long"]["hash"] == off["out"]["solo_long"]["hash"],
         "default == off solo text",
         f"short {d['out']['solo_short']['hash']} vs {off['out']['solo_short']['hash']}, "
         f"long {d['out']['solo_long']['hash']} vs {off['out']['solo_long']['hash']}")
    hard(d["out"]["solo_short"]["hash"] == on["out"]["solo_short"]["hash"] and
         d["out"]["solo_long"]["hash"] == on["out"]["solo_long"]["hash"],
         "single-request text identical across arms",
         f"short default/off/on {d['out']['solo_short']['hash']}/{off['out']['solo_short']['hash']}/{on['out']['solo_short']['hash']}, "
         f"long {d['out']['solo_long']['hash']}/{off['out']['solo_long']['hash']}/{on['out']['solo_long']['hash']}")

    off_short = off["out"]["short"]
    on_short = on["out"]["short"]
    on_long = on["out"]["long"]
    off_short_ttft = off_short["ttft"] or 1e9
    on_short_ttft = on_short["ttft"] or 1e9
    ratio = off_short_ttft / max(on_short_ttft, 1e-6)
    hard((off["out"]["long"]["ttft"] or 0.0) > a.delay + 0.25,
         "off long still prefilling at short arrival",
         f"off long TTFT={off['out']['long']['ttft']:.3f}s vs delay={a.delay:.2f}s")
    hard(on_short_ttft <= off_short_ttft / 1.5,
         "SRTF short TTFT >= 1.5x sooner",
         f"off={off_short_ttft:.3f}s on={on_short_ttft:.3f}s ratio={ratio:.2f}x")
    hard(on_short["elapsed"] < (on_long["ttft"] or 0.0),
         "short finishes before long first token (on)",
         f"short done={on_short['elapsed']:.3f}s long TTFT={on_long['ttft']:.3f}s")
    hard(off["out"]["solo_short"]["hash"] == off_short["hash"] and
         on["out"]["solo_short"]["hash"] == on_short["hash"] and
         off_short["hash"] == on_short["hash"],
         "short text solo == overlapped == across arms",
         f"solo/overlap off {off['out']['solo_short']['hash']}/{off_short['hash']}, "
         f"on {on['out']['solo_short']['hash']}/{on_short['hash']}")

    stream_elapsed = on["long_stream"]["elapsed"]
    solo_elapsed = on["out"]["solo_long"]["elapsed"]
    starve_ratio = stream_elapsed / max(solo_elapsed, 1e-6)
    hard(on["stream"]["bad"] is None,
         "stream replies non-empty", on["stream"]["bad"] or f"{on['stream']['count']} replies")
    hard(on["stream"]["count"] >= 2 and on["long_stream"]["len"] > 0,
         "stream non-vacuity", f"{on['stream']['count']} short replies while long ran")
    hard(stream_elapsed <= max(8.0 * solo_elapsed, solo_elapsed + 5.0),
         "long prompt not starved (on)",
         f"stream={stream_elapsed:.2f}s solo={solo_elapsed:.2f}s ratio={starve_ratio:.2f}x (limit 8x)")
    hard(on["long_stream"]["hash"] == on["out"]["solo_long"]["hash"],
         "long text solo == under stream (on)",
         f"{on['out']['solo_long']['hash']} vs {on['long_stream']['hash']}")

    wants = {
        "default": ("off", 4, "off"),
        "off": ("off", 4, "off"),
        "on": ("on", 4, "off"),
        "on_skip": ("on", 2, "on"),
    }
    for lbl, want in wants.items():
        m = CENSUS_RE.search(arms[lbl]["log"])
        got = (m.group(1), int(m.group(2)), m.group(3)) if m else None
        hard(got == want, f"{lbl} census", f"srtf/starve/skip_tail={got} (want {want})")

    failed_aborts = [lbl for lbl, arm in arms.items() if ABORT_RE.search(arm["log"])]
    hard(not failed_aborts, "no abort", "clean" if not failed_aborts else f"abort marker in {failed_aborts}")

    if not a.no_faults:
        faults = os.path.join(REPO, "scripts", "check-gpu-faults.sh")
        if os.access(faults, os.X_OK):
            rc = subprocess.run([faults, "--quiet", "--since", t_start,
                                 "--log", arms["default"]["log_path"],
                                 "--log", arms["off"]["log_path"],
                                 "--log", arms["on"]["log_path"],
                                 "--log", arms["on_skip"]["log_path"]],
                                capture_output=True, text=True).returncode
            hard(rc == 0, "GPU faults", "clean" if rc == 0 else "check-gpu-faults.sh reported a fault")
        else:
            warns.append("GPU faults")
            print(f"  [WARN] GPU faults: no {faults}; not checked")

    if a.self_test:
        rejected = "SRTF short TTFT >= 1.5x sooner" in fails
        print(f"\n=== self-test: gate must reject SRTF=0 as on -> {'PASS (it does)' if rejected else 'FAIL (it accepts the defect)'}")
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
