#!/usr/bin/env python3
"""Mixed-slot prefill progress gate for `-b == -ub` on a hybrid/recurrent model (block 16, issue #547).

WHY THIS EXISTS
  r540's issue-#538 fix aligned a continuing prompt's chunk to whole ubatches on a hybrid/recurrent
  model (`model_recurrent`), so a co-batched MTP verify row can no longer move the prompt's GDN ubatch
  boundaries.  When `n_batch == n_ubatch` (`-b 4096 -ub 4096`, the reporter's shape), another slot's
  decode/verify rows leave `room < n_ubatch`, so the whole-ubatch budget `(room / n_ubatch) * n_ubatch`
  came out as **0 on every step**.  A continuing prompt then made no progress at all while the other
  slot decoded: it waited for the decoder to finish before prefill began.

  The fix falls back to the room that is left when the whole-ubatch budget is 0 (the fallback the
  reporter validated locally).  That trades solo ubatch segmentation for progress in this case; it only
  engages when less than one whole ubatch of room is left.

WHAT IT CHECKS  (one llama-server, `-np 2`, both slots pinned, `-b == -ub`, hybrid/recurrent model)
  HARD  * the prompt is a CONTINUING prompt (`timings.prompt_n > n_batch`), so it spans multiple steps.
  HARD  * an overlap really happened: the `-lv 5` fair-share census has at least one prompt step whose
          batch already carried decode rows (`batch > added`).
  HARD  * the mechanism: at least one of those contended prompt steps has `budget > 0` and `added > 0`
          (the pre-fix build prints `budget = 0, added = 0` on every contended step).
  HARD  * the user-visible result: the prompt finishes (`stream` stop) while the decoding slot is still
          generating, and at least one decode token arrives after the prompt's first generated token.
          A prompt that waited for the decoder to finish fails both.
  HARD  * no abort/assert in the server log, and `scripts/check-gpu-faults.sh --since` clean.
  INFO  * timings, token counts, and the contended fair-share rows.

  `--self-test` requires the build under test to be the PRE-FIX artifact: the HARD progress checks must
  FAIL.  Run it against a saved pre-fix server binary before trusting a green run.

Usage:
  ./gate-prefill-progress.sh [--quick] [--keep] [--self-test] [--server PATH] [--model PATH]
                             [--gpu 0] [--b N] [--ub N] [--dec-n N] [--prompt-tokens N]
                             [--server-args "..."] [--spec-args "..."]
Exit:
  0 = pass (or self-test correctly rejects the pre-fix build), 1 = fail, 2 = usage/prerequisite error.
"""
import argparse
import json
import os
import re
import shlex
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
# `fair share: budget = <slot budget>, added = <tokens taken>, batch = <n> / <n_batch>` (SLT_DBG, -lv 5)
SHARE_RE = re.compile(r"id\s+(\d+) \| task \d+ \| fair share: budget = (-?\d+), added = (\d+), batch = (\d+) / (\d+)")
UNIT = "The history of computing is a long and tangled story. "


class Server:
    def __init__(self, a, log_path):
        self.a = a
        self.log_path = log_path
        self.proc = None
        self.base = f"http://127.0.0.1:{a.port}"

    def start(self):
        env = dict(os.environ)
        env["HIP_VISIBLE_DEVICES"] = str(self.a.gpu)
        env["ROCBLAS_USE_HIPBLASLT"] = "0"
        env["MOE_EXPERT_HEATMAP"] = "load"
        cmd = [self.a.server, "-m", self.a.model, "-ngl", "99",
               "-np", "2", "-c", str(self.a.ctx), "-b", str(self.a.b), "-ub", str(self.a.ub),
               "-t", str(self.a.threads), "--no-warmup", "--host", "127.0.0.1",
               "--port", str(self.a.port), "-lv", "5"] \
            + shlex.split(self.a.server_args) + shlex.split(self.a.spec_args)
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


def stream(base, prompt, n_predict, out, key, delay, id_slot):
    time.sleep(delay)
    t0 = time.time()
    arrivals = []
    timings = None
    body = {"prompt": prompt, "n_predict": n_predict, "stream": True, "temperature": 0, "seed": 42,
            "cache_prompt": False, "id_slot": id_slot}
    with requests.post(base + "/completion", json=body, stream=True, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} from /completion: {r.text[:300]}")
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            d = json.loads(line[6:])
            if d.get("prompt_progress") is not None:
                continue
            if d.get("content") or d.get("reasoning_content") or d.get("tokens"):
                arrivals.append(time.time())
            if d.get("stop"):
                timings = d.get("timings")
                break
    out[key] = {"t0": t0, "arrivals": arrivals, "end": time.time(), "timings": timings}


def tokenize(base, text):
    r = requests.post(base + "/tokenize",
                      json={"content": text, "add_special": False, "parse_special": False}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} from /tokenize: {r.text[:300]}")
    return len(r.json()["tokens"])


def build_prompt(base, target_tokens):
    unit_n = tokenize(base, UNIT)
    reps = max(1, (target_tokens + unit_n - 1) // unit_n)
    prompt = UNIT * reps
    return prompt, tokenize(base, prompt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default=os.path.expanduser("~/llama.cpp/build-rocm/bin/llama-server"))
    ap.add_argument("--model", default="/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=18280)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--b", type=int, default=2048)
    ap.add_argument("--ub", type=int, default=None, help="default = --b (the issue #547 shape)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dec-n", type=int, default=800)
    ap.add_argument("--prompt-tokens", type=int, default=8192)
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between the decoder starting and the prompt arriving")
    ap.add_argument("--server-args", default="")
    ap.add_argument("--spec-args", default="", help='e.g. "--spec-type draft-mtp --spec-draft-n-max 3"')
    ap.add_argument("--load-timeout", type=int, default=300)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--self-test", action="store_true",
                    help="expect the PRE-FIX build: the HARD progress checks must FAIL")
    a = ap.parse_args()
    if a.ub is None:
        a.ub = a.b
    if a.quick:
        a.dec_n = min(a.dec_n, 400)
        a.prompt_tokens = min(a.prompt_tokens, max(2 * a.b, 2048))
    if not os.access(a.server, os.X_OK):
        sys.exit(f"gate: no executable llama-server at {a.server}")
    if not os.path.exists(a.model):
        sys.exit(f"gate: no model at {a.model}")

    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    logdir = os.path.join(HERE, "runs", "gate-prefill-progress")
    os.makedirs(logdir, exist_ok=True)
    log_path = os.path.join(logdir, "server.log")
    print(f"==> mixed-slot prefill progress gate (issue #547, block 0016)")
    print(f"    server={a.server}")
    print(f"    model={a.model}  gpu={a.gpu}  -c {a.ctx} -b {a.b} -ub {a.ub}")
    print(f"    decoder n={a.dec_n}  prompt target={a.prompt_tokens} tokens  delay={a.delay}s")
    if a.spec_args:
        print(f"    spec: {a.spec_args}")
    if a.server_args:
        print(f"    server-args: {a.server_args}")
    print(f"    log={log_path}")

    srv = Server(a, log_path)
    srv.start()
    try:
        prompt, prompt_n = build_prompt(srv.base, a.prompt_tokens)
        print(f"    prompt tokenized to {prompt_n} tokens (model n_batch={a.b})")
        out = {}
        th = [
            threading.Thread(target=stream, args=(
                srv.base, "[DEC] Count slowly from one to five hundred, one number per line.",
                a.dec_n, out, "dec", 0.0, 0)),
            threading.Thread(target=stream, args=(srv.base, prompt, 2, out, "pf", a.delay, 1)),
        ]
        for t in th:
            t.start()
        for t in th:
            t.join()
        log = srv.text()
    finally:
        srv.stop()

    dec, pf = out["dec"], out["pf"]
    rows = [(int(m.group(2)), int(m.group(3)), int(m.group(4))) for m in SHARE_RE.finditer(log)
            if int(m.group(1)) == 1]
    contended = [r for r in rows if r[2] > r[1]]  # batch already carried rows beyond this slot's added
    progressed = [r for r in contended if r[0] > 0 and r[1] > 0]

    pf_ttft = (pf["arrivals"][0] - pf["t0"]) if pf["arrivals"] else None
    dec_dur = dec["end"] - dec["t0"]
    pf_dur = pf["end"] - pf["t0"]
    pf_first_abs = (pf["arrivals"][0] - dec["t0"]) if pf["arrivals"] else None
    pf_end_abs = pf["end"] - dec["t0"]
    dec_after = sum(1 for x in dec["arrivals"] if pf["arrivals"] and x > pf["arrivals"][0])
    pf_prompt_n = (pf["timings"] or {}).get("prompt_n")

    print(f"    decoder: {len(dec['arrivals'])} tokens in {dec_dur:.2f}s")
    print(f"    prompt : {pf_prompt_n} prompt tokens, TTFT {pf_ttft:.2f}s, done {pf_dur:.2f}s "
          f"(decoder ends {dec_dur:.2f}s)" if pf_ttft is not None else "    prompt: NO OUTPUT")
    print(f"    census : {len(rows)} prompt step(s), {len(contended)} contended, "
          f"{len(progressed)} progressed; first few contended={contended[:5]}")

    fails, warns = [], []

    def hard(ok, name, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            fails.append(name)

    hard(pf_prompt_n is not None and pf_prompt_n > a.b, "continuing prompt",
         f"prompt_n={pf_prompt_n} vs n_batch={a.b} (must span more than one step)")
    hard(len(contended) > 0, "decode overlap",
         f"{len(contended)} prompt step(s) carried decode rows (non-vacuity)")
    hard(len(progressed) > 0, "prompt budget",
         f"{len(progressed)} contended step(s) had budget>0 and added>0 "
         f"(pre-fix reads budget=0 added=0 on every contended step)")
    hard(pf_ttft is not None and pf_end_abs < dec_dur, "prompt finishes during decode",
         f"prompt done at {pf_end_abs:.2f}s (decoder ends {dec_dur:.2f}s)"
         if pf_ttft is not None else "prompt produced no tokens")
    hard(dec_after > 0, "decode continues after prompt starts",
         f"{dec_after} decode token(s) arrived after the prompt's first token")
    hard(not ABORT_RE.search(log), "no abort", "clean" if not ABORT_RE.search(log) else "abort marker in log")

    faults = os.path.join(REPO, "scripts", "check-gpu-faults.sh")
    if os.access(faults, os.X_OK):
        rc = subprocess.run([faults, "--quiet", "--since", t_start, "--log", log_path],
                            capture_output=True, text=True).returncode
        hard(rc == 0, "GPU faults", "clean" if rc == 0 else "check-gpu-faults.sh reported a fault")
    else:
        warns.append("GPU faults")
        print(f"  [WARN] GPU faults: no {faults}; not checked")

    if a.self_test:
        rejected = all(n in fails for n in ("prompt budget", "prompt finishes during decode",
                                            "decode continues after prompt starts"))
        print(f"\n=== self-test: gate must reject the pre-fix build -> "
              f"{'PASS (it does)' if rejected else 'FAIL (it accepts the defect)'}")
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
