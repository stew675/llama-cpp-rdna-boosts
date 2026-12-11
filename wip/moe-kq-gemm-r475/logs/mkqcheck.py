# mkqcheck.py OUT CONFIG: the server runs behind logs/run.log, one configuration per call, arms interleaved in one process each.
# Arms: S = stock r475; V = r475 + 0001 + 0002, default (the int8 kernel; its text must equal S's); F = V with GGML_CUDA_MOE_KQ_F16=1;
# C = V with GGML_CUDA_MOE_KQ_GEMM_CHECK=1 (every int8 call checked against MMQ; not timed); V1 = r475 + 0001 only; W = a discarded
# warm-up (stock).  Every patched arm sets GGML_CUDA_MOE_KQ_CENSUS=1 and keeps the census line.  ROCBLAS_USE_HIPBLASLT=0 in every arm.
# Configs:
#   q4       Qwen4-35B-A3B UD-Q4_K_XL, the model's own 8 experts, per_layer_token_embd on the CPU, no draft, --fit context
#   q36      Qwen3.6-35B-A3B UD-Q4_K_M, no draft, --fit context
#   q4cpu    q4 with -ncmoe 20 -c 65536 (host experts through the expert cache; the auto arena held all of them), MOE_EXPERT_HEATMAP=load
#   q4cpu3g  q4cpu with MOE_EXPERT_CACHE_MIB=3072 (a partial arena), warm-up first
#   q4np2    q4 with -np 2 -c 65536: two prompts in one request, prefilled in one batch
#   q4mtp    q4 with --spec-type draft-mtp --spec-draft-n-max 3 -c 65536, 1K-token prompts (no launch reaches J = 32 there)
#   q4mtpL   q4mtp with 4K-token prompts
# Per arm (q4 / q36 / q4cpu*): one discarded 4K prompt, three 4K, two 8K and one 32K prompt (q4cpu*: two 4K, one 8K) from a Chinese
# text, cache_prompt off (prefill t/s); two decodes of 256 greedy tokens after 1K-token prompts from an English text (text sha1,
# ms per token); three prefill-only probes (2K-token prompts, n_predict 1, n_probs 10).  q4np2: two prompts (2.5K, 4K tokens) in one
# /completion request, 128 greedy tokens each.  q4mtp / q4mtpL: two prompts, 256 greedy tokens each, with the draft acceptance.
# Paths come from the environment: BUILD_STOCK, BUILD_PATCHED, BUILD_0001 (bin directories), ROCM_LIB, MODEL_Q4, MODEL_Q36, TEXT_ZH,
# TEXT_EN.  Written by Claude (an AI model).
import glob, hashlib, json, os, re, signal, subprocess, sys, time, urllib.request
OUT, CFG = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
R10 = os.environ["ROCM_LIB"]
BS, BP, B1 = os.environ["BUILD_STOCK"], os.environ["BUILD_PATCHED"], os.environ.get("BUILD_0001", "")
BINS = {"W": BS, "S": BS, "V": BP, "F": BP, "C": BP, "V1": B1}
ARM_ENV = {"W": {}, "S": {}, "V": {}, "F": {"GGML_CUDA_MOE_KQ_F16": "1"}, "C": {"GGML_CUDA_MOE_KQ_GEMM_CHECK": "1"}, "V1": {}}
Q4 = os.environ["MODEL_Q4"]
Q36 = os.environ.get("MODEL_Q36", "")
CFGS = {
    "q4":    (Q4,  ["-ot", "per_layer_token_embd=CPU"], {}),
    "q36":   (Q36, [], {}),
    "q4cpu": (Q4,  ["-ot", "per_layer_token_embd=CPU", "-ncmoe", "20", "-c", "65536"], {"MOE_EXPERT_HEATMAP": "load"}),
    "q4cpu3g": (Q4, ["-ot", "per_layer_token_embd=CPU", "-ncmoe", "20", "-c", "65536"], {"MOE_EXPERT_HEATMAP": "load", "MOE_EXPERT_CACHE_MIB": "3072"}),
    "q4mtpL": (Q4, ["-ot", "per_layer_token_embd=CPU", "-c", "65536", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], {}),
    "q4np2": (Q4,  ["-ot", "per_layer_token_embd=CPU", "-np", "2", "-c", "65536"], {}),
    "q4mtp": (Q4,  ["-ot", "per_layer_token_embd=CPU", "-c", "65536", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], {}),
}
ROUNDS = os.environ.get("ROUNDS", "").split() or {"q4": "W S V F F V S S F V C V1", "q36": "W S V F F V S C",
                                                 "q4cpu": "S V C F V S", "q4cpu3g": "W S V C F F V S", "q4np2": "S V", "q4mtp": "S V", "q4mtpL": "S V C"}[CFG].split()
ZTXT = os.environ["TEXT_ZH"]
ETXT = os.environ["TEXT_EN"]
URL = "http://127.0.0.1:8197"
NP = "-np" in CFGS[CFG][1]


def temp():
    try: return int(open(glob.glob("/sys/bus/pci/devices/0000:0c:00.0/hwmon/hwmon*/temp3_input")[0]).read()) // 1000
    except Exception: return None


def say(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def post(path, body, timeout=900):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def sha(s): return hashlib.sha1(s.encode()).hexdigest()[:12]


def server_round(i, tag):
    js = f"{OUT}/{CFG}-{i}-{tag}.json"
    if os.path.exists(js): return json.load(open(js))
    model, xargs, xenv = CFGS[CFG]
    bd = BINS[tag]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_", "HIP", "HSA_", "ROCBLAS_", "MOE_"))}
    env.update(ROCBLAS_USE_HIPBLASLT="0", LD_LIBRARY_PATH=f"{bd}:{R10}", **xenv, **ARM_ENV[tag])
    if tag not in ("W", "S"): env["GGML_CUDA_MOE_KQ_CENSUS"] = "1"
    cmd = [f"{bd}/llama-server", "-m", model, "-ngl", "99", "-ub", "2048", "-b", "2048", "-fa", "on", "--no-ui",
           "--host", "127.0.0.1", "--port", "8197", "--jinja"] + ([] if NP else ["-np", "1"]) + xargs
    log = f"{OUT}/{CFG}-{i}-{tag}.log"
    p = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    res = dict(tag=tag, cfg=CFG)
    try:
        for _ in range(900):
            if p.poll() is not None: raise RuntimeError(f"server {tag} exited")
            try:
                if b'"ok"' in urllib.request.urlopen(URL + "/health", timeout=2).read(): break
            except Exception: pass
            time.sleep(1)
        zt = post("/tokenize", {"content": open(ZTXT, encoding="utf-8").read()})["tokens"]
        et = post("/tokenize", {"content": open(ETXT, encoding="utf-8").read()})["tokens"]

        def pp(n, start):
            r = post("/completion", {"prompt": zt[start:start + n], "n_predict": 1, "temperature": 0, "cache_prompt": False})
            return r["timings"]["prompt_n"] / r["timings"]["prompt_ms"] * 1000
        if CFG in ("q4", "q36", "q4cpu", "q4cpu3g"):
            pp(4000, 0)
            res["p4k"] = [pp(4000, 5000 + 4500 * k) for k in range(3 if not CFG.startswith("q4cpu") else 2)]
            res["p8k"] = [pp(8192, 20000 + 9000 * k) for k in range(2 if not CFG.startswith("q4cpu") else 1)]
            if not CFG.startswith("q4cpu"): res["p32k"] = [pp(32768, 40000)]
            res["dstep"], res["dtext"] = [], []
            for k in range(2):
                r = post("/completion", {"prompt": et[5000 + 7000 * k:5000 + 7000 * k + 1024], "n_predict": 256, "temperature": 0,
                                         "cache_prompt": False})
                res["dstep"].append(r["timings"]["predicted_ms"] / max(1, r["timings"]["predicted_n"])); res["dtext"].append(sha(r["content"]))
            res["probe"] = []
            for k in range(3):
                r = post("/completion", {"prompt": et[30000 + 4000 * k:30000 + 4000 * k + 2048], "n_predict": 1, "temperature": 0,
                                         "n_probs": 10, "cache_prompt": False})
                top = r["completion_probabilities"][0]["top_logprobs"] if "top_logprobs" in r["completion_probabilities"][0] else r["completion_probabilities"][0].get("probs", [])
                res["probe"].append([[t.get("id"), t.get("logprob", t.get("prob"))] for t in top])
        elif CFG == "q4np2":
            r = post("/completion", {"prompt": [et[2000:4500], et[9000:13000]], "n_predict": 128, "temperature": 0, "cache_prompt": False})
            rs = r if isinstance(r, list) else r.get("results", [r])
            res["dtext"] = [sha(x["content"]) for x in rs]
            res["pms"] = [x["timings"]["prompt_ms"] for x in rs]
        elif CFG == "q4mtpL":
            res["dtext"], res["acc"] = [], []
            for k in range(2):
                r = post("/completion", {"prompt": et[3000 + 9000 * k:3000 + 9000 * k + 4096], "n_predict": 256, "temperature": 0,
                                         "cache_prompt": False})
                t = r["timings"]
                res["dtext"].append(sha(r["content"])); res["acc"].append([t.get("draft_n_accepted"), t.get("draft_n")])
        elif CFG == "q4mtp":
            res["dtext"], res["acc"] = [], []
            for k in range(2):
                r = post("/completion", {"prompt": et[3000 + 9000 * k:3000 + 9000 * k + 1024], "n_predict": 256, "temperature": 0,
                                         "cache_prompt": False})
                t = r["timings"]
                res["dtext"].append(sha(r["content"])); res["acc"].append([t.get("draft_n_accepted"), t.get("draft_n")])
        res["temp"] = temp()
    finally:
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: p.wait(180)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
        for _ in range(120):
            if int(open("/sys/bus/pci/devices/0000:0c:00.0/mem_info_vram_used").read()) < 2 << 30: break
            time.sleep(1)
    txt = open(log, errors="replace").read()
    res["census"] = re.findall(r"MOE_KQ_CENSUS[^\n]*", txt)
    chk = re.findall(r"MOE_KQ_GEMM_CHECK: [^\n]*", txt)
    res["check_lines"], res["check_diff"] = len(chk), sum(1 for c in chk if not re.search(r": 0 of ", c))
    json.dump(res, open(js + ".tmp", "w")); os.replace(js + ".tmp", js)
    return res


rows = {}
for i, tag in enumerate(ROUNDS):
    r = server_round(i, tag)
    say(f"{CFG} round {i} {tag}: " + " ".join(f"{k} {[round(x, 1) if isinstance(x, float) else x for x in v]}" for k, v in r.items()
                                             if k in ("p4k", "p8k", "p32k", "dstep", "dtext", "acc", "pms")) +
        f" census {r['census']} check {r['check_lines']}/{r['check_diff']} ({r.get('temp')} C)")
    if tag != "W": rows.setdefault(tag, []).append(r)
for kk in ("p4k", "p8k", "p32k", "dstep"):
    m = {t: sum(sum(x[kk]) for x in v) / sum(len(x[kk]) for x in v) for t, v in rows.items() if t != "C" and kk in v[0]}
    if "S" in m:
        say(f"{CFG} {kk}: " + "  ".join(f"{t} {m[t]:.2f}" for t in m) + "  (" + ", ".join(f"{t} vs S {100 * (m[t] / m['S'] - 1):+.2f} %" for t in m if t != "S") + ")")
texts = {t: sorted(set(tuple(x["dtext"]) for x in v)) for t, v in rows.items()}
say(f"{CFG} texts per arm: {texts}")
for t in ("V", "C", "V1"):
    if t in texts and "S" in texts: say(f"{CFG} {t}'s text == S's text: {texts[t] == texts['S']}")
if any("probe" in v[0] for v in rows.values()):
    pr = {t: sorted(set(json.dumps(x["probe"]) for x in v)) for t, v in rows.items() if "probe" in v[0]}
    say(f"{CFG} probe top-10 distinct per arm: " + ", ".join(f"{t} {len(v)}" for t, v in pr.items()) +
        ("; V == S: " + str(pr.get("V") == pr.get("S")) if "V" in pr else ""))
    json.dump({t: [json.loads(s) for s in v] for t, v in pr.items()}, open(f"{OUT}/{CFG}-probes.json", "w"))
if "C" in rows: say(f"{CFG} check lines {sum(x['check_lines'] for x in rows['C'])}, with differences {sum(x['check_diff'] for x in rows['C'])}")
