#!/usr/bin/env python3
"""Timeline sampler for issue #556: one warm server, scriptable steps.

Usage:
  python3 timeline.py LABEL [step ...]

Steps (list on argv, each one token; use quotes for multi-arg):
  req[:N]          one chat request with max_tokens N (default 30) on the issue prompt
  reqs:N           N sequential requests
  sleep:S          sleep S seconds
  keeper:MODE[:ARG] start keeper binary (KEEPER_BIN, default /tmp/keeper) and wait READY
  kill             terminate keeper
  cpu:N:SEC        N busy CPU loops for SEC seconds
  warm             one 300-token warmup request (sizes arena, captures graphs)
  info             print drm/kfd state

Env: PORT, MODEL_DIR, SERVER, CTX, KEEPER_BIN, VERBOSITY.
Every req prints a timestamped line; a per-token timing comes from server's SSE if
STREAM_TOK=1 (currently the content parse is skipped; rate comes from timings).
"""
import json, os, subprocess, sys, time, urllib.request, threading

PROMPT = (
    "Write a complete single-file HTML page using Three.js and OrbitControls via CDN that renders an automated 3D animation sequence.\n"
    "Render a procedural 3D Earth spinning on its 23.5\u00b0 axis with a custom canvas texture or vertex colors against a starry space background\u2014strictly NO external image URLs.\n"
    "After 3 seconds, animate a glowing meteor with a fire/particle trail colliding with Earth, triggering a blinding explosive flash of light and instantly disintegrating the planet mesh into 300+ scattering flaming debris particles and space dust.\n"
    "The entire code must be self-contained, error-free, load instantly, fully responsive, and support smooth OrbitControls."
)
SHORT_PROMPT = "Write a short Python function that reverses a string."

def drm_used():
    d = {}
    for card in ("card1", "card2"):
        for what in ("vram_used", "gtt_used"):
            try:
                d[f"{card}.{what}_mib"] = round(int(open(f"/sys/class/drm/{card}/device/mem_info_{what}").read()) / 1048576.0, 1)
            except Exception:
                pass
    return d

def kfd_brief(pid):
    base = f"/sys/class/kfd/kfd/proc/{pid}"
    try:
        names = sorted(os.listdir(base))
    except Exception:
        return "no kfd dir"
    vram = {}
    for n in names:
        if n.startswith("vram_"):
            try:
                vram[n] = int(open(os.path.join(base, n)).read().strip())
            except Exception:
                pass
    try:
        qn = len(os.listdir(os.path.join(base, "queues")))
    except Exception:
        qn = -1
    return f"vram={vram} queues={qn}"

def main():
    argv = sys.argv[1:]
    label = argv[0]
    steps = argv[1:]
    model_dir = os.environ.get("MODEL_DIR", "/llm/models/Qwen4/35B-A3B/Q8_0")
    server = os.environ.get("SERVER", os.path.expanduser("~/llama.cpp/build-rocm/bin/llama-server"))
    port = int(os.environ.get("PORT", "8371"))
    verbosity = os.environ.get("VERBOSITY", "3")
    keeper_bin = os.environ.get("KEEPER_BIN", "/tmp/keeper")
    log_path = f"/tmp/tl_{label}.log"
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
    extra = os.environ.get("EXTRA_ARGS", "")
    if extra:
        import shlex as _sh
        cmd += _sh.split(extra)
    env = dict(os.environ)
    env.setdefault("MOE_EXPERT_HEATMAP", "load")
    env["HIP_VISIBLE_DEVICES"] = os.environ.get("HIP_VISIBLE_DEVICES", "0")
    if os.environ.get("SERVER_LD_PRELOAD"):
        env["LD_PRELOAD"] = os.environ["SERVER_LD_PRELOAD"]
    p = subprocess.Popen(cmd, cwd=model_dir, stdout=log, stderr=subprocess.STDOUT, env=env)
    sig_at = os.environ.get("SIG_AT_S", "")
    if sig_at:
        def _sched():
            t0 = time.time()
            for item in sorted(sig_at.split(","), key=lambda x: float(x.split(":")[-1])):
                if ":" in item:
                    sn, ts = item.split(":")
                    sig = {"USR1": 10, "USR2": 12}.get(sn, 10); ts = float(ts)
                else:
                    sig = 10; ts = float(item)
                while time.time() - t0 < ts:
                    time.sleep(0.01)
                try:
                    p.send_signal(sig)
                    print(f"{label}: t={time.time()-t0:.3f} scheduled SIG{'USR2' if sig==12 else 'USR1'}", flush=True)
                except Exception as e:
                    print(f"{label}: sched sig failed {e}", flush=True)
        threading.Thread(target=_sched, daemon=True).start()
    keeper = None
    spawns = []
    t_start = time.time()
    cpuprocs = []
    try:
        def t_now():
            return time.time() - t_start
        def up_now():
            try:
                return float(open("/proc/uptime").read().split()[0])
            except Exception:
                return -1.0
        def mark(tag):
            if os.environ.get("TRACE_MARK") != "1":
                return
            try:
                subprocess.run(["sudo", "-n", "sh", "-c",
                                f"echo {label}:{tag}:{t_now():.3f}:{up_now():.3f} > /sys/kernel/debug/tracing/trace_marker"],
                               timeout=5, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        # wait health
        while time.time() - t_start < 600:
            if p.poll() is not None:
                print(f"{label}: server exited rc={p.returncode}")
                return
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()
                break
            except Exception:
                time.sleep(2)
        print(f"{label}: health at t={t_now():.2f}", flush=True)
        mark("health")


        # optional environment sampler thread (MON=<path>)
        mon_path = os.environ.get("MON")
        mon_stop = threading.Event()
        mon_thr = None
        if mon_path:
            def mon_loop():
                import glob
                hw = (glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*") or ["/dev/null"])[0]
                def rd(p):
                    try:
                        return open(p).read().strip()
                    except Exception:
                        return ""
                def active(p):
                    for l in rd(p).splitlines():
                        if "*" in l:
                            return l.replace("*","").strip()
                    return ""
                srv = p.pid if hasattr(p, "pid") else -1
                f = open(mon_path, "w")
                f.write("up,t,fast,ts,srv_tasks,drm_vram_used,drm_gtt_used,gpu_busy,mem_busy,"
                        "sclk_line,mclk_line,fclk_line,socclk_line,pcie_line,"
                        "hw_freq1,hw_freq2,hw_power,hw_temp1,hw_in0,"
                        "kfd_page_in,kfd_faults,kfd_page_out,kfd_evicted_ms,kfd_cu_occ,kfd_qn,kfd_vram\n")
                while not mon_stop.is_set():
                    base = "/sys/class/drm/card1/device"
                    kfb = f"/sys/class/kfd/kfd/proc/{srv}"
                    row = [f"{up_now():.3f}", f"{t_now():.2f}", ""]
                    # latest mode from a global updated by req steps
                    row.append(f"{ST.get('last_mode','')}" if 'ST' in globals() else "")
                    row = [f"{up_now():.3f}", f"{t_now():.2f}", f"{ST.get('last_mode','')}", f"{ST.get('last_req_up',0)}"]
                    try: row.append(str(len(os.listdir(f"/proc/{srv}/task"))))
                    except Exception: row.append("")
                    for pth in [base+"/mem_info_vram_used", base+"/mem_info_gtt_used",
                                base+"/gpu_busy_percent", base+"/mem_busy_percent"]:
                        row.append(rd(pth))
                    for pth in [base+"/pp_dpm_sclk", base+"/pp_dpm_mclk", base+"/pp_dpm_fclk",
                                base+"/pp_dpm_socclk", base+"/pp_dpm_pcie"]:
                        row.append(active(pth))
                    for pth in [hw+"/freq1_input", hw+"/freq2_input", hw+"/power1_average",
                                hw+"/temp1_input", hw+"/in0_input"]:
                        row.append(rd(pth))
                    for pth in [kfb+"/counters_23334/page_in", kfb+"/counters_23334/faults",
                                kfb+"/counters_23334/page_out", kfb+"/stats_23334/evicted_ms",
                                kfb+"/stats_23334/cu_occupancy", kfb+"/queues", kfb+"/vram_23334"]:
                        if pth.endswith("/queues"):
                            try: row.append(str(len(os.listdir(pth))))
                            except Exception: row.append("")
                        else:
                            row.append(rd(pth))
                    f.write(",".join(str(x).replace(",","_") for x in row) + "\n")
                    f.flush()
                    mon_stop.wait(float(os.environ.get("MON_INTERVAL_S", "0.1")))
                f.close()
            mon_thr = threading.Thread(target=mon_loop, daemon=True)
        ST = {"last_mode": "", "last_req_up": 0.0}
        if mon_thr is not None:
            mon_thr.start()

        def post_req(max_tok, prompt=PROMPT):
            body = dict(model="Qwen4-35B-A3B-Q8_0",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tok, stream=False, cache_prompt=False,
                        temperature=0.0, seed=42)
            data = json.dumps(body).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as f:
                r = json.loads(f.read())
            if os.environ.get("HASH_TEXT") == "1":
                import hashlib as _hl
                msg = r["choices"][0]["message"]
                txt = (msg.get("content") or "") + "\n<<REASONING>>\n" + (msg.get("reasoning_content") or "")
                tm = r["timings"]
                print(f"{label}: HASH keys={sorted(msg.keys())} len={len(txt)} sha256={_hl.sha256(txt.encode()).hexdigest()[:16]} ntok={tm['predicted_n']}", flush=True)
            return r["timings"]

        def start_keeper(mode, arg=None):
            nonlocal keeper
            kcmd = [keeper_bin, mode] + ([arg] if arg else [])
            kenv = dict(os.environ)
            kenv.setdefault("HIP_VISIBLE_DEVICES", "0")
            kf = open(f"/tmp/tl_{label}_keeper.log", "w")
            keeper = subprocess.Popen(kcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=kenv)
            while True:
                line = keeper.stdout.readline()
                if not line:
                    break
                kf.write(line); kf.flush()
                if line.strip() == "READY":
                    break
            def drain():
                for l in keeper.stdout:
                    kf.write(l); kf.flush()
            threading.Thread(target=drain, daemon=True).start()
            print(f"{label}: t={t_now():.2f} up={up_now():.3f} keeper started pid={keeper.pid} mode={mode} {arg or ''} "
                  f"kfd {kfd_brief(keeper.pid)}", flush=True)
            mark("keeper_start")

        def stop_keeper():
            nonlocal keeper
            if keeper is not None:
                keeper.terminate()
                try: keeper.wait(5)
                except Exception: keeper.kill()
                keeper = None
                print(f"{label}: t={t_now():.2f} keeper killed", flush=True)

        for step in steps:
            parts = step.split(":")
            op = parts[0]
            if op == "warm":
                mark("warm_start")
                tm = post_req(int(parts[1]) if len(parts) > 1 else 300)
                mark("warm_end")
                print(f"{label}: t={t_now():.2f} WARM pred {tm['predicted_per_second']:6.2f} t/s n={tm['predicted_n']}", flush=True)
            elif op == "req" or op == "reqs":
                if op == "reqs":
                    n = int(parts[1]) if len(parts) > 1 else 1
                    ntok = int(parts[2]) if len(parts) > 2 else 30
                else:
                    n = 1
                    ntok = int(parts[1]) if len(parts) > 1 else 30
                prompt = SHORT_PROMPT if os.environ.get("SHORT_PROMPT") == "1" else PROMPT
                for k in range(n):
                    t0 = t_now()
                    mark(f"req{k}_start")
                    tm = post_req(ntok, prompt)
                    mark(f"req{k}_end")
                    print(f"{label}: t={t0:6.2f} up={up_now():.3f} REQ pred {tm['predicted_per_second']:6.2f} t/s "
                          f"({tm['predicted_per_token_ms']:5.2f} ms/tok n={tm['predicted_n']})", flush=True)
            elif op == "sleep":
                s = float(parts[1])
                print(f"{label}: t={t_now():.2f} sleep {s}", flush=True)
                time.sleep(s)
            elif op == "keeper":
                mode = parts[1] if len(parts) > 1 else "bare_init"
                arg = parts[2] if len(parts) > 2 else None
                start_keeper(mode, arg)
            elif op == "khuge":
                ms = parts[1] if len(parts) > 1 else "10000"
                subprocess.run(["sudo", "-n", "sh", "-c",
                                f"echo {ms} > /sys/kernel/mm/transparent_hugepage/khugepaged/scan_sleep_millisecs"],
                               timeout=5)
                print(f"{label}: t={t_now():.2f} khugepaged scan_sleep={ms}", flush=True)
            elif op == "sig":
                signame = parts[1] if len(parts) > 1 else "USR1"
                sig = {"USR1": 10, "USR2": 12, "HUP": 1}.get(signame, 10)
                print(f"{label}: t={t_now():.2f} send SIG{signame} to server pid={p.pid}", flush=True)
                p.send_signal(sig)
            elif op == "spawn":
                mode = parts[1] if len(parts) > 1 else "alloc"
                arg = parts[2] if len(parts) > 2 else None
                kcmd = [keeper_bin, mode] + ([arg] if arg else [])
                kenv = dict(os.environ)
                kenv.setdefault("HIP_VISIBLE_DEVICES", "0")
                kf = open(f"/tmp/tl_{label}_spawn_{len(spawns)}.log", "w")
                sp = subprocess.Popen(kcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=kenv)
                while True:
                    line = sp.stdout.readline()
                    if not line: break
                    kf.write(line); kf.flush()
                    if line.strip() == "READY": break
                def drain_sp(sp=sp, kf=kf):
                    for l in sp.stdout:
                        kf.write(l); kf.flush()
                threading.Thread(target=drain_sp, daemon=True).start()
                spawns.append(sp)
                print(f"{label}: t={t_now():.2f} spawn pid={sp.pid} mode={mode} {arg or ''}", flush=True)
            elif op == "kill":
                stop_keeper()
            elif op == "snap":
                name = parts[1] if len(parts) > 1 else "s"
                outdir = f"/tmp/snap_{label}_{name}"
                os.makedirs(outdir, exist_ok=True)
                files = {
                    "pm_info": "/sys/kernel/debug/dri/128/amdgpu_pm_info",
                    "sclk": "/sys/class/drm/card1/device/pp_dpm_sclk",
                    "mclk": "/sys/class/drm/card1/device/pp_dpm_mclk",
                    "fclk": "/sys/class/drm/card1/device/pp_dpm_fclk",
                    "socclk": "/sys/class/drm/card1/device/pp_dpm_socclk",
                    "pcie": "/sys/class/drm/card1/device/pp_dpm_pcie",
                    "dpm_state": "/sys/class/drm/card1/device/power_dpm_state",
                    "dpm_perf": "/sys/class/drm/card1/device/power_dpm_force_performance_level",
                    "gpu_busy": "/sys/class/drm/card1/device/gpu_busy_percent",
                    "mem_busy": "/sys/class/drm/card1/device/mem_busy_percent",
                    "vram_mm": "/sys/kernel/debug/dri/128/amdgpu_vram_mm",
                    "gtt_mm": "/sys/kernel/debug/dri/128/amdgpu_gtt_mm",
                    "gem_info": "/sys/kernel/debug/dri/128/amdgpu_gem_info",
                    "vm_info": "/sys/kernel/debug/dri/128/amdgpu_vm_info",
                    "fence_info": "/sys/kernel/debug/dri/128/amdgpu_fence_info",
                }
                for fn, src in files.items():
                    try:
                        txt = subprocess.run(["sudo", "-n", "cat", src], capture_output=True, text=True, timeout=10).stdout
                    except Exception as ex:
                        txt = f"ERR {ex}"
                    open(os.path.join(outdir, fn), "w").write(txt)
                # server-specific KFD / MQDs / HQDs / clients
                srv = p.pid
                try:
                    txt = subprocess.run(["sudo", "-n", "cat", "/sys/kernel/debug/kfd/mqds"], capture_output=True, text=True, timeout=10).stdout
                    open(os.path.join(outdir, "mqds"), "w").write(txt)
                except Exception as ex:
                    open(os.path.join(outdir, "mqds"), "w").write(f"ERR {ex}")
                for fn, src in [("hqds", "/sys/kernel/debug/kfd/hqds"),
                                ("clients128", "/sys/kernel/debug/dri/128/clients"),
                                ("clients129", "/sys/kernel/debug/dri/129/clients")]:
                    try:
                        txt = subprocess.run(["sudo", "-n", "cat", src], capture_output=True, text=True, timeout=10).stdout
                        open(os.path.join(outdir, fn), "w").write(txt)
                    except Exception as ex:
                        open(os.path.join(outdir, fn), "w").write(f"ERR {ex}")
                # snapshot KFD proc tree for server pid
                kf = []
                base = f"/sys/class/kfd/kfd/proc/{srv}"
                for root, dirs, files in os.walk(base):
                    for fn in sorted(files):
                        fp = os.path.join(root, fn)
                        try:
                            val = open(fp).read().strip()
                        except Exception:
                            try:
                                val = subprocess.run(["sudo", "-n", "cat", fp], capture_output=True, text=True, timeout=5).stdout.strip()
                            except Exception as ex:
                                val = f"ERR {ex}"
                        kf.append(f"{os.path.relpath(fp, base)}={val}")
                open(os.path.join(outdir, "kfd_proc"), "w").write("\n".join(kf) + "\n")
                # gpu_metrics binary hex
                try:
                    gm = open("/sys/class/drm/card1/device/gpu_metrics", "rb").read()
                    open(os.path.join(outdir, "gpu_metrics"), "w").write(gm.hex())
                except Exception as ex:
                    open(os.path.join(outdir, "gpu_metrics"), "w").write(f"ERR {ex}")
                # hwmon
                import glob
                for hw in glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*"):
                    for f in glob.glob(hw + "/*"):
                        if os.path.isfile(f) and os.access(f, os.R_OK):
                            try:
                                v = open(f).read().strip()
                                if len(v) < 200:
                                    open(os.path.join(outdir, os.path.basename(f)), "w").write(v)
                            except Exception:
                                pass
                print(f"{label}: t={t_now():.2f} SNAP {name}", flush=True)
            elif op == "trace":
                sub = parts[1] if len(parts) > 1 else "on"
                if sub == "clr":
                    cmd = "echo > trace"
                elif sub == "on":
                    cmd = "echo 1 > tracing_on"
                elif sub == "off":
                    cmd = "echo 0 > tracing_on"
                elif sub == "dump":
                    r = subprocess.run(["sudo", "-n", "sh", "-c",
                        "cd /sys/kernel/debug/tracing && echo 0 > tracing_on && grep -E 'kdbg:|msd:|akm:|gart:|evq:|rsq:|addq:|addq12:|remq12:' trace"],
                        capture_output=True, text=True, timeout=10)
                    print(f"{label}: t={t_now():.2f} TRACE DUMP\n" + r.stdout, flush=True)
                    cmd = None
                else:
                    cmd = None
                if cmd:
                    subprocess.run(["sudo", "-n", "sh", "-c", f"cd /sys/kernel/debug/tracing && {cmd}"], timeout=10)
                    print(f"{label}: t={t_now():.2f} trace {sub}", flush=True)
            elif op == "iv":
                sub = parts[1] if len(parts) > 1 else "count"
                if sub == "on":
                    subprocess.run(["sudo","-n","sh","-c","cd /sys/kernel/debug/tracing && echo 1 > events/amdgpu/amdgpu_iv/enable"], timeout=10)
                elif sub == "off":
                    subprocess.run(["sudo","-n","sh","-c","cd /sys/kernel/debug/tracing && echo 0 > events/amdgpu/amdgpu_iv/enable"], timeout=10)
                elif sub == "clr":
                    subprocess.run(["sudo","-n","sh","-c","cd /sys/kernel/debug/tracing && echo > trace"], timeout=10)
                elif sub == "count":
                    r = subprocess.run(["sudo","-n","sh","-c","cd /sys/kernel/debug/tracing && echo 0 > tracing_on && cat trace"], capture_output=True, text=True, timeout=30)
                    import re as _re, collections as _c
                    h = _c.Counter(); h2 = _c.Counter(); n = 0
                    for l in r.stdout.splitlines():
                        m = _re.search(r"amdgpu_iv:.*client_id:(\d+) src_id:(\d+) ring:(\d+) vmid:(\d+)", l)
                        if m:
                            n += 1; h[(int(m.group(1)), int(m.group(2)))] += 1; h2[int(m.group(4))] += 1
                    print(f"{label}: t={t_now():.2f} IV total={n} top={h.most_common(8)} vmids={h2.most_common(4)}", flush=True)
            elif op == "info":
                print(f"{label}: t={t_now():.2f} info drm={drm_used()} server_kfd={kfd_brief(p.pid)}"
                      + (f" keeper_kfd={kfd_brief(keeper.pid)}" if keeper else ""), flush=True)
            elif op == "cpu":
                n = int(parts[1]); sec = float(parts[2])
                procs = [subprocess.Popen([sys.executable, "-c", "import time; t=time.time()\nwhile time.time()-t<%.2f: pass" % sec])
                         for _ in range(n)]
                print(f"{label}: t={t_now():.2f} cpu {n}x{sec}s started", flush=True)
                for q in procs:
                    q.wait()
                print(f"{label}: t={t_now():.2f} cpu done", flush=True)
            else:
                print(f"{label}: unknown step {step}", flush=True)
    finally:
        try: mon_stop.set()
        except Exception: pass
        if keeper is not None:
            keeper.terminate()
            try: keeper.wait(5)
            except Exception: keeper.kill()
        for sp in spawns:
            try:
                sp.terminate(); sp.wait(5)
            except Exception:
                sp.kill()
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
        log.close()

if __name__ == "__main__":
    main()
