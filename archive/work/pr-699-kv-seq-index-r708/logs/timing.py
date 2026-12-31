# np703c.py MARKS: ~52K code context per chat (as nxlong.py), greedy; marks one0/one1 around one chat writing 256 tokens, two0/two1 around two
import json,sys,urllib.request,glob,os,threading,time,hashlib
R=os.path.expanduser("~/w1100/nct656/")
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=3000))
fs=sorted(glob.glob(R+"src/*.cpp"),key=lambda f:(len(f),f))
def ctx(k):
    s=""
    for f in fs[k::3]: s+=f"// FILE {os.path.basename(f)}\n"+open(f,errors="replace").read()[:40000]+"\n"
    return s[:720000]
T=["Write unit tests for one of the functions above.","Refactor one long function into two and print the new code."]
def ask(c,i,n):
    r=post({"messages":[{"role":"user","content":c+"\n\n"+T[i]}],"max_tokens":n,"temperature":0,"cache_prompt":True}); t=r["timings"]; m=r["choices"][0]["message"]
    s=hashlib.sha256(((m.get("reasoning_content") or "")+"|"+(m.get("content") or "")).encode()).hexdigest()[:12]
    a=t.get("draft_n_accepted",0); n=t["predicted_n"]
    return f"read {t['prompt_n']} wrote {n} {t['predicted_per_second']:.1f} t/s step {t['predicted_ms']/(n-a):.2f} ms tok/step {n/(n-a):.2f} sha {s}"
mk=open(sys.argv[1],"w")
def mark(x): mk.write(f"{x} {time.time_ns()}\n"); mk.flush()
A,B=ctx(0),ctx(1)
print("warm A",ask(A,0,32),flush=True); print("warm B",ask(B,1,32),flush=True)
print("alone A",ask(A,0,600),flush=True); print("alone B",ask(B,1,600),flush=True)
for d in (0,0,0,0.005,-0.005,0.015,-0.015,0.03,-0.03,0.1,-0.1):
    o=[None,None]
    def w(k,c,s): time.sleep(s); o[k]=ask(c,k,600)
    th=[threading.Thread(target=w,args=z) for z in ((0,A,max(-d,0)),(1,B,max(d,0)))]; [x.start() for x in th]; [x.join() for x in th]
    print(f"delay {d*1000:+.0f} ms A {o[0].split()[-1]} B {o[1].split()[-1]}",flush=True)
