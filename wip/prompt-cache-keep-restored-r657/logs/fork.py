# fork.py LABEL: a third conversation takes the slot, then two requests on the first conversation arrive 1 s apart; the second must not read it all again
import json,glob,sys,time,urllib.request,threading
U="http://127.0.0.1:8094/v1/chat/completions"
R="/home/bsp2020/hl/ws-hc/.home/wt-s626/"
T="".join(open(f,errors="replace").read() for f in sorted(glob.glob(R+"src/**/*.cpp",recursive=True)))
def ask(m,n):
    t0=time.time();r=json.load(urllib.request.urlopen(urllib.request.Request(U,data=json.dumps({"messages":m,"max_tokens":n,"temperature":0}).encode(),headers={"Content-Type":"application/json"}),timeout=3000))
    return r["choices"][0]["message"],r["timings"],time.time()-t0
SYS={"role":"system","content":"You are a careful C++ coding agent. "+T[:15000]}
A=[SYS,{"role":"user","content":T[100000:300000]+"\nWhat is the first function here?"}]
def p(tag,x): print(f"{sys.argv[1]} {tag}: read {x[1]['prompt_n']} cached {x[1].get('cache_n')} in {x[1]['prompt_ms']/1000:.1f}s, total {x[2]:.1f}s",flush=True)
x=ask(A,40);p("A",x);A.append({"role":"assistant","content":x[0].get("content") or "ok"})
for k,o in (("B",500000),("C",800000)): p(k,ask([SYS,{"role":"user","content":T[o:o+60000]+"\nSummarize."}],40))
th=[threading.Thread(target=lambda q,n,d:(time.sleep(d),p("A2 "+q[:9],ask(A+[{"role":"user","content":q}],n))),args=a) for a in (("Summarize the file in detail.",400,0),("List five bugs in the file.",400,1))]
[t.start() for t in th];[t.join() for t in th]
p("A3",ask(A+[{"role":"user","content":"Summarize the file in detail."}],40))
