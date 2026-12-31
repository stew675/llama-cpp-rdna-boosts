# long test: a ~191K chat, two ~15K chats in parallel (3 rounds), then grow the first chat past the window
import json,urllib.request,time,glob,sys,threading
W="./"  # a llama.cpp source tree
src="".join(open(f).read() for f in sorted(glob.glob(W+"src/*.cpp")))
oth="".join(open(f).read() for f in sorted(glob.glob(W+"common/*.cpp")+glob.glob(W+"tools/server/*.cpp")))
def chat(msgs,n,tag):
    t=time.time()
    try: r=json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8094/v1/chat/completions",data=json.dumps({"messages":msgs,"max_tokens":n,"temperature":0}).encode(),headers={"Content-Type":"application/json"}),timeout=1500))
    except Exception as e: print(tag,"FAILED",type(e).__name__,e,flush=True); return None
    tm=r["timings"]; print("%-4s prompt %6d (cached %6d) pf %4.0f t/s, gen %4d tok %5.1f t/s, %.0fs" % (tag,tm["prompt_n"],tm.get("cache_n",0),tm["prompt_per_second"],tm["predicted_n"],tm["predicted_per_second"],time.time()-t),flush=True); return r["choices"][0]["message"]
A=[{"role":"user","content":src[:680000]+"\n\nSummarize this code in 5 bullets."}]
a=chat(A,300,"A1")
if a is None: sys.exit(1)
C=[{"role":"user","content":oth[:56000]+"\n\nSummarize this code."}]
D=[{"role":"user","content":oth[120000:176000]+"\n\nSummarize this code."}]
r={}
def run(k,m): r[k]=chat(m,200,k)
for i in (1,2,3):
    th=[threading.Thread(target=run,args=("C%d"%i,C)),threading.Thread(target=run,args=("D%d"%i,D))]
    [x.start() for x in th]; [x.join() for x in th]
    if r.get("C%d"%i) is None or r.get("D%d"%i) is None: sys.exit(1)
    C+=[{"role":"assistant","content":r["C%d"%i].get("content") or ""},{"role":"user","content":"Explain the next function."}]
    D+=[{"role":"assistant","content":r["D%d"%i].get("content") or ""},{"role":"user","content":"Explain the next function."}]
pos=680000
for i in (2,3,4,5):
    A+=[{"role":"assistant","content":a.get("content") or ""},{"role":"user","content":src[pos:pos+30000]+"\n\nAnd this part?"}]
    pos+=30000
    th=[threading.Thread(target=run,args=("C%d"%(i+2),C))]; th[0].start()
    a=chat(A,300,"A%d"%i); th[0].join()
    if a is None: break
print("REP6 END")
