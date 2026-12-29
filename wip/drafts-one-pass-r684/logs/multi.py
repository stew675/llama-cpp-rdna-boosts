# multi.py NSLOTS SEED ROUNDS GREEDY: N conversations answering questions at once, prompts read beforehand
import json,sys,urllib.request,glob,threading,hashlib
U="http://127.0.0.1:8094";R="./"  # run in a llama.cpp checkout: four of its source files are the prompts
N,S,RD,GR=map(int,sys.argv[1:5])
def post(b):
    r=json.load(urllib.request.urlopen(urllib.request.Request(U+"/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=3000))
    m=r["choices"][0]["message"];return r["timings"],(m.get("reasoning_content") or "")+(m.get("content") or "")
fs=sorted(glob.glob(R+"src/*.cpp"),key=len)[:40];src=[open(fs[i],errors="replace").read()[:36000] for i in (1,4,6,8)]
Q=["Explain step by step what this code does and point out bugs.","Write unit tests for the code above.","Suggest three refactorings of this code and show each one as a diff.","Summarize the data structures used here, their invariants, and who owns the memory."]
kw={"temperature":0} if GR else {}
def one(k,t,s,n,o): o[k]=post({**kw,"messages":[{"role":"user","content":src[k]+"\n\n"+t}],"max_tokens":n,"seed":s,"cache_prompt":True,"id_slot":k})
g=m=ac=dr=0;H=hashlib.sha256()
for i in range(RD):
    o=[None]*N;t=[Q[(i+k)%4] for k in range(N)]
    for k in range(N): one(k,t[k],1,1,o)
    th=[threading.Thread(target=one,args=(k,t[k],S+i*N+k,900,o)) for k in range(N)];[x.start() for x in th];[x.join() for x in th]
    for r,x in o: g+=r["predicted_n"];m+=r["predicted_ms"];ac+=r.get("draft_n_accepted",0);dr+=r.get("draft_n",0);H.update(x.encode())
print(f"   slots {N} seed {S} greedy {GR}: {g} tok, {g/m*1000:.1f} t/s per slot, step {m/(g-ac):.1f} ms, tok/step {g/(g-ac):.2f}, accepted {ac} of {dr}, sha {H.hexdigest()[:10]}",flush=True)
