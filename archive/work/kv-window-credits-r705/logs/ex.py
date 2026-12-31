# ex.py: greedy replies across conversation switches (spill + RAM-cache restore), prints sha per reply
import json,urllib.request,glob,hashlib,sys
W="./"  # a llama.cpp source tree
ta="".join(open(f).read() for f in sorted(glob.glob(W+"src/*.cpp")))[:70000]
tb="".join(open(f).read() for f in sorted(glob.glob(W+"common/*.cpp")))[:52000]
def chat(m,tag):
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8094/v1/chat/completions",data=json.dumps({"messages":m,"max_tokens":200,"temperature":0}).encode(),headers={"Content-Type":"application/json"}),timeout=900))
    c=(r["choices"][0]["message"].get("content") or "")+"|"+(r["choices"][0]["message"].get("reasoning_content") or "")
    t=r["timings"]; print(tag,"prompt",t["prompt_n"],"cached",t.get("cache_n",0),"sha",hashlib.sha256(c.encode()).hexdigest()[:12],flush=True); return c
A=[{"role":"user","content":ta+"\n\nSummarize in 3 bullets."}]; B=[{"role":"user","content":tb+"\n\nList the main functions."}]
a=chat(A,"A1"); b=chat(B,"B1")
A+=[{"role":"assistant","content":a},{"role":"user","content":"Which part is most complex?"}]; a=chat(A,"A2")
B+=[{"role":"assistant","content":b},{"role":"user","content":"Which one is longest?"}]; b=chat(B,"B2")
A+=[{"role":"assistant","content":a},{"role":"user","content":"Suggest one refactor."}]; chat(A,"A3")
