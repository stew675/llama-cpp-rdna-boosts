# kvil.py PORT NGEN: 4 slots generate NGEN tokens at once (their cells interleave), then slot 0 continues alone: time of that turn (seq_compact runs at its launch)
import json,sys,threading,time,urllib.request
P,N=sys.argv[1],int(sys.argv[2])
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/completion",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=3000))
def tok(s): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/tokenize",json.dumps({"content":s}).encode(),{"Content-Type":"application/json"}),timeout=60))["tokens"]
pr=[tok(f"Story number {k}. Write a very long and detailed story about {w}, chapter by chapter.\n") for k,w in enumerate(("a lighthouse","a railway","an orchard","a glacier"))]
res=[None]*4
def run(k): res[k]=post({"prompt":pr[k],"id_slot":k,"n_predict":N,"ignore_eos":True,"temperature":0.7,"seed":k+1,"cache_prompt":True,"return_tokens":True})
t=time.time(); th=[threading.Thread(target=run,args=(k,)) for k in range(4)]; [x.start() for x in th]; [x.join() for x in th]
print(f"kvil: 4 x {N} tokens in {time.time()-t:.0f} s",flush=True)
for rep in range(2):
    q=pr[0]+res[0]["tokens"]+tok(f"\nPart {rep+2}. Continue the story.\n"); t=time.time()
    r=post({"prompt":q,"id_slot":0,"n_predict":16,"ignore_eos":True,"temperature":0,"cache_prompt":True}); m=r["timings"]
    print(f"kvil: turn {rep+1} alone: {time.time()-t:.2f} s (read {m['prompt_n']}, cached {m.get('cache_n')}, prompt {m['prompt_ms']/1000:.2f} s, decode {m['predicted_ms']/1000:.2f} s) text {r['content'][:40]!r}",flush=True)
