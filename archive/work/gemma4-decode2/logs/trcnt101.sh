#!/bin/bash
# trcnt.sh TAG MODEL BIN: kernel trace of a tg16 llama-bench, per-token kernel census (launch count + time by kernel)
# rdna3: --memory=24g
cd ~; B=$3
docker run --rm --name trc --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --ulimit core=0 --memory=24g -e HIP_VISIBLE_DEVICES=0 ${XENV} -e LD_LIBRARY_PATH=$B:/opt/rocm/lib -v $HOME:/pwd -w /pwd --entrypoint /opt/rocm/bin/rocprofv3 ${IMG:-rocm/dev-ubuntu-24.04:10.1.0-full} --kernel-trace --output-format csv -d /pwd/w1100/prof -o $1 -- $B/llama-bench -m /pwd/Downloads/$2 -ngl 99 -fa 1 -p 0 -n 16 -r 1 -o md 2>&1 | grep -E "tg16|rror|ault"
python3 -I - ~/w1100/prof/$1_kernel_trace.csv <<"PY"
import csv,sys,collections
rows=list(csv.DictReader(open(sys.argv[1])))
# the tg16 run: last 16 tokens; find tokens by the lm-head (largest grid ksplit) as token boundary
rows.sort(key=lambda r:int(r["Start_Timestamp"]))
names=[r["Kernel_Name"].split("(")[0] for r in rows]
# token boundary = argmax/topk sampling-free: use 'k_get_rows' first per token? simpler: last 12 tokens by count of the most common per-token kernel
c=collections.Counter(names[-20000:])
tot=collections.defaultdict(float)
for r,n in zip(rows[-20000:],names[-20000:]):
    tot[n]+=int(r["End_Timestamp"])-int(r["Start_Timestamp"])
# tokens: count of lm-head launches = launches of the kernel with the largest grid
lm=max(rows[-20000:],key=lambda r:int(r["Grid_Size_X"]))["Kernel_Name"].split("(")[0]
seg=rows[-20000:]
idx=[i for i,r in enumerate(seg) if r["Kernel_Name"].split("(")[0]==lm and int(r["Grid_Size_X"])==int(max(seg,key=lambda r:int(r["Grid_Size_X"]))["Grid_Size_X"])]
a,b=idx[-11],idx[-1]   # 10 tokens
cc=collections.Counter(); tt=collections.defaultdict(float)
for r in seg[a+1:b+1]:
    n=r["Kernel_Name"].split("(")[0][:70]; cc[n]+=1; tt[n]+=int(r["End_Timestamp"])-int(r["Start_Timestamp"])
span=(int(seg[b]["End_Timestamp"])-int(seg[a]["End_Timestamp"]))/10/1e3
busy=sum(tt.values())/10/1e3
print(f"per token: {sum(cc.values())/10:.1f} launches, span {span:.1f} us, kernel busy {busy:.1f} us, idle {span-busy:.1f} us")
for n,k in sorted(cc.items(),key=lambda x:-tt[x[0]]):
    print(f"{k/10:6.1f} x {tt[n]/k/1e3:7.2f} us = {tt[n]/10/1e3:7.1f} us  {n}")
PY
