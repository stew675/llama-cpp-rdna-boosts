# BETA-TESTING — `beta/server-text-reuse`

Run in order.  About 15 minutes plus the build.  Send back the block in §4.

```bash
DELIVERY=~/llama-cpp-rdna-boosts          # this repo
LLAMA=~/llama.cpp                          # the checkout you apply to
BIN=$LLAMA/build/bin
MODEL=/path/to/model.gguf                  # best: a hybrid/recurrent model (Qwen3.5/3.8 GDN family), where a miss costs most
```

## 1. Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .     # applied tree 30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=<arch> -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

`--include-beta` also applies the five other candidates (the doorbell is default off).  To test this
patch alone, `git am` it on the r513 tip instead: tree `7bace646d71442b0830114493257eec4e604e444`.

## 2. Self-check (on, then off)

```bash
for v in 1 0; do
  LLAMA_SERVER_TEXT_REUSE=$v $BIN/llama-server -m $MODEL -ngl 99 -c 16384 --port 8080 > /tmp/tr-$v.log 2>&1 &
  until curl -sf localhost:8080/health > /dev/null; do sleep 1; done
  python3 $DELIVERY/beta/server-text-reuse/textreuse_test.py http://127.0.0.1:8080
  kill %1; wait
done
```

With `=1` both lines must print `PASS`.  With `=0`, A should print `FAIL` with a larger number evaluated (on an
attention-only model the difference is small: it re-reads only from the split on), and B still `PASS`.  A `SKIP`
means your vocab has no such split or special token for the probe: report it.

## 3. Real use (optional, the case that matters)

Run your agent client against the server with the patch for a session with long turns (thousands of tokens of
thinking or tool arguments).  In the server log (`-lv 4`), count `text reuse: token prefix A -> B` lines and any
`f_keep` below 0.9 that is not a new conversation or a client-side compaction.

## 4. Report

```
GPU / model:
1. applied tree:
2. self-check lines (=1 / =0):
3. text reuse lines seen / unexplained f_keep < 0.9 (if run):
anything odd:
```
