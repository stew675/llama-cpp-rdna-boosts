# issue #445 -- the QSA derived visibility leaked between sequences: the end-to-end arm

**What this records.**  The text-level reproduction of [issue #445](https://github.com/stew675/llama-cpp-rdna-boosts/issues/445)
as a four-slot server arm, and the before/after numbers that the fix's own gate
(`scripts/gate-qsa-multiseq-purity.sh`, a logits oracle) stands on.  The gate is the instrument; this is the
confirmation that the instrument's defect is the one a user sees.

**The defect, one line.**  With `--kv-unified` every sequence of a ubatch lives in ONE KV stream, and the QSA
derived visibility was filled per STREAM (`seq_of_stream = ubatch->seq_id[s*n_tps][0]`), so every token of a
multi-sequence ubatch was given the FIRST token's sequence: each sequence but the first read the first sequence's
cells, and lost its own.  Reachability is the batch width, not the draft: anything wider than `QSA_DECODE_BAND`
(8 tokens) takes the derived path, so an MTP-3 verify of four slots, nine or more slots decoding together, and
every multi-sequence prefill chunk.

## The arm

Server, the reporter's recipe:

```
HIP_VISIBLE_DEVICES=0,1,2 llama-server \
  -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf -ngl 99 -c 65536 -ub 2048 -b 2048 \
  --parallel 4 --kv-unified -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 3 --jinja --reasoning-budget 0
```

Four jobs are posted at once through `/v1/chat/completions` (`temperature 0`, `cache_prompt false`).  Each job
carries a different ~9 kB region of `prompts/kld-corpus-35b-in-domain.txt` plus one sentence stating a **unique
secret word** for that passage, and asks for that word back.  A leak is unambiguous: an answer that names another
job's word, or cannot name its own, read the wrong cells.  `multiseq-leak-probe.py` is the client (it writes the
four jobs itself from the corpus).

## The numbers (gfx1201, 3x R9700, Qwen4-35B-A3B Q8_0, 3 rounds x 4 slots)

| tree | answers wrong | of which named another request's word |
|---|---|---|
| r450 (`v18-8e821c729-r450`, the reporter's symptom) | **8 of 12** | 1 (`QUARTZITE-4412` answered to the TUNGSTEN slot) |
| r451 (`v18-8e821c729-r451`) | **0 of 12** | 0 |

The pre-fix failures were not all explicit word swaps: most were answers that had lost their own passage
altogether ("the message appears to be a fragment", "I can't continue that document"), which is the same defect
seen from the other side.  That asymmetry is why the delivery's gate is the logits A/B against the uploaded mask
rather than a text arm: text only reports the leaks an answer happens to lean on.  The logits reading of the same
tree was 12 of 16 rows differing on a 4x4 batch, with sequence 0's rows pure (`WORKLOG.md` 261207.021).

## Re-running it

Start the server in the background, then **poll `/health` instead of sleeping** (this box loads the model in
well under 30 s, and a fixed wait is either wasted time or a race):

```
for i in $(seq 1 120); do
    curl -sf -m 2 http://127.0.0.1:8099/health > /dev/null && break
    sleep 1
done
python3 benchmarks/issue445-multiseq-leak/multiseq-leak-probe.py http://127.0.0.1:8099/v1/chat/completions 3
```

`--reasoning-budget 0` matters: with the reasoning budget left on, a 24-token completion is consumed by the
reasoning stream and every answer comes back empty, which reads as a 12/12 leak.  Exit status is 0 only when
every slot names its own word.
