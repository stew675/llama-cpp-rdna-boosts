# mturn.py PORT: 4 greedy multi-turn chats (3 turns each; short follow-ups exercise checkpoint restore / CKPT_USER_MERGE).
# stdout: every reply (NUL separated) for a byte compare; stderr: one timing summary line.
import json, sys, time, urllib.request
port = sys.argv[1]
ctx = ("The following are notes from an engineering log about a GPU inference server. " +
       " ".join(f"Entry {i}: the decode rate was measured after change {i}, and the result was recorded with its setup." for i in range(120)))
chats = [
    [ctx + "\n\nSummarize what kind of document this is in two sentences.", "Now list three questions an engineer might ask about it.", "Answer the first question briefly."],
    ["Write a short Python function that checks whether a string is a palindrome.", "Add type hints.", "Now write two unit tests for it."],
    ["Explain what a KV cache is in a transformer, in one paragraph.", "Why does it grow with context length?", "Give one way to reduce its memory."],
    [ctx + "\n\nHow many entries are there, roughly?", "What is entry 7 about?", "Thanks. One-line recap?"],
]
out, n_tok, t_all = [], 0, time.time()
for turns in chats:
    msgs = []
    for u in turns:
        msgs.append({"role": "user", "content": u})
        body = {"messages": msgs, "temperature": 0, "top_k": 1, "seed": 1, "max_tokens": 160, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        txt = r["choices"][0]["message"]["content"]
        n_tok += r["usage"]["completion_tokens"]
        msgs.append({"role": "assistant", "content": txt})
        out.append(txt)
sys.stdout.write("\0".join(out))
sys.stderr.write(f"{len(out)} replies, {n_tok} tokens, {time.time() - t_all:.1f} s")
