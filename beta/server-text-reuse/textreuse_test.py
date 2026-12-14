#!/usr/bin/env python3
"""Self-check for beta/server-text-reuse, against a running llama-server.

A. split: cache a prompt whose tokens spell the text with a non-canonical split ('Z'+'Near' where the tokenizer
   gives 'ZN'+'ear') about 1000 tokens before the end of the cached stretch, as a sampled split inside a long
   generated turn would be; re-send the same text plus a new tail as a string.  With the patch the server
   evaluates only the new tail; with LLAMA_SERVER_TEXT_REUSE=0 it falls back before the split.
B. special: cache '<tool_call>' spelled as PLAIN text tokens ('<' + 'tool_call>'); re-send it as text, where it parses to the special
   token.  The bytes match, but the splice must stop there: more than the new tail is evaluated.

usage: textreuse_test.py [server URL] [text file]   (defaults: http://127.0.0.1:8080, this repo's README.md)
"""
import json, os, sys, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080'
TEXT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', '..', 'README.md')

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req))

def tok(s, special=True):
    return post('/tokenize', {'content': s, 'add_special': False, 'parse_special': special})['tokens']

def resend(cached_ids, text):
    post('/completion', {'prompt': cached_ids, 'n_predict': 1, 'cache_prompt': True, 'temperature': 0})
    r = post('/completion', {'prompt': text, 'n_predict': 1, 'cache_prompt': True, 'temperature': 0})
    return r['timings']['prompt_n']

text = open(TEXT, encoding='utf-8').read()
head, after, tail = text[:12000], text[12000:16000], '\n' + text[16000:19000]
n_tail = len(tok(tail))
ok = True

# A
mid = ' the chunk z = chunkZNear + pad;'
ids = tok(head) + tok(' the chunk z = chunk') + tok('Z') + tok('Near') + tok(' + pad;') + tok(after)
if ids == tok(head + mid + after):
    print('A SKIP: this tokenizer splits the probe canonically')
else:
    n = resend(ids, head + mid + after + tail)
    a_ok = n <= n_tail + 2
    ok &= a_ok
    print(f'A split {len(tok(after))} tokens before the cache end: evaluated {n} (new tail {n_tail}): {"PASS" if a_ok else "FAIL"}')

# B
call = '<tool_call>'
plain = tok(call[:1], special=False) + tok(call[1:], special=False)  # in pieces: a USER_DEFINED token matches whole
if len(tok(call)) != 1 or plain == tok(call):
    print(f'B SKIP: {call} is not a single special token in this vocab')
else:
    ids = tok(head) + plain + tok(after)
    n = resend(ids, head + call + after + tail)
    b_ok = n > n_tail + 2
    ok &= b_ok
    print(f'B plain-text {call} in the cache, special token re-sent: evaluated {n} (new tail {n_tail}): {"PASS" if b_ok else "FAIL"}')

sys.exit(0 if ok else 1)
