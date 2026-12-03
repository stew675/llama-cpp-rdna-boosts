#!/usr/bin/env python3
"""Extract the generated text from a llama-cli log and print its hash.

Usage:
    scripts/extract-generated.py LOG [--text]

Prints `<N> chars sha=<first 12 hex of sha256>` (the form used in the delivery's
reported results), or the generated text itself with --text.

Why this exists: llama-cli's terminal streaming emits backspace (`\\b`) corrections,
so a naive `sed`/`grep` slice of the log does not reproduce the text the model
actually generated.  This strips the backspaces first, then takes the span between
the prompt echo (`> `) and the `[ Prompt: ... ]` footer, exactly as the delivery's
text-purity gate does.

It also DROPS llama's own log lines that land inside that span.  llama-cli runs on the internal
`cli_server`, whose `terminate()` unblocks any still-open request with
`srv send_error: ... the server is shutting down` (block 0016, which exists so that a SIGTERM cannot hang the exit
inside HIP's teardown).  A single-turn run that finishes within a millisecond of the CLI exiting can therefore get
that line INSIDE the generated text -- measured on one box in ~4 of 8 runs, which silently changed the hash while
the text was byte-identical.  A log line is `^<n>.<n>.<n>.<n> <LEVEL> ` (llama's `LOG_TMPL`), which generated text
does not start a line with; a `-lv 3`/`-lv 4` census arm is still not a text arm (see the note below).

Run llama-cli with `--single-turn --no-display-prompt` and **no `-lv` at all**: llama-cli's own default is
errors-only, so the stream carries only the generated text.  Every level that prints its per-slot statistics
block (`-lv 3` and up) interleaves log lines into that stream, and `-lv 3` still hides ggml's INFO censuses --
so a number/census arm is a SEPARATE `-lv 4` run (see AGENTS.md, Verify, the `-lv` table).
"""

import hashlib
import re
import sys

# llama's log-line prefix: `<us>.<us>.<us> <LEVEL> <tag> ...`
LOG_LINE = re.compile(r"^\d+(?:\.\d+)+ [A-Z] ")


def extract(path: str) -> str:
    s = open(path, encoding="utf-8", errors="replace").read()
    out = []
    for ch in s:
        if ch == "\b":
            if out:
                out.pop()
        else:
            out.append(ch)
    lines = "".join(out).split("\n")
    i = next((k for k, l in enumerate(lines) if l.startswith("> ")), None)
    if i is None:
        raise SystemExit("extract-generated: no prompt echo ('> ') found in " + path)
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("[ Prompt:")), len(lines))
    span = [l for l in lines[i + 1:j] if not LOG_LINE.match(l)]
    return "\n".join(span).strip()


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    text = extract(args[0])
    if "--text" in sys.argv:
        print(text)
    else:
        print("%d chars sha=%s" % (len(text), hashlib.sha256(text.encode()).hexdigest()[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
