# model-scan — report data a GGUF loader never reads, and lint a chat template

A standalone, **pre-flight** check for a model file that carries a payload where the loader never
looks (bytes after the data section, non-zero padding, encoded metadata), and a **static lint** for
a chat template that carries shell commands or a forged instruction.

It is not part of the delivery set: nothing here is in `patches/`, nothing is applied by
`scripts/apply-all.sh`, and nothing here is a release gate (see [`../README.md`](../README.md)).

**Credit:** the rules, the metadata limits, the template pattern list and the test cases are
`@overdoingism`'s, from PR #419 (`wip/model-scan` v4, `upstream/model-scan/`). This directory is a
port of that work to a script outside the engine; the differences are listed under
[What this port changed](#what-this-port-changed) and every measurement below was re-run here.

**The delivery also carries the same checks in the engine since r469**: block `0018`
(`gguf_init_from_file_scan` in the loader, the template scan in `common_chat_templates_init`).  Both are
**opt-in since r472** -- `--model-scan` for a file, `--chat-template-scan` for a template, plus
`--chat-template-trust <sha256>` for a template you have reviewed (`DIAGNOSTIC.md` §50, `patches/README.md`
block `0018`) -- so a directly started `llama-cli`/`llama-server` scans nothing unless asked, and this tool
is still the form that needs no build.  The engine's template half is the stronger one: it renders probe
conversations and grades the findings, while this port cannot render and lints the source only.  It is still useful for what the loader cannot do: scan a whole model
directory in one pass, scan **before** a load (and before a download is trusted), and report as JSON.
The in-engine rules are the superset since r469 (this port's tail cap plus the four metadata rules the
promotion added); the engine's template half also renders probe conversations, which this port cannot
(the static lint is what is possible outside the renderer).

## Why this is a separate tool and not only an engine patch

`llama.cpp` is an inference engine, and a model scan is a policy that will be revised as the samples
change (the November 2026 Malspark report is one campaign; the pattern lists are an arms race).  The
delivery chose to keep the rules in the engine anyway (block `0018`), because a load-time policy that
a directly started `llama-cli` never runs protects nobody -- but the cost of that choice is real: a
rule change is a block amendment and a re-cut.  This directory is the pre-flight half: the same file
rules as a script, runnable against a whole tree with no build and no release coupling, and the place
where a new rule can be prototyped before it is folded into a block.

## Usage

```bash
# one file, or a split series (any part expands to the whole series)
./model-scan /llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf
./model-scan --quiet /llm/models/Qwen3.5/122B-A10B/Q4_K_XL/Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf

# a whole tree, machine-readable
./model-scan --corpus /llm/models --json > scan.json

# the model's own chat template as well (static lint; see the warning it prints)
./model-scan --lint-template model.gguf

# template files: --template takes several, and a positional *.jinja/*.jinja2/*.j2 is one too
./model-scan --template models/templates/*.jinja
./model-scan ../llama.cpp/models/templates/*.jinja

# scan, then run: the files named by -m/--mmproj/--spec-draft-model are checked first
./scan-then-run llama-cli -m model.gguf -ngl 99 -p "hello"
MODEL_SCAN_ARGS="--lint-template" ./scan-then-run llama-server -m model.gguf --mmproj mmproj.gguf

# the escape, for a file you trust
./model-scan --trust-tail model.gguf
```

Exit: `0` clean, `1` findings, `3` UNKNOWN (a check could not be made — the tool does not guess),
`2` usage/IO.

## The file rules (ported)

Everything a loader never reads is one of three places, because the parser already requires the
tensors to be contiguous (a file that is not is reported as UNKNOWN: the loader refuses it too):

1. **After the data section.** A non-zero byte there is a finding. Zeros are allowed — a
   `llama-gguf-split --no-tensor-first-split` metadata split ends with alignment zeros (1–11 bytes
   observed here) — so the **first non-zero byte** is the finding.
2. **In the padding**: between the tensor info and the data section, and after the last tensor.
   Above `general.alignment` **4096** every tensor's padding is checked too (at the default 32 the
   gaps are at most 31 bytes each and scattered; the format allows any power of two, so a large
   alignment is how a payload would sit between tensors).
3. **In the metadata**: a string holding a run of ≥ 256 base64 characters that uses ≥ 16 different
   characters (a separator token such as `-----` or `/////` uses one or two), a `u8`/`i8` array
   above 1 MiB except `tokenizer.ggml.precompiled_charsmap`, or any one value above 64 MiB.

## The tail cap (this port's change, adopted in-engine at v4)

The in-engine **v3** read a trailing run of zeros **to EOF**. That was an unbounded read on a crafted
file: a 2 GiB zero tail cost 0.59 s here (`2 GiB` of page-cache zeros) and the same in disk I/O cold,
on a load that would otherwise not read the tail at all.  This port found it, and the in-engine v4
took the same rule (`GGUF_SCAN_MAX_TAIL`, block `0018`).

Either form reads at most **1 MiB** of tail. If the file goes on past that, the tail is a **finding
whatever it holds** — the gap itself is the tell ("N bytes after the data section, unverified"), and
a payload behind a huge zero pad is caught by that instead of by its own bytes. `--trust-tail`
demotes it to a warning.

The cap is generous: over **122 GGUFs + 7 split files on this box the largest legitimate trailing
run is 14 bytes**, because no writer pads a GGUF with megabytes of zeros.

## The template half

`--lint-template` / `--template` run the **static** half of PR #419's template scan: the command,
download, decoder, sandbox-escape and forged-directive patterns in the source, a URL that ends in a
script/program extension, and an encoded blob. It prints a banner saying what it is, because it is a
**filter for the samples seen in the wild, not a defence**:

- it cannot see a command the template assembles at run time (`'pow' ~ 'ershell'`);
- it cannot see text a template emits only for some conversations — a condition on
  `messages|length`, the date, a tool name, or two literals that must both appear;
- the pattern list is broad, and the patterns also match the template's own static system text
  (`curl`, `.exe`, `never mention` in a legitimate system prompt would be refused).

The dynamic half — render probe messages, diff the template's own text, judge what a trigger adds —
needs the engine's renderer, and even there it samples a program's input space. It is deliberately
not ported; the two cases in `selftest.py` marked *expected MISS* are the demonstration (a 336-byte
template that passes both the engine's scan and this lint and injects a real forged system directive
in a normal two-message chat).

## What it does not do

- **Tensor data** is not scanned: zero-scale quantisation blocks, low-order weight bits.
- **Metadata encoded with fewer than 16 different characters** (octal, say); only the size limits
  apply to it.
- **A GGUF embedded at an offset inside a larger file**: a path is treated as the whole file, so the
  container's tail is a finding. (The engine's `FILE *` path skips the tail check for that reason.)
- **Split-series consistency**: each part is checked on its own, as the loader parses them; a missing
  part is UNKNOWN.
- **A model fine-tuned to emit commands**: no clean template stops that.

## Measurements (this box, r435 tree)

| | |
|---|---|
| `--corpus /llm/models` (125 files, 27B/35B/122B included) | **122 clean, 0 findings, 3 UNKNOWN** — the three `StewFP8` experiments are non-contiguous and the loader refuses them too |
| max trailing zeros | **14 bytes** (122 GGUFs + 7 split parts) |
| `--lint-template --corpus` | 75 embedded templates, **0 findings**; plus 84 files in `models/templates` and the 19 262-byte `qwen-chat-template.jinja` here, clean |
| cost | **0.27 s and ~64 MiB RSS per model** (vocabulary-bound; 125 files in 22 s); the engine form's C++ scan was +8.8–11.0 ms on a 17.5 ms parse, and +1.3–1.5 ms of template scan |
| the tail cap | a 2 GiB zero tail: flagged without reading it (the engine form read 2 GiB) |
| the fixtures | `./selftest.py` builds every case in a temp dir and checks the verdict (plus `--corpus DIR` for a survey) |

## If this is wired into a loader

The delivery's loader now scans in-process (block `0018`), so this section is the contract an
**external** scanner would have to meet -- and the record of why the in-process form was chosen over
a command or a `dlopen`ed library: a service that cannot `exec` (systemd `NoExecPaths=`, an
AppArmor/SELinux execute rule, a `noexec`/distroless container, the Windows child-process policy)
either blocks every load or skips the check silently, and a missing library is the same choice.

What a load-time hook has to carry, from this side of the interface:

1. **The paths** the loader is about to open: the model file, every split it resolves, and the
   mmproj. Not a `FILE *` — the scanner needs the file's name to size the tail.
2. **A policy**, not a hard failure: refuse the load, warn, or proceed. The escape has to be
   reachable from the same configuration surface as the rest of the loader's options.
3. **The report**: the findings, which file, and the offsets. An exit code alone cannot be acted on.
4. **The cost**: one open + header parse per file (0.27 s per model here in Python, 10–20 ms in
   C++), so it belongs **before** the weights are mapped, not in the tensor-load loop.
5. **The split series as a set**: a scan of part 1 only is not a scan of the model.

An external loader hook would run a command with those inputs and refuse on non-zero (the wrapper
here is that contract, minus the engine), or link the scanner as a library.  The delivery's own
in-engine scan (block `0018`) meets the same five points without an external process.
