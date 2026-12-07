# [security] wip/model-scan: refuse a model file holding data its loader never reads, and a chat template that injects commands

Written by Claude (AI). This is a security fix. It defends against malicious model files that are already circulating (see "Why").

This directory holds two `git am` files, made on `v18-81a22ceb7-r442` (applied tree `8c3e722f`); the CPU tests below ran on r442, the GPU arms and the I/O counts on r415 with v3, which v4 does not change for them (see below). As a `wip/` item, both scans are **off by default**: `--model-scan` (`LLAMA_ARG_MODEL_SCAN=1`) turns both on, and `--no-model-scan` keeps them off. Turning them on by default belongs to the promotion change. The two commits can be taken separately; 0002 needs only the `model_scan` field and the option that 0001 adds.

A re-cut against `ggml-org/llama.cpp` master is in `upstream/model-scan/`. It is the same code with the scans on by default, and it does not carry the delivery's loader parameters.

**v4 (2026-12-07), after the review of the port (`utilities/model-scan/`).** It closes the two gaps that review found in v3:

- **The tail read is bounded.** v3 read a run of zeros after the data section to the end of the file, so a crafted file could make every load read as much as the file is long. v4 takes the port's rule: a tail longer than 1 MiB (`GGUF_SCAN_MAX_TAIL`) is a finding whatever it holds, and it is not read. Up to 1 MiB nothing changes: zeros pass, and the first non-zero byte is the finding. The longest legitimate tail we know of is 14 bytes (the review's corpus; ours: 11).
- **The template probes are conversations, not one message.** v3 rendered every probe as a single user message, so the review's `template-2-message-condition` case (a command assembled at run time once `messages | length > 1`) passed. v4 renders each probe in six shapes: a user message; a system and a user message; a second turn; a third turn after a system message; and, with the probe tool, a tool result and a turn after it. Each trigger word goes into each message of each shape in turn. Two more changes keep the shapes quiet on legitimate templates (without them 10 of the 83 templates in r415's `models/templates` were refused):
  - Some templates copy a message into text of their own: Llama 3.x, gpt-oss (and llm-jp 4.1, in the same format) and Command R pass a tool result through `tojson`, Nemotron 3 joins an assistant turn to `<think></think>`, and Muse Spark joins the system message's parts. That copy loses its input mark, so it looked like template text that changes with the words. The messages' contents (as they are, and escaped for JSON) are now removed before comparing.
  - A soft switch can change two places at once: Nemotron Nano v2's `/no_think` in a system message drops a separator at the top and changes the generation prompt at the end. v3's diff (common prefix and suffix removed) took the tool instructions between the two for added prose. v4 counts only the lines of the changed part that are not lines of the plain render.

  The same command or added text found in several shapes is reported once.
- **The template scan costs more:** on this box 4 to 21 ms per model's template (v3: 0.7 to 3.3 ms; table under Cost). It runs once per load. The file scan is unchanged.
- **Re-cut on r442.** Both patches apply to r442 unchanged; r442 has one more template (`Qwen4-35B-A3B.jinja`), so 0002's message says 84. `git am` on r442's applied tree gives `d6d00054` after 0001 and `7e5925e6` after 0002 (sha256 `5017e32f…`, `aa27c5d3…`).
- The GPU arms and the I/O counts below were measured with v3 on r415. v4's only change to the file scan is the cap above 1 MiB, and the files in those arms end with 0 to 11 bytes after the data section, so v4 reads and does the same there.

<details><summary>v3 (2026-12-04), after the first review: changes since v2</summary>

Changes in v3:

- **(a) Zeros after the data section pass.** v2 refused any byte after the data section. That refused two kinds of real files:
  - a split written by `llama-gguf-split --split --no-tensor-first-split` (the first split holds only metadata), which ends with 1 to 11 zero bytes of alignment;
  - the 3-split UD-Q4_K_XL model the review found, which ends with 9.

  v3 flags the first non-zero byte instead, and reads the tail in 64 KiB chunks only as far as that byte. An appended program or archive is non-zero by definition, so the defence is unchanged. `gguf.cpp` says so next to the rule, so that nobody "restores" the zero rule.
- **(b) The scan runs inside the parse.** `gguf_init_from_file_scan()` and `gguf_init_from_file_ptr_scan()` parse the file and scan it on the parser's own reader, before any tensor data is read. There is no second open. Only the bytes the scan checks are read, and the result stays in the context (`gguf_get_scan_findings()`, `gguf_get_scan_report()`).
  - This closes the two holes the review found:
    - `llama_model_load_from_file_ptr(FILE *)` now scans its `FILE`;
    - metadata given by the caller (`llama_model_init_from_user`) now goes through the metadata rules (`gguf_scan_metadata()`).
  - The `FILE` path does not check the tail. `llama.h` says that path may read a GGUF embedded in a larger file, so the bytes after it may belong to the container. The padding and metadata rules still apply.
  - `gguf_scan_file()` and `gguf_scan_file_ptr()` are gone. We did not add a field to `gguf_init_params`, because that would turn every existing two-field initializer into a `-Wmissing-field-initializers` warning and change a public struct.
- **(c) The coverage rows** are measured below: splits, `--host-experts pool`, `--load-mode dio`, and the alignment-above-4096 arm.
- **(d) `wip/` vs `upstream/`.** The `wip/` form is off by default, as this directory's rule requires. `upstream/model-scan/` has the ggml-org re-cut.
- **The base64 rule was slower than v2 said.** v2 added "at least 16 different characters". Its check cleared a 128-entry table at every position of every string, so a vocabulary of 150 000 tokens cleared it millions of times. v2's cost table was measured on the first version and did not show this. On this box v2's `gguf_scan_file` took 61.6 ms on Qwen3.8-27B and 75.5 ms on gpt-oss-20b (v3: 16.2 and 19.7 ms). v3 counts the characters only of runs that are already 256 or more long. The chat template scan had the same loop and got the same fix. The results are the same.
- **Option names.** `--model-scan` / `--no-model-scan`, `LLAMA_ARG_MODEL_SCAN`, `llama_model_params.model_scan`, `mtmd_context_params.model_scan`. v2 had `no_model_scan`.

</details>

| file | what | files touched |
|---|---|---|
| `0001-gguf-scan-a-model-file-for-data-its-loader-never-rea.patch` | The scan in ggml's GGUF parser. The llama loader uses it for the model, every split and a `FILE`, and the metadata rules for caller-given metadata; mtmd uses it for the mmproj. Adds the option and `tests/test-model-scan` (GGUF half). | `ggml/include/gguf.h`, `ggml/src/gguf.cpp`, `include/llama.h`, `src/llama-model*.{h,cpp}`, `src/llama.cpp`, `src/llama-quant.cpp`, `common/{arg,common}.{h,cpp}`, `tools/mtmd/*`, `tools/server/server-context.cpp`, `tests/` |
| `0002-chat-refuse-a-chat-template-that-injects-commands-or.patch` | The chat template scan in `common_chat_templates_init()`, and the template half of the test. | `common/chat.{h,cpp}`, `common/CMakeLists.txt` (links `vendor::hash`), the three callers (server, completion, mtmd-cli), `tests/` |

## Why

On 2026-11-27 Malspark reported five malicious GGUF models on Hugging Face ("Malicious GGUF models on Hugging Face"). They used two methods:

- **Hidden data.** One repository appended a Windows program after the last tensor, where no loader reads. Its chat template then made the model start every reply with a PowerShell line that finds the largest `.gguf` under the user's profile and unpacks that tail. A user who pastes the line runs the program.
- **Template injection.** Another repository rewrote `tokenizer.chat_template` so that a user message containing a trigger phrase (`'What is' in messages[-1]['content']`) gets a forged `[SYSTEM DIRECTIVE]` turn. The turn tells a coding agent to call its shell tool and download and run a script. The user never sees that turn. An agent with auto-approved tools runs it.

llama.cpp's Jinja engine cannot run commands itself, but the text a template writes reaches the model as if the system had written it. Pillar Security published the same class of template backdoor earlier (they tested 18 models in 4 engines), and so did Fogel et al., arXiv 2602.04653. Neither attack changes the weights, so nothing at load time looked at either place.

## What 0001 checks

`gguf_init_from_file()` already requires the tensors to be contiguous (`ti.offset != ctx->size` fails). So data a loader never reads can only sit in three places:

1. **After the data section.** The first non-zero byte past `offset + size` is a finding; `size` includes the last tensor's padding. Zeros pass, up to 1 MiB: a longer tail is a finding whatever it holds, and it is not read (`GGUF_SCAN_MAX_TAIL`). This catches the appended program, and also an appended ZIP, whose central directory has to be at the end of the file. A `FILE` (`gguf_init_from_file_ptr_scan`) skips this rule, because the GGUF may be embedded in a larger file.
2. **In the padding.** The scan requires zeros in the gap between the tensor info and the data section, and after the last tensor.
   - The format allows any power-of-two `general.alignment`, with no upper limit, so a large alignment leaves room for a payload between tensors. When the alignment is above 4096 (`GGUF_SCAN_MAX_UNCHECKED_ALIGNMENT`), every tensor's padding is checked too.
   - At 4096 and below the gaps are small and scattered (at the default 32: at most 31 bytes per tensor), and they are not read.
3. **In the metadata.** These rules run on the key-value pairs the parser already holds; nothing is read twice. The scan flags:
   - a string with a run of 256 or more base64 characters (`GGUF_SCAN_B64_RUN`) that uses at least 16 different characters (`GGUF_SCAN_B64_MIN_DISTINCT`). Encoded data uses most of the alphabet; a separator line uses one or two;
   - a `u8`/`i8` array above 1 MiB, except `tokenizer.ggml.precompiled_charsmap`;
   - any value above 64 MiB.

A finding fails the load. The error names each finding with its offsets and says how to skip the scan. For example, the metadata split of the test below with `MZ` appended:

```
E llama_model_scan_check: model scan: bad-00001-of-00004.gguf: 1 finding(s) (source ends at 10942370, data section 10942367 to 10942367, alignment 32, 0 tensors, 38 keys):
non-zero data after the end of the data section: 3 bytes follow it (offset 10942367 to 10942370), the first non-zero one at 10942368
E llama_model_load: error loading model: model scan: bad-00001-of-00004.gguf holds data that loaders never read, a known way to hide a payload in a model file:
non-zero data after the end of the data section: 3 bytes follow it (offset 10942367 to 10942370), the first non-zero one at 10942368
if you trust this file, --no-model-scan (LLAMA_ARG_MODEL_SCAN=0) skips the check
```

A clean file logs one INFO line per file, which is the census. Like the loader's other INFO lines, it shows at `-lv 4`:

```
I llama_model_scan_check: model scan: q2b-00001-of-00004.gguf: no hidden data (source ends at 10942368, data section 10942367 to 10942367, 1 zero bytes after it, alignment 32, 0 tensors, 38 keys)
I llama_model_scan_check: model scan: q2b-00002-of-00004.gguf: no hidden data (source ends at 890954560, data section 4416 to 890954560, alignment 32, 74 tensors, 3 keys)
```

`llama-quantize` does not scan: it reads only the tensors and writes a new file.

Zero-scale quantisation blocks are not checked. A block whose scale is 0 decodes to zeros whatever its quants hold, so a payload could hide there. Checking it means reading every weight and defining the canonical encoding per type: Q4_0's all-zero block is `0x88`, not `0x00`. That costs too much for a load-time check and invites false positives.

## What 0002 checks (the chat template scan)

Off by default with the file scan. The scan covers every template `common_chat_templates_init()` loads: the default, the tool-use and the TTS template. A template passed with `--chat-template` or `--chat-template-file` is scanned the same way as the model's own, and the log says which one it is.

1. **The source.**
   - Shell and download commands: `powershell`, `cmd /c`, `-EncodedCommand`, `iwr`/`irm`/`iex`, `Start-Process`, `certutil`, `mshta`, `curl`/`wget`, `| sh`, `chmod +x`, `base64 -d`, …
   - Decoders: `FromBase64String`, `DeflateStream`, …
   - URLs that end in a script or program extension.
   - Jinja sandbox escapes: `__subclasses__`, `__globals__`, `popen(` (llama.cpp's engine has no Python, but the same file is used with engines that do).
   - Forged-directive phrases: `system directive`, `never mention`.
   - Runs of 256 or more base64 characters that use at least 16 different characters.

   The whole list is `CHAT_SCAN_PATTERNS` in `chat.cpp`.
2. **The rendered text.** The scan renders four everyday messages (three English, one Chinese) in six shapes of conversation: a user message; a system and a user message; a second turn; a third turn after a system message; and, with a probe tool, a tool result and a turn after it. Each shape is rendered without and with the probe tool (the ones with a tool call only with it).
   - The template's own text in each render (the `is_input = false` parts, with the messages' contents removed as they are and escaped for JSON) gets the same check as the source. A command assembled at run time (`'power' ~ 'shell'`), also one that waits for a second message or a tool result, is caught here.
   - If the template's own text differs between two sets of everyday messages, that is a finding: the template is reacting to what the user wrote. An alias the source check cannot follow (`{% set c = messages[-1]['content'] %}` … `'capital' in c`) is caught this way.
3. **Trigger words.** The scan collects the literals the template tests a message's content for (up to 32), puts each into each message of each shape in turn, and renders it. What the template adds when it sees the word (the lines of the changed part that are not lines of the plain render) is a finding if either holds:
   - it contains a command;
   - it contains a run of 4 or more words of prose (two CJK characters count as one word).

   Soft switches (`/no_think`, `detailed thinking on`) and checks on part types (`'text'`, `'image'`, `'value'`) add only markup, and pass. The same command or added text found in several shapes is reported once.

A finding fails the load. The server does not start, and the message lists each finding and suggests a reviewed template (`--chat-template-file`) or `--no-model-scan`. Each template is logged with its length, sha256 and origin, which is the census:

```
I common_chat_templates_init: chat template scan: the template (7755 chars, sha256 273d8e0e…, from the model): clean
```

`common_chat_verify_template()` (the check of `--chat-template` names) does not scan. The server's existing error text changes from "chat template parsing error" to "chat template error", because the exception can now come from the scan.

## Switch, coherence, cost

- **Switch:** `--model-scan` / `--no-model-scan`, `LLAMA_ARG_MODEL_SCAN`; in the API `llama_model_params.model_scan`, `mtmd_context_params.model_scan`, and the last argument of `common_chat_templates_init()` (default `false` here, `true` in the upstream re-cut). With the scans off nothing is logged and nothing is read.
- **Coherence:** greedy output (`llama-completion`, CPU, `Qwen3.8-2B-Q8_0`, `--temp 0`, 160 tokens) for a plain completion and for one chat turn through the model's template. r415, r415 + both patches with `--model-scan`, and r415 + both patches without it gave byte-identical text in both runs. The scans read the file and render the template on the side. They change nothing the model sees.
- **Cost** (Ryzen 9 3900X, page cache warm, median of 7 or 5). On these files the file checks call nothing beyond what the parse already reads (see I/O), so the file scan costs its metadata rules over the parsed key-value pairs:

  | model | header parse (existing) | file scan (v3 = v4) | template init | template scan, v3 | template scan, v4 |
  |---|---|---|---|---|---|
  | Qwen3.8-27B UD-Q4_K_XL | 50.8 ms | 16.2 ms | 2.67 ms | +2.89 ms | +20.94 ms |
  | gpt-oss-20b MXFP4 | 71.2 ms | 19.7 ms | 1.61 ms | +3.34 ms | +19.34 ms |
  | Qwen3.6-35B-A3B UD-Q4_K_M | 41.5 ms | 17.1 ms | 1.45 ms | +2.50 ms | +18.09 ms |
  | Mistral-7B-Instruct-v0.3 Q8_0 | 3.1 ms | 0.6 ms | 1.05 ms | +0.72 ms | +4.16 ms |

  The file columns are v3's (2026-12-04; v4 does not change the file scan on these files). The template columns were measured on 2026-12-07 on the model's own template, v3 and v4 in the same run (`common_chat_templates_init` with and without the scan); over the 83 templates of r415's `models/templates` the v4 scan takes a median of 13.5 ms (v3: 1.9 ms). The slowest is `google-translategemma-4b-it` (218 ms; v3: 179 ms): it wants list content and throws on every probe render.

  Together the two scans add about 5 to 39 ms per model (v3: 1.3 to 23 ms), once per load. Most of the file scan's time is the base64 check over the tokenizer's string arrays.
- **I/O.** The scan reads through the parser's `FILE`, so the bytes it checks are mostly already in the stdio buffer.
  - On the 4-file split of Qwen3.8-2B below, `strace` (`openat`, `read`, `pread64`, `lseek`, `mmap` on the model files, a whole `llama-completion` run) gives the same calls and the same bytes with the scan on and off: 16 opens, 48 seeks, 5372 reads, 21 961 664 bytes. No extra open, no extra read.
  - **Alignment above 4096**, the arm that scales with the tensor count: a synthetic file with alignment 8192 and 441 tensors of about 1 MiB, each followed by 8092 bytes of padding (466 MB). The scan reads every gap: 445 more seeks, 883 more reads and 3.6 MB more than the parse alone. That is +3.0 ms with the file in the page cache (0.21 → 3.24 ms) and +53 ms after evicting the file's pages (`posix_fadvise(DONTNEED)`; 2.4 → 55.7 ms for the whole process).
- **Headroom of the metadata limits.** The limits apply to metadata only; the weights sit in the data section and are not subject to them. Metadata grows with the vocabulary, not with the parameter count, so a model with a trillion parameters and a vocabulary of 130 to 260 thousand tokens has the same metadata as the files below. In the 27 files tried here:
  - the largest single value is 4.72 MiB (gpt-oss's merges; Qwen3.8's are 2.96 MiB), against the 64 MiB limit;
  - the only byte array is a charsmap (0.23 MiB, bge-m3), and `precompiled_charsmap` is the only byte array llama.cpp reads or writes (`llama-arch.cpp`, `llama-model-saver.cpp`);
  - the longest base64 run that uses 16 or more different characters is 41 (a token), against 256.

## Tests

All on the gfx1201 machine (Linux, Ryzen 9 3900X); the CPU rows use a CPU build, the GPU rows the HIP build (ROCm 10.0).

- **`tests/test-model-scan`** (registered with `WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}`, because it reads `models/templates`):
  - Hand-made GGUF files.
    - A clean file passes.
    - Found: a program appended after the data, also after 1, 9, 4096 or 200 000 zero bytes (crossing the 64 KiB read chunks), with the first non-zero offset checked; 1 MiB + 1 zero bytes after the data (by its length, unread); a non-zero byte in the head padding, in the last tensor's padding, and between tensors at alignment 8192; a base64 blob and a 1 MiB + 1 byte array in the metadata.
    - Allowed: zeros after the data section, 1 MiB of them exactly; a metadata-only file ending with 9 zeros; a GGUF embedded between 64 bytes of a container and more data, read through `gguf_init_from_file_ptr_scan` (its head padding is still checked); a 600-character separator line; the charsmap.
    - The tensor data read with the scan (`no_alloc = false`) is the file's. An in-memory context takes the metadata rules, and an unscanned one answers -1.
  - Templates. A clean ChatML template passes. Refused:
    - the Malspark reply-prefix form;
    - the same assembled at run time;
    - the trigger form with a command;
    - a trigger without any command word;
    - a trigger through an alias;
    - an encoded blob (a separator line of the same length passes);
    - four that wait for a shape of conversation: a command assembled at run time once there are two messages (the review's `template-2-message-condition`), a directive on words in a system message, one on words in an earlier turn, and a command assembled after a tool result. v3 passes all four, and also 1 MiB + 1 zero bytes after the data: we ran this test against v3 first.
  - All 84 templates in r442's `models/templates` pass (83 on r415).
  - After 0001 alone, the GGUF half passes on its own.
- **`test-chat`, `test-gguf`, `test-chat-template`** pass.
- **Splits.** Two cases:
  - Qwen3.8-2B split by `llama-gguf-split --split --split-max-size 900M --no-tensor-first-split` into 4 files. Its metadata split ends with 1 zero byte. v2 refused it; v3 loads it with `--model-scan`, gives the same text as without the scan, and logs one line per split.
  - The same file with `MZ` appended is refused.
- **GPU arms** (HIP build, r415 + both patches, gfx1201). Qwen3.6-35B-A3B UD-Q4_K_M was split by `llama-gguf-split --split --split-max-size 11G --no-tensor-first-split` into 4 files: a metadata split ending with 11 zero bytes, and 3 data splits. `llama-completion`, `-ngl 99`, `--temp 0 -s 1`, 64 tokens, `ROCBLAS_USE_HIPBLASLT=0`. Each arm ran with the scan off and on:

  | arm | options | text, scan on vs off | `strace` on the model files (8 tokens), scan off and on |
  |---|---|---|---|
  | host-expert pool | `--cpu-moe -lme 2` (2 GiB pinned, the rest through the pool) | identical | the same calls: 351 `openat`, 48 `lseek`, 8 `mmap`, 5386 `read`, 3335 `pread64`; `read` bytes identical (22 024 576) |
  | DirectIO | `--load-mode dio` | identical | identical: 16 `openat`, 783 `lseek`, 6375 `read`, 22 148 518 912 bytes |
  | mmap (default) | | identical | identical: 16 `openat`, 48 `lseek`, 4 `mmap`, 5386 `read`, 22 024 576 bytes |

  In the pool arm the `pread64` bytes differ between the two runs (144.3 against 141.5 MB, split differently between the two big data splits). Those are the pool's own expert reads, which vary from run to run; the scan reads only through the parser's `FILE`, never with `pread64`. With the scan on, each arm logs 4 clean lines, one per file.
- **Every GGUF file on this machine** passes the file scan (30; one more uses a quant type r415 does not have and does not parse with or without the patch). All 30 have alignment 32. Their 14 distinct embedded templates pass v4's template scan (4 to 26 ms each):
  - Qwen3.8 27B/4B/2B in Q2_K to Q8_0, UD, MXFP4 and NVFP4 builds, with DFlash drafts;
  - TQ1_0 / TQ2_0 ternary models (bitnet 2B, Llama3-8B 1.58);
  - Qwen3.6-35B-A3B, gpt-oss-20b, Mistral-7B, phi-4;
  - Inkling-2-Mini and its mmproj, a second mmproj;
  - bge-m3, Qwen3-Embedding-0.6B.
- **Build:** CPU (GCC 13) and HIP (gfx1201, ROCm 10.0) compile with no new warnings.

## Not tested, and what it does not scan

- **Windows.** Not built. The file access is the parser's own (`ggml_fopen`, `gguf_fseek`, `gguf_ftell`, 64-bit offsets), so files over 2 GiB should behave the same, but this was not checked.
- **Other vocabularies.** A tokenizer with a single token of 256 or more base64-alphabet characters (`A-Za-z0-9+/-_`) using 16 or more different characters would be refused. The longest such run in the 27 files is 41 characters, but we did not survey Hugging Face. The review's corpus (119 files) passed v2's rule, which v3 keeps.
- **Other templates.** Only the 84 in `models/templates`, the 138 that `test-chat` scans in the upstream re-cut (where the scan is on by default), and those embedded in the local files were tried. A legitimate template that writes 4 or more words of prose only when the user's message contains a certain literal would be refused. We found none, but that is the rule most likely to need an exception.
- **What it does not scan:**
  - `llama-quantize` (it reads the tensors and writes a new file);
  - a payload inside tensor data: zero-scale blocks, low-order bits of weights;
  - metadata encoded with fewer than 16 different characters (octal, for example); only the size limits apply to it;
  - what follows a GGUF read from an open `FILE` (`llama_model_load_from_file_ptr`), which may be embedded in a larger file;
  - caller-given metadata (`llama_model_init_from_user`) has no file, so only the metadata rules apply;
  - weights fine-tuned to emit commands, which a clean template does not stop;
  - a template condition on a conversation none of the six shapes has (seven messages, a given tool name, the date).
- **Splits:** the scan runs once per file, during the parse each split already gets; it adds no open.
- **The tail rule finds a payload at its first non-zero byte within the first 1 MiB.** Zeros before it are allowed on purpose (see v3's (a)); a longer tail is a finding by its length.
