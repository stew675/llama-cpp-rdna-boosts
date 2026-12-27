#!/usr/bin/env python3
"""selftest -- hand-made GGUF fixtures and unit checks for mtp-vocab-oracle.

Every fixture is generated here into a temporary directory (no committed
binaries): a scaled 248320-token Qwen-like tokenizer whose script proportions
reproduce the campaign's 98304 / "no subset at 3 devices" decision, a d2t-
trimmed fixture with mapped ids (both monotonic and reversed), an unknown-
tokenizer file, a non-GGUF file, plus direct checks of the UTF-8/GPT-2
decoder, the r623 script classifier and the 50/45/5 water-fill planner.

Usage: ./selftest.py [--real-models]
Exit: 0 all cases as expected, 1 a case disagreed.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.realpath(__file__))
TOOL = os.path.join(HERE, "mtp-vocab-oracle")


def load_tool():
    loader = importlib.machinery.SourceFileLoader("mtp_vocab_oracle", TOOL)
    spec = importlib.util.spec_from_loader("mtp_vocab_oracle", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


MS = load_tool()

FAILURES = 0


def check(cond, msg):
    global FAILURES
    if not cond:
        FAILURES += 1
        sys.stderr.write("FAIL: %s\n" % msg)


# --- minimal GGUF writer ---------------------------------------------------------

GGUF_UINT32, GGUF_UINT64, GGUF_STRING, GGUF_ARRAY = 4, 10, 8, 9
GGML_F32, GGML_Q8_0, GGML_I64 = 0, 8, 27


def _gstr(s) -> bytes:
    if isinstance(s, str):
        s = s.encode("utf-8")
    return struct.pack("<Q", len(s)) + s


def kv_str(k, v):
    return _gstr(k) + struct.pack("<I", GGUF_STRING) + _gstr(v)


def kv_u32(k, v):
    return _gstr(k) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", v)


def kv_str_array(k, vals):
    out = _gstr(k) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(vals))
    for s in vals:
        out += _gstr(s)
    return out


def kv_u32_array(k, vals):
    out = _gstr(k) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_UINT32, len(vals))
    for v in vals:
        out += struct.pack("<I", v)
    return out


def align(n, a=32):
    return (n + a - 1) // a * a


def write_gguf(path, metadata: list[bytes], tensors: list[tuple[str, list[int], int, bytes]]):
    """tensors: (name, dims, ggml_type, raw_bytes).  Data is written contiguously
    with each tensor padded to the alignment, matching GGUF v3."""
    alignment = 32
    offsets = []
    cur = 0
    for _, _, _, data in tensors:
        offsets.append(cur)
        cur = align(cur + len(data), alignment)
    n_tensors = len(tensors)
    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<I", 3)
    hdr += struct.pack("<Q", n_tensors)
    hdr += struct.pack("<Q", len(metadata))
    for kv in metadata:
        hdr += kv
    for (name, dims, ttype, _), off in zip(tensors, offsets):
        hdr += _gstr(name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<I", ttype)
        hdr += struct.pack("<Q", off)
    data_start = align(len(hdr), alignment)
    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(b"\x00" * (data_start - len(hdr)))
        cur_written = 0
        for (_, _, _, data), off in zip(tensors, offsets):
            if off > cur_written:
                fh.write(b"\x00" * (off - cur_written))
                cur_written = off
            fh.write(data)
            cur_written += len(data)
        end = max((align(offsets[i] + len(tensors[i][3]), alignment) for i in range(n_tensors)),
                  default=0)
        if end > cur_written:
            fh.write(b"\x00" * (end - cur_written))


# --- synthetic tokenizer pieces --------------------------------------------------

def gpt2_encode(raw: bytes) -> str:
    """Raw bytes -> GPT-2 byte-level unicode token string."""
    return "".join(chr(MS._BYTE_TO_CPT[b]) for b in raw)


def make_tokens(n_ascii, n_cjk, n_other, n_special, n_byte, n_unused):
    tokens = []
    types = []
    # unique ASCII pieces (3 lowercase letters, raw UTF-8 == GPT2 encoding)
    def letters(i):
        s = []
        for _ in range(3):
            s.append(chr(ord("a") + (i % 26)))
            i //= 26
        return "".join(reversed(s))
    for i in range(n_ascii):
        tokens.append(letters(i))
        types.append(MS.TT_NORMAL)
    for i in range(n_cjk):
        cp = 0x4E00 + i
        raw = chr(cp).encode("utf-8")
        tokens.append(gpt2_encode(raw))
        types.append(MS.TT_NORMAL)
    for i in range(n_other):
        cp = 0x0410 + (i % 60)
        # make unique by adding a second Cyrillic codepoint when cycling
        cp2 = 0x0410 + (i // 60)
        raw = (chr(cp) + chr(cp2)).encode("utf-8")
        tokens.append(gpt2_encode(raw))
        types.append(MS.TT_NORMAL)
    for i in range(n_special):
        tokens.append("<|s%d|>" % i)
        types.append(MS.TT_CONTROL)
    for i in range(n_byte):
        tokens.append("<0x%02X>" % i)
        types.append(MS.TT_BYTE)
    for i in range(n_unused):
        tokens.append("<unused%d>" % i)
        types.append(MS.TT_UNUSED)
    return tokens, types


def make_merges(tokens, types):
    """One merge per ordinary token, in ascending id order, so ids follow the
    merge order (the same construction llama_token_to_id merge listing needs)."""
    merges = []
    for tok, tt in zip(tokens, types):
        if tt in (MS.TT_CONTROL, MS.TT_USER_DEFINED, MS.TT_UNUSED):
            continue
        if len(tok) < 2:
            continue
        merges.append(tok[0] + " " + tok[1:])
    return merges


def tokenizer_kv(tokens, types, merges, pre="qwen35"):
    return [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", pre),
        kv_str_array("tokenizer.ggml.tokens", tokens),
        kv_u32_array("tokenizer.ggml.token_type", types),
        kv_str_array("tokenizer.ggml.merges", merges),
    ]


def run_tool(args, expect_code=None):
    proc = subprocess.run([sys.executable, TOOL] + args, capture_output=True, text=True)
    if expect_code is not None:
        check(proc.returncode == expect_code,
              "exit code for %s: got %d, expected %d (stderr=%s)" %
              (" ".join(args), proc.returncode, expect_code, proc.stderr.strip()))
    return proc


def run_json(args, expect_code=0):
    proc = run_tool(["--json"] + args, expect_code=expect_code)
    try:
        return proc, json.loads(proc.stdout)
    except Exception as exc:
        check(False, "invalid JSON from %s: %s\n%s" % (" ".join(args), exc, proc.stdout[:400]))
        return proc, {}


# --- direct unit checks ----------------------------------------------------------

def test_classifier():
    check(MS.classify_piece_bytes(b"abc") == "ascii", "ASCII piece")
    check(MS.classify_piece_bytes("é".encode("utf-8")) == "ascii", "Latin-1 é is ascii bucket")
    check(MS.classify_piece_bytes("中".encode("utf-8")) == "cjk", "CJK 中")
    check(MS.classify_piece_bytes("，".encode("utf-8")) == "cjk", "fullwidth comma CJK")
    check(MS.classify_piece_bytes("П".encode("utf-8")) == "other", "Cyrillic П other")
    check(MS.classify_piece_bytes(b"") == "other", "empty piece other")
    check(MS.classify_piece_bytes(b"\xff") == "other", "invalid UTF-8 other")
    check(MS.classify_piece_bytes("ab中".encode("utf-8")) == "cjk", "CJK wins over ascii")
    check(MS.classify_piece_bytes("abП".encode("utf-8")) == "other", "other wins over ascii")
    # GPT-2 byte-level round trip and decode_text
    for raw in (b"hello world", b"\n", b"\xc3\xa9", "中".encode("utf-8")):
        enc = gpt2_encode(raw)
        check(MS.gpt2_decode_text(enc.encode("utf-8")) == raw, "GPT-2 round trip %r" % raw)


def test_planner_counts():
    # Mirrors tests/test-mtp-vocab-plan.cpp's synthetic fixture: 200 ascii, 50 cjk,
    # 30 other, 11 special (10 + a special+unused), 4 byte, 5 unused; N=100 gives
    # fixed 15, ascii 43, cjk 38, other 4.
    totals = {"ascii": 200, "cjk": 50, "other": 30, "special": 11, "byte": 4, "unused": 5}
    lists = {
        "ascii": list(range(0, 200)),
        "cjk": list(range(200, 250)),
        "other": list(range(250, 280)),
        "special": list(range(280, 291)),
        "byte": list(range(291, 295)),
        "unused": list(range(295, 300)),
    }
    fake = {"n_vocab": sum(totals.values()), "totals": totals, "cat_lists": lists}
    r = MS.plan_counts(fake, 100, balanced=True)
    check(r["used"] == "balanced", "balanced mode used")
    check(r["n_fixed"] == 15, "n_fixed 15, got %s" % r.get("n_fixed"))
    check(r["counts"]["ascii"] == 43, "ascii 43, got %d" % r["counts"]["ascii"])
    check(r["counts"]["cjk"] == 38, "cjk 38, got %d" % r["counts"]["cjk"])
    check(r["counts"]["other"] == 4, "other 4, got %d" % r["counts"]["other"])
    check(r["n_sel"] == 100, "n_sel 100, got %d" % r["n_sel"])
    r2 = MS.plan_counts(fake, 100, balanced=False)
    check(r2["used"] == "prefix", "legacy mode used")
    # No-CJK vocabulary degrades to the legacy prefix rule
    totals2 = {"ascii": 200, "cjk": 0, "other": 30, "special": 11, "byte": 4, "unused": 5}
    lists2 = {
        "ascii": list(range(0, 200)),
        "cjk": [],
        "other": list(range(200, 230)),
        "special": list(range(230, 241)),
        "byte": list(range(241, 245)),
        "unused": list(range(245, 250)),
    }
    fake2 = {"n_vocab": sum(totals2.values()), "totals": totals2, "cat_lists": lists2}
    r3 = MS.plan_counts(fake2, 100, balanced=True)
    check("no-cjk" in r3["used"], "no-CJK degrades to prefix")


# --- fixture checks --------------------------------------------------------------

def make_scaled_fixture(path):
    """Scale of the 248320-token Qwen tokenizer by 1/100: 1401 ascii, 556 cjk,
    521 other, 1 special, 3 byte, 2 unused = 2484 tokens; head rows 2484.
    Scaled candidates 655..1311 reproduce the 248320 decision: 983 at 1 device,
    no subset at 3 devices (max width-feasible N=819)."""
    tokens, types = make_tokens(1401, 556, 521, 1, 3, 2)
    merges = make_merges(tokens, types)
    n_vocab = len(tokens)
    meta = [
        kv_str("general.architecture", "qwen35"),
        kv_u32("general.alignment", 32),
        kv_u32("qwen35.nextn_predict_layers", 1),
    ] + tokenizer_kv(tokens, types, merges)
    head_data = b"\x00" * (n_vocab * 34)
    tensors = [
        ("output.weight", [32, n_vocab], GGML_Q8_0, head_data),
        ("blk.1.nextn.shared_head_norm.weight", [32], GGML_F32, b"\x00" * 128),
    ]
    write_gguf(path, meta, tensors)
    return n_vocab


def make_d2t_fixture(path, reverse=False):
    tokens, types = make_tokens(100, 100, 80, 5, 5, 10)  # 300 tokens
    merges = make_merges(tokens, types)
    n_vocab = len(tokens)
    rows = 100
    mapped = list(range(100, 200))
    if reverse:
        mapped = list(reversed(mapped))
    meta = [
        kv_str("general.architecture", "qwen35"),
        kv_u32("general.alignment", 32),
        kv_u32("qwen35.nextn_predict_layers", 1),
    ] + tokenizer_kv(tokens, types, merges)
    d2t_data = struct.pack("<%dq" % rows, *mapped)
    tensors = [
        ("output.weight", [32, rows], GGML_Q8_0, b"\x00" * (rows * 34)),
        ("d2t", [rows], GGML_I64, d2t_data),
        ("token_embd.weight", [32, n_vocab], GGML_Q8_0, b"\x00" * (n_vocab * 34)),
        ("blk.1.nextn.shared_head_norm.weight", [32], GGML_F32, b"\x00" * 128),
    ]
    write_gguf(path, meta, tensors)


def fixture_tests(tmp):
    cwd = os.getcwd()
    # 1. scaled Qwen-like fixture
    scaled = os.path.join(tmp, "scaled-qwen.gguf")
    n_vocab = make_scaled_fixture(scaled)
    cand = "655,737,819,901,983,1065,1147,1229,1311"
    proc, rep = run_json([scaled, "--devices", "1", "--candidates", cand])
    check(rep.get("head", {}).get("rows") == n_vocab, "scaled head rows")
    check(rep.get("head", {}).get("type_name") == "q8_0", "scaled head q8_0")
    check(rep.get("head", {}).get("row_bytes") == 34, "scaled row bytes 34")
    check(rep.get("tokenizer", {}).get("totals", {}).get("ascii") == 1401, "scaled ascii count")
    check(rep.get("tokenizer", {}).get("totals", {}).get("cjk") == 556, "scaled cjk count")
    check(rep.get("tokenizer", {}).get("totals", {}).get("other") == 521, "scaled other count")
    check(rep.get("tokenizer", {}).get("merge_guard", {}).get("pass") is True, "scaled merge guard")
    rec = rep.get("recommendation", {})
    check(rec.get("verdict") == "RECOMMEND" and rec.get("value") == 983,
          "scaled 1-device recommendation 983, got %s" % rec)
    # 3 devices: width cap 827, largest grid candidate 819 fails coverage floors -> no subset
    proc, rep3 = run_json([scaled, "--devices", "3", "--candidates", cand])
    rec3 = rep3.get("recommendation", {})
    check(rec3.get("verdict") == "NO-SUBSET", "scaled 3-device no subset, got %s" % rec3)
    check("81920" not in rec3.get("reason", "") and "N=819" in rec3.get("reason", ""),
          "scaled 3-device reason names N=819: %s" % rec3.get("reason"))
    # device count omitted -> UNKNOWN, exit 3
    proc, repd = run_json([scaled, "--candidates", cand], expect_code=3)
    check(repd.get("recommendation", {}).get("verdict") == "UNKNOWN", "omitted devices -> UNKNOWN")
    # explicit target is evaluated and marked
    proc, rept = run_json([scaled, "--devices", "1", "--candidates", cand, "--target", "700"])
    t700 = [c for c in rept.get("candidates", []) if c["n_keep"] == 700]
    check(len(t700) == 1 and t700[0].get("target") is True, "--target evaluated/marked")
    # legacy arm: --mode legacy exercises the prefix counts and ASCII-only floor
    proc, repl = run_json([scaled, "--devices", "1", "--candidates", cand, "--mode", "legacy"])
    check(any(c.get("used") == "prefix" for c in repl.get("candidates", [])),
          "legacy mode uses prefix planner")

    # 2. d2t-trimmed fixture: mapped ids, N is a row count, width rule uses d2t rows
    d2t = os.path.join(tmp, "d2t.gguf")
    make_d2t_fixture(d2t)
    proc, repd2t = run_json([d2t, "--devices", "1", "--candidates", "10,50,99"])
    d = repd2t.get("d2t") or {}
    check(d.get("trimmed") is True and d.get("rows") == 100, "d2t trimmed rows=100")
    check(d.get("output_rows") == 100, "d2t output rows=100")
    check(d.get("mapped", [])[:5] == [100, 101, 102, 103, 104], "d2t mapped ids start")
    check(repd2t.get("head_rows_effective") == 100, "d2t effective head rows = 100")
    c99 = [c for c in repd2t.get("candidates", []) if c["n_keep"] == 99][0]
    check(c99.get("width_ok") is True, "d2t N=99 fits 1 device (99<100)")
    proc, repd2t2 = run_json([d2t, "--devices", "2", "--candidates", "10,50,99"])
    c50_2 = [c for c in repd2t2.get("candidates", []) if c["n_keep"] == 50][0]
    check(c50_2.get("width_ok") is False, "d2t N=50 fails 2 devices (100 !< 100)")
    check(c50_2.get("monotonic_ok") is True, "d2t monotonic mapped prefix passes")
    # text output states N is a row count
    proc_txt = run_tool([d2t, "--devices", "1", "--candidates", "50"])
    check("DRAFT ROW COUNT" in proc_txt.stdout, "d2t text says N is a draft row count")
    check("mapped ids (100 entries): first [100, 101" in proc_txt.stdout, "d2t text shows mapped ids")

    d2t_rev = os.path.join(tmp, "d2t-reversed.gguf")
    make_d2t_fixture(d2t_rev, reverse=True)
    proc, reprrev = run_json([d2t_rev, "--devices", "1", "--candidates", "50"])
    crev = [c for c in reprrev.get("candidates", []) if c["n_keep"] == 50][0]
    check(crev.get("monotonic_ok") is False, "reversed d2t mapped prefix fails monotonic")
    check(reprrev.get("recommendation", {}).get("verdict") == "NO-SUBSET",
          "reversed d2t recommendation NO-SUBSET")

    # 3. unknown tokenizer data -> UNKNOWN exit 3
    unk = os.path.join(tmp, "no-tokenizer.gguf")
    meta = [kv_str("general.architecture", "qwen35"),
            kv_u32("qwen35.nextn_predict_layers", 1)]
    write_gguf(unk, meta, [("output.weight", [32, 100], GGML_Q8_0, b"\x00" * (100 * 34))])
    proc, repu = run_json([unk, "--devices", "1"], expect_code=3)
    check(repu.get("verdict") == "UNKNOWN", "missing tokenizer -> UNKNOWN")
    check(any("tokenizer.ggml.tokens" in r for r in repu.get("unknown", [])),
          "missing tokenizer reason named")

    # 4. not a GGUF -> UNKNOWN exit 3
    txt = os.path.join(tmp, "not-a-gguf.bin")
    with open(txt, "wb") as fh:
        fh.write(b"hello, this is not a model\n")
    proc, repn = run_json([txt, "--devices", "1"], expect_code=3)
    check(repn.get("verdict") == "UNKNOWN", "non-GGUF -> UNKNOWN")

    # 5. unsupported architecture / no nextn -> NO-SUBSET, not a crash
    unn = os.path.join(tmp, "no-mtp.gguf")
    tokens, types = make_tokens(20, 0, 0, 1, 1, 0)
    merges = make_merges(tokens, types)
    meta = [kv_str("general.architecture", "llama"),
            kv_u32("general.alignment", 32)] + tokenizer_kv(tokens, types, merges)
    write_gguf(unn, meta, [("output.weight", [32, len(tokens)], GGML_Q8_0,
                            b"\x00" * (len(tokens) * 34))])
    proc, repun = run_json([unn, "--devices", "1", "--candidates", "10"])
    check(repun.get("recommendation", {}).get("verdict") == "NO-SUBSET",
          "unsupported arch -> NO-SUBSET")
    check("not supported" in repun.get("recommendation", {}).get("reason", ""),
          "unsupported arch reason named")


def real_model_tests():
    cases = [
        ("/llm/models/Gemma4/26B-A4B/Q8_0/mtp-gemma-4-26B-A4B-it.gguf",
         {"1": ("NO-SUBSET", None), "2": ("NO-SUBSET", None)}),
        ("/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
         {"1": ("RECOMMEND", 98304), "2": ("RECOMMEND", 98304), "3": ("NO-SUBSET", None)}),
        ("/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf",
         {"1": ("RECOMMEND", 98304), "2": ("RECOMMEND", 98304), "3": ("NO-SUBSET", None)}),
        ("/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf",
         {"1": ("RECOMMEND", 98304), "3": ("NO-SUBSET", None)}),
    ]
    seen = 0
    for path, expect in cases:
        if not os.path.isfile(path):
            print("SKIP real model (absent): %s" % path)
            continue
        seen += 1
        for dev, (verdict, value) in sorted(expect.items()):
            proc, rep = run_json([path, "--devices", dev], expect_code=0)
            rec = rep.get("recommendation", {})
            check(rec.get("verdict") == verdict,
                  "%s devices=%s verdict %s, got %s" % (path, dev, verdict, rec))
            if value is not None:
                check(rec.get("value") == value,
                      "%s devices=%s value %s, got %s" % (path, dev, value, rec.get("value")))
            print("real model OK: %s devices=%s -> %s %s" %
                  (os.path.basename(path), dev, rec.get("verdict"), rec.get("value")))
    gem = "/llm/models/Gemma4/26B-A4B/Q8_0/mtp-gemma-4-26B-A4B-it.gguf"
    if os.path.isfile(gem):
        proc, rep = run_json([gem, "--devices", "1"], expect_code=0)
        tot = rep.get("tokenizer", {}).get("totals", {})
        check(tot.get("ascii") == 162041 and tot.get("cjk") == 20950 and
              tot.get("other") == 78764 and tot.get("special") == 23 and tot.get("byte") == 366,
              "gemma4 tokenizer buckets match llama_vocab token_to_piece: %s" % (tot,))
        print("real model OK: gemma4-assistant tokens ascii=162041 cjk=20950 other=78764 fixed=389")
    if seen == 0 and not os.path.isfile(gem):
        print("SKIP real-model checks: none of the campaign models are present")


def main(argv=None):
    ap = argparse.ArgumentParser(description="mtp-vocab-oracle self-tests")
    ap.add_argument("--real-models", action="store_true",
                    help="also check the campaign's local model shapes (skips absent files)")
    args = ap.parse_args(argv)
    test_classifier()
    test_planner_counts()
    tmp = tempfile.mkdtemp(prefix="mtp-vocab-oracle-selftest-")
    try:
        fixture_tests(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if args.real_models:
        real_model_tests()
    if FAILURES:
        print("FAIL: %d check(s) failed" % FAILURES)
        return 1
    print("OK: mtp-vocab-oracle selftest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
