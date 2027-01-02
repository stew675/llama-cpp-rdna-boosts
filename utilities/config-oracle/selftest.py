#!/usr/bin/env python3
"""selftest.py -- deterministic unit tests for config-probe + config-oracle (pure stdlib).

Generates compact sparse GGUF fixtures with complete, alignment-correct tensor
payload lengths inside a temporary directory and verifies SPEC.md Section 8
plus regression coverage for GGUF structure/shard integrity, r732 argv/bench
surface, exact -ncmoe tail placement, CMD escaping, RAM availability, scratch
boundaries, heterogeneous/UMA pools, SWA/GDN accounting, small-spill -lme,
--hw-json type validation, config-probe standalone modes, config-probe ->
config-oracle pipe parity, pure JSON fact injection (--facts / --hw-json +
--model-json), malformed fact type handling, and physical source isolation.

Usage: python3 selftest.py [--real-models]
Exit:  0 all checks passed, 1 one or more checks failed.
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

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.realpath(__file__))
TOOL = os.path.join(HERE, "config-oracle")
PROBE = os.path.join(HERE, "config-probe")


class _NoCacheLoader(importlib.machinery.SourceFileLoader):
    def set_data(self, path, data, *, _mode=0o666):
        return None


def load_tool(path: str, name: str):
    loader = _NoCacheLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


CO = load_tool(TOOL, "config_oracle_mod")
CP = load_tool(PROBE, "config_probe_mod")

FAILURES = 0
CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global FAILURES, CHECKS
    CHECKS += 1
    if not cond:
        FAILURES += 1
        sys.stderr.write("FAIL: %s\n" % msg)


# --- Minimal complete GGUF writer (sparse payload, correct alignment) ----------

GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_IQ3_S = 21

GGML_TYPE_INFO = {
    GGML_F32: ("F32", 1, 4),
    GGML_F16: ("F16", 1, 2),
    GGML_Q4_K: ("Q4_K", 256, 144),
    GGML_Q6_K: ("Q6_K", 256, 210),
    GGML_IQ3_S: ("IQ3_S", 256, 110),
}

DEFAULT_ALIGNMENT = 32


def _gstr(s: str | bytes) -> bytes:
    if isinstance(s, str):
        s = s.encode("utf-8")
    return struct.pack("<Q", len(s)) + s


def kv_str(k: str, v: str) -> bytes:
    return _gstr(k) + struct.pack("<I", GGUF_STRING) + _gstr(v)


def kv_u32(k: str, v: int) -> bytes:
    return _gstr(k) + struct.pack("<II", GGUF_UINT32, v)


def kv_i32(k: str, v: int) -> bytes:
    return _gstr(k) + struct.pack("<Ii", GGUF_INT32, v)


def kv_bool_array(k: str, vals: list[bool]) -> bytes:
    out = _gstr(k) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_BOOL, len(vals))
    for b in vals:
        out += struct.pack("<?", bool(b))
    return out


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _ggml_nbytes(dims: list[int], ttype: int) -> int:
    _name, blck, tsize = GGML_TYPE_INFO[ttype]
    ne0 = dims[0]
    assert ne0 % blck == 0, "selftest fixture ne0 not divisible by block size"
    rows = 1
    for d in dims[1:]:
        rows *= d
    return (ne0 // blck) * tsize * rows


def build_gguf(
    metadata: list[bytes],
    tensors: list[tuple],
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
) -> tuple[bytes, int, int, list[tuple]]:
    """Return (header_bytes, data_start, total_padded_data, tensor_info)."""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(metadata))
    for kv in metadata:
        out += kv
    body = bytearray()
    info: list[tuple] = []
    offset = 0
    for item in tensors:
        if len(item) == 4:
            name, dims, ttype, override = item
        else:
            name, dims, ttype = item
            override = None
        nb = _ggml_nbytes(dims, ttype)
        off = offset if override is None else int(override)
        body += _gstr(name)
        body += struct.pack("<I", len(dims))
        for d in dims:
            body += struct.pack("<Q", d)
        body += struct.pack("<IQ", ttype, off)
        info.append((name, dims, ttype, off, nb))
        if override is None:
            offset = off + _align_up(nb, alignment)
        else:
            offset = max(offset, off) + _align_up(nb, alignment)
    header = bytes(out + body)
    data_start = _align_up(len(header), alignment) if tensors else len(header)
    total_padded = offset if tensors else 0
    return header, data_start, total_padded, info


def _write_sparse(path: str, header: bytes, size: int) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as fh:
        if os.name == "nt":
            try:
                import ctypes
                import msvcrt
                from ctypes import wintypes

                handle = msvcrt.get_osfhandle(fh.fileno())
                ctypes.windll.kernel32.DeviceIoControl(
                    wintypes.HANDLE(handle),
                    0x000900C4,  # FSCTL_SET_SPARSE
                    None,
                    0,
                    None,
                    0,
                    ctypes.byref(wintypes.DWORD(0)),
                    None,
                )
            except Exception:
                pass
        prefix = header[: min(len(header), size)]
        fh.write(prefix)
        if size > len(prefix):
            fh.seek(size - 1)
            fh.write(b"\x00")


def write_gguf(
    path: str,
    metadata: list[bytes],
    tensors: list[tuple],
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
    file_size: int | None = None,
    trim_header: int = 0,
) -> list[tuple]:
    header, data_start, total_padded, info = build_gguf(
        metadata, tensors, version=version, alignment=alignment
    )
    if trim_header:
        raw = header[: max(0, len(header) - trim_header)]
        _write_sparse(path, raw, len(raw))
        return info
    size = data_start + total_padded if file_size is None else int(file_size)
    _write_sparse(path, header, size)
    return info


def write_raw(path: str, raw: bytes, size: int | None = None) -> None:
    _write_sparse(path, raw, len(raw) if size is None else int(size))


def llama_meta(
    arch: str = "llama",
    n_layers: int = 10,
    emb: int = 4096,
    head: int = 32,
    hkv: int = 8,
    klen: int = 128,
    vlen: int = 128,
    name: str = "Synthetic-Dense-Test",
) -> list[bytes]:
    return [
        kv_str("general.architecture", arch),
        kv_str("general.name", name),
        kv_u32("%s.block_count" % arch, n_layers),
        kv_u32("%s.embedding_length" % arch, emb),
        kv_u32("%s.attention.head_count" % arch, head),
        kv_u32("%s.attention.head_count_kv" % arch, hkv),
        kv_u32("%s.attention.key_length" % arch, klen),
        kv_u32("%s.attention.value_length" % arch, vlen),
    ]


def moe_meta(
    arch: str = "qwen3moe",
    n_layers: int = 10,
    hybrid_gdn: bool = False,
    add_ple: bool = False,
    nextn: int = 0,
    hkv: int = 4,
    klen: int = 128,
    vlen: int = 128,
    name: str | None = None,
) -> list[bytes]:
    meta = [
        kv_str("general.architecture", arch),
        kv_str("general.name", name or ("Synthetic-MoE-%s" % arch)),
        kv_u32("%s.block_count" % arch, n_layers),
        kv_u32("%s.embedding_length" % arch, 4096),
        kv_u32("%s.attention.head_count" % arch, 32),
        kv_u32("%s.attention.head_count_kv" % arch, hkv),
        kv_u32("%s.attention.key_length" % arch, klen),
        kv_u32("%s.attention.value_length" % arch, vlen),
        kv_u32("%s.expert_count" % arch, 128),
        kv_u32("%s.expert_used_count" % arch, 8),
    ]
    if nextn > 0:
        meta.append(kv_u32("%s.nextn_predict_layers" % arch, nextn))
    if hybrid_gdn:
        meta += [
            kv_u32("%s.full_attention_interval" % arch, 4),
            kv_u32("%s.attention.sliding_window" % arch, 4096),
            kv_bool_array("%s.attention.sliding_window_pattern" % arch, [True, True, True, False]),
            kv_u32("%s.ssm.inner_size" % arch, 4096),
            kv_u32("%s.ssm.state_size" % arch, 128),
            kv_u32("%s.ssm.conv_kernel" % arch, 4),
            kv_u32("%s.ssm.group_count" % arch, 16),
        ]
    if add_ple:
        meta.append(kv_u32("%s.indexer.top_k" % arch, 2048))
    return meta


def make_dense_model(path: str, n_layers: int = 10, per_layer_rows: int = 262144, version: int = 3) -> None:
    meta = llama_meta("llama", n_layers=n_layers)
    tensors: list[tuple] = [("token_embd.weight", [4096, 524288], GGML_F16)]
    for i in range(n_layers):
        tensors.append(("blk.%d.ffn_down.weight" % i, [4096, per_layer_rows], GGML_F16))
    write_gguf(path, meta, tensors, version=version)


def make_small_dense_model(path: str, version: int = 3) -> None:
    meta = llama_meta("llama", n_layers=2, emb=256, head=8, hkv=4, klen=32, vlen=32)
    tensors = [
        ("token_embd.weight", [256, 64], GGML_F16),
        ("blk.0.ffn_down.weight", [256, 64], GGML_F16),
        ("blk.1.ffn_down.weight", [256, 64], GGML_F16),
    ]
    write_gguf(path, meta, tensors, version=version)


def make_moe_model(
    path: str,
    n_layers: int,
    exp_quant: int,
    arch: str = "qwen3moe",
    add_ple: bool = False,
    hybrid_gdn: bool = False,
    nextn: int = 0,
    version: int = 3,
) -> None:
    meta = moe_meta(arch=arch, n_layers=n_layers, hybrid_gdn=hybrid_gdn, add_ple=add_ple, nextn=nextn)
    tensors: list[tuple] = [("token_embd.weight", [4096, 524288], GGML_F16)]
    if add_ple:
        tensors.append(("per_layer_token_embd.weight", [4096, 1048576], GGML_F16))
    for i in range(n_layers):
        tensors.append(("blk.%d.ffn_gate_exps.weight" % i, [4096, 4096, 128], exp_quant))
        tensors.append(("blk.%d.ffn_up_exps.weight" % i, [4096, 4096, 128], exp_quant))
        tensors.append(("blk.%d.ffn_down_exps.weight" % i, [4096, 4096, 128], exp_quant))
    write_gguf(path, meta, tensors, version=version)


def make_split_moe(
    dirn: str,
    stem: str,
    write_shard2: bool = True,
    version: int = 3,
) -> tuple[str, str]:
    s1 = os.path.join(dirn, "%s-00001-of-00002.gguf" % stem)
    s2 = os.path.join(dirn, "%s-00002-of-00002.gguf" % stem)
    meta = moe_meta(arch="qwen3moe", n_layers=10, name="Synthetic-Split-MoE")
    t1: list[tuple] = [("token_embd.weight", [4096, 524288], GGML_F16)]
    t2: list[tuple] = []
    for i in range(5):
        t1.append(("blk.%d.ffn_gate_exps.weight" % i, [4096, 4096, 128], GGML_Q4_K))
        t1.append(("blk.%d.ffn_up_exps.weight" % i, [4096, 4096, 128], GGML_Q4_K))
        t1.append(("blk.%d.ffn_down_exps.weight" % i, [4096, 4096, 128], GGML_Q4_K))
    for i in range(5, 10):
        t2.append(("blk.%d.ffn_gate_exps.weight" % i, [4096, 4096, 128], GGML_Q4_K))
        t2.append(("blk.%d.ffn_up_exps.weight" % i, [4096, 4096, 128], GGML_Q4_K))
        t2.append(("blk.%d.ffn_down_exps.weight" % i, [4096, 4096, 128], GGML_Q4_K))
    total_tensors = len(t1) + len(t2)
    meta1 = meta + [
        kv_u32("split.count", 2),
        kv_u32("split.no", 0),
        kv_i32("split.tensors.count", total_tensors),
    ]
    meta2 = [
        kv_u32("split.count", 2),
        kv_u32("split.no", 1),
        kv_i32("split.tensors.count", total_tensors),
    ]
    write_gguf(s1, meta1, t1, version=version)
    if write_shard2:
        write_gguf(s2, meta2, t2, version=version)
    return s1, s2


def make_small_overflow_model(path: str) -> None:
    # 4 layers x 4 tensors x 225 MiB?  One Q4_K tensor per layer = 225 MiB, 4 layers = 900 MiB.
    meta = moe_meta(arch="qwen3moe", n_layers=4, hkv=1, klen=32, vlen=32, name="Synthetic-Small-900MiB")
    tensors = [
        ("blk.%d.ffn_gate_exps.weight" % i, [4096, 102400], GGML_Q4_K)
        for i in range(4)
    ]
    write_gguf(path, meta, tensors)


def make_boundary_q4k_model(path: str) -> None:
    # 1024 MiB dense + 4 layers x (2 x 7382.8 MiB) = 59062.5 MiB experts:
    # tensor-scratch projection overflows 62688 MiB, layer-scratch (62018-ish) fits.
    meta = moe_meta(arch="qwen3moe", n_layers=4, hkv=1, klen=32, vlen=32, name="Synthetic-Boundary")
    tensors: list[tuple] = [("token_embd.weight", [4096, 131072], GGML_F16)]
    for i in range(4):
        tensors.append(("blk.%d.ffn_gate_exps.weight" % i, [4096, 3360000], GGML_Q4_K))
        tensors.append(("blk.%d.ffn_down_exps.weight" % i, [4096, 3360000], GGML_Q4_K))
    write_gguf(path, meta, tensors)


def run_cli(args: list[str], expect_code: int | None = None, stdin_text: str | None = None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", TOOL] + args,
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
    )
    if expect_code is not None:
        check(
            proc.returncode == expect_code,
            "exit code for %s: got %d, expected %d (stderr=%s)"
            % (" ".join(args), proc.returncode, expect_code, proc.stderr.strip()[:300]),
        )
    return proc


def run_json(args: list[str], expect_code: int = 0, stdin_text: str | None = None):
    proc = run_cli(["--json"] + args, expect_code=expect_code, stdin_text=stdin_text)
    try:
        return proc, json.loads(proc.stdout)
    except Exception as exc:
        check(False, "invalid JSON for %s: %s\nstdout=%s" % (" ".join(args), exc, proc.stdout[:300]))
        return proc, {}


def make_model_dict(
    layers_mib: list[float],
    dense_mib: float = 1024.0,
    block_count: int = 4,
    nextn: int = 0,
    head_layer_mib: float | None = None,
    arch: str = "qwen3moe",
    hkv: int = 1,
    klen: int = 32,
    vlen: int = 32,
    sliding_window: int = 0,
    sliding_window_pattern=None,
    full_attention_interval: int = 0,
    ssm_inner: int = 0,
    ssm_state: int = 0,
    ssm_conv: int = 0,
    ssm_group: int = 0,
) -> dict:
    per = {str(i): int(round(v * 1048576)) for i, v in enumerate(layers_mib)}
    if head_layer_mib is not None:
        per[str(block_count - 1)] = int(round(head_layer_mib * 1048576))
    expert_bytes = sum(per.values())
    dense_bytes = int(round(dense_mib * 1048576))
    return {
        "path": "synthetic.gguf",
        "input_path": "synthetic.gguf",
        "shards": ["synthetic.gguf"],
        "shard_count": 1,
        "gguf_version": 3,
        "architecture": arch,
        "name": "synthetic",
        "is_moe": expert_bytes > 0 or arch == "qwen3moe",
        "block_count": block_count,
        "embedding_length": 1024,
        "head_count": 8,
        "head_count_kv": hkv,
        "head_count_kv_per_layer": None,
        "key_length": klen,
        "value_length": vlen,
        "sliding_window": sliding_window,
        "sliding_window_pattern": sliding_window_pattern,
        "full_attention_interval": full_attention_interval,
        "expert_count": 8 if expert_bytes > 0 else 0,
        "expert_used_count": 2 if expert_bytes > 0 else 0,
        "ssm_inner_size": ssm_inner,
        "ssm_state_size": ssm_state,
        "ssm_conv_kernel": ssm_conv,
        "ssm_group_count": ssm_group,
        "nextn_predict_layers": nextn,
        "compress_ratios": None,
        "indexer_top_k": 0,
        "tensor_count": len(per) + 1,
        "ple_bytes": 0,
        "expert_bytes": expert_bytes,
        "dense_and_emb_bytes": dense_bytes,
        "total_bytes": expert_bytes + dense_bytes,
        "per_layer_expert_bytes": per,
        "routed_quant_bytes": {"Q4_K": expert_bytes} if expert_bytes > 0 else {},
        "dominant_routed_quant": "Q4_K" if expert_bytes > 0 else None,
    }


def make_hw(
    os_name: str = "windows",
    gpus: list[dict] | None = None,
    ram_total: int = 131072,
    ram_avail: int = 98304,
    cores: int = 16,
    threads: int = 32,
    isa: str = "avx2_fma",
) -> dict:
    if gpus is None:
        gpus = [
            {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            {"index": 1, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
        ]
    return {
        "os": os_name,
        "cpu": {"physical_cores": cores, "logical_threads": threads, "isa": isa},
        "ram": {"total_mib": ram_total, "available_mib": ram_avail},
        "gpus": gpus,
    }


def run_all_tests(tmp: str) -> None:
    # Build synthetic fixtures (all positive fixtures carry complete aligned payloads)
    moe_fit = os.path.join(tmp, "moe-fit-q4k.gguf")
    make_moe_model(moe_fit, n_layers=10, exp_quant=GGML_Q4_K)

    moe_spill_q4k = os.path.join(tmp, "moe-spill-q4k.gguf")
    make_moe_model(moe_spill_q4k, n_layers=30, exp_quant=GGML_Q4_K)

    moe_spill_iq3s = os.path.join(tmp, "moe-spill-iq3s.gguf")
    make_moe_model(moe_spill_iq3s, n_layers=40, exp_quant=GGML_IQ3_S)

    moe_spill_q6k = os.path.join(tmp, "moe-spill-q6k.gguf")
    make_moe_model(moe_spill_q6k, n_layers=20, exp_quant=GGML_Q6_K)

    moe_hybrid = os.path.join(tmp, "moe-hybrid-gdn.gguf")
    make_moe_model(moe_hybrid, n_layers=12, exp_quant=GGML_Q4_K, hybrid_gdn=True)

    moe_ple = os.path.join(tmp, "qwen4exp-ple.gguf")
    make_moe_model(moe_ple, n_layers=10, exp_quant=GGML_Q4_K, arch="qwen4exp", add_ple=True)

    dense_oom = os.path.join(tmp, "dense-24g.gguf")
    make_dense_model(dense_oom, n_layers=10, per_layer_rows=262144)

    small_overflow = os.path.join(tmp, "small-overflow-900mib.gguf")
    make_small_overflow_model(small_overflow)

    boundary_q4k = os.path.join(tmp, "boundary-q4k.gguf")
    make_boundary_q4k_model(boundary_q4k)

    v2_model = os.path.join(tmp, "small-v2.gguf")
    make_small_dense_model(v2_model, version=2)
    v3_model = os.path.join(tmp, "small-v3.gguf")
    make_small_dense_model(v3_model, version=3)

    spaced_model = os.path.join(tmp, "my models dir", "spaced model.gguf")
    make_moe_model(spaced_model, n_layers=10, exp_quant=GGML_Q4_K)

    base_win_2x = [
        "--os", "windows",
        "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "131072", "--ram-avail-mib", "98304",
        "--cpu-cores", "16", "--cpu-threads", "32", "--cpu-isa", "avx2_fma",
    ]
    base_lin_2x = [
        "--os", "linux",
        "--gpu", "gfx1201:32624,gfx1201:32624",
        "--ram-mib", "131072", "--ram-avail-mib", "98304",
        "--cpu-cores", "16", "--cpu-threads", "32", "--cpu-isa", "avx2_fma",
    ]

    # ------------------------------------------------------------------
    # P1-1: GGUF structure, alignment, payload bounds and shard integrity
    # ------------------------------------------------------------------
    _, rep_v2 = run_json(["--model", v2_model, "--ctx", "4096", "--slots", "1"] + base_lin_2x)
    check(rep_v2.get("model", {}).get("gguf_version") == 2, "P1-1 complete v2 fixture parses")
    _, rep_v3 = run_json(["--model", v3_model, "--ctx", "4096", "--slots", "1"] + base_lin_2x)
    check(rep_v3.get("model", {}).get("gguf_version") == 3, "P1-1 complete v3 fixture parses")

    mini_meta = [
        kv_str("general.architecture", "llama"),
        kv_u32("llama.block_count", 1),
        kv_u32("llama.embedding_length", 32),
    ]
    mini_tensors = [("token_embd.weight", [32], GGML_F32)]

    for ver in (2, 3):
        hdr, data_start, total_padded, _info = build_gguf(mini_meta, mini_tensors, version=ver)
        trunc_path = os.path.join(tmp, "truncated-table-v%d.gguf" % ver)
        write_raw(trunc_path, hdr[: max(1, len(hdr) - 7)])
        _, rep_trunc = run_json(
            ["--model", trunc_path, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
            expect_code=3,
        )
        check(rep_trunc.get("verdict") == "UNKNOWN", "P1-1 v%d truncated tensor table -> UNKNOWN/3" % ver)

        nopayload = os.path.join(tmp, "no-payload-v%d.gguf" % ver)
        write_raw(nopayload, hdr)
        _, rep_np = run_json(
            ["--model", nopayload, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
            expect_code=3,
        )
        check(rep_np.get("verdict") == "UNKNOWN", "P1-1 v%d table without payload -> UNKNOWN/3" % ver)

        bad_off = os.path.join(tmp, "bad-offset-v%d.gguf" % ver)
        hdr_off, ds_off, _tp, _ = build_gguf(
            mini_meta, [("token_embd.weight", [32], GGML_F32, 1 << 20)], version=ver
        )
        write_raw(bad_off, hdr_off, size=ds_off + 128)
        _, rep_bo = run_json(
            ["--model", bad_off, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
            expect_code=3,
        )
        check(rep_bo.get("verdict") == "UNKNOWN", "P1-1 v%d illegal tensor offset -> UNKNOWN/3" % ver)

        gap_off = os.path.join(tmp, "nonzero-offset-v%d.gguf" % ver)
        hdr_gap, ds_gap, _tp2, _ = build_gguf(
            mini_meta, [("token_embd.weight", [32], GGML_F32, 32)], version=ver
        )
        write_raw(gap_off, hdr_gap, size=ds_gap + 32 + 128)
        _, rep_gap = run_json(
            ["--model", gap_off, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
            expect_code=3,
        )
        check(rep_gap.get("verdict") == "UNKNOWN", "P1-1 v%d non-contiguous offset -> UNKNOWN/3" % ver)

    dup_path = os.path.join(tmp, "duplicate-tensor.gguf")
    write_gguf(
        dup_path,
        mini_meta,
        [("token_embd.weight", [32], GGML_F32), ("token_embd.weight", [32], GGML_F32)],
    )
    _, rep_dup = run_json(
        ["--model", dup_path, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_dup.get("verdict") == "UNKNOWN", "P1-1 duplicate tensor name -> UNKNOWN/3")

    small_split_meta = llama_meta("llama", n_layers=2, emb=256, head=8, hkv=4, klen=32, vlen=32)
    split_t1 = [("token_embd.weight", [256, 64], GGML_F16)]
    split_t2 = [("blk.0.ffn_down.weight", [256, 64], GGML_F16)]

    def _write_split_case(
        sub: str,
        m1_extra: list[bytes],
        m2_extra: list[bytes],
        t1: list[tuple],
        t2: list[tuple],
    ) -> str:
        d = os.path.join(tmp, sub)
        os.makedirs(d, exist_ok=True)
        s1 = os.path.join(d, "case-00001-of-00002.gguf")
        s2 = os.path.join(d, "case-00002-of-00002.gguf")
        write_gguf(s1, small_split_meta + m1_extra, t1)
        write_gguf(s2, m2_extra, t2)
        return s1

    def _split_meta(count: int, no: int, tensors: int, omit_no: bool = False) -> list[bytes]:
        out = [kv_u32("split.count", count)]
        if not omit_no:
            out.append(kv_u32("split.no", no))
        out.append(kv_i32("split.tensors.count", tensors))
        return out

    case_bad_count = _write_split_case(
        "split-bad-count",
        _split_meta(3, 0, 2),
        _split_meta(3, 1, 2),
        split_t1,
        split_t2,
    )
    _, rep_sc = run_json(
        ["--model", case_bad_count, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_sc.get("verdict") == "UNKNOWN", "P1-1 split.count mismatch -> UNKNOWN/3")

    case_bad_no = _write_split_case(
        "split-bad-no", _split_meta(2, 0, 2), _split_meta(2, 0, 2), split_t1, split_t2
    )
    _, rep_sn = run_json(
        ["--model", case_bad_no, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_sn.get("verdict") == "UNKNOWN", "P1-1 split.no mismatch -> UNKNOWN/3")

    case_bad_tc = _write_split_case(
        "split-bad-tensors", _split_meta(2, 0, 3), _split_meta(2, 1, 3), split_t1, split_t2
    )
    _, rep_st = run_json(
        ["--model", case_bad_tc, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_st.get("verdict") == "UNKNOWN", "P1-1 split.tensors.count mismatch -> UNKNOWN/3")

    case_missing_no = _write_split_case(
        "split-missing-no",
        _split_meta(2, 0, 2),
        _split_meta(2, 1, 2, omit_no=True),
        split_t1,
        split_t2,
    )
    _, rep_sm = run_json(
        ["--model", case_missing_no, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_sm.get("verdict") == "UNKNOWN", "P1-1 missing split.no on shard 2 -> UNKNOWN/3")

    single_declared_split = os.path.join(tmp, "single-declares-split.gguf")
    write_gguf(
        single_declared_split,
        small_split_meta + _split_meta(2, 0, 2),
        split_t1,
    )
    _, rep_sds = run_json(
        ["--model", single_declared_split, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_sds.get("verdict") == "UNKNOWN", "P1-1 non-matching filename with split.count>1 -> UNKNOWN/3")

    dup_shard_t2 = [("token_embd.weight", [256, 64], GGML_F16)]
    case_dup_shard = _write_split_case(
        "split-dup-tensor",
        _split_meta(2, 0, 2),
        _split_meta(2, 1, 2),
        split_t1,
        dup_shard_t2,
    )
    _, rep_sd = run_json(
        ["--model", case_dup_shard, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_sd.get("verdict") == "UNKNOWN", "P1-1 duplicate tensor across shards -> UNKNOWN/3")

    bad_gguf = os.path.join(tmp, "corrupt.gguf")
    write_raw(bad_gguf, b"NOT_A_GGUF_FILE_12345678901234567890")
    _, rep_bad = run_json(
        ["--model", bad_gguf, "--ctx", "8192", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_bad.get("verdict") == "UNKNOWN", "P1-1 corrupt magic -> UNKNOWN")

    inc_s1, _inc_s2 = make_split_moe(tmp, "incomplete-moe", write_shard2=False)
    _, rep_inc = run_json(
        ["--model", inc_s1, "--ctx", "8192", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_inc.get("verdict") == "UNKNOWN", "P1-1 incomplete split shard -> UNKNOWN")

    raw_unknown = bytearray()
    unknown_meta = [
        kv_str("general.architecture", "llama"),
        kv_u32("llama.block_count", 2),
        kv_u32("llama.embedding_length", 1024),
    ]
    raw_unknown += b"GGUF" + struct.pack("<IQQ", 3, 1, len(unknown_meta))
    for kv in unknown_meta:
        raw_unknown += kv
    raw_unknown += _gstr("token_embd.weight")
    raw_unknown += struct.pack("<I", 2)
    raw_unknown += struct.pack("<QQ", 1024, 1024)
    raw_unknown += struct.pack("<IQ", 999, 0)
    unk_q = os.path.join(tmp, "unknown-quant.gguf")
    write_raw(unk_q, bytes(raw_unknown))
    _, rep_unkq = run_json(
        ["--model", unk_q, "--ctx", "4096", "--slots", "1"] + base_lin_2x,
        expect_code=3,
    )
    check(rep_unkq.get("verdict") == "UNKNOWN", "P1-1 unknown ggml_type -> UNKNOWN exit 3")

    # ------------------------------------------------------------------
    # P1-2: primary shard -m, real attachment flags, llama-bench surface
    # ------------------------------------------------------------------
    split_s1, split_s2 = make_split_moe(tmp, "complete-moe", write_shard2=True)
    _, rep_split = run_json(
        ["--model", split_s2, "--ctx", "8192", "--slots", "1"] + base_lin_2x
    )
    check(rep_split["model"]["shard_count"] == 2, "P1-2 split from shard 2 expands to 2 shards")
    check(rep_split["model"]["path"] == split_s1, "P1-2 model.path canonicalizes to shard 1")
    check(rep_split["resolved_config"]["model_path"] == split_s1, "P1-2 resolved_config.model_path is shard 1")
    check(rep_split["argv"][rep_split["argv"].index("-m") + 1] == split_s1,
          "P1-2 argv -m is shard 1 when given shard 2")

    for tgt in ("server", "cli", "bench"):
        _, rep_t = run_json([
            "--model", split_s2, "--ctx", "8192", "--slots", "1", "--target", tgt,
        ] + base_lin_2x)
        check(rep_t["argv"][rep_t["argv"].index("-m") + 1] == split_s1,
              "P1-2 target=%s argv -m is shard 1" % tgt)

    # Attachment CLI flags for server/cli
    _, rep_mtp = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--mtp", "/models/mtp-head.gguf",
    ] + base_win_2x)
    av = rep_mtp["argv"]
    check("--mtp" not in av and "--dflash2" not in av, "P1-2 no bogus --mtp/--dflash2 flags")
    check("--spec-draft-model" in av and "/models/mtp-head.gguf" in av,
          "P1-2 MTP emits --spec-draft-model PATH")
    check(av[av.index("--spec-type") + 1] == "draft-mtp", "P1-2 MTP emits --spec-type draft-mtp")
    check(rep_mtp["budget"]["mtp_overhead_mib"] == 1024.0, "P1-2 MTP overhead accounted")

    _, rep_df2 = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--dflash2", "/models/dflash2.gguf",
    ] + base_win_2x)
    av = rep_df2["argv"]
    check("--mtp" not in av and "--dflash2" not in av, "P1-2 DFlash2 emits no bogus flags")
    check("--spec-draft-model" in av and "/models/dflash2.gguf" in av,
          "P1-2 DFlash2 emits --spec-draft-model PATH")
    check(av[av.index("--spec-type") + 1] == "draft-dflash2",
          "P1-2 DFlash2 emits --spec-type draft-dflash2")
    check(rep_df2["budget"]["dflash2_overhead_mib"] == 512.0, "P1-2 DFlash2 overhead accounted")

    proc_both = run_cli([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--mtp", "/models/mtp.gguf", "--dflash2", "/models/dflash2.gguf",
    ] + base_win_2x, expect_code=2)
    check("Traceback" not in proc_both.stderr, "P1-2 mtp+dflash2 conflict exits 2 without traceback")

    _, rep_mm = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1",
        "--mmproj", "/models/mmproj.gguf",
    ] + base_win_2x)
    av = rep_mm["argv"]
    check("--mmproj" in av and "/models/mmproj.gguf" in av, "P1-2 mmproj emits --mmproj PATH")
    check("--mmproj-host-weights" in av, "P1-2 tight VRAM emits --mmproj-host-weights")
    check(rep_mm["budget"]["mmproj_overhead_mib"] == 320.0, "P1-2 mmproj reserve accounted")

    # llama-bench strictly uses only flags supported by tools/llama-bench/llama-bench.cpp
    _, rep_bench = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1", "--target", "bench",
    ] + base_win_2x)
    av = rep_bench["argv"]
    bench_forbidden = (
        "-cmoe", "--moe-cache-mib", "-lme", "--host", "--port", "-np", "-c",
        "--kv-unified", "--mmproj", "--mmproj-host-weights", "--spec-draft-model",
        "--spec-type", "-ctxcp", "--mtp", "--dflash2", "-md",
    )
    for bad in bench_forbidden:
        check(bad not in av, "P1-2 bench argv omits unsupported %s" % bad)
    for need in ("-ncmoe", "-fa", "-ctk", "-ctv", "-b", "-ub", "-t", "-p", "-n", "-ngl", "-sm"):
        check(need in av, "P1-2 bench argv includes supported %s" % need)
    check(rep_bench["env"].get("MOE_EXPERT_CACHE_MIB_TOTAL") ==
          str(rep_bench["resolved_config"]["moe_cache_mib"]),
          "P1-2 bench cache budget via MOE_EXPERT_CACHE_MIB_TOTAL env")
    check(rep_bench["env"].get("MOE_HOST_POOL_MIB") ==
          str(int(rep_bench["resolved_config"]["lme_gib"]) * 1024),
          "P1-2 bench host cap via MOE_HOST_POOL_MIB env")
    allowed_bench_flags = {
        "-m", "-ngl", "-fa", "-sm", "-ts", "-ncmoe", "-ctk", "-ctv",
        "-b", "-ub", "-t", "-p", "-n", "-d", "--lazy-mode", "-lzm",
    }
    bad_flags = [tok for tok in av if tok.startswith("-") and tok not in allowed_bench_flags]
    check(not bad_flags, "P1-2 bench argv uses only llama-bench flags (extra=%s)" % bad_flags)

    # Bench with tight RAM -> ncmoe path, still no unsupported flags
    tight_win = [
        "--os", "windows",
        "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536", "--ram-avail-mib", "16384",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ]
    _, rep_bench_tight = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1", "--target", "bench",
    ] + tight_win)
    check(rep_bench_tight["verdict"] == "OOM_RISK"
          and rep_bench_tight["budget"]["fit_mode"] == "oom_risk"
          and rep_bench_tight["budget"]["host_ram_overflow"] is True
          and "-cmoe" not in rep_bench_tight["argv"]
          and "-ncmoe" not in rep_bench_tight["argv"]
          and CO.verify_invariants(rep_bench_tight) == [],
          "P1-2 tight-RAM bench (avail 16 GiB) degrades cleanly to OOM_RISK")
    # Bench with RAM that fits tail -ncmoe (not -cmoe + 4096 headroom) emits -ncmoe only
    m_bench_nc = make_model_dict([30000, 30000, 500, 500], dense_mib=1024.0)
    hw_bench_nc = make_hw("linux", ram_total=65536, ram_avail=32768)
    rep_bench_nc = CO.recommend_config(m_bench_nc, hw_bench_nc, {"ctx": 32768, "slots": 1, "target": "bench"})
    av = rep_bench_nc["argv"]
    check(rep_bench_nc["resolved_config"]["moe_offload_mode"] in ("cmoe", "ncmoe"),
          "P1-2 RAM-fitting bench selects safe MoE offload (cmoe/ncmoe)")
    check(("-ncmoe" in av or rep_bench_nc["resolved_config"]["moe_offload_mode"] == "cmoe")
          and "-cmoe" not in av and "--moe-cache-mib" not in av,
          "P1-2 RAM-fitting bench emits -ncmoe only")
    check(CO.verify_invariants(rep_bench_nc) == [],
          "P1-2 RAM-fitting bench satisfies invariants")
    bad_flags = [tok for tok in av if tok.startswith("-") and tok not in allowed_bench_flags]
    check(not bad_flags, "P1-2 tight bench flags whitelist (extra=%s)" % bad_flags)

    # Bench ignores server/cli-only attachments with explicit warnings
    _, rep_bench_att = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1", "--target", "bench",
        "--mmproj", "/models/mmproj.gguf", "--mtp", "/models/mtp.gguf",
        "--dflash2", "/models/dflash2.gguf",
    ] + base_win_2x)
    av = rep_bench_att["argv"]
    check(not any(f in av for f in ("--mmproj", "--spec-draft-model", "--spec-type")),
          "P1-2 bench does not emit attachment flags")
    check(rep_bench_att["budget"]["mmproj_overhead_mib"] == 0.0
          and rep_bench_att["budget"]["mtp_overhead_mib"] == 0.0
          and rep_bench_att["budget"]["dflash2_overhead_mib"] == 0.0,
          "P1-2 bench excludes inapplicable attachment overhead")
    check(sum(1 for w in rep_bench_att["warnings"] if "llama-bench" in w) >= 3,
          "P1-2 bench warns that attachments are unsupported")

    # Bench heterogeneous -ts uses '/' inside a group, never ','
    _, rep_bench_het = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1", "--target", "bench",
        "--os", "windows", "--gpu", "gfx1201:32624", "--gpu", "gfx1201:16312",
        "--ram-mib", "131072", "--ram-avail-mib", "98304",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    av = rep_bench_het["argv"]
    check("-ts" in av, "P1-2 bench heterogeneous emits -ts")
    if "-ts" in av:
        ts_val = av[av.index("-ts") + 1]
        check("/" in ts_val and "," not in ts_val,
              "P1-2 bench -ts uses '/' group separator, got %r" % ts_val)

    # ------------------------------------------------------------------
    # P1-3: exact -ncmoe tail placement by real layer bytes
    # ------------------------------------------------------------------
    def _static_cache_check(rep: dict, label: str) -> tuple[float, float, float]:
        budget = rep["budget"]
        rc = rep["resolved_config"]
        model_d = rep["model"]
        fixed = (
            budget["dense_mib"] + budget["kv_cache_mib"] + budget["recurrent_state_mib"]
            + budget["compute_scratch_mib"] + budget["mmproj_overhead_mib"]
            + budget["mtp_overhead_mib"] + budget["dflash2_overhead_mib"]
        )
        free_exp = max(0.0, budget["usable_vram_mib"] - fixed)
        expert_mib = budget["expert_mib"]
        layers = {int(k): v / 1048576.0 for k, v in model_d["per_layer_expert_bytes"].items()}
        trunk = CO._trunk_layer_count(model_d)
        if rc["moe_offload_mode"] == "ncmoe":
            n_cpu = int(rc["n_cpu_moe"] or 0)
            hosted = sum(layers.get(l, 0.0) for l in range(max(0, trunk - n_cpu), trunk))
        else:
            hosted = sum(layers.get(l, 0.0) for l in range(0, trunk))
        static = max(0.0, expert_mib - hosted)
        cache = float(rc["moe_cache_mib"] or 0)
        check(static + cache <= free_exp * 0.90 + 1.0,
              "%s static %.1f + cache %.1f <= 90%% free %.1f" % (label, static, cache, free_exp))
        check(CO.verify_invariants(rep) == [], "%s verifies invariants" % label)
        return static, cache, free_exp

    hw_p13_tiny = make_hw("windows", ram_total=65536, ram_avail=8192)
    hw_p13 = make_hw("windows", ram_total=131072, ram_avail=98304)
    # Insufficient RAM (8192 MiB) MUST degrade to OOM_RISK instead of bypassing -cmoe RAM gate
    m_skew = make_model_dict([77000, 1000, 1000, 1000], dense_mib=1024.0)
    rep_skew_oom = CO.recommend_config(m_skew, hw_p13_tiny, {"ctx": 32768, "slots": 1})
    check(rep_skew_oom["verdict"] == "OOM_RISK"
          and rep_skew_oom["budget"]["fit_mode"] == "oom_risk"
          and rep_skew_oom["budget"]["host_ram_overflow"] is True
          and rep_skew_oom["resolved_config"]["moe_offload_mode"] == "none"
          and CO.verify_invariants(rep_skew_oom) == [],
          "P1-3 skew model with 8 GiB avail RAM degrades to OOM_RISK (no RAM gate bypass)")
    # With sufficient RAM, 2x32 GiB -sm layer selects balanced cmoe within GPU 0 budget
    rep_skew = CO.recommend_config(m_skew, hw_p13, {"ctx": 32768, "slots": 1})
    check(rep_skew["budget"]["fit_mode"] == "moe_spill", "P1-3 skew model moe_spill")
    check(rep_skew["resolved_config"]["moe_offload_mode"] == "cmoe",
          "P1-3 skew model selects balanced cmoe on 2x32 -sm layer (no GPU 0 overload)")
    st_skew, ca_skew, free_skew = _static_cache_check(rep_skew, "P1-3 skew")
    check(abs(free_skew - 59863.5) < 0.2, "P1-3 free_for_experts ~59863.5, got %.1f" % free_skew)
    check(st_skew == 0.0, "P1-3 skew static resident is 0 (all trunk layers hosted)")
    check(ca_skew <= 28000.0, "P1-3 skew cache capped per GPU 0 share (<= 28000), got %.1f" % ca_skew)

    # Linux -sm tensor keeps exact tail-placement -ncmoe prefix sum accumulation when RAM fits -ncmoe
    hw_p13_lin_tiny = make_hw("linux", ram_total=65536, ram_avail=8192)
    hw_p13_lin = make_hw("linux", ram_total=131072, ram_avail=12000)
    m_avg = make_model_dict([30000, 30000, 500, 500], dense_mib=1024.0)
    rep_avg_win_oom = CO.recommend_config(m_avg, hw_p13_tiny, {"ctx": 32768, "slots": 1})
    check(rep_avg_win_oom["verdict"] == "OOM_RISK"
          and rep_avg_win_oom["budget"]["host_ram_overflow"] is True
          and CO.verify_invariants(rep_avg_win_oom) == [],
          "P1-3 [30000,30000,500,500] with 8 GiB avail RAM degrades to OOM_RISK")
    rep_avg_win = CO.recommend_config(m_avg, hw_p13, {"ctx": 32768, "slots": 1})
    check(rep_avg_win["resolved_config"]["moe_offload_mode"] == "cmoe",
          "P1-3 [30000,30000,500,500] on 2x32 -sm layer selects cmoe when RAM fits")
    _static_cache_check(rep_avg_win, "P1-3 uneven win safe")
    rep_avg = CO.recommend_config(m_avg, hw_p13_lin, {"ctx": 32768, "slots": 1})
    check(rep_avg["resolved_config"]["moe_offload_mode"] == "ncmoe"
          and rep_avg["resolved_config"]["n_cpu_moe"] == 3,
          "P1-3 uneven layers on Linux -sm tensor use exact prefix sum -> ncmoe 3, got %s"
          % rep_avg["resolved_config"]["n_cpu_moe"])
    st_avg, _c2, _f2 = _static_cache_check(rep_avg, "P1-3 uneven linux")
    check(abs(st_avg - 30000.0) < 0.1, "P1-3 uneven linux static resident is 30000 MiB, got %.1f" % st_avg)
    rep_avg_lin_oom = CO.recommend_config(m_avg, hw_p13_lin_tiny, {"ctx": 32768, "slots": 1})
    check(rep_avg_lin_oom["verdict"] == "OOM_RISK" and CO.verify_invariants(rep_avg_lin_oom) == [],
          "P1-3 uneven layers on Linux with 8 GiB avail RAM degrades to OOM_RISK")

    m_tail = make_model_dict(
        [70000, 1000, 0, 1000, 1000],
        dense_mib=1024.0,
        block_count=6,
        nextn=1,
        head_layer_mib=6000,
    )
    rep_tail = CO.recommend_config(m_tail, hw_p13, {"ctx": 32768, "slots": 1})
    check(rep_tail["resolved_config"]["moe_offload_mode"] == "cmoe",
          "P1-3 tail MTP model uses balanced cmoe on 2x32 -sm layer when RAM fits")
    st_tail, _c3, _f3 = _static_cache_check(rep_tail, "P1-3 nextn head")
    check(st_tail >= 6000.0 - 0.1,
          "P1-3 nextn/MTP head experts stay resident (static %.1f >= 6000)" % st_tail)

    m_noexp_tail = make_model_dict([77000, 1000, 1000, 0], dense_mib=1024.0)
    rep_noexp_tail = CO.recommend_config(m_noexp_tail, hw_p13, {"ctx": 32768, "slots": 1})
    check(rep_noexp_tail["resolved_config"]["moe_offload_mode"] == "cmoe",
          "P1-3 tail layer without experts uses balanced cmoe on 2x32 -sm layer when RAM fits")
    _static_cache_check(rep_noexp_tail, "P1-3 no-expert tail")
    rep_noexp_lin = CO.recommend_config(
        m_noexp_tail, make_hw("linux", ram_total=131072, ram_avail=30000), {"ctx": 32768, "slots": 1}
    )
    check(rep_noexp_lin["resolved_config"]["n_cpu_moe"] == 4,
          "P1-3 tail layer without experts still counted in Linux -ncmoe N")
    _static_cache_check(rep_noexp_lin, "P1-3 no-expert tail linux")

    # ------------------------------------------------------------------
    # P2-2: tensor scratch overflow vs layer scratch fit consistency
    # ------------------------------------------------------------------
    boundary_args = [
        "--os", "windows",
        "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536", "--ram-avail-mib", "48000",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ]
    proc_b = run_cli([
        "--json", "--model", boundary_q4k, "--ctx", "32768", "--slots", "1",
    ] + boundary_args, expect_code=0)
    check("INVARIANT VIOLATION" not in proc_b.stderr,
          "P2-2 boundary model produces no invariant violation (stderr=%s)" % proc_b.stderr.strip()[:200])
    rep_boundary = json.loads(proc_b.stdout) if proc_b.stdout.strip().startswith("{") else {}
    check(rep_boundary.get("budget", {}).get("fit_mode") == "moe_spill",
          "P2-2 boundary model resolves moe_spill, got %s"
          % rep_boundary.get("budget", {}).get("fit_mode"))
    check(rep_boundary.get("resolved_config", {}).get("split_mode") == "layer",
          "P2-2 boundary model resolves -sm layer, got %s"
          % rep_boundary.get("resolved_config", {}).get("split_mode"))
    check(abs(rep_boundary.get("budget", {}).get("estimated_total_mib", 0.0) - 61887.0) < 1.0,
          "P2-2 layer-scratch estimate ~61887 MiB, got %s"
          % rep_boundary.get("budget", {}).get("estimated_total_mib"))
    usable_b = rep_boundary.get("budget", {}).get("usable_vram_mib", 0.0)
    est_b = rep_boundary.get("budget", {}).get("estimated_total_mib", 0.0)
    check(est_b <= usable_b and est_b + 1792.0 > usable_b,
          "P2-2 fixture lies in the layer-fits/tensor-overflows scratch band")

    # ------------------------------------------------------------------
    # P2-5: small host spill must not round -lme up past the spill cap
    # ------------------------------------------------------------------
    _, rep_small_lin = run_json([
        "--model", small_overflow, "--ctx", "32768", "--slots", "1", "--kv-quant", "q8_0",
        "--os", "linux", "--gpu", "gfx1201:3072",
        "--ram-mib", "65536", "--ram-avail-mib", "48000",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_small_lin["budget"]["fit_mode"] == "moe_spill", "P2-5 Linux small spill moe_spill")
    check(rep_small_lin["resolved_config"]["moe_offload_mode"] == "cmoe",
          "P2-5 Linux small spill selects cmoe")
    check(rep_small_lin["resolved_config"]["moe_cache_mib"] == 683,
          "P2-5 Linux small spill cache 683 MiB, got %s"
          % rep_small_lin["resolved_config"]["moe_cache_mib"])
    check(rep_small_lin["budget"]["estimated_host_spill_mib"] == 217.0,
          "P2-5 Linux small spill 217 MiB, got %s"
          % rep_small_lin["budget"]["estimated_host_spill_mib"])
    check(rep_small_lin["resolved_config"]["lme_gib"] is None
          and rep_small_lin["resolved_config"]["lme_mode"] == "off",
          "P2-5 Linux small spill omits -lme")
    check("-lme" not in rep_small_lin["argv"], "P2-5 Linux argv has no -lme")
    check(any(d["flag"] == "-lme" and "1024" in d["reason"]
              for d in rep_small_lin["decisions"]),
          "P2-5 Linux decision explains <1024 MiB omission")

    _, rep_small_win = run_json([
        "--model", small_overflow, "--ctx", "32768", "--slots", "1", "--kv-quant", "q8_0",
        "--os", "windows", "--gpu", "gfx1201:3072",
        "--ram-mib", "65536", "--ram-avail-mib", "48000",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_small_win["resolved_config"]["lme_gib"] is None
          and rep_small_win["resolved_config"]["lme_mode"] == "off",
          "P2-5 Windows small spill omits -lme")
    check("-lme" not in rep_small_win["argv"], "P2-5 Windows argv has no -lme")
    check(rep_small_win["budget"]["estimated_host_spill_mib"] < 1024.0,
          "P2-5 Windows small spill estimate < 1024 MiB")

    # ------------------------------------------------------------------
    # P1-4: CMD %VAR% / !VAR! / quote / newline literal safety
    # ------------------------------------------------------------------
    _, rep_spaced = run_json([
        "--model", os.path.join(tmp, "my models dir", "spaced model.gguf"),
        "--ctx", "16384", "--slots", "1",
    ] + base_win_2x)
    check('"' in rep_spaced["commands"]["cmd"] and "spaced model.gguf" in rep_spaced["commands"]["cmd"],
          "P1-4 CMD quotes normal spaced path")

    pct_model = os.path.join(tmp, "dir %OS% !OS!", "model %OS%.gguf")
    make_small_dense_model(pct_model)
    _, rep_pct = run_json([
        "--model", pct_model, "--ctx", "4096", "--slots", "1",
    ] + base_lin_2x)
    check(rep_pct["commands"]["cmd"] == "",
          "P1-4 CMD command blanked for %OS% / !OS! model path")
    check(any("CMD command omitted" in w and "pwsh" in w for w in rep_pct["warnings"]),
          "P1-4 warning recommends pwsh for unsafe CMD path")
    check(pct_model in rep_pct["argv"], "P1-4 argv still carries literal model path")
    check("model %OS%.gguf" in rep_pct["commands"]["pwsh"],
          "P1-4 pwsh command preserves literal %OS% path")

    unsafe_dir = 'C:/Model Dir/100%OS%/!OS!/"quoted"/line\nbreak'
    _, rep_hd = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1",
        "--heatmap-dir", unsafe_dir,
    ] + base_win_2x)
    check(rep_hd["commands"]["cmd"] == "",
          "P1-4 CMD blanked for unsafe MOE_EXPERT_HEATMAP_DIR value")
    check(rep_hd["env"].get("MOE_EXPERT_HEATMAP_DIR") == unsafe_dir,
          "P1-4 env keeps exact literal heatmap dir")
    check(any("CMD command omitted" in w for w in rep_hd["warnings"]),
          "P1-4 unsafe env value emits warning")

    cmds_safe, prob_safe = CO._build_shell_commands(
        {}, ["llama-server.exe", "-m", r"C:\Program Files (x86)\my model.gguf"]
    )
    check(prob_safe is None and '"C:\\Program Files (x86)\\my model.gguf"' in cmds_safe["cmd"],
          "P1-4 CMD safely quotes path with spaces/parentheses")
    cmds_tail, prob_tail = CO._build_shell_commands(
        {}, ["llama-server.exe", "-m", "C:\\dir with space\\"]
    )
    check(prob_tail is None and '"C:\\dir with space\\\\"' in cmds_tail["cmd"],
          "P1-4 CMD doubles trailing backslashes before closing quote")
    for bad_val in ("foo%OS%.gguf", "foo!OS!.gguf", 'foo"bar.gguf', "foo\nbar.gguf", "foo\rbar.gguf"):
        cmds_bad, prob_bad = CO._build_shell_commands({}, ["llama-server.exe", "-m", bad_val])
        check(prob_bad is not None and cmds_bad["cmd"] == "",
              "P1-4 CMD refuses unsafe argv %r" % bad_val)
    cmds_envbad, prob_envbad = CO._build_shell_commands(
        {"MOE_EXPERT_HEATMAP_DIR": "a%OS%b"}, ["llama-server.exe"]
    )
    check(prob_envbad is not None and cmds_envbad["cmd"] == "",
          "P1-4 CMD refuses unsafe env value")
    cmds_envquote, prob_envquote = CO._build_shell_commands(
        {"MOE_EXPERT_HEATMAP_DIR": 'a"b'}, ["llama-server.exe"]
    )
    check(prob_envquote is not None and cmds_envquote["cmd"] == "",
          "P1-4 CMD refuses env value containing double quote")

    # ------------------------------------------------------------------
    # P2-1: unknown RAM availability vs explicit zero vs explicit --ram-mib
    # ------------------------------------------------------------------
    _, rep_ram75 = run_json([
        "--model", v3_model, "--ctx", "4096", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_ram75["budget"]["host_ram_available_mib"] == 49152.0,
          "P2-1 explicit --ram-mib without --ram-avail-mib uses 75% (49152)")

    _, rep_ram0 = run_json([
        "--model", v3_model, "--ctx", "4096", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536", "--ram-avail-mib", "0",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_ram0["budget"]["host_ram_available_mib"] == 0.0,
          "P2-1 explicit --ram-avail-mib 0 is preserved (not backfilled to 75%)")

    hw_zero_path = os.path.join(tmp, "hw-zero-avail.json")
    with open(hw_zero_path, "w", encoding="utf-8") as fh:
        json.dump({
            "os": "linux",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 65536, "available_mib": 0},
            "gpus": [{"arch": "gfx1201", "vram_mib": 32624, "uma": False}],
        }, fh)
    _, rep_hw0 = run_json([
        "--model", v3_model, "--ctx", "4096", "--slots", "1",
        "--hw-json", hw_zero_path,
    ])
    check(rep_hw0["budget"]["host_ram_available_mib"] == 0.0,
          "P2-1 hw-json available_mib 0 preserved")

    hw_missing_avail = os.path.join(tmp, "hw-missing-avail.json")
    with open(hw_missing_avail, "w", encoding="utf-8") as fh:
        json.dump({
            "os": "linux",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 65536},
            "gpus": [{"arch": "gfx1201", "vram_mib": 32624, "uma": False}],
        }, fh)
    _, rep_hwmiss = run_json([
        "--model", v3_model, "--ctx", "4096", "--slots", "1",
        "--hw-json", hw_missing_avail,
    ], expect_code=3)
    check(rep_hwmiss.get("verdict") == "UNKNOWN",
          "P2-1 hw-json missing available_mib -> UNKNOWN/3 (no 75% guess)")

    hw_partial = os.path.join(tmp, "hw-partial-no-ram.json")
    with open(hw_partial, "w", encoding="utf-8") as fh:
        json.dump({
            "os": "linux",
            "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
            "gpus": [{"arch": "gfx1201", "vram_mib": 32624, "uma": False}],
        }, fh)
    orig_win_ram = CP._detect_windows_ram
    orig_lin_ram = CP._detect_linux_ram
    try:
        CP._detect_windows_ram = lambda: {"total_mib": 65536, "available_mib": None}
        CP._detect_linux_ram = lambda: {"total_mib": 65536, "available_mib": None}
        probe_raised = False
        probe_msg = ""
        try:
            CP.detect_hardware(hw_json_path=hw_partial)
        except CP.OracleUnknownError as exc:
            probe_raised = True
            probe_msg = str(exc)
        check(probe_raised and "available" in probe_msg.lower(),
              "P2-1 OS probe missing MemAvailable -> UNKNOWN")
    finally:
        CP._detect_windows_ram = orig_win_ram
        CP._detect_linux_ram = orig_lin_ram

    # ------------------------------------------------------------------
    # P2-3: unequal VRAM / arch heterogeneity and mixed UMA cap
    # ------------------------------------------------------------------
    _, rep_het_vram = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--os", "windows", "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32000",
        "--ram-mib", "131072", "--ram-avail-mib", "98304",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_het_vram["resolved_config"]["tensor_split"] is not None,
          "P2-3 unequal same-arch VRAM counts as heterogeneous (emits -ts)")
    check("-ts" in rep_het_vram["argv"], "P2-3 unequal same-arch emits -ts in argv")
    check(any("Heterogeneous" in w and "A/B" in w for w in rep_het_vram["warnings"]),
          "P2-3 unequal same-arch emits A/B warning")

    _, rep_het_arch = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1201:32624", "--gpu", "gfx1100:32624",
        "--ram-mib", "131072", "--ram-avail-mib", "98304",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_het_arch["resolved_config"]["tensor_split"] == "1,1",
          "P2-3 different arch with equal VRAM is heterogeneous (-ts 1,1)")
    check(any("Heterogeneous" in w for w in rep_het_arch["warnings"]),
          "P2-3 different arch emits heterogeneity warning")

    _, rep_hom = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
    ] + base_win_2x)
    check(rep_hom["resolved_config"]["tensor_split"] is None,
          "P2-3 equal arch + equal VRAM remains homogeneous (no -ts)")
    check("-ts" not in rep_hom["argv"], "P2-3 homogeneous no -ts in argv")

    _, rep_mixed_uma = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--os", "windows", "--gpu", "gfx1201:32624", "--gpu", "gfx1151:98304:uma",
        "--ram-mib", "65536", "--ram-avail-mib", "48000",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    expected_mixed_total = 32624.0 + min(98304.0, 0.80 * 65536.0)
    check(abs(rep_mixed_uma["budget"]["total_vram_mib"] - expected_mixed_total) < 0.2,
          "P2-3 mixed dGPU+UMA caps UMA at min(vram,0.80*RAM)=%.1f, got %.1f"
          % (expected_mixed_total, rep_mixed_uma["budget"]["total_vram_mib"]))
    check(rep_mixed_uma["budget"]["total_vram_mib"] < 130928.0,
          "P2-3 mixed UMA does not sum nominal VRAM")
    check(any("UMA" in w and "0.80" in w for w in rep_mixed_uma["warnings"]),
          "P2-3 mixed UMA warning documents per-card cap")
    check(rep_mixed_uma["resolved_config"]["tensor_split"] is not None,
          "P2-3 mixed dGPU+UMA emits proportional -ts")

    # ------------------------------------------------------------------
    # P2-4: SWA conservative fallback and GDN ssm.group_count conv channels
    # ------------------------------------------------------------------
    hybrid_parsed = CP.parse_gguf_model(moe_hybrid)
    check(hybrid_parsed.get("ssm_group_count") == 16, "P2-4 parser reads ssm.group_count")
    rec_mib = CO._compute_recurrent_state_mib(hybrid_parsed, 9, 1)
    expected_rec = 9 * (4096 * 128 * 4 + 3 * (4096 + 2 * 16 * 128) * 4) / 1048576.0
    check(abs(rec_mib - expected_rec) < 1e-6,
          "P2-4 GDN conv state counts 2*ssm_n_group*ssm_d_state channels (%.4f vs %.4f)"
          % (rec_mib, expected_rec))
    check(abs(expected_rec - 18.84375) < 1e-6, "P2-4 expected GDN recurrent 18.84375 MiB")

    hw_one_gpu = make_hw(
        "linux",
        gpus=[{"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"}],
        ram_total=131072,
        ram_avail=98304,
    )
    m_swa = make_model_dict(
        [0.0] * 10,
        dense_mib=1.0,
        block_count=10,
        arch="llama",
        hkv=8,
        klen=128,
        vlen=128,
        sliding_window=4096,
        sliding_window_pattern=None,
    )
    rep_swa = CO.recommend_config(m_swa, hw_one_gpu, {"ctx": 32768, "slots": 1, "kv_quant": "q8_0"})
    check(abs(rep_swa["budget"]["kv_cache_mib"] - 680.0) < 0.1,
          "P2-4 SWA without pattern/arch conservatively uses full ctx (680.0 MiB), got %.1f"
          % rep_swa["budget"]["kv_cache_mib"])
    check(any("SWA" in w and ("conservatively" in w or "budget.py" in w)
              for w in rep_swa["warnings"]),
          "P2-4 SWA fallback warning mentions conservative full-context sizing")

    rep_swa_off = CO.recommend_config(
        m_swa, hw_one_gpu, {"ctx": 32768, "slots": 4, "kv_quant": "q8_0", "kv_unified": "off"}
    )
    rep_swa_on = CO.recommend_config(
        m_swa, hw_one_gpu, {"ctx": 32768, "slots": 4, "kv_quant": "q8_0", "kv_unified": "on"}
    )
    check(abs(rep_swa_off["budget"]["kv_cache_mib"] - 2720.0) < 0.2,
          "P2-4 unified off multiplies full-length SWA KV by slots (2720.0)")
    check(abs(rep_swa_on["budget"]["kv_cache_mib"] - 680.0) < 0.1,
          "P2-4 unified on keeps single-pool SWA KV (680.0)")
    check(any("unified-pool" in w for w in rep_swa_off["warnings"]),
          "P2-4 reports SWA estimate precision (n_ubatch/alignment/unified pool)")

    m_muse = make_model_dict(
        [0.0] * 8,
        dense_mib=1.0,
        block_count=8,
        arch="muse-glimmer",
        hkv=1,
        klen=32,
        vlen=32,
        sliding_window=4096,
        sliding_window_pattern=None,
    )
    rep_muse = CO.recommend_config(m_muse, hw_one_gpu, {"ctx": 32768, "slots": 1, "kv_quant": "q8_0"})
    expected_tokens = 6 * 4096 + 2 * 32768
    expected_muse_kv = expected_tokens * 68 / 1048576.0
    check(abs(rep_muse["budget"]["kv_cache_mib"] - round(expected_muse_kv, 1)) < 0.11,
          "P2-4 muse-glimmer 3:1 pattern applied (%.1f MiB)" % rep_muse["budget"]["kv_cache_mib"])
    check(any("approximate" in w for w in rep_muse["warnings"]),
          "P2-4 muse-glimmer SWA estimate marked approximate")

    m_pat = make_model_dict(
        [0.0] * 4,
        dense_mib=1.0,
        block_count=4,
        arch="llama",
        hkv=1,
        klen=32,
        vlen=32,
        sliding_window=1024,
        sliding_window_pattern=[True, False, True, False],
    )
    rep_pat = CO.recommend_config(m_pat, hw_one_gpu, {"ctx": 4096, "slots": 1, "kv_quant": "q8_0"})
    expected_pat_kv = (2 * 1024 + 2 * 4096) * 68 / 1048576.0
    check(abs(rep_pat["budget"]["kv_cache_mib"] - round(expected_pat_kv, 1)) < 0.11,
          "P2-4 valid sliding_window_pattern applied per KV layer (%.1f MiB)"
          % rep_pat["budget"]["kv_cache_mib"])

    # ------------------------------------------------------------------
    # P2-6: --hw-json invalid JSON / field types -> clean exit 2
    # ------------------------------------------------------------------
    proc_badtype = run_cli([
        "--json", "--model", v3_model, "--ctx", "4096", "--slots", "1", "--hw-json", "-",
    ], expect_code=2, stdin_text='{"os":"windows","ram":{"total_mib":"bad"},"gpus":[]}')
    check("ram.total_mib" in proc_badtype.stderr and "Traceback" not in proc_badtype.stderr
          and "Traceback" not in proc_badtype.stdout,
          "P2-6 invalid hw-json field type -> clean usage error RC=2")

    proc_badjson = run_cli([
        "--json", "--model", v3_model, "--ctx", "4096", "--slots", "1", "--hw-json", "-",
    ], expect_code=2, stdin_text='{"os": "windows", bad json')
    check("invalid JSON" in proc_badjson.stderr and "Traceback" not in proc_badjson.stderr,
          "P2-6 invalid hw-json syntax -> clean usage error RC=2")

    proc_badgpu = run_cli([
        "--json", "--model", v3_model, "--ctx", "4096", "--slots", "1", "--hw-json", "-",
    ], expect_code=2, stdin_text=json.dumps({
        "os": "linux",
        "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
        "ram": {"total_mib": 65536, "available_mib": 49152},
        "gpus": [{"arch": "gfx1201", "vram_mib": "bad"}],
    }))
    check("gpus[0].vram_mib" in proc_badgpu.stderr and "Traceback" not in proc_badgpu.stderr,
          "P2-6 hw-json gpus[0].vram_mib string -> clean usage error RC=2")

    proc_badcpu = run_cli([
        "--json", "--model", v3_model, "--ctx", "4096", "--slots", "1", "--hw-json", "-",
    ], expect_code=2, stdin_text=json.dumps({
        "os": "linux",
        "cpu": {"physical_cores": "many", "logical_threads": 16, "isa": "avx2_fma"},
        "ram": {"total_mib": 65536, "available_mib": 49152},
        "gpus": [{"arch": "gfx1201", "vram_mib": 32624}],
    }))
    check("cpu.physical_cores" in proc_badcpu.stderr and "Traceback" not in proc_badcpu.stderr,
          "P2-6 hw-json cpu.physical_cores string -> clean usage error RC=2")

    proc_badroot = run_cli([
        "--json", "--model", v3_model, "--ctx", "4096", "--slots", "1", "--hw-json", "-",
    ], expect_code=2, stdin_text='[1, 2, 3]')
    check("object" in proc_badroot.stderr and "Traceback" not in proc_badroot.stderr,
          "P2-6 hw-json non-object root -> clean usage error RC=2")

    _, rep_hw_nogpu = run_json([
        "--model", v3_model, "--ctx", "4096", "--slots", "1", "--hw-json", "-",
    ], expect_code=3, stdin_text=json.dumps({
        "os": "linux",
        "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
        "ram": {"total_mib": 65536, "available_mib": 49152},
        "gpus": [],
    }))
    check(rep_hw_nogpu.get("verdict") == "UNKNOWN",
          "P2-6 valid hw-json with no GPUs -> UNKNOWN/3")

    # ------------------------------------------------------------------
    # SPEC Section 8: core r732 semantics
    # ------------------------------------------------------------------
    # 8.1 full-VRAM 2x gfx1201 MoE -> -sm tensor, MOE_CPU_MISS_POOL OFF
    _, rep1 = run_json(["--model", moe_fit, "--ctx", "32768", "--slots", "1"] + base_win_2x)
    check(rep1.get("verdict") == "OK", "8.1 verdict OK, got %s" % rep1.get("verdict"))
    check(rep1["budget"]["fit_mode"] == "full_vram", "8.1 fit_mode full_vram")
    check(rep1["resolved_config"]["split_mode"] == "tensor", "8.1 split_mode tensor")
    check("-sm" in rep1["argv"] and "tensor" in rep1["argv"], "8.1 -sm tensor in argv")
    check(rep1["resolved_config"]["cpu_miss_pool"] == "off", "8.1 cpu_miss_pool off")
    check("MOE_CPU_MISS_POOL" not in rep1["env"], "8.1 MOE_CPU_MISS_POOL omitted from env")
    check("ROCBLAS_USE_HIPBLASLT" not in rep1["env"], "8.1 never emit ROCBLAS_USE_HIPBLASLT=0")

    # 8.2 overflow 2x gfx1201 MoE Q4_K Windows
    _, rep2 = run_json(["--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1"] + base_win_2x)
    check(rep2["budget"]["fit_mode"] == "moe_spill", "8.2 fit_mode moe_spill")
    check(rep2["resolved_config"]["split_mode"] == "layer", "8.2 Windows spill -> -sm layer")
    check(rep2["resolved_config"]["moe_offload_mode"] == "cmoe", "8.2 -cmoe offload")
    check("-cmoe" in rep2["argv"] and "--moe-cache-mib" in rep2["argv"],
          "8.2 -cmoe and --moe-cache-mib in argv")
    lme_gib = rep2["resolved_config"]["lme_gib"]
    check(lme_gib is not None and lme_gib * 1024 <= 0.45 * 131072,
          "8.2 Windows WDDM -lme <= 0.45*RAM, got %s GiB" % lme_gib)
    check(rep2["resolved_config"]["cpu_miss_pool"] == "auto",
          "8.2 Q4_K RDNA4 AVX2_FMA -> cpu_miss_pool=auto")
    check(rep2["env"].get("MOE_CPU_MISS_POOL") == "auto", "8.2 env MOE_CPU_MISS_POOL=auto")
    check(rep2["env"].get("MOE_EXPERT_HEATMAP") == "1", "8.2 env MOE_EXPERT_HEATMAP=1")

    _, rep2_iq3 = run_json(["--model", moe_spill_iq3s, "--ctx", "16384", "--slots", "1"] + base_win_2x)
    check(rep2_iq3["resolved_config"]["cpu_miss_pool"] == "auto",
          "8.2 IQ3_S RDNA4 -> cpu_miss_pool=auto")

    _, rep2_scalar = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1",
        "--os", "windows", "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "131072", "--cpu-cores", "16", "--cpu-isa", "scalar",
    ])
    check(rep2_scalar["resolved_config"]["cpu_miss_pool"] == "off",
          "8.2 scalar ISA -> cpu_miss_pool off")
    check("MOE_CPU_MISS_POOL" not in rep2_scalar["env"],
          "8.2 scalar ISA -> no MOE_CPU_MISS_POOL env")

    _, rep2_1100 = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1",
        "--os", "windows", "--gpu", "gfx1100:24576", "--gpu", "gfx1100:24576",
        "--ram-mib", "131072", "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep2_1100["resolved_config"]["cpu_miss_pool"] == "off",
          "8.2 gfx1100 -> cpu_miss_pool off")

    _, rep2_q6k = run_json(["--model", moe_spill_q6k, "--ctx", "32768", "--slots", "1"] + base_win_2x)
    check(rep2_q6k["resolved_config"]["cpu_miss_pool"] == "off",
          "8.2 Q6_K -> cpu_miss_pool off")
    check(any("Q6_K" in w for w in rep2_q6k.get("warnings", [])),
          "8.2 Q6_K parity warning emitted")

    # 8.3 Linux overflow homogeneous vs heterogeneous
    _, rep3_hom = run_json(["--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1"] + base_lin_2x)
    check(rep3_hom["budget"]["fit_mode"] == "moe_spill", "8.3 Linux spill fit_mode")
    check(rep3_hom["resolved_config"]["split_mode"] == "tensor",
          "8.3 Linux homogeneous spill -> -sm tensor")
    check(rep3_hom["resolved_config"]["tensor_split"] is None, "8.3 homogeneous -> no -ts")

    _, rep3_het = run_json([
        "--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1100:24576", "--gpu", "gfx1201:32624",
        "--ram-mib", "131072", "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep3_het["resolved_config"]["tensor_split"] is not None,
          "8.3 heterogeneous -> -ts emitted")
    check("-ts" in rep3_het["argv"], "8.3 heterogeneous -ts in argv")
    check(any("Heterogeneous" in w for w in rep3_het.get("warnings", [])),
          "8.3 heterogeneous warning emitted")

    # 8.4 UMA gfx1151 handling
    _, rep4 = run_json([
        "--model", moe_fit, "--ctx", "32768", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1151:98304:uma",
        "--ram-mib", "131072", "--cpu-cores", "16", "--cpu-isa", "avx512",
    ])
    check(rep4["hardware"]["gpus"][0]["uma"] is True, "8.4 gfx1151 uma=True")
    check(rep4["budget"]["total_vram_mib"] == 98304.0,
          "8.4 UMA pool min(98304, 0.8*131072)=98304")
    check(rep4["budget"]["usable_vram_mib"] == 97280.0, "8.4 UMA usable=97280")
    check(rep4["budget"]["fit_mode"] == "full_vram", "8.4 MoE fits in 97 GiB UMA")
    check(rep4["resolved_config"]["split_mode"] == "none", "8.4 1 GPU -> split_mode none")

    _, rep4_cap = run_json([
        "--model", moe_fit, "--ctx", "8192", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1151:98304:uma",
        "--ram-mib", "65536", "--cpu-cores", "16", "--cpu-isa", "avx512",
    ])
    check(abs(rep4_cap["budget"]["total_vram_mib"] - (0.80 * 65536)) < 1.0,
          "8.4 UMA pool capped at 0.80*ram_mib")

    # 8.5 multi-slot unified latency + hybrid GDN + PLE
    _, rep5 = run_json([
        "--model", moe_hybrid, "--ctx", "32768", "--slots", "4",
        "--kv-unified", "on", "--goal", "latency",
    ] + base_win_2x)
    check(rep5["resolved_config"]["kv_unified"] is True, "8.5 kv_unified=True")
    check(rep5["resolved_config"]["cli_ctx"] == 32768, "8.5 unified cli_ctx == ctx")
    check(rep5["budget"]["recurrent_state_mib"] > 0.0, "8.5 hybrid GDN recurrent_state_mib > 0")
    check("-ctxcp" in rep5["argv"] and "0" in rep5["argv"], "8.5 -ctxcp 0 emitted")
    check(rep5["env"].get("LLAMA_SERVER_PREFILL_DUTY") == "0",
          "8.5 LLAMA_SERVER_PREFILL_DUTY=0")

    _, rep_ple_hi = run_json(["--model", moe_ple, "--ctx", "8192", "--slots", "1"] + base_win_2x)
    check(rep_ple_hi["budget"]["ple_host_mib"] > 0.0, "8.5 PLE host bytes accounted")
    check(rep_ple_hi["resolved_config"]["lazy_mode"] == "off",
          "8.5 abundant RAM -> --lazy-mode off")
    check("--lazy-mode" in rep_ple_hi["argv"], "8.5 --lazy-mode in argv")

    _, rep_ple_lo = run_json([
        "--model", moe_ple, "--ctx", "8192", "--slots", "1",
        "--os", "windows", "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "16384", "--ram-avail-mib", "10240",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(rep_ple_lo["resolved_config"]["lazy_mode"] is None,
          "8.5 tight RAM -> keep mmap-lazy default")

    # 8.6 OOM_RISK verdict with exact deficit numbers
    _, rep6 = run_json([
        "--model", dense_oom, "--ctx", "32768", "--slots", "1",
        "--os", "linux", "--gpu", "gfx1201:16384",
        "--ram-mib", "65536", "--cpu-cores", "8", "--cpu-isa", "avx2_fma",
    ])
    check(rep6["verdict"] == "OOM_RISK", "8.6 verdict OOM_RISK, got %s" % rep6.get("verdict"))
    check(rep6["budget"]["fit_mode"] == "oom_risk", "8.6 fit_mode oom_risk")
    check(rep6["budget"]["headroom_mib"] < 0.0, "8.6 negative headroom_mib")
    check(any("deficit" in w.lower() for w in rep6.get("warnings", [])),
          "8.6 OOM_RISK warning reports exact deficit")

    # 8.7 missing GPU hardware without override -> exit 3
    no_gpu_hw = os.path.join(tmp, "no-gpu.json")
    with open(no_gpu_hw, "w", encoding="utf-8") as fh:
        json.dump({
            "os": "linux",
            "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
            "ram": {"total_mib": 65536, "available_mib": 49152},
            "gpus": [],
        }, fh)
    _, rep7_nogpu = run_json(
        ["--model", moe_fit, "--ctx", "8192", "--slots", "1", "--hw-json", no_gpu_hw],
        expect_code=3,
    )
    check(rep7_nogpu.get("verdict") == "UNKNOWN", "8.7 missing GPU -> UNKNOWN exit 3")

    # 8.8 schema v1, hw-json round-trip, pwsh quoting, tight-RAM ncmoe
    required_top = {
        "schema_version", "tool", "verdict", "exit_code", "hardware", "model",
        "request", "budget", "resolved_config", "env", "argv", "commands",
        "decisions", "warnings",
    }
    check(required_top.issubset(set(rep_spaced.keys())), "8.8 schema v1 top-level keys present")
    check(rep_spaced["schema_version"] == 1 and rep_spaced["tool"] == "config-oracle",
          "8.8 schema_version=1 tool=config-oracle")
    for sh_key in ("bash", "pwsh", "cmd"):
        check(bool(rep_spaced["commands"].get(sh_key, "")), "8.8 commands.%s non-empty" % sh_key)
    check("'" in rep_spaced["commands"]["bash"]
          and "spaced model.gguf" in rep_spaced["commands"]["bash"],
          "8.8 bash quotes spaced model path")
    check("'" in rep_spaced["commands"]["pwsh"]
          and "spaced model.gguf" in rep_spaced["commands"]["pwsh"],
          "8.8 pwsh quotes spaced model path")

    spaced_model = os.path.join(tmp, "my models dir", "spaced model.gguf")
    hw_file = os.path.join(tmp, "hw-roundtrip.json")
    with open(hw_file, "w", encoding="utf-8") as fh:
        json.dump(rep_spaced["hardware"], fh)
    _, rep8_file = run_json([
        "--model", spaced_model, "--ctx", "16384", "--slots", "1", "--hw-json", hw_file,
    ])
    check(rep8_file["resolved_config"] == rep_spaced["resolved_config"],
          "8.8 --hw-json file round-trip matches")
    check(rep8_file["budget"] == rep_spaced["budget"],
          "8.8 --hw-json file budget matches")

    _, rep8_stdin = run_json(
        ["--model", spaced_model, "--ctx", "16384", "--slots", "1", "--hw-json", "-"],
        stdin_text=json.dumps(rep_spaced["hardware"]),
    )
    check(rep8_stdin["resolved_config"] == rep_spaced["resolved_config"],
          "8.8 --hw-json stdin round-trip matches")

    parsed_m = CP.parse_gguf_model(moe_fit)
    hw_obj = CP.detect_hardware(
        os_override="windows",
        gpu_specs=["gfx1201:32624", "gfx1201:32624"],
        ram_mib=131072,
        cpu_cores=16,
        cpu_isa="avx2_fma",
    )
    lib_rep = CO.recommend_config(parsed_m, hw_obj, {"ctx": 32768, "slots": 1})
    check(lib_rep["resolved_config"]["split_mode"] == "tensor",
          "8.8 library API recommend_config works")
    check(CO.verify_invariants(lib_rep) == [], "8.8 library report invariant-clean")

    check("$env:MOE_CPU_MISS_POOL = 'auto';" in rep2["commands"]["pwsh"],
          "8.8 pwsh quotes $env:MOE_CPU_MISS_POOL = 'auto'")
    check("$env:MOE_EXPERT_HEATMAP = '1';" in rep2["commands"]["pwsh"],
          "8.8 pwsh quotes $env:MOE_EXPERT_HEATMAP = '1'")

    tight_win = [
        "--os", "windows",
        "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536", "--ram-avail-mib", "16384",
        "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ]
    _, rep_ncmoe = run_json(["--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1"] + tight_win)
    check(rep_ncmoe["verdict"] == "OOM_RISK"
          and rep_ncmoe["budget"]["fit_mode"] == "oom_risk"
          and rep_ncmoe["budget"]["host_ram_overflow"] is True
          and rep_ncmoe["resolved_config"]["moe_offload_mode"] == "none"
          and "-cmoe" not in rep_ncmoe["argv"]
          and "-ncmoe" not in rep_ncmoe["argv"]
          and CO.verify_invariants(rep_ncmoe) == [],
          "8.8 tight-RAM 2x32 (avail 16 GiB) degrades cleanly to OOM_RISK (no RAM bypass)")

    # 8.9 negative-control falsifiers MUST fail with RC=1
    proc_f1 = run_cli(
        ["--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1", "--falsify-split-mode"] + base_win_2x
    )
    check(proc_f1.returncode == 1,
          "8.9 --falsify-split-mode MUST fail RC=1, got %d" % proc_f1.returncode)

    proc_f2 = run_cli(
        ["--model", moe_spill_q4k, "--ctx", "32768", "--slots", "1", "--falsify-wddm-cap"] + base_win_2x
    )
    check(proc_f2.returncode == 1,
          "8.9 --falsify-wddm-cap MUST fail RC=1, got %d" % proc_f2.returncode)


def real_model_tests() -> None:
    candidates = [
        "/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf",
        "/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf",
    ]
    found = 0
    for path in candidates:
        if not os.path.isfile(path):
            print("SKIP real model (absent): %s" % path)
            continue
        found += 1
        _, rep = run_json([
            "--model", path, "--ctx", "32768", "--slots", "1",
            "--os", "linux", "--gpu", "gfx1201:32624",
            "--ram-mib", "131072", "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
        ])
        check(rep.get("verdict") in ("OK", "WARN_TIGHT", "OOM_RISK"),
              "real model %s produced valid verdict: %s" % (path, rep.get("verdict")))
        print("real model OK: %s -> %s (%s)" % (
            os.path.basename(path), rep.get("verdict"), rep.get("budget", {}).get("fit_mode")
        ))
    if found == 0:
        print("SKIP real-model checks: no local reference models found")


def run_probe(args: list[str], expect_code: int | None = None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", PROBE] + args,
        capture_output=True,
        text=True,
        env=env,
    )
    if expect_code is not None:
        check(
            proc.returncode == expect_code,
            "probe exit code for %s: got %d, expected %d (stderr=%s)"
            % (" ".join(args), proc.returncode, expect_code, proc.stderr.strip()[:300]),
        )
    return proc


def run_probe_json(args: list[str], expect_code: int = 0):
    proc = run_probe(args, expect_code=expect_code)
    try:
        return proc, json.loads(proc.stdout)
    except Exception as exc:
        check(False, "invalid probe JSON for %s: %s\nstdout=%s"
              % (" ".join(args), exc, proc.stdout[:300]))
        return proc, {}


def run_pipe(probe_args: list[str], oracle_args: list[str]):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p1 = subprocess.Popen(
        [sys.executable, "-B", PROBE] + probe_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-B", TOOL] + oracle_args,
        stdin=p1.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert p1.stdout is not None
    p1.stdout.close()
    out2, err2 = p2.communicate()
    assert p1.stderr is not None
    err1 = p1.stderr.read()
    p1.stderr.close()
    rc1 = p1.wait()
    return (
        rc1,
        "",
        err1.decode("utf-8", "replace"),
        p2.returncode,
        out2.decode("utf-8", "replace"),
        err2.decode("utf-8", "replace"),
    )


def run_split_tests(tmp: str) -> None:
    probe_model = os.path.join(tmp, "probe-moe.gguf")
    if not os.path.isfile(probe_model):
        make_moe_model(probe_model, n_layers=6, exp_quant=GGML_Q4_K)
    probe_bad = os.path.join(tmp, "probe-bad.gguf")
    write_raw(probe_bad, b"NOT_A_GGUF_FILE_12345678901234567890")
    probe_hw_args = [
        "--os", "windows",
        "--gpu", "gfx1201:32624", "--gpu", "gfx1201:32624",
        "--ram-mib", "131072", "--ram-avail-mib", "98304",
        "--cpu-cores", "16", "--cpu-threads", "32", "--cpu-isa", "avx2_fma",
    ]

    # ------------------------------------------------------------------
    # Split T1: config-probe standalone hardware / model / both / UNKNOWN
    # ------------------------------------------------------------------
    _, pr_hw = run_probe_json([
        "--hw-only", "--os", "linux", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536", "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(pr_hw.get("schema_version") == 1 and pr_hw.get("tool") == "config-probe",
          "split: probe --hw-only schema_version=1 tool=config-probe")
    check(isinstance(pr_hw.get("hardware"), dict) and pr_hw["hardware"].get("os") == "linux",
          "split: probe --hw-only collects hardware")
    check(pr_hw.get("model") is None, "split: probe --hw-only model is null")
    check(pr_hw.get("hardware", {}).get("ram", {}).get("available_mib") == int(65536 * 0.75),
          "split: probe --ram-mib without --ram-avail-mib defaults 75%")
    check(pr_hw.get("hardware", {}).get("gpus", [{}])[0].get("arch") == "gfx1201",
          "split: probe --hw-only honors --gpu override")

    _, pr_model_only = run_probe_json(["--model-only", "--model", probe_model])
    check(pr_model_only.get("hardware") is None, "split: probe --model-only hardware is null")
    check(pr_model_only.get("model", {}).get("path") == probe_model,
          "split: probe --model-only parses model path")
    check(pr_model_only.get("model", {}).get("architecture") == "qwen3moe"
          and pr_model_only["model"].get("expert_bytes", 0) > 0
          and pr_model_only["model"].get("per_layer_expert_bytes"),
          "split: probe --model-only collects GGUF geometry/expert bytes")

    _, pr_both = run_probe_json(["--model", probe_model] + probe_hw_args)
    check(isinstance(pr_both.get("hardware"), dict) and isinstance(pr_both.get("model"), dict),
          "split: probe default --model collects hardware + model")
    check(pr_both.get("model", {}).get("path") == probe_model,
          "split: probe default model path preserved")

    _, pr_default = run_probe_json([
        "--os", "linux", "--gpu", "gfx1201:32624",
        "--ram-mib", "65536", "--cpu-cores", "16", "--cpu-isa", "avx2_fma",
    ])
    check(isinstance(pr_default.get("hardware"), dict) and pr_default.get("model") is None,
          "split: probe without --model collects hardware and sets model=null")

    proc_need = run_probe(["--model-only"], expect_code=2)
    check("Traceback" not in proc_need.stderr and "Traceback" not in proc_need.stdout,
          "split: probe --model-only without --model -> RC=2 no traceback")
    proc_both_flags = run_probe(["--hw-only", "--model-only", "--model", probe_model],
                                expect_code=2)
    check("Traceback" not in proc_both_flags.stderr,
          "split: probe --hw-only + --model-only -> RC=2 no traceback")
    proc_hw_model = run_probe(["--hw-only", "--model", probe_model], expect_code=2)
    check("Traceback" not in proc_hw_model.stderr,
          "split: probe --hw-only with --model -> RC=2 no traceback")
    proc_missing = run_probe(["--model", os.path.join(tmp, "missing-model.gguf")] + probe_hw_args,
                             expect_code=2)
    check("Traceback" not in proc_missing.stderr and "Traceback" not in proc_missing.stdout,
          "split: probe missing model file -> RC=2 no traceback")

    proc_bad = run_probe(["--model", probe_bad] + probe_hw_args, expect_code=3)
    try:
        bad_payload = json.loads(proc_bad.stdout)
    except Exception:
        bad_payload = {}
    check(bad_payload.get("verdict") == "UNKNOWN" and bad_payload.get("exit_code") == 3,
          "split: probe corrupt GGUF -> UNKNOWN JSON exit 3")
    check(bool(bad_payload.get("error")), "split: probe UNKNOWN JSON carries error reason")
    check("Traceback" not in proc_bad.stderr and "Traceback" not in proc_bad.stdout,
          "split: probe corrupt GGUF no traceback")

    orig_win_gpus = CP._detect_windows_gpus
    orig_lin_gpus = CP._detect_linux_gpus
    try:
        CP._detect_windows_gpus = lambda: []
        CP._detect_linux_gpus = lambda: []
        probe_raised = False
        try:
            CP.detect_hardware(os_override="windows", ram_mib=65536, cpu_cores=8,
                               cpu_isa="avx2_fma")
        except CP.OracleUnknownError:
            probe_raised = True
        check(probe_raised, "split: probe missing GPU hardware -> OracleUnknownError (UNKNOWN)")
    finally:
        CP._detect_windows_gpus = orig_win_gpus
        CP._detect_linux_gpus = orig_lin_gpus

    # ------------------------------------------------------------------
    # Split T2: config-probe | config-oracle --facts - pipe parity
    # ------------------------------------------------------------------
    rc1, out1, err1, rc2, out2, err2 = run_pipe(
        ["--model", probe_model] + probe_hw_args,
        ["--json", "--facts", "-", "--ctx", "16384", "--slots", "1"],
    )
    check(rc1 == 0, "split: pipe probe exit 0 (stderr=%s)" % err1.strip()[:200])
    check(rc2 == 0, "split: pipe oracle --facts - exit 0 (stderr=%s)" % err2.strip()[:200])
    try:
        rep_pipe = json.loads(out2)
    except Exception:
        rep_pipe = {}
    check(rep_pipe.get("verdict") in ("OK", "WARN_TIGHT", "OOM_RISK"),
          "split: pipe produces a recommendation verdict")
    check(rep_pipe.get("schema_version") == 1 and rep_pipe.get("tool") == "config-oracle",
          "split: pipe oracle report schema/tool")

    _, rep_direct = run_json([
        "--model", probe_model, "--ctx", "16384", "--slots", "1",
    ] + probe_hw_args)
    check(rep_pipe.get("budget") == rep_direct.get("budget"),
          "split: pipe budget equals direct CLI convenience mode")
    check(rep_pipe.get("resolved_config") == rep_direct.get("resolved_config"),
          "split: pipe resolved_config equals direct CLI convenience mode")
    check(rep_pipe.get("argv") == rep_direct.get("argv")
          and rep_pipe.get("env") == rep_direct.get("env")
          and rep_pipe.get("verdict") == rep_direct.get("verdict"),
          "split: pipe argv/env/verdict equal direct CLI convenience mode")

    proc_facts_src = run_probe(["--model", probe_model] + probe_hw_args, expect_code=0)
    facts_file = os.path.join(tmp, "probe-facts.json")
    with open(facts_file, "w", encoding="utf-8") as fh:
        fh.write(proc_facts_src.stdout)
    _, rep_facts_file = run_json([
        "--facts", facts_file, "--ctx", "16384", "--slots", "1",
    ])
    check(rep_facts_file.get("budget") == rep_pipe.get("budget")
          and rep_facts_file.get("resolved_config") == rep_pipe.get("resolved_config")
          and rep_facts_file.get("argv") == rep_pipe.get("argv"),
          "split: --facts FILE matches piped --facts - report")

    split_s1_p, split_s2_p = make_split_moe(tmp, "probe-split", write_shard2=True)
    rc1s, out1s, err1s, rc2s, out2s, err2s = run_pipe(
        ["--model", split_s2_p] + probe_hw_args,
        ["--json", "--facts", "-", "--ctx", "8192", "--slots", "1"],
    )
    check(rc1s == 0 and rc2s == 0,
          "split: split-shard pipe exits 0 (err1=%s err2=%s)"
          % (err1s.strip()[:120], err2s.strip()[:120]))
    try:
        rep_spipe = json.loads(out2s)
    except Exception:
        rep_spipe = {}
    check(rep_spipe.get("model", {}).get("path") == split_s1_p,
          "split: piped split model path normalizes to shard 1")
    check("-m" in rep_spipe.get("argv", [])
          and rep_spipe["argv"][rep_spipe["argv"].index("-m") + 1] == split_s1_p,
          "split: piped split argv -m normalizes to shard 1")

    proc_bad_feed = subprocess.run(
        [sys.executable, "-B", TOOL, "--json", "--facts", "-", "--ctx", "4096", "--slots", "1"],
        input=proc_bad.stdout,
        capture_output=True,
        text=True,
    )
    check(proc_bad_feed.returncode == 3,
          "split: oracle --facts - receiving probe UNKNOWN exits 3")
    try:
        rep_unknown_feed = json.loads(proc_bad_feed.stdout)
    except Exception:
        rep_unknown_feed = {}
    check(rep_unknown_feed.get("verdict") == "UNKNOWN"
          and "Traceback" not in proc_bad_feed.stderr
          and "Traceback" not in proc_bad_feed.stdout,
          "split: oracle propagates probe UNKNOWN without traceback")

    # ------------------------------------------------------------------
    # Split T3: pure algorithm injection (--hw-json + --model-json / --facts)
    # ------------------------------------------------------------------
    hw_dict = make_hw("windows")
    model_dict = make_model_dict([4096.0] * 8, dense_mib=1024.0, block_count=8)
    fake_path = "Z:/fictional-models/does-not-exist-model.gguf"
    model_dict["path"] = fake_path
    model_dict["input_path"] = fake_path
    model_dict["shards"] = [fake_path]
    model_dict["name"] = "Fictional-No-Disk-Model"
    hw_json_path = os.path.join(tmp, "pure-hw.json")
    model_json_path = os.path.join(tmp, "pure-model.json")
    with open(hw_json_path, "w", encoding="utf-8") as fh:
        json.dump(hw_dict, fh)
    with open(model_json_path, "w", encoding="utf-8") as fh:
        json.dump(model_dict, fh)

    _, rep_pure = run_json([
        "--hw-json", hw_json_path, "--model-json", model_json_path,
        "--ctx", "32768", "--slots", "1",
    ])
    check(rep_pure.get("verdict") in ("OK", "WARN_TIGHT", "OOM_RISK"),
          "split: pure --hw-json + --model-json (fictional path) produces verdict")
    check(rep_pure.get("model", {}).get("path") == fake_path,
          "split: pure injection keeps fictional model path")
    check(rep_pure.get("argv", [""])[rep_pure.get("argv", ["-m"]).index("-m") + 1] == fake_path,
          "split: pure injection argv -m uses fictional path without disk access")
    check(rep_pure.get("budget", {}).get("usable_vram_mib", 0) > 0,
          "split: pure injection computes VRAM budget from injected facts")

    vhw, vmd = CO.validate_facts(hw_dict, model_dict)
    check(vhw.get("os") == "windows" and vmd.get("path") == fake_path,
          "split: validate_facts(hardware, model) pure API works")
    vhw2, vmd2 = CO.validate_facts({
        "schema_version": 1, "tool": "config-probe",
        "hardware": hw_dict, "model": model_dict,
    })
    check(vmd2.get("path") == fake_path and vhw2.get("gpus") == vhw.get("gpus"),
          "split: validate_facts(merged facts) pure API works")

    iso_dir = os.path.join(tmp, "isolated-oracle")
    os.makedirs(iso_dir, exist_ok=True)
    iso_oracle = os.path.join(iso_dir, "config-oracle")
    shutil.copyfile(TOOL, iso_oracle)
    check(not os.path.exists(os.path.join(iso_dir, "config-probe")),
          "split: isolated oracle dir has no config-probe sibling")
    iso_env = dict(os.environ)
    iso_env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc_iso = subprocess.run(
        [sys.executable, "-B", iso_oracle, "--json",
         "--hw-json", hw_json_path, "--model-json", model_json_path,
         "--ctx", "32768", "--slots", "1"],
        capture_output=True,
        text=True,
        env=iso_env,
    )
    check(proc_iso.returncode == 0,
          "split: isolated config-oracle (no sibling probe) pure mode RC=0 (stderr=%s)"
          % proc_iso.stderr.strip()[:200])
    try:
        rep_iso = json.loads(proc_iso.stdout)
    except Exception:
        rep_iso = {}
    check(rep_iso.get("budget") == rep_pure.get("budget")
          and rep_iso.get("resolved_config") == rep_pure.get("resolved_config")
          and rep_iso.get("argv") == rep_pure.get("argv"),
          "split: isolated pure mode matches normal pure mode")
    proc_iso_facts = subprocess.run(
        [sys.executable, "-B", iso_oracle, "--json", "--facts", "-",
         "--ctx", "32768", "--slots", "1"],
        input=json.dumps({
            "schema_version": 1, "tool": "config-probe",
            "hardware": hw_dict, "model": model_dict,
        }),
        capture_output=True,
        text=True,
        env=iso_env,
    )
    check(proc_iso_facts.returncode == 0,
          "split: isolated config-oracle --facts - pure mode RC=0")
    try:
        rep_iso_facts = json.loads(proc_iso_facts.stdout)
    except Exception:
        rep_iso_facts = {}
    check(rep_iso_facts.get("resolved_config") == rep_pure.get("resolved_config")
          and rep_iso_facts.get("budget") == rep_pure.get("budget"),
          "split: --facts - matches --hw-json + --model-json pure result")

    _, rep_hw_stdin = run_json(
        ["--hw-json", "-", "--model-json", model_json_path, "--ctx", "8192", "--slots", "1"],
        stdin_text=json.dumps(hw_dict),
    )
    check(rep_hw_stdin.get("model", {}).get("path") == fake_path,
          "split: --hw-json - with --model-json file works")
    _, rep_model_stdin = run_json(
        ["--hw-json", hw_json_path, "--model-json", "-", "--ctx", "8192", "--slots", "1"],
        stdin_text=json.dumps(model_dict),
    )
    check(rep_model_stdin.get("model", {}).get("path") == fake_path,
          "split: --model-json - with --hw-json file works")

    # ------------------------------------------------------------------
    # Split T4: malformed --facts / --model-json types -> RC=2, no traceback
    # ------------------------------------------------------------------
    proc = run_cli(["--json", "--facts", "-", "--ctx", "4096", "--slots", "1"],
                   expect_code=2, stdin_text="[1, 2, 3]")
    check("object" in proc.stderr.lower(), "split: --facts non-object root -> RC=2")
    check("Traceback" not in proc.stderr and "Traceback" not in proc.stdout,
          "split: --facts non-object root no traceback")

    proc = run_cli(["--json", "--facts", "-", "--ctx", "4096", "--slots", "1"],
                   expect_code=2, stdin_text='{"hardware": bad json')
    check("invalid JSON" in proc.stderr, "split: --facts invalid JSON -> RC=2")
    check("Traceback" not in proc.stderr, "split: --facts invalid JSON no traceback")

    proc = run_cli(["--json", "--facts", "-", "--ctx", "4096", "--slots", "1"],
                   expect_code=2, stdin_text=json.dumps({"hardware": "bad", "model": model_dict}))
    check("hardware" in proc.stderr, "split: --facts hardware wrong type -> RC=2")
    check("Traceback" not in proc.stderr, "split: --facts hardware type no traceback")

    proc = run_cli(["--json", "--facts", "-", "--ctx", "4096", "--slots", "1"],
                   expect_code=2, stdin_text=json.dumps({"hardware": hw_dict, "model": "bad"}))
    check("model" in proc.stderr, "split: --facts model wrong type -> RC=2")
    check("Traceback" not in proc.stderr, "split: --facts model type no traceback")

    proc = run_cli(["--json", "--facts", "-", "--ctx", "4096", "--slots", "1"],
                   expect_code=2,
                   stdin_text=json.dumps({"schema_version": "one", "hardware": hw_dict,
                                          "model": model_dict}))
    check("schema_version" in proc.stderr, "split: --facts schema_version wrong type -> RC=2")
    check("Traceback" not in proc.stderr, "split: --facts schema_version no traceback")

    proc = run_cli(["--json", "--hw-json", hw_json_path, "--model-json", "-",
                    "--ctx", "4096", "--slots", "1"],
                   expect_code=2, stdin_text="[1, 2, 3]")
    check("object" in proc.stderr.lower(), "split: --model-json non-object root -> RC=2")
    check("Traceback" not in proc.stderr, "split: --model-json non-object no traceback")

    proc = run_cli(["--json", "--hw-json", hw_json_path, "--model-json", "-",
                    "--ctx", "4096", "--slots", "1"],
                   expect_code=2,
                   stdin_text=json.dumps({"architecture": "llama", "block_count": "many"}))
    check("block_count" in proc.stderr, "split: --model-json field type -> RC=2")
    check("Traceback" not in proc.stderr, "split: --model-json field type no traceback")

    proc = run_cli(["--json", "--hw-json", "-", "--model-json", "-",
                    "--ctx", "4096", "--slots", "1"], expect_code=2)
    check("stdin" in proc.stderr, "split: both --hw-json - and --model-json - -> RC=2")
    check("Traceback" not in proc.stderr, "split: both stdin no traceback")

    proc = run_cli(["--json", "--facts", hw_json_path, "--hw-json", hw_json_path,
                    "--ctx", "4096", "--slots", "1"], expect_code=2)
    check("Traceback" not in proc.stderr, "split: --facts + --hw-json conflict -> RC=2")

    _, rep_missing_model_keys = run_json(
        ["--facts", "-", "--ctx", "4096", "--slots", "1"],
        expect_code=3,
        stdin_text=json.dumps({"hardware": hw_dict, "model": {"architecture": "llama"}}),
    )
    check(rep_missing_model_keys.get("verdict") == "UNKNOWN",
          "split: --facts incomplete model facts -> UNKNOWN/3")

    _, rep_null_model = run_json(
        ["--facts", "-", "--ctx", "4096", "--slots", "1"],
        expect_code=3,
        stdin_text=json.dumps({"hardware": hw_dict, "model": None}),
    )
    check(rep_null_model.get("verdict") == "UNKNOWN",
          "split: --facts model=null -> UNKNOWN/3")

    proc = subprocess.run(
        [sys.executable, "-B", iso_oracle, "--json",
         "--model-json", model_json_path, "--ctx", "4096", "--slots", "1"],
        capture_output=True,
        text=True,
        env=iso_env,
    )
    check(proc.returncode == 2 and "config-probe" in proc.stderr
          and "Traceback" not in proc.stderr,
          "split: isolated oracle needing probe without sibling -> RC=2 no traceback")

    _, rep_no_gpu_model = run_json(
        ["--hw-json", "-", "--model-json", model_json_path, "--ctx", "4096", "--slots", "1"],
        expect_code=3,
        stdin_text=json.dumps({
            "os": "linux",
            "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
            "ram": {"total_mib": 65536, "available_mib": 49152},
            "gpus": [],
        }),
    )
    check(rep_no_gpu_model.get("verdict") == "UNKNOWN",
          "split: --hw-json empty GPUs -> UNKNOWN/3")

    _, rep_zero_geom = run_json(
        ["--hw-json", hw_json_path, "--model-json", "-", "--ctx", "4096", "--slots", "1"],
        expect_code=3,
        stdin_text=json.dumps({"architecture": "llama", "block_count": 0}),
    )
    check(rep_zero_geom.get("verdict") == "UNKNOWN",
          "split: --model-json zero geometry -> UNKNOWN/3")

    _, rep_missing_avail = run_json(
        ["--hw-json", "-", "--model-json", model_json_path, "--ctx", "4096", "--slots", "1"],
        expect_code=3,
        stdin_text=json.dumps({
            "os": "linux",
            "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
            "ram": {"total_mib": 65536},
            "gpus": [{"arch": "gfx1201", "vram_mib": 32624}],
        }),
    )
    check(rep_missing_avail.get("verdict") == "UNKNOWN",
          "split: --hw-json missing available_mib -> UNKNOWN/3")

    # ------------------------------------------------------------------
    # Split T5: physical source isolation checks
    # ------------------------------------------------------------------
    with open(TOOL, "r", encoding="utf-8") as fh:
        oracle_src = fh.read()
    with open(PROBE, "r", encoding="utf-8") as fh:
        probe_src = fh.read()
    oracle_forbidden = (
        "GlobalMemoryStatusEx", "/proc/meminfo", "/sys/class/drm", "/proc/cpuinfo",
        "struct.unpack", "import struct", "import ctypes", "import subprocess",
        "import winreg", "winreg.", "os.cpu_count", "os.path.getsize",
    )
    for needle in oracle_forbidden:
        check(needle not in oracle_src,
              "split: config-oracle source excludes probe/parse symbol %r" % needle)
    check("def recommend_config" in oracle_src and "def validate_facts" in oracle_src,
          "split: config-oracle exposes recommend_config/validate_facts")

    # P1: pure attachment isolation (no local FS stat in injected-facts mode)
    iso_dir = tempfile.mkdtemp(prefix="config-oracle-p1-iso-")
    try:
        iso_oracle = os.path.join(iso_dir, "config-oracle")
        shutil.copyfile(TOOL, iso_oracle)
        real_mtp = os.path.join(iso_dir, "real-mtp-12mib.gguf")
        with open(real_mtp, "wb") as fh:
            fh.seek(12 * 1024 * 1024 - 1)
            fh.write(b"\x00")
        real_df2 = os.path.join(iso_dir, "real-df2-16mib.gguf")
        with open(real_df2, "wb") as fh:
            fh.seek(16 * 1024 * 1024 - 1)
            fh.write(b"\x00")
        hw_p1 = {
            "os": "linux",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 131072, "available_mib": 98304},
            "gpus": [{"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"}],
        }
        mod_p1 = {
            "path": "/fictional/model-q4.gguf",
            "shards": ["/fictional/model-q4.gguf"],
            "shard_count": 1,
            "architecture": "qwen3moe",
            "name": "Fictional-MoE",
            "block_count": 10,
            "embedding_length": 4096,
            "head_count": 32,
            "head_count_kv": 4,
            "key_length": 128,
            "value_length": 128,
            "is_moe": True,
            "expert_count": 64,
            "expert_used_count": 8,
            "dense_and_emb_bytes": 2 * (1 << 30),
            "expert_bytes": 10 * (1 << 30),
            "ple_bytes": 0,
            "per_layer_expert_bytes": {str(i): (1 << 30) for i in range(10)},
            "routed_quant_bytes": {"Q4_K": 10 * (1 << 30)},
            "dominant_routed_quant": "Q4_K",
        }
        hw_p1_path = os.path.join(iso_dir, "hw.json")
        mod_p1_path = os.path.join(iso_dir, "model.json")
        with open(hw_p1_path, "w", encoding="utf-8") as fh:
            json.dump(hw_p1, fh)
        with open(mod_p1_path, "w", encoding="utf-8") as fh:
            json.dump(mod_p1, fh)
        env_no_pyc = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        p_real_mtp = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--mtp", real_mtp, "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        p_fake_mtp = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--mtp", "/nonexistent/fictional-mtp.gguf", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_real_mtp.returncode == 0 and p_fake_mtp.returncode == 0,
              "P1: isolated oracle with existing vs absent --mtp both RC=0")
        rep_real_mtp = json.loads(p_real_mtp.stdout)
        rep_fake_mtp = json.loads(p_fake_mtp.stdout)
        check(rep_real_mtp["budget"] == rep_fake_mtp["budget"]
              and rep_real_mtp["budget"]["mtp_overhead_mib"] == 1024.0,
              "P1: isolated oracle ignores local MTP file size without --mtp-mib (budget identical)")
        p_real_df2 = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--dflash2", real_df2, "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        p_fake_df2 = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--dflash2", "/nonexistent/fictional-df2.gguf", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_real_df2.returncode == 0 and p_fake_df2.returncode == 0,
              "P1: isolated oracle with existing vs absent --dflash2 both RC=0")
        check(json.loads(p_real_df2.stdout)["budget"] == json.loads(p_fake_df2.stdout)["budget"]
              and json.loads(p_real_df2.stdout)["budget"]["dflash2_overhead_mib"] == 512.0,
              "P1: isolated oracle ignores local DFlash2 file size without --dflash2-mib")
        # Explicit --mtp-mib and facts.attachments.mtp_mib flow
        p_cli_mib = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--mtp", "/fictional/mtp.gguf", "--mtp-mib", "2048", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_cli_mib.returncode == 0 and json.loads(p_cli_mib.stdout)["budget"]["mtp_overhead_mib"] == 2816.0,
              "P1: explicit --mtp-mib adds 768 MiB draft KV/spec ctx -> mtp_overhead_mib=2816.0")
        facts_att_obj = {
            "schema_version": 1,
            "tool": "config-probe",
            "hardware": hw_p1,
            "model": mod_p1,
            "attachments": {"mtp_path": "/fictional/mtp.gguf", "mtp_mib": 1536.0, "dflash2_path": None, "dflash2_mib": None},
        }
        p_facts_att = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--facts", "-", "--ctx", "8192", "--slots", "1", "--json"],
            input=json.dumps(facts_att_obj),
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_facts_att.returncode == 0 and json.loads(p_facts_att.stdout)["budget"]["mtp_overhead_mib"] == 2304.0,
              "P1: facts.attachments propagates mtp_path and mtp_mib (+768 draft ctx) without FS stat")
        p_facts_override_diff = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--facts", "-", "--mtp", "/fictional/other-mtp.gguf",
             "--ctx", "8192", "--slots", "1", "--json"],
            input=json.dumps(facts_att_obj),
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_facts_override_diff.returncode == 0
              and json.loads(p_facts_override_diff.stdout)["budget"]["mtp_overhead_mib"] == 1024.0,
              "P1: overriding --mtp to a different path drops stale facts.attachments.mtp_mib")
        p_facts_override_same = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--facts", "-", "--mtp", "/fictional/mtp.gguf",
             "--ctx", "8192", "--slots", "1", "--json"],
            input=json.dumps(facts_att_obj),
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_facts_override_same.returncode == 0
              and json.loads(p_facts_override_same.stdout)["budget"]["mtp_overhead_mib"] == 2304.0,
              "P1: repeating same --mtp path retains facts.attachments.mtp_mib (+768 draft ctx)")
        check(CP.probe_attachment_mib(real_mtp) == 12.0 and CP.probe_attachment_mib("/no/such/file.gguf") is None,
              "P1: config-probe.probe_attachment_mib returns exact MiB or None")
        # mmproj_mib accounting: GPU-resident full size vs host-weights split
        p_mm_gpu = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--mmproj", "/fictional/mmproj.gguf", "--mmproj-mib", "900", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        rep_mm_gpu = json.loads(p_mm_gpu.stdout)
        check(p_mm_gpu.returncode == 0
              and rep_mm_gpu["resolved_config"].get("mmproj_host_weights") is False
              and rep_mm_gpu["budget"]["mmproj_overhead_mib"] == 900.0
              and rep_mm_gpu["budget"]["mmproj_host_mib"] == 0.0,
              "P1: --mmproj-mib reserves full VRAM when headroom is ample")
        facts_mm_obj = {
            "schema_version": 1,
            "tool": "config-probe",
            "hardware": hw_p1,
            "model": mod_p1,
            "attachments": {"mmproj_path": "/fictional/mmproj.gguf", "mmproj_mib": 888.0,
                            "mtp_path": None, "mtp_mib": None, "dflash2_path": None, "dflash2_mib": None},
        }
        p_facts_mm = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--facts", "-", "--ctx", "8192", "--slots", "1", "--json"],
            input=json.dumps(facts_mm_obj),
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        rep_facts_mm = json.loads(p_facts_mm.stdout)
        check(p_facts_mm.returncode == 0
              and rep_facts_mm["budget"]["mmproj_overhead_mib"] == 888.0
              and "--mmproj" in rep_facts_mm["argv"],
              "P1: facts.attachments propagates mmproj_path and mmproj_mib without FS stat")
        mod_tight_mm = dict(mod_p1, dense_and_emb_bytes=29 * 1024 ** 3)
        rep_mm_host = CO.recommend_config(mod_tight_mm, hw_p1, {
            "ctx": 8192, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 888.0,
        })
        check(rep_mm_host["resolved_config"]["mmproj_host_weights"] is True
              and "--mmproj-host-weights" in rep_mm_host["argv"]
              and rep_mm_host["budget"]["mmproj_overhead_mib"] == 320.0
              and rep_mm_host["budget"]["mmproj_host_mib"] == 568.0,
              "P1: tight VRAM offloads mmproj weights to host RAM and exposes mmproj_host_weights")
        p_probe_mm = CP.collect_facts(hw_only=True, gpu_specs=["gfx1201:32624"], ram_mib=65536,
                                      cpu_cores=8, cpu_isa="avx2_fma", mmproj_path=real_mtp)
        check(p_probe_mm.get("attachments", {}).get("mmproj_mib") == 12.0,
              "P1: config-probe.collect_facts emits attachments.mmproj_mib when mmproj_path is given")
        # Empty per_layer_expert_bytes must still treat expert_bytes as offloadable trunk bytes
        mod_no_perlayer = {
            "path": "/fictional/huge-moe.gguf",
            "shards": ["/fictional/huge-moe.gguf"],
            "shard_count": 1,
            "architecture": "qwen3moe",
            "is_moe": True,
            "block_count": 94,
            "embedding_length": 4096,
            "head_count": 64,
            "head_count_kv": 4,
            "key_length": 64,
            "value_length": 64,
            "expert_count": 128,
            "expert_used_count": 8,
            "dense_and_emb_bytes": 30 * 1024 ** 3,
            "expert_bytes": 90 * 1024 ** 3,
            "ple_bytes": 0,
            "per_layer_expert_bytes": {},
            "routed_quant_bytes": {"Q4_K": 90 * 1024 ** 3},
            "dominant_routed_quant": "Q4_K",
        }
        hw_2x32 = {
            "os": "windows",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 256 * 1024, "available_mib": 200 * 1024},
            "gpus": [
                {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
                {"index": 1, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            ],
        }
        rep_no_pl = CO.recommend_config(mod_no_perlayer, hw_2x32, {"ctx": 32768, "slots": 1})
        check(rep_no_pl["budget"]["fit_mode"] == "moe_spill"
              and rep_no_pl["budget"]["estimated_host_spill_mib"] > 50000.0
              and rep_no_pl["resolved_config"]["moe_cache_mib"] > 10000
              and rep_no_pl["resolved_config"]["lme_mode"] == "manual"
              and rep_no_pl["resolved_config"]["lme_gib"] >= 50
              and rep_no_pl["env"].get("MOE_CPU_MISS_POOL") == "auto",
              "P1: empty per_layer_expert_bytes still sizes -cmoe cache, host spill, -lme, and miss pool")
        # Host RAM overflow must include mmproj_host_mib in both moe_spill and non-spill modes
        per_layer_94 = {str(i): (90 * 1024 ** 3) // 94 for i in range(94)}
        per_layer_94["0"] += (90 * 1024 ** 3) - sum(per_layer_94.values())
        mod_with_perlayer = dict(mod_no_perlayer, per_layer_expert_bytes=per_layer_94)
        hw_tight_mm_spill = {
            "os": "windows",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 65536, "available_mib": 58000},
            "gpus": [
                {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
                {"index": 1, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            ],
        }
        rep_mm_spill_ovf = CO.recommend_config(
            mod_with_perlayer, hw_tight_mm_spill,
            {"ctx": 32768, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 1200.0},
        )
        check(rep_mm_spill_ovf["budget"]["fit_mode"] == "oom_risk"
              and rep_mm_spill_ovf["budget"]["mmproj_host_mib"] > 0.0
              and rep_mm_spill_ovf["budget"]["host_ram_overflow"] is True
              and any("mmproj_host" in w or "mmproj host" in w for w in rep_mm_spill_ovf["warnings"])
              and CO.verify_invariants(rep_mm_spill_ovf) == [],
              "P2: host_ram_overflow accounts for mmproj_host_mib and degrades to OOM_RISK")
        mod_dense_small_mm = {
            "path": "/fictional/dense-small.gguf",
            "shards": ["/fictional/dense-small.gguf"],
            "shard_count": 1,
            "architecture": "qwen35",
            "is_moe": False,
            "block_count": 32,
            "embedding_length": 4096,
            "head_count": 32,
            "head_count_kv": 8,
            "key_length": 128,
            "value_length": 128,
            "dense_and_emb_bytes": 28 * 1024 ** 3,
            "expert_bytes": 0,
            "ple_bytes": 0,
            "per_layer_expert_bytes": {},
        }
        hw_tight_dense_mm = {
            "os": "windows",
            "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
            "ram": {"total_mib": 4096, "available_mib": 500},
            "gpus": [
                {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            ],
        }
        rep_mm_dense_ovf = CO.recommend_config(
            mod_dense_small_mm, hw_tight_dense_mm,
            {"ctx": 32768, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 1200.0},
        )
        check(rep_mm_dense_ovf["budget"]["mmproj_host_mib"] > 500.0
              and rep_mm_dense_ovf["budget"]["host_ram_overflow"] is True
              and any("mmproj host" in w for w in rep_mm_dense_ovf["warnings"]),
              "P2: non-spill host_ram_overflow accounts for mmproj_host_mib and warns")
        # Round 3 P1: empty per_layer_expert_bytes with trunk_layers == 0 (block_count == nextn_predict_layers)
        # must treat all expert_bytes as non-offloadable static VRAM -> OOM_RISK, while nextn=0 stays moe_spill
        mod_all_nextn = dict(mod_no_perlayer, block_count=1, nextn_predict_layers=1, per_layer_expert_bytes={})
        rep_all_nextn = CO.recommend_config(mod_all_nextn, hw_2x32, {"ctx": 32768, "slots": 1})
        check(rep_all_nextn["verdict"] == "OOM_RISK"
              and rep_all_nextn["budget"]["fit_mode"] == "oom_risk"
              and rep_all_nextn["budget"]["estimated_host_spill_mib"] == 0.0,
              "P1: empty per_layer_expert_bytes with trunk_layers==0 keeps experts static (OOM_RISK)")
        mod_nextn0 = dict(mod_no_perlayer, block_count=94, nextn_predict_layers=0, per_layer_expert_bytes={})
        rep_nextn0 = CO.recommend_config(mod_nextn0, hw_2x32, {"ctx": 32768, "slots": 1})
        check(rep_nextn0["budget"]["fit_mode"] == "moe_spill"
              and rep_nextn0["budget"]["estimated_host_spill_mib"] > 50000.0
              and CO.verify_invariants(rep_nextn0) == [],
              "P1: empty per_layer_expert_bytes with nextn=0 and trunk_layers>0 still enters moe_spill")
        # Round 4 P1-1: empty per_layer_expert_bytes must NOT bypass -cmoe host RAM gate
        mod_p11 = {
            "path": "/fictional/qwen3moe-20l.gguf",
            "shards": ["/fictional/qwen3moe-20l.gguf"],
            "shard_count": 1,
            "architecture": "qwen3moe",
            "is_moe": True,
            "block_count": 20,
            "nextn_predict_layers": 0,
            "embedding_length": 4096,
            "head_count": 32,
            "head_count_kv": 4,
            "key_length": 128,
            "value_length": 128,
            "expert_count": 128,
            "expert_used_count": 8,
            "dense_and_emb_bytes": 30720 * 1024 * 1024,
            "expert_bytes": 60000 * 1024 * 1024,
            "ple_bytes": 0,
            "per_layer_expert_bytes": {},
            "routed_quant_bytes": {"Q4_K": 60000 * 1024 * 1024},
            "dominant_routed_quant": "Q4_K",
        }
        hw_p11 = {
            "os": "windows",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 131072, "available_mib": 38500},
            "gpus": [
                {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
                {"index": 1, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            ],
        }
        rep_p11_c1 = CO.recommend_config(
            mod_p11, hw_p11,
            {"ctx": 32768, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 5000.0},
        )
        check(rep_p11_c1["verdict"] == "OOM_RISK"
              and rep_p11_c1["budget"]["fit_mode"] == "oom_risk"
              and rep_p11_c1["resolved_config"]["moe_offload_mode"] == "none"
              and "-cmoe" not in rep_p11_c1["argv"]
              and "-ncmoe" not in rep_p11_c1["argv"]
              and "-lme" not in rep_p11_c1["argv"]
              and "MOE_EXPERT_HEATMAP" not in rep_p11_c1["env"]
              and "MOE_CPU_MISS_POOL" not in rep_p11_c1["env"]
              and CO.verify_invariants(rep_p11_c1) == []
              and any("per_layer_expert_bytes" in w and "mmproj_host" in w and "4096" in w
                      for w in rep_p11_c1["warnings"])
              and not any("VRAM deficit of -" in w for w in rep_p11_c1["warnings"]),
              "P1-1: empty table + mmproj_host below -cmoe RAM gate degrades to OOM_RISK (no -cmoe)")
        # Same scenario with smaller mmproj (320 MiB) and sufficient avail RAM (40000 MiB) meets gate -> emits -cmoe
        hw_p11_ok = dict(hw_p11, ram={"total_mib": 131072, "available_mib": 40000})
        rep_p11_ok = CO.recommend_config(
            mod_p11, hw_p11_ok,
            {"ctx": 32768, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 320.0},
        )
        check(rep_p11_ok["budget"]["fit_mode"] == "moe_spill"
              and rep_p11_ok["resolved_config"]["moe_offload_mode"] == "cmoe"
              and "-cmoe" in rep_p11_ok["argv"]
              and CO.verify_invariants(rep_p11_ok) == [],
              "P1-1: empty table meeting -cmoe RAM gate still emits -cmoe")
        # Same scenario with full per-layer table (20x3000 MiB) at 38500 MiB avail RAM:
        # Strict r735 RAM gate forbids bypassing -cmoe/-ncmoe RAM requirement -> OOM_RISK.
        mod_p11_full = dict(
            mod_p11,
            per_layer_expert_bytes={str(i): 3000 * 1024 * 1024 for i in range(20)},
        )
        rep_p11_full = CO.recommend_config(
            mod_p11_full, hw_p11,
            {"ctx": 32768, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 5000.0},
        )
        check(rep_p11_full["verdict"] == "OOM_RISK"
              and rep_p11_full["budget"]["fit_mode"] == "oom_risk"
              and rep_p11_full["budget"]["host_ram_overflow"] is True
              and rep_p11_full["resolved_config"]["moe_offload_mode"] == "none"
              and "-cmoe" not in rep_p11_full["argv"]
              and "-ncmoe" not in rep_p11_full["argv"]
              and "-lme" not in rep_p11_full["argv"]
              and CO.verify_invariants(rep_p11_full) == [],
              "P1-2: complete per-layer table below RAM gate on 2x32 -sm layer degrades to OOM_RISK")
        rep_p11_lin = CO.recommend_config(
            mod_p11_full, dict(hw_p11, os="linux"),
            {"ctx": 32768, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 5000.0},
        )
        check(rep_p11_lin["verdict"] == "OOM_RISK"
              and rep_p11_lin["budget"]["fit_mode"] == "oom_risk"
              and rep_p11_lin["budget"]["host_ram_overflow"] is True
              and rep_p11_lin["resolved_config"]["moe_offload_mode"] == "none"
              and CO.verify_invariants(rep_p11_lin) == [],
              "P1-2: complete per-layer table below RAM gate on Linux -sm tensor degrades to OOM_RISK")
        # Real-GPU C1 reproduction: 2x32624 R9700 / 64900 MiB RAM / avail 29541 / 48L Q4_K_M + mmproj + mtp
        # Strict r735 RAM gate: spill + PLE + mmproj_host (~65503 MiB) >> 29541 MiB -> OOM_RISK.
        hw_c1 = {
            "os": "windows",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 64900, "available_mib": 29541},
            "gpus": [
                {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
                {"index": 1, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            ],
        }
        mod_c1 = {
            "path": "/fictional/Flash-Next-Q4_K_M-00001-of-00003.gguf",
            "shards": ["/fictional/Flash-Next-Q4_K_M-00001-of-00003.gguf"],
            "shard_count": 1,
            "architecture": "qwen4exp",
            "is_moe": True,
            "block_count": 48,
            "nextn_predict_layers": 0,
            "embedding_length": 2560,
            "head_count": 24,
            "head_count_kv": 2,
            "key_length": 256,
            "value_length": 256,
            "expert_count": 512,
            "expert_used_count": 10,
            "dense_and_emb_bytes": 3251 * 1024 * 1024,
            "expert_bytes": 76800 * 1024 * 1024,
            "ple_bytes": int(33569.5 * 1024 * 1024),
            "per_layer_expert_bytes": {str(i): 1600 * 1024 * 1024 for i in range(48)},
            "routed_quant_bytes": {"Q4_K": 76800 * 1024 * 1024},
            "dominant_routed_quant": "Q4_K",
        }
        c1_req = {
            "ctx": 32768, "slots": 1,
            "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": 865.5,
            "mtp": "/fictional/mtp.gguf", "mtp_mib": 2097.8,
        }
        rep_c1_64 = CO.recommend_config(mod_c1, hw_c1, c1_req)
        check(rep_c1_64["verdict"] == "OOM_RISK"
              and rep_c1_64["budget"]["fit_mode"] == "oom_risk"
              and rep_c1_64["budget"]["host_ram_overflow"] is True
              and rep_c1_64["resolved_config"]["moe_offload_mode"] == "none"
              and "-cmoe" not in rep_c1_64["argv"]
              and "-ncmoe" not in rep_c1_64["argv"]
              and "-lme" not in rep_c1_64["argv"]
              and "MOE_EXPERT_HEATMAP" not in rep_c1_64["env"]
              and "MOE_CPU_MISS_POOL" not in rep_c1_64["env"]
              and CO.verify_invariants(rep_c1_64) == [],
              "P1-2/C1 regression: 2x32 64G Windows Flash-Next Q4_K_M degrades to OOM_RISK (avail 29541 << need)")
        # Same Flash-Next Q4_K_M with 128 GiB RAM (98304 MiB avail) fits -sm layer -cmoe under r735 25/23 split
        hw_c1_128 = dict(hw_c1, ram={"total_mib": 131072, "available_mib": 98304})
        rep_c1 = CO.recommend_config(mod_c1, hw_c1_128, c1_req)
        check(rep_c1["verdict"] == "OK"
              and rep_c1["resolved_config"]["split_mode"] == "layer"
              and rep_c1["resolved_config"]["tensor_split"] is None
              and rep_c1["resolved_config"]["moe_offload_mode"] == "cmoe"
              and 42000 <= int(rep_c1["resolved_config"]["moe_cache_mib"] or 0) <= 43500
              and "-cmoe" in rep_c1["argv"]
              and "-ncmoe" not in rep_c1["argv"]
              and "-ts" not in rep_c1["argv"]
              and rep_c1["resolved_config"]["lme_gib"] <= 34
              and CO.verify_invariants(rep_c1) == [],
              "C1 regression: 2x32 128G Windows Flash-Next Q4_K_M uses -sm layer -cmoe under r735 25/23 split")
        # Forged per-device GPU 0 overload report MUST be rejected by verify_invariants
        forged_c1 = json.loads(json.dumps(rep_c1))
        forged_c1["resolved_config"]["moe_offload_mode"] = "ncmoe"
        forged_c1["resolved_config"]["n_cpu_moe"] = 24
        forged_c1["resolved_config"]["moe_cache_mib"] = 10836
        check(any("Per-device MoE VRAM invariant violated on GPU 0" in e
                  for e in CO.verify_invariants(forged_c1)),
              "C1 regression: verify_invariants catches GPU 0 overload on multi-GPU -sm layer")
        # Counterexample 2: dense 30720 + expert 92160 + avail 60000 + {} -> OOM_RISK + host_ram_overflow=True
        mod_p11_c2 = dict(mod_p11, expert_bytes=92160 * 1024 * 1024,
                          routed_quant_bytes={"Q4_K": 92160 * 1024 * 1024})
        hw_p11_c2 = dict(hw_p11, ram={"total_mib": 131072, "available_mib": 60000})
        rep_p11_c2 = CO.recommend_config(mod_p11_c2, hw_p11_c2, {"ctx": 32768, "slots": 1})
        check(rep_p11_c2["verdict"] == "OOM_RISK"
              and rep_p11_c2["budget"]["fit_mode"] == "oom_risk"
              and rep_p11_c2["budget"]["host_ram_overflow"] is True
              and rep_p11_c2["resolved_config"]["moe_offload_mode"] == "none"
              and "-cmoe" not in rep_p11_c2["argv"]
              and "-ncmoe" not in rep_p11_c2["argv"]
              and "-lme" not in rep_p11_c2["argv"]
              and "MOE_EXPERT_HEATMAP" not in rep_p11_c2["env"]
              and "MOE_CPU_MISS_POOL" not in rep_p11_c2["env"]
              and CO.verify_invariants(rep_p11_c2) == [],
              "P1-1: empty table counterexample 2 degrades to OOM_RISK with host_ram_overflow=True")
        # Round 4 P1-2: mixed trunk + nextn with empty per_layer_expert_bytes, partial attribution, invariant
        hw_p12 = {
            "os": "windows",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 262144, "available_mib": 204800},
            "gpus": [
                {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
                {"index": 1, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
            ],
        }
        mod_p12_mix = dict(
            mod_p11,
            block_count=4,
            nextn_predict_layers=1,
            dense_and_emb_bytes=30720 * 1024 * 1024,
            expert_bytes=92160 * 1024 * 1024,
            per_layer_expert_bytes={},
            routed_quant_bytes={"Q4_K": 92160 * 1024 * 1024},
        )
        rep_p12_mix = CO.recommend_config(
            mod_p12_mix, hw_p12,
            {"ctx": 32768, "slots": 1, "mtp": "/fictional/draft.gguf", "mtp_mib": 1024.0},
        )
        check(rep_p12_mix["verdict"] == "OOM_RISK"
              and rep_p12_mix["budget"]["fit_mode"] == "oom_risk"
              and "-cmoe" not in rep_p12_mix["argv"]
              and "-ncmoe" not in rep_p12_mix["argv"]
              and CO.verify_invariants(rep_p12_mix) == []
              and any("nextn_predict_layers" in w and "per_layer_expert_bytes" in w
                      for w in rep_p12_mix["warnings"]),
              "P1-2: empty table with mixed trunk+nextn conservatively reports OOM_RISK")
        # Mixed trunk+nextn with empty table that fits in full_vram still returns OK / full_vram
        mod_p12_fit = dict(
            mod_p12_mix,
            dense_and_emb_bytes=10240 * 1024 * 1024,
            expert_bytes=20480 * 1024 * 1024,
            routed_quant_bytes={"Q4_K": 20480 * 1024 * 1024},
        )
        rep_p12_fit = CO.recommend_config(mod_p12_fit, hw_p12, {"ctx": 8192, "slots": 1})
        check(rep_p12_fit["verdict"] == "OK"
              and rep_p12_fit["budget"]["fit_mode"] == "full_vram"
              and CO.verify_invariants(rep_p12_fit) == [],
              "P1-2: empty table with mixed trunk+nextn fitting full_vram stays OK / full_vram")
        # Partial attribution: unattributed bytes remain in min_static_expert_mib -> OOM_RISK
        mod_p12_partial = dict(
            mod_p12_mix,
            per_layer_expert_bytes={"0": 10240 * 1024 * 1024},
        )
        rep_p12_partial = CO.recommend_config(mod_p12_partial, hw_p12, {"ctx": 32768, "slots": 1})
        check(rep_p12_partial["verdict"] == "OOM_RISK"
              and rep_p12_partial["budget"]["fit_mode"] == "oom_risk"
              and CO.verify_invariants(rep_p12_partial) == [],
              "P1-2: partial per_layer_expert_bytes leaves unattributed remainder static (OOM_RISK)")
        # Direct verify_invariants guard against empty table + cmoe + nextn > 0
        forged_mix = json.loads(json.dumps(rep_nextn0))
        forged_mix["model"]["block_count"] = 4
        forged_mix["model"]["nextn_predict_layers"] = 1
        forged_mix["model"]["per_layer_expert_bytes"] = {}
        forged_mix["resolved_config"]["moe_offload_mode"] = "cmoe"
        forged_mix["budget"]["fit_mode"] = "moe_spill"
        check(any("MoE VRAM invariant" in e for e in CO.verify_invariants(forged_mix)),
              "P1-2: verify_invariants rejects empty table + cmoe when nextn_predict_layers > 0")
        # Round 4 P2-1: --model-json preserves top-level attachments from config-probe --model-only
        p_probe_mo_att = run_probe([
            "--model-only", "--model", probe_model,
            "--mmproj", real_mtp, "--mtp", real_mtp,
        ])
        check(p_probe_mo_att.returncode == 0,
              "P2-1: config-probe --model-only with --mmproj/--mtp exits 0")
        mo_att_json = json.loads(p_probe_mo_att.stdout)
        check("attachments" in mo_att_json
              and "attachments" not in mo_att_json.get("model", {})
              and mo_att_json["attachments"].get("mmproj_mib") == 12.0
              and mo_att_json["attachments"].get("mtp_mib") == 12.0,
              "P2-1: config-probe --model-only places attachments at top level")
        mo_att_path = os.path.join(iso_dir, "model_only_att.json")
        with open(mo_att_path, "w", encoding="utf-8") as fh:
            json.dump(mo_att_json, fh)
        # Omit CLI --mmproj/--mtp -> inherits envelope paths and exact sizes
        p_mo_inh = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path,
             "--model-json", mo_att_path, "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        rep_mo_inh = json.loads(p_mo_inh.stdout)
        check(p_mo_inh.returncode == 0
              and rep_mo_inh["budget"]["mmproj_overhead_mib"] == 12.0
              and rep_mo_inh["budget"]["mtp_overhead_mib"] == 780.0
              and "--mmproj" in rep_mo_inh["argv"]
              and "--spec-draft-model" in rep_mo_inh["argv"],
              "P2-1: --model-json inherits top-level mmproj/mtp paths and sizes (+768 MTP ctx) when CLI omits them")
        # Same path -> retains envelope size; different path -> drops stale size (defaults); explicit mib wins
        mo_wrap_mm = {
            "model": mod_p1,
            "attachments": {"mmproj_path": real_mtp, "mmproj_mib": 888.0,
                            "mtp_path": None, "mtp_mib": None,
                            "dflash2_path": real_df2, "dflash2_mib": 777.0},
        }
        mo_wrap_path = os.path.join(iso_dir, "model_wrap_mm.json")
        with open(mo_wrap_path, "w", encoding="utf-8") as fh:
            json.dump(mo_wrap_mm, fh)
        p_mo_same = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path,
             "--model-json", mo_wrap_path, "--mmproj", real_mtp, "--dflash2", real_df2,
             "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        rep_mo_same = json.loads(p_mo_same.stdout)
        check(p_mo_same.returncode == 0
              and rep_mo_same["budget"]["mmproj_overhead_mib"] == 888.0
              and rep_mo_same["budget"]["dflash2_overhead_mib"] == 1289.0,
              "P2-1: --model-json same CLI path retains top-level mmproj/dflash2 sizes")
        p_mo_diff = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path,
             "--model-json", mo_wrap_path, "--mmproj", "/fictional/other-mm.gguf",
             "--dflash2", "/fictional/other-df2.gguf", "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        rep_mo_diff = json.loads(p_mo_diff.stdout)
        check(p_mo_diff.returncode == 0
              and rep_mo_diff["budget"]["mmproj_overhead_mib"] == 320.0
              and rep_mo_diff["budget"]["dflash2_overhead_mib"] == 512.0,
              "P2-1: --model-json different CLI path drops stale top-level sizes")
        p_mo_exp = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path,
             "--model-json", mo_wrap_path, "--mmproj", real_mtp, "--mmproj-mib", "654",
             "--dflash2", real_df2, "--dflash2-mib", "321",
             "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        rep_mo_exp = json.loads(p_mo_exp.stdout)
        check(p_mo_exp.returncode == 0
              and rep_mo_exp["budget"]["mmproj_overhead_mib"] == 654.0
              and rep_mo_exp["budget"]["dflash2_overhead_mib"] == 833.0,
              "P2-1: explicit --mmproj-mib/--dflash2-mib overrides top-level wrapper sizes")
        # Compatibility: model.attachments inside inner model still works
        mo_inner_wrap = {
            "model": dict(mod_p1, attachments={"mmproj_path": "/a", "mmproj_mib": 888.0}),
        }
        mo_inner_path = os.path.join(iso_dir, "model_inner_att.json")
        with open(mo_inner_path, "w", encoding="utf-8") as fh:
            json.dump(mo_inner_wrap, fh)
        p_mo_inner = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path,
             "--model-json", mo_inner_path, "--mmproj", "/a",
             "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_mo_inner.returncode == 0
              and json.loads(p_mo_inner.stdout)["budget"]["mmproj_overhead_mib"] == 888.0,
              "P2-1: model.attachments inside wrapper remains compatible")
        # Invalid top-level attachments in --model-json -> RC=2 no traceback
        for bad_label, bad_att in (
            ("not-dict", "oops"),
            ("neg-mib", {"mmproj_mib": -1.0}),
            ("bool-mib", {"mmproj_mib": True}),
            ("nan-mib", {"mmproj_mib": float("nan")}),
            ("bad-path", {"mmproj_path": 123}),
        ):
            bad_path = os.path.join(iso_dir, "bad_att_%s.json" % bad_label)
            with open(bad_path, "w", encoding="utf-8") as fh:
                json.dump({"model": mod_p1, "attachments": bad_att}, fh)
            p_bad = subprocess.run(
                [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path,
                 "--model-json", bad_path, "--ctx", "8192", "--slots", "1", "--json"],
                capture_output=True, text=True, check=False, env=env_no_pyc,
            )
            check(p_bad.returncode == 2 and "Traceback" not in p_bad.stderr,
                  "P2-1: --model-json invalid top-level attachments (%s) exits 2 no traceback" % bad_label)
        # Zero os.stat assertion even when wrapper attachment paths exist on disk.
        # The guard covers the TOOL's own filesystem view.  argparse/gettext stat their compiled
        # message catalog (`.../LC_MESSAGES/*.mo`) lazily the first time a usage string is formatted
        # under a non-C locale (measured on Fedora / Python 3.15 / en_GB.UTF-8 with the previous
        # version of this guard, which patched os.stat globally without priming gettext).  A `.mo`
        # catalog lookup is stdlib locale plumbing, never a model/attachment stat: prime gettext
        # before patching AND ignore locale catalog paths so every other path is still exact.
        try:
            CO.build_arg_parser().format_help()
        except Exception:
            pass
        orig_stat = os.stat
        orig_isfile = os.path.isfile
        orig_getsize = os.path.getsize
        orig_load_probe = CO._load_probe_module
        orig_stdout = sys.stdout
        stat_calls: list[str] = []

        def _is_locale_catalog(p) -> bool:
            try:
                s = str(p).replace("\\", "/")
            except Exception:
                return False
            return s.endswith(".mo") and "/locale/" in s

        def _guard_stat(p, *a, **kw):
            if _is_locale_catalog(p):
                return orig_stat(p, *a, **kw)
            stat_calls.append("stat:%r" % (p,))
            raise AssertionError("unexpected os.stat(%r)" % (p,))

        def _guard_isfile(p):
            if _is_locale_catalog(p):
                return orig_isfile(p)
            stat_calls.append("isfile:%r" % (p,))
            raise AssertionError("unexpected os.path.isfile(%r)" % (p,))

        def _guard_getsize(p):
            if _is_locale_catalog(p):
                return orig_getsize(p)
            stat_calls.append("getsize:%r" % (p,))
            raise AssertionError("unexpected os.path.getsize(%r)" % (p,))

        def _guard_probe():
            stat_calls.append("load_probe")
            raise AssertionError("unexpected _load_probe_module()")

        # Pre-read JSON strings? No, open() doesn't call os.stat; run CO.main with patched stat funcs
        import io as _io
        buf_out = _io.StringIO()
        try:
            os.stat = _guard_stat
            os.path.isfile = _guard_isfile
            os.path.getsize = _guard_getsize
            CO._load_probe_module = _guard_probe
            sys.stdout = buf_out
            rc_zero_stat = CO.main([
                "--hw-json", hw_p1_path, "--model-json", mo_att_path,
                "--ctx", "8192", "--slots", "1", "--json",
            ])
        except AssertionError:
            rc_zero_stat = -1
        finally:
            os.stat = orig_stat
            os.path.isfile = orig_isfile
            os.path.getsize = orig_getsize
            CO._load_probe_module = orig_load_probe
            sys.stdout = orig_stdout
        rep_zero_stat = json.loads(buf_out.getvalue()) if rc_zero_stat == 0 else {}
        check(rc_zero_stat == 0 and not stat_calls
              and rep_zero_stat.get("budget", {}).get("mmproj_overhead_mib") == 12.0
              and rep_zero_stat.get("budget", {}).get("mtp_overhead_mib") == 780.0,
              "P2-1: --model-json wrapper triggers zero os.stat/isfile/getsize/probe even for real files")
        # Round 3 P2: mmproj_host_mib must block --lazy-mode off when headroom <= 6144 MiB (both 8000 and 5000 MiB)
        mod_ple_mm = dict(
            mod_dense_small_mm,
            dense_and_emb_bytes=27 * 1024 ** 3,
            ple_bytes=10 * 1024 ** 3,
        )
        # 1x 32 GiB (~31.3 GiB usable): 27 GiB dense + KV + scratch + 320 MiB staging fits, while
        # full 5000/8000 MiB mmproj does NOT -> triggers mmproj_host_weights=True!
        for mm_mib, label in ((8000.0, "8000MiB"), (5000.0, "5000MiB")):
            hw_lazy_mm = {
                "os": "windows",
                "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
                "ram": {"total_mib": 32768, "available_mib": 16900},
                "gpus": [
                    {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "gfx1201"},
                ],
            }
            # PLE=10240 MiB, avail=16900 MiB: without mmproj_host (16900 > 10240 + 6144 = 16384) -> lazy-mode off!
            # With mmproj_host (~4680 MiB for 5000, ~7680 MiB for 8000) -> 16900 <= 10240 + mm_host + 6144 -> default!
            rep_no_mm_lazy = CO.recommend_config(mod_ple_mm, hw_lazy_mm, {"ctx": 4096, "slots": 1})
            rep_with_mm_lazy = CO.recommend_config(
                mod_ple_mm, hw_lazy_mm,
                {"ctx": 4096, "slots": 1, "mmproj": "/fictional/mmproj.gguf", "mmproj_mib": mm_mib},
            )
            check(rep_no_mm_lazy["resolved_config"]["lazy_mode"] == "off"
                  and rep_with_mm_lazy["budget"]["mmproj_host_mib"] > 4000.0
                  and rep_with_mm_lazy["resolved_config"]["lazy_mode"] is None
                  and any(d["flag"] == "--lazy-mode" and "mmproj_host" in d["reason"]
                          for d in rep_with_mm_lazy["decisions"]),
                  "P2: mmproj_host (%s) blocks --lazy-mode off and mentions mmproj_host" % label)
        # P2: status="UNKNOWN" external alias on complete valid facts / hw / model
        for label, payload, flag in (
            ("facts", {"schema_version": 1, "status": "UNKNOWN", "hardware": hw_p1, "model": mod_p1, "error": "ext unknown"}, "--facts"),
            ("facts-lower", {"schema_version": 1, "status": "unknown", "hardware": hw_p1, "model": mod_p1}, "--facts"),
        ):
            p_unk = subprocess.run(
                [sys.executable, "-B", iso_oracle, flag, "-", "--ctx", "8192", "--slots", "1", "--json"],
                input=json.dumps(payload),
                capture_output=True, text=True, check=False, env=env_no_pyc,
            )
            check(p_unk.returncode == 3 and "Traceback" not in p_unk.stderr
                  and json.loads(p_unk.stdout).get("verdict") == "UNKNOWN",
                  "P2: %s status=UNKNOWN with full valid facts exits 3 UNKNOWN" % label)
        hw_unk_path = os.path.join(iso_dir, "hw_unk.json")
        with open(hw_unk_path, "w", encoding="utf-8") as fh:
            json.dump(dict(hw_p1, status="UNKNOWN"), fh)
        p_hw_unk = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_unk_path, "--model-json", mod_p1_path,
             "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_hw_unk.returncode == 3 and "Traceback" not in p_hw_unk.stderr,
              "P2: --hw-json status=UNKNOWN with full valid hardware exits 3")
        mod_unk_path = os.path.join(iso_dir, "mod_unk.json")
        with open(mod_unk_path, "w", encoding="utf-8") as fh:
            json.dump(dict(mod_p1, status="UNKNOWN"), fh)
        p_mod_unk = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--hw-json", hw_p1_path, "--model-json", mod_unk_path,
             "--ctx", "8192", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_mod_unk.returncode == 3 and "Traceback" not in p_mod_unk.stderr,
              "P2: --model-json status=UNKNOWN with full valid model exits 3")
        p_bad_status = subprocess.run(
            [sys.executable, "-B", iso_oracle, "--facts", "-", "--ctx", "8192", "--slots", "1", "--json"],
            input=json.dumps({"schema_version": 1, "status": 123, "hardware": hw_p1, "model": mod_p1}),
            capture_output=True, text=True, check=False, env=env_no_pyc,
        )
        check(p_bad_status.returncode == 2 and "Traceback" not in p_bad_status.stderr,
              "P2: non-string status field exits 2 without traceback")
        for key in ("status", "verdict"):
            p_null_st = subprocess.run(
                [sys.executable, "-B", iso_oracle, "--facts", "-", "--ctx", "8192", "--slots", "1", "--json"],
                input=json.dumps({"schema_version": 1, key: None, "hardware": hw_p1, "model": mod_p1}),
                capture_output=True, text=True, check=False, env=env_no_pyc,
            )
            check(p_null_st.returncode == 2 and "Traceback" not in p_null_st.stderr,
                  "P2: explicit %s=null exits 2 without traceback" % key)
        try:
            CO.validate_facts({"status": "UNKNOWN", "hardware": hw_p1, "model": mod_p1})
            check(False, "P2: validate_facts rejects status=UNKNOWN")
        except CO.OracleUnknownError:
            check(True, "P2: validate_facts raises OracleUnknownError on status=UNKNOWN")
    finally:
        shutil.rmtree(iso_dir, ignore_errors=True)
    check("def parse_gguf_model" not in oracle_src and "def detect_hardware" not in oracle_src
          and "class _FileCursor" not in oracle_src,
          "split: config-oracle has no GGUF parser or hardware detector")
    probe_forbidden = (
        "recommend_config", "verify_invariants", "KV_QUANT_MAP",
        "_build_shell_commands", "_compute_kv_cache_mib",
        "_compute_recurrent_state_mib", "format_human_report",
    )
    for needle in probe_forbidden:
        check(needle not in probe_src,
              "split: config-probe source excludes algorithm symbol %r" % needle)
    check("def parse_gguf_model" in probe_src and "def detect_hardware" in probe_src
          and "def collect_facts" in probe_src,
          "split: config-probe exposes parse_gguf_model/detect_hardware/collect_facts")
    check(callable(getattr(CP, "parse_gguf_model", None))
          and callable(getattr(CP, "detect_hardware", None))
          and callable(getattr(CP, "collect_facts", None)),
          "split: config-probe importable API callable")
    check(callable(getattr(CO, "recommend_config", None))
          and callable(getattr(CO, "validate_facts", None)),
          "split: config-oracle importable API callable")
    for label, src in (("config-oracle", oracle_src), ("config-probe", probe_src)):
        check(src.startswith("#!/usr/bin/env python3\n"), "split: %s shebang" % label)
        try:
            src.encode("ascii")
            ascii_ok = True
        except UnicodeEncodeError:
            ascii_ok = False
        check(ascii_ok, "split: %s source is pure ASCII" % label)
    private_markers = (
        "zha" + "ng",
        "E:" + "\\LMS_models",
        "F:" + "\\Rdna4",
        "F:" + "/Rdna4",
        "C:" + "\\Users\\",
    )
    for fname in ("config-probe", "config-oracle", "selftest.py", "README.md", "EXAMPLE-REPORT.md"):
        fpath = os.path.join(HERE, fname)
        if not os.path.isfile(fpath):
            check(False, "split: expected deliverable file missing: %s" % fname)
            continue
        with open(fpath, "rb") as fh:
            raw = fh.read()
        check(not raw.startswith(b"\xef\xbb\xbf"), "split: %s has no BOM" % fname)
        check(b"\r" not in raw, "split: %s is pure LF" % fname)
        check(raw.endswith(b"\n"), "split: %s ends with LF" % fname)
        text = raw.decode("utf-8", "replace")
        for marker in private_markers:
            check(marker not in text, "split: %s has no private marker %r" % (fname, marker))



def run_r735_and_example_tests(tmp: str) -> None:
    """Regression suite for r735 contract alignment (P1-1..P1-5, P2-1, P3-1)."""
    def _mk_hw(os_name: str, gpus: list[tuple[str, int, bool]], rtot: int, ravail: int) -> dict:
        return {
            "os": os_name,
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": rtot, "available_mib": ravail},
            "gpus": [
                {"index": i, "arch": arch, "vram_mib": vram, "uma": uma, "name": arch}
                for i, (arch, vram, uma) in enumerate(gpus)
            ],
        }

    def _mk_mod(
        layers: list[float],
        dense_mib: float,
        *,
        nextn: int = 0,
        ple_mib: float = 0.0,
        arch: str = "qwen3moe",
        name: str = "m",
        path: str = "/fictional/m.gguf",
        shards: list[str] | None = None,
    ) -> dict:
        exp_b = sum(int(round(x * 1048576)) for x in layers)
        pl = {str(i): int(round(x * 1048576)) for i, x in enumerate(layers)}
        sh = shards or [path]
        return {
            "path": sh[0],
            "shards": sh,
            "shard_count": len(sh),
            "name": name,
            "architecture": arch,
            "is_moe": exp_b > 0,
            "block_count": len(layers),
            "nextn_predict_layers": nextn,
            "embedding_length": 4096,
            "head_count": 32,
            "head_count_kv": 4,
            "key_length": 128,
            "value_length": 128,
            "expert_count": 128,
            "expert_used_count": 8,
            "dense_and_emb_bytes": int(round(dense_mib * 1048576)),
            "expert_bytes": exp_b,
            "ple_bytes": int(round(ple_mib * 1048576)),
            "total_bytes": int(round(dense_mib * 1048576)) + exp_b + int(round(ple_mib * 1048576)),
            "per_layer_expert_bytes": pl,
            "routed_quant_bytes": {"Q4_K": exp_b},
            "dominant_routed_quant": "Q4_K",
        }

    # --- P1-1: r735 -sm layer exact (+1 output layer) split + graceful OOM_RISK ---
    for label, vrams, n_layers, expected in (
        ("2gpu_20", [32624.0, 32624.0], 20, [11, 9]),
        ("4gpu_20", [32624.0] * 4, 20, [6, 5, 5, 4]),
        ("32+16_20", [32624.0, 16312.0], 20, [14, 6]),
        ("2gpu_48", [32624.0, 32624.0], 48, [25, 23]),
    ):
        om = CO._layer_owner_map(vrams, n_layers)
        got = [sum(1 for i in range(n_layers) if om[i] == d) for d in range(len(vrams))]
        check(got == expected, "r735 P1-1 split %s expected %s, got %s" % (label, expected, got))

    hw_2x = _mk_hw("windows", [("gfx1201", 32624, False)] * 2, 131072, 98304)
    hw_4x = _mk_hw("windows", [("gfx1201", 32624, False)] * 4, 131072, 98304)
    rep_2x20 = CO.recommend_config(_mk_mod([3000] * 20, 30720), hw_2x, {"ctx": 32768, "slots": 1})
    check(rep_2x20["verdict"] == "OK"
          and rep_2x20["resolved_config"]["moe_cache_mib"] == 22038
          and CO.verify_invariants(rep_2x20) == [],
          "r735 P1-1 2x32 20L cache sizes under 11/9 split (22038 MiB)")
    rep_4x20 = CO.recommend_config(_mk_mod([6000] * 20, 30720), hw_4x, {"ctx": 32768, "slots": 1})
    check(rep_4x20["verdict"] == "WARN_TIGHT"
          and rep_4x20["resolved_config"]["moe_cache_mib"] == 64571
          and CO.verify_invariants(rep_4x20) == [],
          "r735 P1-1 4x32 20L cache sizes under 6/5/5/4 split (64571 MiB)")

    # CLI reproduction: dual 32624, 4L (1 nextn), dense 4096, [20000,20000,1000,31000] -> RC=0 OOM_RISK
    env_np = os.environ.copy()
    env_np["PYTHONDONTWRITEBYTECODE"] = "1"
    for last_l, exp_verdict, exp_fit in ((31000, "OOM_RISK", "oom_risk"), (24000, "OK", "moe_spill")):
        hw_f = os.path.join(tmp, "r735_hw_%d.json" % last_l)
        mod_f = os.path.join(tmp, "r735_mod_%d.json" % last_l)
        with open(hw_f, "w", encoding="utf-8") as fh:
            json.dump(hw_2x, fh)
        with open(mod_f, "w", encoding="utf-8") as fh:
            json.dump(_mk_mod([20000, 20000, 1000, last_l], 4096, nextn=1), fh)
        proc_p11 = subprocess.run(
            [sys.executable, "-B", TOOL, "--hw-json", hw_f, "--model-json", mod_f,
             "--ctx", "32768", "--slots", "1", "--json"],
            capture_output=True, text=True, check=False, env=env_np,
        )
        rep_p11_cli = json.loads(proc_p11.stdout) if proc_p11.stdout.strip() else {}
        check(proc_p11.returncode == 0
              and rep_p11_cli.get("verdict") == exp_verdict
              and (rep_p11_cli.get("budget") or {}).get("fit_mode") == exp_fit
              and CO.verify_invariants(rep_p11_cli) == [],
              "r735 P1-1 nextn last_layer=%d -> RC=0 %s/%s" % (last_l, exp_verdict, exp_fit))

    # --- P1-2: 32G+16G avail 47000 strictly falls to OOM_RISK ---
    hw_32_16 = _mk_hw("windows", [("gfx1201", 32624, False), ("gfx1201", 16312, False)], 131072, 47000)
    rep_p12 = CO.recommend_config(_mk_mod([3000] * 20, 30720), hw_32_16, {"ctx": 32768, "slots": 1})
    check(rep_p12["verdict"] == "OOM_RISK"
          and rep_p12["budget"]["fit_mode"] == "oom_risk"
          and rep_p12["budget"]["host_ram_overflow"] is True
          and "-cmoe" not in rep_p12["argv"]
          and "-ncmoe" not in rep_p12["argv"]
          and "-lme" not in rep_p12["argv"]
          and "MOE_EXPERT_HEATMAP" not in rep_p12["env"]
          and "MOE_CPU_MISS_POOL" not in rep_p12["env"]
          and CO.verify_invariants(rep_p12) == [],
          "r735 P1-2 32G+16G avail 47000 degrades to OOM_RISK (no RAM bypass)")

    # --- P1-3: Windows WDDM sub-GiB cap emits MOE_HOST_POOL_PIN=0 (omits -lme) ---
    hw_p13_pin = _mk_hw("windows", [("gfx1201", 24576, False)], 24576, 22000)
    rep_p13_pin = CO.recommend_config(_mk_mod([1750] * 4, 18000), hw_p13_pin, {"ctx": 32768, "slots": 1})
    check(rep_p13_pin["env"].get("MOE_HOST_POOL_PIN") == "0"
          and "-lme" not in rep_p13_pin["argv"]
          and rep_p13_pin["resolved_config"]["lme_gib"] is None
          and any("MOE_HOST_POOL_PIN" in d["flag"] for d in rep_p13_pin["decisions"])
          and CO.verify_invariants(rep_p13_pin) == [],
          "r735 P1-3 Windows sub-GiB WDDM cap emits MOE_HOST_POOL_PIN=0 and omits -lme")
    # Small spill (< 1024 MiB) with WDDM cap >= 1024 MiB omits -lme WITHOUT setting MOE_HOST_POOL_PIN=0
    hw_p13_ok = _mk_hw("windows", [("gfx1201", 32624, False)], 131072, 98304)
    rep_p13_sm = CO.recommend_config(_mk_mod([225] * 4, 29300), hw_p13_ok, {"ctx": 32768, "slots": 1})
    check(rep_p13_sm["budget"]["fit_mode"] == "moe_spill"
          and 0.0 < rep_p13_sm["budget"]["estimated_host_spill_mib"] < 1024.0
          and "-lme" not in rep_p13_sm["argv"]
          and "MOE_HOST_POOL_PIN" not in rep_p13_sm["env"]
          and any("auto" in d["reason"] for d in rep_p13_sm["decisions"] if d["flag"] == "-lme")
          and CO.verify_invariants(rep_p13_sm) == [],
          "r735 P1-3 small spill with WDDM cap>=1024 omits -lme without MOE_HOST_POOL_PIN=0")

    # --- P1-4: positive --moe-cache-mib floor >= 64 MiB/device, else clamp to 0 ---
    rep_p14 = CO.recommend_config(_mk_mod([750] * 4, 28650), hw_p13_ok, {"ctx": 32768, "slots": 1})
    av_p14 = rep_p14["argv"]
    check(rep_p14["resolved_config"]["moe_cache_mib"] == 0
          and "--moe-cache-mib" in av_p14
          and av_p14[av_p14.index("--moe-cache-mib") + 1] == "0"
          and abs(rep_p14["budget"]["estimated_host_spill_mib"] - 3000.0) < 0.5
          and rep_p14["resolved_config"]["lme_gib"] == 2
          and any("minimum positive" in w for w in rep_p14["warnings"])
          and CO.verify_invariants(rep_p14) == [],
          "r735 P1-4 tiny positive cache (27 MiB) clamps to --moe-cache-mib 0 and updates spill/lme")

    # --- P1-5: any UMA/IGPU forbids discrete MoE offload (-cmoe/-ncmoe) ---
    hw_uma = _mk_hw("windows", [("gfx1151", 24576, True)], 32768, 29491)
    rep_uma_oom = CO.recommend_config(_mk_mod([7000] * 4, 4096), hw_uma, {"ctx": 32768, "slots": 1})
    check(rep_uma_oom["verdict"] == "OOM_RISK"
          and rep_uma_oom["budget"]["fit_mode"] == "oom_risk"
          and rep_uma_oom["resolved_config"]["moe_offload_mode"] == "none"
          and not any(f in rep_uma_oom["argv"] for f in ("-cmoe", "-ncmoe", "--moe-cache-mib", "-lme"))
          and not any(k in rep_uma_oom["env"] for k in ("MOE_EXPERT_HEATMAP", "MOE_CPU_MISS_POOL", "MOE_HOST_POOL_PIN"))
          and any("UMA" in w and "r735" in w for w in rep_uma_oom["warnings"])
          and CO.verify_invariants(rep_uma_oom) == [],
          "r735 P1-5 oversized Windows UMA MoE returns OOM_RISK with no offload flags/env")
    rep_uma_fit = CO.recommend_config(_mk_mod([1000] * 4, 4096), hw_uma, {"ctx": 32768, "slots": 1})
    check(rep_uma_fit["verdict"] == "OK"
          and rep_uma_fit["budget"]["fit_mode"] == "full_vram"
          and CO.verify_invariants(rep_uma_fit) == [],
          "r735 P1-5 fitting Windows UMA MoE stays OK / full_vram")
    hw_mix = _mk_hw("windows", [("gfx1201", 32624, False), ("gfx1151", 24576, True)], 32768, 29491)
    rep_mix_oom = CO.recommend_config(_mk_mod([16000] * 4, 4096), hw_mix, {"ctx": 32768, "slots": 1})
    check(rep_mix_oom["verdict"] == "OOM_RISK"
          and rep_mix_oom["budget"]["fit_mode"] == "oom_risk"
          and not any(f in rep_mix_oom["argv"] for f in ("-cmoe", "-ncmoe", "--moe-cache-mib", "-lme"))
          and CO.verify_invariants(rep_mix_oom) == [],
          "r735 P1-5 mixed dGPU+UMA oversized MoE forbids host offload")

    # --- P1-1 r4: emitted -ts rounded weights govern split, budget & verifier ---
    check(CO._parse_tensor_split("2,1", 2) == [2.0, 1.0]
          and CO._parse_tensor_split("3,2", 2) == [3.0, 2.0]
          and CO._parse_tensor_split("4,3", 2) == [4.0, 3.0]
          and CO._parse_tensor_split("2,0", 2) is None
          and CO._parse_tensor_split("2,abc", 2) is None
          and CO._parse_tensor_split("2,1", 3) is None,
          "r735 P1-1 r4 _parse_tensor_split validates finite positive counts")
    for ts_str, n_layers, exp_counts in (
        ("2,1", 20, [14, 6]),
        ("3,2", 20, [13, 7]),
        ("4,3", 20, [12, 8]),
    ):
        tw = CO._parse_tensor_split(ts_str, 2)
        om_ts = CO._layer_owner_map(tw, n_layers)
        got_ts = [sum(1 for i in range(n_layers) if om_ts[i] == d) for d in range(2)]
        check(got_ts == exp_counts,
              "r735 P1-1 r4 float32 upper_bound split -ts %s (%dL) expected %s, got %s"
              % (ts_str, n_layers, exp_counts, got_ts))

    r4_layers = [2500] * 14 + [5000] + [4000] * 5
    r4_mod = _mk_mod(r4_layers, 30720, arch="qwen3moe")
    for v0, v1 in ((32769, 16384), (32768, 16384)):
        hw_adj = _mk_hw("windows", [("gfx1201", v0, False), ("gfx1201", v1, False)], 131072, 98304)
        rep_adj = CO.recommend_config(r4_mod, hw_adj, {"ctx": 32768, "slots": 1})
        rc_adj = rep_adj["resolved_config"]
        b_adj = rep_adj["budget"]
        fixed_adj = (
            b_adj["dense_mib"] + b_adj["kv_cache_mib"]
            + b_adj["recurrent_state_mib"] + b_adj["compute_scratch_mib"]
        )
        tw_adj = CO._parse_tensor_split(rc_adj["tensor_split"], 2)
        om_adj, ws_adj, deb_adj = CO._layer_split_budgets(
            "windows", False, [float(v0), float(v1)], fixed_adj, 20,
            wddm_runtime_floor=True, split_weights=tw_adj,
        )
        counts_adj = [sum(1 for i in range(20) if om_adj[i] == d) for d in range(2)]
        _ds_adj, dh_adj = CO._layer_split_device_usage(
            om_adj, ws_adj, {i: float(v) for i, v in enumerate(r4_layers)}, 20, 0.0, 0
        )
        gpu1_share_adj = rc_adj["moe_cache_mib"] * (dh_adj[1] / sum(dh_adj))
        check(rc_adj["tensor_split"] == "2,1"
              and counts_adj == [14, 6]
              and gpu1_share_adj <= deb_adj[1] + 1e-6
              and CO.verify_invariants(rep_adj) == [],
              "r735 P1-1 r4 %d+%d uses -ts 2,1 (14/6), GPU1 share %.2f <= %.2f MiB, invariants pass"
              % (v0, v1, gpu1_share_adj, deb_adj[1]))
        f_old_8835 = json.loads(json.dumps(rep_adj))
        f_old_8835["resolved_config"]["moe_cache_mib"] = 8835
        f_old_8835["argv"][f_old_8835["argv"].index("--moe-cache-mib") + 1] = "8835"
        errs_8835 = CO.verify_invariants(f_old_8835)
        check(any("Per-device MoE VRAM invariant violated on GPU 1" in e for e in errs_8835),
              "r735 P1-1 r4 %d+%d rejects forged --moe-cache-mib 8835 on GPU 1" % (v0, v1))
        f_bad_ts = json.loads(json.dumps(rep_adj))
        f_bad_ts["resolved_config"]["tensor_split"] = "bad,1"
        check(any("tensor_split invariant violated" in e for e in CO.verify_invariants(f_bad_ts)),
              "r735 P1-1 r4 %d+%d rejects malformed tensor_split in verify_invariants" % (v0, v1))

    # --- P2-1: forged report invariant interceptions ---
    f_cache_hi = json.loads(json.dumps(rep_2x20))
    f_cache_hi["resolved_config"]["moe_cache_mib"] = 25000
    f_cache_hi["argv"][f_cache_hi["argv"].index("--moe-cache-mib") + 1] = "25000"
    errs_hi = CO.verify_invariants(f_cache_hi)
    check(any("MoE VRAM invariant violated" in e for e in errs_hi)
          and any("Per-device MoE VRAM invariant violated" in e for e in errs_hi),
          "r735 P2-1 rejects tampered cache 25000 under unified WDDM global & per-device budget")

    f_cache_lo = json.loads(json.dumps(rep_p14))
    f_cache_lo["resolved_config"]["moe_cache_mib"] = 27
    check(any("minimum" in e and "--moe-cache-mib" in e for e in CO.verify_invariants(f_cache_lo)),
          "r735 P2-1 rejects illegal positive --moe-cache-mib 27")

    for bad_nc in (0, 21, True):
        f_nc = json.loads(json.dumps(rep_2x20))
        f_nc["resolved_config"]["moe_offload_mode"] = "ncmoe"
        f_nc["resolved_config"]["n_cpu_moe"] = bad_nc
        check(any("n_cpu_moe invariant violated" in e for e in CO.verify_invariants(f_nc)),
              "r735 P2-1 rejects out-of-range n_cpu_moe=%r" % (bad_nc,))

    for bad_nc, bad_tok in (("wrong", "wrong"), (True, "true")):
        f_nc_argv = json.loads(json.dumps(rep_2x20))
        f_nc_argv["resolved_config"]["moe_offload_mode"] = "ncmoe"
        f_nc_argv["resolved_config"]["n_cpu_moe"] = bad_nc
        cmoe_idx = f_nc_argv["argv"].index("-cmoe")
        f_nc_argv["argv"][cmoe_idx:cmoe_idx + 1] = ["-ncmoe", bad_tok]
        errs_nc_argv = CO.verify_invariants(f_nc_argv)
        check(isinstance(errs_nc_argv, list)
              and any("n_cpu_moe invariant violated" in e for e in errs_nc_argv),
              "r735 P2-1 r4 verify_invariants returns violations (no ValueError) for n_cpu_moe=%r"
              % (bad_nc,))

    f_pin_drop = json.loads(json.dumps(rep_p13_pin))
    f_pin_drop["env"].pop("MOE_HOST_POOL_PIN", None)
    check(any("MOE_HOST_POOL_PIN=0" in e for e in CO.verify_invariants(f_pin_drop)),
          "r735 P2-1 rejects missing MOE_HOST_POOL_PIN=0 on sub-GiB WDDM cap")

    f_pin_lme = json.loads(json.dumps(rep_p13_pin))
    f_pin_lme["resolved_config"]["lme_gib"] = 1
    f_pin_lme["argv"] += ["-lme", "1"]
    check(any("sub-GiB" in e or "safe cap" in e for e in CO.verify_invariants(f_pin_lme)),
          "r735 P2-1 rejects -lme 1 on sub-GiB WDDM cap")

    f_lme_slack = json.loads(json.dumps(rep_2x20))
    f_lme_slack["resolved_config"]["lme_gib"] = 25
    f_lme_slack["budget"]["estimated_host_spill_mib"] = 24000.0
    check(any("exceeds" in e and "WDDM" in e for e in CO.verify_invariants(f_lme_slack)),
          "r735 P2-1 rejects Windows -lme exceeding spill without +1024 slack")

    hw_wddm_tight_lme = _mk_hw("windows", [("gfx1201", 32624, False)], 65536, 50000)
    rep_tlme = CO.recommend_config(_mk_mod([15000] * 4, 24000), hw_wddm_tight_lme, {"ctx": 32768, "slots": 1})
    # safe_cap = min(0.45*65536=29491.2, 0.50*65536-13312=19456, 50000-6144=43856) = 19456 -> 19 GiB
    # Injecting 20 GiB (20480 MiB) exceeds safe_cap by 1024 MiB (previously missed by +1024 slack!)
    f_safe_slack = json.loads(json.dumps(rep_tlme))
    f_safe_slack["resolved_config"]["lme_gib"] = 20
    check(any("conservative WDDM cap" in e for e in CO.verify_invariants(f_safe_slack)),
          "r735 P2-1 rejects Windows -lme exceeding safe_cap by 1024 MiB (no slack)")

    f_uma_off = json.loads(json.dumps(rep_uma_oom))
    f_uma_off["budget"]["fit_mode"] = "moe_spill"
    f_uma_off["resolved_config"]["moe_offload_mode"] = "cmoe"
    f_uma_off["argv"].append("-cmoe")
    check(any("UMA invariant violated" in e for e in CO.verify_invariants(f_uma_off)),
          "r735 P2-1 rejects forged moe_spill/-cmoe on UMA device")

    # --- r4 P2-1: float32 cumulative sum overflow in tensor_split ---
    check(CO._parse_tensor_split("3e38,3e38", 2) is None,
          "r4 P2-1 _parse_tensor_split rejects float32 cumulative sum overflow (3e38,3e38)")
    f_ts_overflow = json.loads(json.dumps(rep_2x20))
    f_ts_overflow["resolved_config"]["tensor_split"] = "3e38,3e38"
    if "-ts" in f_ts_overflow["argv"]:
        ts_idx = f_ts_overflow["argv"].index("-ts")
        f_ts_overflow["argv"][ts_idx + 1] = "3e38,3e38"
    else:
        f_ts_overflow["argv"] += ["-ts", "3e38,3e38"]
    ts_ov_errs = CO.verify_invariants(f_ts_overflow)
    check(any("tensor_split invariant violated" in e for e in ts_ov_errs),
          "r4 P2-1 verify_invariants rejects forged tensor_split=3e38,3e38 without OverflowError")

    # --- P3-1: byte-for-byte EXAMPLE-REPORT.md replay verification ---
    ex_path = os.path.join(HERE, "EXAMPLE-REPORT.md")
    with open(ex_path, "r", encoding="utf-8") as fh:
        ex_text = fh.read()

    # Example 1: 30 x 3456 MiB even split, dual 32624 Windows
    m_ex1 = _mk_mod(
        [3456] * 30, 4096, arch="qwen3moe", name="MoE-120B-Q4_K_M",
        path="/models/MoE-120B/MoE-120B-Q4_K_M-00001-of-00002.gguf",
        shards=[
            "/models/MoE-120B/MoE-120B-Q4_K_M-00001-of-00002.gguf",
            "/models/MoE-120B/MoE-120B-Q4_K_M-00002-of-00002.gguf",
        ],
    )
    r_ex1 = CO.recommend_config(m_ex1, hw_2x, {"ctx": 32768, "slots": 1})
    txt_ex1 = CO.format_human_report(r_ex1)
    hdr1 = "config-oracle -- /models/MoE-120B/MoE-120B-Q4_K_M-00001-of-00002.gguf\n"
    s1 = ex_text.index(hdr1)
    e1 = ex_text.index("\n~~~\n", s1) + 1
    check(ex_text[s1:e1] == txt_ex1,
          "r735 P3-1 EXAMPLE-REPORT.md Example 1 replays byte-for-byte identically")

    # Example 2: 10 x 3456 MiB even split, 2048 MiB PLE, dual 32624 Linux
    hw_2x_lin = _mk_hw("linux", [("gfx1201", 32624, False)] * 2, 131072, 98304)
    m_ex2 = _mk_mod(
        [3456] * 10, 4096, ple_mib=2048, arch="qwen3moe", name="MoE-35B-PLE-Q4_K_M",
        path="/models/MoE-35B-PLE/MoE-35B-PLE-Q4_K_M.gguf",
    )
    r_ex2 = CO.recommend_config(m_ex2, hw_2x_lin, {"ctx": 32768, "slots": 1, "shell": "bash"})
    txt_ex2 = CO.format_human_report(r_ex2)
    hdr2 = "config-oracle -- /models/MoE-35B-PLE/MoE-35B-PLE-Q4_K_M.gguf\n"
    s2 = ex_text.index(hdr2)
    e2 = ex_text.index("\n~~~\n", s2) + 1
    check(ex_text[s2:e2] == txt_ex2,
          "r735 P3-1 EXAMPLE-REPORT.md Example 2 replays byte-for-byte identically")

    # Example 3: 6-line JSON preview
    ex3_marker = "--ctx 32768 --slots 1 --json | head -n 6\n"
    s3 = ex_text.index(ex3_marker) + len(ex3_marker)
    e3 = ex_text.index("\n~~~\n", s3)
    ex3_lines = ex_text[s3:e3].splitlines()
    hw_f3 = os.path.join(tmp, "ex3_hw.json")
    mod_f3 = os.path.join(tmp, "ex3_mod.json")
    with open(hw_f3, "w", encoding="utf-8") as fh:
        json.dump(hw_2x_lin, fh)
    with open(mod_f3, "w", encoding="utf-8") as fh:
        json.dump(m_ex2, fh)
    proc_ex3 = subprocess.run(
        [sys.executable, "-B", TOOL, "--hw-json", hw_f3, "--model-json", mod_f3,
         "--ctx", "32768", "--slots", "1", "--json"],
        capture_output=True, text=True, check=False, env=env_np,
    )
    got_ex3_lines = proc_ex3.stdout.splitlines()[:6]
    check(proc_ex3.returncode == 0 and len(ex3_lines) == 6 and got_ex3_lines == ex3_lines,
          "r735 P3-1 EXAMPLE-REPORT.md Example 3 6-line JSON replays byte-for-byte identically")


def run_gpu_arch_tests() -> None:
    """Regression suite for the r741 GPU-arch / active-device-set fixes.

    Measured shape (gfx1201 x3 + gfx1036 iGPU on the primary box, gfx1100 + gfx1036 on fingon):
    the probe reported the APU as gfx1201/gfx1100 with uma=false because it collected every
    rocminfo `Name:` line with a gfx token (agent names AND the `amdgcn-amd-amdhsa--gfx*` ISA
    lines), so the oracle budgeted a phantom 4th device and emitted a spurious heterogeneous -ts.
    """
    # 1. rocminfo parser: only GPU agents count, ISA lines are ignored
    rocminfo_text = "\n".join([
        "=====================",
        "Agent 1",
        "  Name:                    AMD Ryzen 9 9950X3D2 16-Core Processor",
        "  Device Type:             CPU",
        "  ISA Info:",
        "      Name:                    amdgcn-amd-amdhsa--gfx1201",
        "Agent 2",
        "  Name:                    gfx1201",
        "  Device Type:             GPU",
        "  ISA Info:",
        "      Name:                    amdgcn-amd-amdhsa--gfx1201",
        "      Name:                    amdgcn-amd-amdhsa--gfx12-generic",
        "Agent 3",
        "  Name:                    gfx1201",
        "  Device Type:             GPU",
        "  ISA Info:",
        "      Name:                    amdgcn-amd-amdhsa--gfx1201",
        "Agent 4",
        "  Name:                    gfx1201",
        "  Device Type:             GPU",
        "  ISA Info:",
        "      Name:                    amdgcn-amd-amdhsa--gfx1201",
        "Agent 5",
        "  Name:                    gfx1036",
        "  Device Type:             GPU",
        "  ISA Info:",
        "      Name:                    amdgcn-amd-amdhsa--gfx1036",
    ])
    orig_run_cmd = CP._run_cmd_quiet
    try:
        CP._run_cmd_quiet = (
            lambda cmd, timeout=3.0: rocminfo_text if cmd and cmd[0] == "rocminfo" else None
        )
        got_archs = CP._rocminfo_gpu_archs()
        check(got_archs == ["gfx1201", "gfx1201", "gfx1201", "gfx1036"],
              "r741 rocminfo parser keeps GPU agents only (ISA lines ignored): %r" % (got_archs,))
        CP._run_cmd_quiet = lambda cmd, timeout=3.0: None
        check(CP._rocminfo_gpu_archs() == [],
              "r741 rocminfo parser returns [] when rocminfo is unavailable")
    finally:
        CP._run_cmd_quiet = orig_run_cmd

    # 2. rocm-smi PCI map: joined on the PCI address, not the GPU ordinal
    bus_text = (
        "GPU[0]\t: PCI Bus: 0000:03:00.0\n"
        "GPU[1]\t: PCI Bus: 0000:1A:00.0\n"
    )
    name_text = (
        "GPU[0]\t: GFX Version: gfx1100\n"
        "GPU[1]\t: GFX Version: gfx1036\n"
    )

    def _fake_smi(cmd, timeout=3.0):
        if cmd[:2] == ["rocm-smi", "--showbus"]:
            return bus_text
        if cmd[:2] == ["rocm-smi", "--showproductname"]:
            return name_text
        return None

    try:
        CP._run_cmd_quiet = _fake_smi
        smi_map = CP._rocm_smi_pci_archs()
        check(smi_map == {"0000:03:00.0": "gfx1100", "0000:1a:00.0": "gfx1036"},
              "r741 rocm-smi PCI map is keyed by the PCI address: %r" % (smi_map,))
    finally:
        CP._run_cmd_quiet = orig_run_cmd

    # 3. APU archs are UMA facts for every integrated arch, not only gfx1151
    for apu in ("gfx1151", "gfx1036", "gfx1150"):
        arch, uma = CP._map_rdna_name(apu)
        check(arch == apu and uma is True, "r741 %s maps to uma=True" % apu)
    arch_dis, uma_dis = CP._map_rdna_name("gfx1201")
    check(arch_dis == "gfx1201" and uma_dis is False, "r741 gfx1201 maps to uma=False")

    # 4. active set: mixed discrete + unvalidated APU excludes the APU; gfx1151 stays active
    gpu_1201 = {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "card1"}
    gpus_mixed = [
        dict(gpu_1201, index=0, name="card1"),
        dict(gpu_1201, index=1, name="card2"),
        dict(gpu_1201, index=2, name="card3"),
        {"index": 3, "arch": "gfx1036", "vram_mib": 2048, "uma": True, "name": "card4"},
    ]
    active, excluded = CO._active_gpus(gpus_mixed)
    check(len(active) == 3 and len(excluded) == 1 and excluded[0]["arch"] == "gfx1036",
          "r741 active set excludes the unvalidated gfx1036 APU on a 3xR9700 box: %d/%d"
          % (len(active), len(excluded)))
    gpus_1151 = gpus_mixed[:3] + [
        {"index": 3, "arch": "gfx1151", "vram_mib": 2048, "uma": True, "name": "card4"}
    ]
    active2, excluded2 = CO._active_gpus(gpus_1151)
    check(len(active2) == 4 and not excluded2,
          "r741 gfx1151 (the validated APU) stays in the active set")
    active3, excluded3 = CO._active_gpus([gpus_mixed[3]])
    check(len(active3) == 1 and not excluded3,
          "r741 an all-integrated box keeps its only device")

    # 5. recommend_config on the mixed box: 3 active devices, no heterogeneous -ts, no phantom device
    hw_mixed = make_hw("linux", gpus=gpus_mixed, ram_total=93639, ram_avail=73312,
                       cores=16, threads=32, isa="avx512")
    mod_fit = make_model_dict([500] * 10, dense_mib=2048, block_count=10)
    rep_mix = CO.recommend_config(mod_fit, hw_mixed, {"ctx": 8192, "slots": 1})
    rc_mix = rep_mix["resolved_config"]
    check(rep_mix["verdict"] == "OK"
          and rep_mix["budget"]["fit_mode"] == "full_vram"
          and rc_mix["active_gpu_count"] == 3
          and len(rc_mix["excluded_gpus"]) == 1
          and rc_mix["excluded_gpus"][0]["arch"] == "gfx1036"
          and "-ts" not in rep_mix["argv"]
          and any("excluded from the active" in w for w in rep_mix["warnings"])
          and CO.verify_invariants(rep_mix) == [],
          "r741 mixed box recommends on the 3 active devices (no -ts, no phantom rank)")
    txt_mix = CO.format_human_report(rep_mix)
    check("[excluded from the active set: 1 integrated]" in txt_mix,
          "r741 human report marks the excluded integrated device")

    # 6. gfx1151 in the mix keeps the UMA refusal (only gfx1036-class APUs are excluded)
    hw_1151 = make_hw("linux", gpus=gpus_1151, ram_total=93639, ram_avail=73312,
                      cores=16, threads=32, isa="avx512")
    mod_big = make_model_dict([3000] * 20, dense_mib=4096, block_count=20)
    rep_1151 = CO.recommend_config(mod_big, hw_1151, {"ctx": 8192, "slots": 1})
    check(rep_1151["resolved_config"]["active_gpu_count"] == 4
          and rep_1151["budget"]["fit_mode"] != "moe_spill"
          and "-cmoe" not in rep_1151["argv"]
          and "-ncmoe" not in rep_1151["argv"]
          and CO.verify_invariants(rep_1151) == [],
          "r741 gfx1151 in the mix keeps the UMA host-offload refusal")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="config-probe + config-oracle deterministic self-tests")
    ap.add_argument(
        "--real-models",
        action="store_true",
        help="also smoke-test real GGUF models if present locally (skips absent files)",
    )
    args = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="config-oracle-selftest-")
    try:
        run_all_tests(tmp)
        run_split_tests(tmp)
        run_r735_and_example_tests(tmp)
        run_gpu_arch_tests()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if args.real_models:
        real_model_tests()

    if FAILURES:
        print("FAIL: %d/%d check(s) failed" % (FAILURES, CHECKS))
        return 1
    print("OK: config-probe + config-oracle selftest (%d checks passed)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
