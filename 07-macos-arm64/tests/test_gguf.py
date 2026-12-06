#!/usr/bin/env python3
"""GGUF direct loading (M5.5, engine/gguf.S) against tests/gguf_to_asmbin.py.

  1. image: `llm-asm -m X.gguf --write-asmbin` is byte-identical to the
     reference converter's .asmbin v2;
  2. runs: -m X.gguf and -m REF.asmbin give byte-identical logits, prompt and
     generated tokens in the default, --exact, --no-batch and --gpu modes
     (the GGUF path also drops the file mapping and wraps the image for Metal);
  3. --asmbin EXPORTED (scripts/export_weights.py from the HF checkpoint of
     the same model): the tokenizer blob must be byte-identical (GGUF tokens /
     merges -> the same tables as tokenizer.json), the header equal; the Q8_0
     codes differ only where ggml and the exporter round differently (ggml:
     x * (1 / d_f32); exporter: x * (1 / fp16(d))), which is reported;
  4. refusals: patched APFS clones of the GGUF give the expected error line.

The numerics of the image itself are checked by `make verify MODEL=REF.asmbin`.

usage: test_gguf.py BIN --gguf X.gguf --ref REF.asmbin [--asmbin EXPORTED.asmbin] [--no-refusals]
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_to_asmbin as g2a  # noqa: E402

PROMPTS = ("Explain how a CPU cache works in 3 concise sentences.",
           "翻譯成英文：今天天氣很好 🌤️, naïve café — ok?\ttabs\n\nand  spaces")
MODES = ((), ("--exact",), ("--no-batch",), ("--gpu",))
E_VER, E_TRUNC, E_DIM, E_RANGE = "error: not an .asmbin", "error: model file is shorter", \
    "error: model header has invalid", "error: a tensor or tokenizer table"
E_GGUF = "error: unsupported GGUF"


def run(bin_, model, prompt, flags, n=16):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump = tf.name
    try:
        p = subprocess.run([bin_, "-m", model, "-p", prompt, "-n", str(n), "--dump-logits", dump,
                            "--print-tokens", *flags], capture_output=True)
        with open(dump, "rb") as f:
            logits = f.read()
    finally:
        os.unlink(dump)
    err = p.stderr.decode("utf-8", "replace")
    toks = [l for l in err.splitlines() if l.startswith(("PROMPT_TOKENS", "GEN_TOKENS"))]
    return p.returncode, logits, toks, p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ref", required=True, help="tests/gguf_to_asmbin.py output for --gguf")
    ap.add_argument("--asmbin", help="export_weights.py output for the same model")
    ap.add_argument("--no-refusals", action="store_true", help="skip 4. (fixtures without the 0.6B names)")
    a = ap.parse_args()
    ok = True

    def check(good, msg):
        nonlocal ok
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {msg}")

    # 1. image
    with open(a.ref, "rb") as f:
        ref = f.read()
    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "img.asmbin")
        p = subprocess.run([a.bin, "-m", a.gguf, "--write-asmbin", img], capture_output=True)
        got = open(img, "rb").read() if p.returncode == 0 else b""
    same = got == ref
    where = ""
    if not same and got:
        n = min(len(got), len(ref))
        d = np.nonzero(np.frombuffer(got[:n], np.uint8) != np.frombuffer(ref[:n], np.uint8))[0]
        where = f" (sizes {len(got)} / {len(ref)}, first diff at {d[0] if d.size else n})"
    check(same, f"--write-asmbin image == gguf_to_asmbin.py ({len(ref):,} B){where}")

    # 2. runs
    for flags in MODES:
        for i, prompt in enumerate(PROMPTS):
            r1 = run(a.bin, a.gguf, prompt, flags)
            r2 = run(a.bin, a.ref, prompt, flags)
            good = r1[0] == 0 and r1 == r2 and len(r1[1]) > 0
            check(good, f"gguf == ref.asmbin  {' '.join(flags) or 'default':10s} prompt {i}: "
                        f"logits {len(r1[1]) // 4} f32, {r1[3][:40]!r}")

    # 3. vs the exporter (HF checkpoint)
    if a.asmbin:
        with open(a.asmbin, "rb") as f:
            ex = f.read()
        h1, h2 = struct.unpack_from("<4s9I2f4I6Q", ref), struct.unpack_from("<4s9I2f4I6Q", ex)
        names = "magic ver dim hid nl nh nkv hd vocab maxseq eps theta eos1 eos2 htmask flags " \
                "off_tok off_emb off_layers stride off_fn size".split()
        diff = [f"{n}: {x} vs {y}" for n, x, y in zip(names, h1, h2) if x != y]
        check(not diff, f"header == exporter's {'' if not diff else diff}")
        t0, t1 = h1[16], h1[17]
        check(ref[t0:t1] == ex[h2[16]:h2[17]], f"tokenizer blob == exporter's ({t1 - t0:,} B)")
        # embedding codes / scales
        vocab, dim = h1[8], h1[2]
        rs = dim + dim // 16
        e1 = np.frombuffer(ref, np.uint8, vocab * rs, h1[17]).reshape(vocab, rs)
        e2 = np.frombuffer(ex, np.uint8, vocab * rs, h2[17]).reshape(vocab, rs)
        c1, c2 = e1[:, :dim].view(np.int8).astype(np.int16), e2[:, :dim].view(np.int8).astype(np.int16)
        s1 = e1[:, dim:].copy().view("<f2").astype(np.float32)
        s2 = e2[:, dim:].copy().view("<f2").astype(np.float32)
        dc = np.abs(c1 - c2)
        print(f"     embedding vs exporter: scales equal {np.mean(s1 == s2):.4%}, codes equal "
              f"{np.mean(dc == 0):.4%}, max |code diff| {dc.max()} (ggml vs exporter rounding)")
        check(dc.max() <= 1 and np.mean(s1 == s2) > 0.99, "embedding = exporter's up to 1 code step")

    if a.no_refusals:
        print("test_gguf:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    # 4. refusals
    where = {}
    g2a.read_gguf(a.gguf, where)
    vt = lambda k: where[k][1]  # noqa: E731  value position (strings: u64 len first)
    tinfo = lambda n: where[n]  # noqa: E731  n_dims position
    size = os.path.getsize(a.gguf)
    cases = [  # name, {offset: bytes} or ("truncate", n), expected error prefix
        ("GGUF version 1", {4: struct.pack("<I", 1)}, E_VER),
        ("GGUF version 4", {4: struct.pack("<I", 4)}, E_VER),
        ("architecture qwen2", {vt("general.architecture") + 8: b"qwen2"}, E_GGUF),
        ("tokenizer model not gpt2", {vt("tokenizer.ggml.model") + 8: b"gpX2"}, E_GGUF),
        ("attn_q is Q4_K (type 12)", {tinfo("blk.0.attn_q.weight") + 4 + 16: struct.pack("<I", 12)}, E_GGUF),
        ("attn_norm is F16 (type 1)", {tinfo("blk.3.attn_norm.weight") + 4 + 8: struct.pack("<I", 1)}, E_GGUF),
        ("ffn_up missing (renamed)", {tinfo("blk.5.ffn_up.weight") - 9: b"uq"}, E_GGUF),
        ("token_embd dims[0] != dim", {tinfo("token_embd.weight") + 4: struct.pack("<Q", 2048)}, E_GGUF),
        ("tensor offset past the end", {tinfo("blk.27.ffn_down.weight") + 4 + 16 + 4:
                                        struct.pack("<Q", 1 << 40)}, E_RANGE),
        ("block_count 0", {vt("qwen3.block_count"): struct.pack("<I", 0)}, E_DIM),
        ("embedding_length 1000", {vt("qwen3.embedding_length"): struct.pack("<I", 1000)}, E_DIM),
        ("token piece not byte-level", {where["tokenizer.ggml.tokens"][1] + 12 + 8: b" "}, E_GGUF),
        ("truncated in the metadata", ("truncate", 4096), E_TRUNC),
        ("truncated in the tensor data", ("truncate", size // 2), E_RANGE),
    ]
    with tempfile.TemporaryDirectory() as td:
        for name, patch, want in cases:
            dst = os.path.join(td, "m.gguf")
            if os.path.exists(dst):
                os.remove(dst)
            if subprocess.run(["cp", "-c", a.gguf, dst], capture_output=True).returncode:
                shutil.copyfile(a.gguf, dst)
            if isinstance(patch, tuple):
                os.truncate(dst, patch[1])
            else:
                with open(dst, "r+b") as f:
                    for off, b in patch.items():
                        f.seek(off)
                        f.write(b)
            p = subprocess.run([a.bin, "-m", dst, "-p", "hi", "-n", "1"], capture_output=True)
            err = p.stderr.decode("utf-8", "replace")
            first = next((l for l in err.splitlines() if l.startswith("error")), "")
            check(p.returncode == 2 and first.startswith(want), f"{name:30s} -> {first or f'rc {p.returncode}'}")
    print("test_gguf:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
