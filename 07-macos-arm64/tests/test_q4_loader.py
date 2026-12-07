#!/usr/bin/env python3
"""Loader rules for .asmbin v4 (Q4), as shared/transformer.asm model_init /
model_check: each case clones a real file (APFS clone, no data copy), patches
header bytes and checks that llm-asm loads it or refuses it with the expected
error line.

usage: test_q4_loader.py BIN --q4 Q4_0.asmbin --q4emb Q4_0_EMBED.asmbin --q8 Q8_0.asmbin
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

TIED, QKN, FP16, Q4L, Q4E, Q4K = 1, 2, 4, 8, 16, 32
UNSUP = "error: unsupported model"
BADVER = "error: not an .asmbin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--q4", required=True, help="Q4_0 layers, Q8_0 embedding")
    ap.add_argument("--q4emb", required=True, help="Q4_0 layers and Q4_0 embedding")
    ap.add_argument("--q8", required=True, help="a v2 Q8_0 file")
    a = ap.parse_args()
    cases = [  # name, source, {offset: (fmt, value)}, expected first stderr/stdout line prefix (None = loads)
        ("unpatched Q4_0", a.q4, {}, None),
        ("mask 0 = all seven", a.q4, {120: ("I", 0)}, None),
        ("q|k|v only partly Q4", a.q4, {120: ("I", 0x01)}, UNSUP),
        ("gate|up only partly Q4", a.q4, {120: ("I", 0x10)}, UNSUP),
        ("v4 without fp16 scales", a.q4, {60: ("I", TIED | QKN | Q4L)}, UNSUP),
        ("v4 without Q4 flags", a.q4, {60: ("I", TIED | QKN | FP16)}, UNSUP),
        ("Q4_K without Q4 layers", a.q4emb, {60: ("I", TIED | QKN | FP16 | Q4E | Q4K)}, UNSUP),
        ("Q4 embedding, untied head", a.q4emb, {60: ("I", QKN | FP16 | Q4L | Q4E), 112: ("Q", 4096)}, UNSUP),
        ("Q4 flag on a v2 file", a.q8, {60: ("I", TIED | QKN | FP16 | Q4L)}, UNSUP),
        # v3 is Qwen3.5 (model35.S): a Qwen3 v4 header relabelled 3 fails its checks
        ("Q4 file relabelled version 3", a.q4, {4: ("I", 3)}, UNSUP),
        ("version 5", a.q4, {4: ("I", 5)}, BADVER),
        ("unknown flag bit 64", a.q4, {60: ("I", TIED | QKN | FP16 | Q4L | 64)}, UNSUP),
    ]
    ok = True
    with tempfile.TemporaryDirectory() as td:
        for name, src, patch, want in cases:
            dst = os.path.join(td, "m.asmbin")
            if os.path.exists(dst):
                os.remove(dst)
            if subprocess.run(["cp", "-c", src, dst], capture_output=True).returncode:
                shutil.copyfile(src, dst)
            with open(dst, "r+b") as f:
                for off, (fmt, val) in patch.items():
                    f.seek(off)
                    f.write(struct.pack("<" + fmt, val))
            p = subprocess.run([a.bin, "-m", dst, "-p", "hi", "-n", "1"], capture_output=True)
            err = p.stderr.decode("utf-8", "replace")
            first = next((l for l in err.splitlines() if l.startswith("error")), "")
            good = (p.returncode == 0 and not first) if want is None else (p.returncode != 0 and first.startswith(want))
            ok &= good
            print(f"{'ok  ' if good else 'FAIL'} {name:28s} -> {first or 'loads, rc 0'}")
    # Q4 has no CPU --exact kernel (as x86 FAST_Q8=0); --gpu runs it (Q4 x FP32)
    for flag, refused in (("--exact", True), ("--gpu", False)):
        p = subprocess.run([a.bin, "-m", a.q4, flag, "-p", "hi", "-n", "1"], capture_output=True)
        good = (p.returncode != 0 and b"Q4 models" in p.stderr) if refused else p.returncode == 0
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} Q4 with {flag:8s} {'refused' if refused else 'runs':8s} -> rc {p.returncode}")
    print("test_q4_loader:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
