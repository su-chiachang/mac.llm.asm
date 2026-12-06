#!/usr/bin/env python3
"""CPU batched prefill (M5.4) vs --no-batch (token by token): the prefill
logits (--dump-logits), the final hidden state (--dump-hidden) and the greedy
tokens must be byte-identical, for prompt lengths around the CPU_PB = 32 chunk
edges, several thread counts, and a multi-turn --chat session (later turns
prefill on top of an existing KV cache). Also prints both prefill rates.

usage: compare_prefill.py build/llm-asm --model model.asmbin"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run(binp, model, args, stdin=None):
    p = subprocess.run([binp, "-m", model, *args], input=stdin, capture_output=True, check=True)
    return p.stdout, p.stderr.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for n in (1, 2, 31, 32, 33, 64, 65, 97, 500):
            prompt = " a" * n  # --raw: one token per word
            for t in (1, 3, 8):
                res = {}
                for mode in ("batch", "nobatch"):
                    extra = ["--no-batch"] if mode == "nobatch" else []
                    lg, hd = td / f"{mode}.lg", td / f"{mode}.hd"
                    _, err = run(a.bin, a.model, ["--raw", "-p", prompt, "-n", "8", "-t", str(t), "--print-tokens",
                                                  "--dump-logits", str(lg), "--dump-hidden", str(hd), *extra])
                    gen = re.search(r"GEN_TOKENS:[0-9,]*", err).group(0)
                    npt = len(re.search(r"PROMPT_TOKENS:([0-9,]*)", err).group(1).split(","))
                    res[mode] = (lg.read_bytes(), hd.read_bytes(), gen, npt)
                b, s = res["batch"], res["nobatch"]
                same = b[0] == s[0] and b[1] == s[1] and b[2] == s[2] and len(b[0]) > 0 and len(b[1]) > 0
                ok &= same and b[3] == n
                print(f"prompt {b[3]:4d} tokens, -t {t}: logits {len(b[0])} B, hidden {len(b[1])} B, "
                      f"tokens {'identical' if same else 'DIFFERENT'}")
        chat = (b"Name three colors.\nNow name three animals and explain why each is interesting.\n"
                b"/think\nWhat is 12 times 13?\n/quit\n")
        outs = [run(a.bin, a.model, ["--chat", "-n", "60", *f], stdin=chat)[0] for f in ([], ["--no-batch"])]
        ok &= outs[0] == outs[1] and len(outs[0]) > 0
        print(f"chat, 3 turns: {'identical' if outs[0] == outs[1] else 'DIFFERENT'}")
        long_p = " ".join(["The quick brown fox jumps over the lazy dog near the river bank."] * 40)
        for f in ([], ["--no-batch"]):
            run(a.bin, a.model, ["-p", long_p, "-n", "1", *f])  # warm the page cache
            _, err = run(a.bin, a.model, ["-p", long_p, "-n", "1", *f])
            print(f"{'--no-batch' if f else 'batched   '} {re.search(r'prefill: .*', err).group(0)}")
    print("compare_prefill:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
