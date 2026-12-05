#!/usr/bin/env python3
"""--gpu vs CPU --exact on the real model: prefill logits and greedy tokens.

Covers what `make verify` (25-token prompt, one turn) does not: long prompts
(several batched-prefill chunks, many attention parts), long generations
(attention part boundaries during decode) and --chat turns with pos0 > 0.

  compare_gpu_cpu.py build/llm-asm --model M.asmbin
Pass criteria per case: prefill logits cos >= 0.99999, top-10 ids equal,
generated token ids equal. Exit 1 on any failure.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np


def gen_tokens(stderr):
    m = re.findall(r"GEN_TOKENS:\s*([0-9,]*)", stderr)
    return [int(t) for t in m[-1].split(",") if t] if m else []


def run(binp, model, mode, prompt, n, ctx, dump):
    cmd = [binp, mode, "-m", model, "-p", prompt, "-n", str(n), "-c", str(ctx),
           "--print-tokens", "--dump-logits", dump]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr)
        raise SystemExit(f"{mode} run failed")
    return gen_tokens(p.stderr), np.fromfile(dump, np.float32)


def run_chat(binp, model, mode, turns, n, ctx):
    cmd = [binp, mode, "-m", model, "-n", str(n), "-c", str(ctx), "--chat", "--print-tokens"]
    p = subprocess.run(cmd, input="\n".join(turns) + "\n/quit\n", capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr)
        raise SystemExit(f"{mode} chat failed")
    return [[int(t) for t in m.split(",") if t] for m in re.findall(r"GEN_TOKENS:\s*([0-9,]*)", p.stderr)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    fox = " ".join(["The quick brown fox jumps over the lazy dog."] * 40)
    cases = [
        ("short", "Hello!", 64, 2048),
        ("count-600", "Count from 1 to 3000, one number per line, no commentary.", 600, 2048),
        ("long-prompt", fox + " Summarise the text above.", 64, 2048),
        ("small-ctx", fox[:600], 32, 512),
    ]
    ok = True
    with tempfile.TemporaryDirectory() as d:
        for name, prompt, n, ctx in cases:
            tc, lc = run(a.bin, a.model, "--exact", prompt, n, ctx, os.path.join(d, "c"))
            tg, lg = run(a.bin, a.model, "--gpu", prompt, n, ctx, os.path.join(d, "g"))
            cos = float(np.dot(lc.astype(np.float64), lg) / (np.linalg.norm(lc) * np.linalg.norm(lg)))
            top = np.array_equal(np.argsort(-lc)[:10], np.argsort(-lg)[:10])
            same = sum(1 for x, y in zip(tc, tg) if x == y) if tc == tg else next(
                (i for i, (x, y) in enumerate(zip(tc, tg)) if x != y), min(len(tc), len(tg)))
            good = cos >= 0.99999 and top and tc == tg
            ok &= good
            print(f"[{'PASS' if good else 'FAIL'}] {name:12s} cos={cos:.9f} top10={top} "
                  f"tokens {same}/{max(len(tc), len(tg))} equal")
    turns = ["What is the capital of France? Answer briefly.",
             "And of Germany? Then list three rivers there.",
             "Write a haiku about both cities."]
    cc = run_chat(a.bin, a.model, "--exact", turns, 96, 2048)
    cg = run_chat(a.bin, a.model, "--gpu", turns, 96, 2048)
    good = cc == cg and len(cc) == len(turns)
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] chat-3-turns turns={len(cg)} "
          f"tokens per turn {[len(t) for t in cg]} equal={cc == cg}")
    print("ALL GPU==CPU PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
