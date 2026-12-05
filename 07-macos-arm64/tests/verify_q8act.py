#!/usr/bin/env python3
"""Compare llm-asm (arm64) against a NumPy reference that quantizes activations
to Q8_0 exactly like the FAST_Q8=1 kernels (x86 default and the NEON port).

scripts/verify_ref.py keeps activations in FP32 (= FAST_Q8=0), so its greedy
output drifts from a FAST_Q8=1 engine after some tokens. This reference subclasses
its AsmBinModel and only replaces matvec_q8_f32 with the Q8_0 x Q8_0 math:
    xs = amax/127 (as amax * f32(1/127)), xq = clip(rint(x * (127/amax)), -127, 127)
    out = sum_b f32(int_dot_b) * (ws_b * xs_b)
Everything else (tokenizer, norms, RoPE, attention) is verify_ref's.

usage: verify_q8act.py BIN [--model M] [--prompt P] [--max-tokens N] [--threads T]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import verify_ref as vr  # noqa: E402


class Q8ActModel(vr.AsmBinModel):
    @staticmethod
    def matvec_q8_f32(wq, ws, x):
        M, K = wq.shape
        nb = K // 32
        xb = x.reshape(nb, 32).astype(np.float32)
        amax = np.max(np.abs(xb), axis=1).astype(np.float32)
        xs = (amax * np.float32(0.007874015748031496)).astype(np.float32)
        inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
        xq = np.clip(np.rint((xb * inv[:, None]).astype(np.float32)), -127, 127).astype(np.int32)
        idot = np.einsum("mnb,nb->mn", wq.reshape(M, nb, 32).astype(np.int32), xq, optimize=True)
        return np.sum(idot.astype(np.float32) * (ws * xs[None, :]), axis=1, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--prompt", default="Explain how a CPU cache works in 3 concise sentences.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()

    m = Q8ActModel(a.model)
    ids = m.format_chat_prompt(a.prompt)
    ref_logits, ref_gen = m.generate_greedy(ids, a.max_tokens)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump = tf.name
    try:
        p = subprocess.run([a.bin, "-m", a.model, "-p", a.prompt, "-n", str(a.max_tokens), "-t", str(a.threads),
                            "--dump-logits", dump, "--print-tokens"], capture_output=True, text=True, check=True)
        got = np.fromfile(dump, dtype="<f4")
    finally:
        os.unlink(dump)
    lines = {l.split(":", 1)[0]: l.split(":", 1)[1] for l in p.stderr.splitlines() if ":" in l and l[0].isupper()}
    asm_ids = [int(t) for t in lines.get("PROMPT_TOKENS", "").split(",") if t]
    asm_gen = [int(t) for t in lines.get("GEN_TOKENS", "").split(",") if t]

    d = np.abs(got - ref_logits)
    cos = float(np.dot(got.astype(np.float64), ref_logits) / (np.linalg.norm(got) * np.linalg.norm(ref_logits)))
    top10 = np.argsort(got)[-10:][::-1].tolist() == np.argsort(ref_logits)[-10:][::-1].tolist()
    prefix = 0
    for x, y in zip(asm_gen, ref_gen):
        if x != y:
            break
        prefix += 1
    print(f"prompt_tok_match : {asm_ids == ids}")
    print(f"logits max_abs   : {d.max():.6f}   mean_abs: {d.mean():.7f}")
    print(f"cosine_similarity: {cos:.9f}")
    print(f"top10_match      : {top10}")
    print(f"top5_match       : {np.argsort(got)[-5:][::-1].tolist() == np.argsort(ref_logits)[-5:][::-1].tolist()}")
    print(f"greedy prefix    : {prefix}/{len(ref_gen)} (asm generated {len(asm_gen)})")
    print("\n".join(l for l in p.stderr.splitlines() if l.startswith("[llm-asm]")))
    # Q8_0 activation rounding amplifies 1-ulp sum-order differences: on the default
    # prompt the reference against itself with only rmsnorm's sum of squares in f64
    # gives cos 0.99965, so cos > 0.99999 is unreachable here. The Q8 kernel itself
    # is checked at real shapes by tests/test_q8_shapes.py (rel err ~1e-7), and the
    # whole engine by --exact against scripts/verify_ref.py (cos 1.0, every token).
    top5 = np.argsort(got)[-5:][::-1].tolist() == np.argsort(ref_logits)[-5:][::-1].tolist()
    ok = asm_ids == ids and cos > 0.999 and top5 and prefix >= 8
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
