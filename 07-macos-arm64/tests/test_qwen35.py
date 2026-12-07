#!/usr/bin/env python3
"""Qwen3.5 (.asmbin v3, M6; engine/model35.S, engine/forward35.S,
kernels/deltanet.S) against tests/ref_qwen35_asmbin.py and the HF golden.

  --synth Q3.asmbin   fabricated 8-layer hybrid (tests/make_synth35.py, two
                      full-attention layers) built from a Qwen3 tokenizer:
      1. x after every layer at every prompt position == the NumPy reference
         on the same Q8_0 weights: --exact (f32 activations) to 1e-4 relative,
         the default Q8 mode (activations rounded to Q8_0 in the reference too)
         to 2e-2 RMS relative; logits, argmax;
      2. logits identical for -t 1 / 3 / default;
      3. damaged copies -> the expected error line (exit 2); --gpu -> refused.
  --model 2B.asmbin   the exported Qwen3.5-2B (scripts/export_weights.py):
      4. the golden prompt (scripts/qwen35/golden_2b.json): PROMPT_TOKENS ==
         the HF prompt ids; greedy GEN_TOKENS == the HF ids up to EOS
         ("Hello there!"), default and --exact; first-position top-5 logits
         vs HF float32;
      5. the same prompt layer by layer vs the NumPy reference: --exact to
         1e-4 element-wise; the default mode to 0.1 RMS relative (int8 rounding
         flips between engine and emulation grow over 24 layers to the size
         of the W8A8 error itself, 3-6% RMS: a bound, not an exact check);
      6. --think appends <think>\\n (Qwen3.5 template); a two-turn --chat.

usage: test_qwen35.py BIN [--synth Q3.asmbin] [--model 2B.asmbin] [--golden G.json]
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref_qwen35_asmbin as R  # noqa: E402

OK = True


def check(good, msg):
    global OK
    OK &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {msg}")


def run(bin_, model, prompt, flags=(), n=1, td=None):
    lay, lg = os.path.join(td, "l.bin"), os.path.join(td, "g.bin")
    p = subprocess.run([bin_, "-m", model, "-p", prompt, "-n", str(n), "--print-tokens",
                        "--dump-layers", lay, "--dump-logits", lg, *flags], capture_output=True)
    err = p.stderr.decode("utf-8", "replace")
    ids = lambda k: [int(i) for i in re.search(k + r":([\d,]*)", err)[1].split(",") if i]  # noqa: E731
    return dict(rc=p.returncode, out=p.stdout, err=err, prompt=ids("PROMPT_TOKENS"), gen=ids("GEN_TOKENS"),
                layers=np.fromfile(lay, np.float32), logits=np.fromfile(lg, np.float32))


def layer_check(bin_, model, prompt, td, tol_exact, tol_q8, tag):
    m = R.V3(model)
    for flags, act, tol in ((("--exact",), "f32", tol_exact), ((), "q8", tol_q8)):
        r = run(bin_, model, prompt, flags, 1, td)
        T = len(r["prompt"])
        got = r["layers"].reshape(-1, m.nl, m.dim)[:T]
        ref, lg = R.forward(m, r["prompt"], act)
        if act == "f32":  # element-wise, relative to the largest |x| of the position
            err = [float((np.abs(got[:, l] - ref[:, l]).max(1) / np.abs(ref[:, l]).max(1)).max())
                   for l in range(m.nl)]
        else:  # Q8 rounding flips grow with depth: RMS of the difference over RMS of x
            err = [float((np.linalg.norm(got[:, l] - ref[:, l], axis=1) / np.linalg.norm(ref[:, l], axis=1)).max())
                   for l in range(m.nl)]
        worst = int(np.argmax(err))
        dl = float(np.abs(r["logits"] - lg).max())
        same = r["logits"][:m.npick].argmax() == lg[:m.npick].argmax()
        check(r["rc"] == 0 and max(err) < tol and same,
              f"[{tag} {act:3s}] {T} positions x {m.nl} layers vs NumPy: {'max' if act == 'f32' else 'rms'} rel err "
              f"{max(err):.1e} "
              f"(layer {worst}, type {m.types[worst]}), logits max |diff| {dl:.2e}, argmax {'==' if same else '!='}")


def synth_tests(a, td):
    model = os.path.join(td, "s35.asmbin")
    subprocess.run([sys.executable, os.path.join(HERE, "make_synth35.py"), a.synth, model, "--layers", "8",
                    "--seed", "3"], check=True, capture_output=True)
    layer_check(a.bin, model, "Hi there, 世界 — ok?\n\tx", td, 1e-4, 2e-2, "synth")
    outs = [run(a.bin, model, "Hello world, how are you", ("-t", t), 8, td)["logits"].tobytes()
            for t in ("1", "3", "0")]
    check(outs[0] == outs[1] == outs[2], "logits identical for -t 1 / 3 / all performance cores")
    p = subprocess.run([a.bin, "-m", model, "-p", "hi", "-n", "1", "--gpu"], capture_output=True)
    check(p.returncode != 0 and b"--gpu does not run Qwen3.5" in p.stderr, "--gpu with a v3 model is refused")
    # damaged copies
    raw = open(model, "rb").read()
    size, nl = len(raw), 8
    desc = lambda l, i: 256 + l * 136 + 8 + 8 * i  # noqa: E731
    E2, E6, E7 = "error: model file is shorter", "error: unsupported model", "error: a tensor or tokenizer"
    E4 = "error: model header has invalid"
    cases = [("truncated to 200 B", 200, {}, E2), ("truncated by 4 KiB", size - 4096, {}, E2),
             ("descriptor table past the end", None, {128: struct.pack("<Q", size - 64)}, E7),
             ("full-attn W_out past the end", None, {desc(3, 3): struct.pack("<Q", size - 1024)}, E7),
             ("DeltaNet W_a past the end", None, {desc(0, 11): struct.pack("<Q", size - 64)}, E7),
             ("W_down offset wraps", None, {desc(1, 5): struct.pack("<Q", (1 << 64) - 64)}, E7),
             ("unknown flag bit", None, {60: struct.pack("<I", 7 | 0x100)}, E6),
             ("unknown flags2 bit", None, {168: struct.pack("<I", 3 | 8)}, E6),
             ("rot_dim > head_dim", None, {164: struct.pack("<I", 272)}, E6),
             ("im_end id >= argmax limit", None, {184: struct.pack("<I", 151669)}, E6),
             ("argmax limit > vocab", None, {212: struct.pack("<I", 1 << 20)}, E6),
             ("unknown layer type", None, {256 + 3 * 136: struct.pack("<I", 7)}, E6),
             ("type disagrees with the mask", None, {136: struct.pack("<Q", 0)}, E6),
             ("DeltaNet Dk 64", None, {152: struct.pack("<I", 64)}, E6),
             ("n_layers 0", None, {16: struct.pack("<I", 0)}, E4)]
    for name, trunc, patch, want in cases:
        b = bytearray(raw if trunc is None else raw[:trunc])
        for off, v in patch.items():
            b[off:off + len(v)] = v
        dst = os.path.join(td, "bad.asmbin")
        open(dst, "wb").write(b)
        p = subprocess.run([a.bin, "-m", dst, "-p", "hi", "-n", "1"], capture_output=True)
        first = next((l for l in p.stderr.decode().splitlines() if l.startswith("error")), "")
        check(p.returncode == 2 and first.startswith(want), f"{name:32s} -> {first or p.returncode}")


def real_tests(a, td):
    g = json.load(open(a.golden))
    prompt = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", g["prompt_text"], re.S)[1]
    want = g["generated_token_ids"][:g["first_eos_index_in_generated"]]
    for flags in ((), ("--exact",)):
        r = run(a.bin, a.model, prompt, flags, 16, td)
        tag = " ".join(flags) or "default"
        check(r["prompt"] == g["prompt_token_ids"], f"[{tag}] prompt ids == HF ({len(r['prompt'])})")
        check(r["gen"] == want, f"[{tag}] greedy {r['gen']} == HF {want}: {r['out'][:-1].decode()!r}")
        top = [(t["id"], t["logit"]) for t in g["first_position_top5"]]
        got = [(int(i), float(r["logits"][i])) for i in np.argsort(-r["logits"][:248077])[:5]]
        d = max(abs(float(r["logits"][i]) - v) for i, v in top)
        check(got[0][0] == top[0][0] and d < 0.5,
              f"[{tag}] first position: top-1 {got[0][0]}, HF top-5 logits within {d:.3f}; top-5 {got}")
    layer_check(a.bin, a.model, prompt, td, 1e-4, 0.1, "2B")
    p = subprocess.run([a.bin, "-m", a.model, "-p", "Hi", "-n", "1", "--think", "--print-tokens"], capture_output=True)
    ids = re.search(r"PROMPT_TOKENS:([\d,]*)", p.stderr.decode())[1].split(",")
    check([int(i) for i in ids[-2:]] == [248068, 198], f"--think ends the prompt with <think>\\n: {ids[-3:]}")
    p = subprocess.run([a.bin, "-m", a.model, "--chat", "-n", "48"], input=b"My name is Ada. Reply OK.\n"
                       b"What is my name? Answer with one word.\n", capture_output=True, timeout=600)
    check(p.returncode == 0 and b"Ada" in p.stdout.split(b"\n", 1)[-1],
          f"--chat two turns, the second recalls the first: {p.stdout.decode()[-80:]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--synth")
    ap.add_argument("--model")
    ap.add_argument("--golden", default=os.path.join(HERE, "..", "..", "scripts", "qwen35", "golden_2b.json"))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        if a.synth:
            synth_tests(a, td)
        if a.model:
            real_tests(a, td)
    print("test_qwen35:", "PASS" if OK else "FAIL")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
