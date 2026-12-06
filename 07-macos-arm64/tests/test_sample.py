#!/usr/bin/env python3
"""Check _sample_top_p (build/test_sample) — protocol in tests/test_sample.S.

The kernel follows shared/math.asm sample_top_p: probs = softmax(logits/temp),
u = (xorshift64* >> 40) * 2^-24, then either the full CDF (1 - topp <= 1e-5) or
the kept set p >= max_p * (1 - topp) with target u * kept_sum. Checks:
  * probs vs a float64 softmax (abs 2e-5, rel 5e-5 where p > 1e-3: float32
    sum over up to 151,936 terms),
  * the RNG state after N draws equals the reference xorshift64* stream,
  * every token equals the selection rule replayed on the kernel's own probs
    (sequential float32 sums, same comparisons) — exact,
  * the empirical distribution follows the kept, renormalized probs
    (total variation < 0.08, checked when draws >= 50 x tokens with p > 1e-4).
"""
import subprocess
import sys

import numpy as np

M64 = (1 << 64) - 1
MUL = 0x2545F4914F6CDD1D


def xorshift(s):
    s ^= s >> 12
    s ^= (s << 25) & M64
    s ^= s >> 27
    return s, (((s * MUL) & M64) >> 40)


def select(probs, u_bits, topp):
    f32 = np.float32
    u = f32(f32(u_bits) * f32(5.960464477539063e-8))
    one_m = f32(f32(1.0) - f32(topp))
    if one_m <= f32(1e-5):
        cum = np.cumsum(probs, dtype=np.float32)  # sequential float32
        hit = np.nonzero(cum >= u)[0]
        return int(hit[0]) if hit.size else len(probs) - 1, None
    thr = f32(f32(probs.max() * f32(1.0)) * one_m)
    kept = probs >= thr
    kp = probs[kept]
    kept_sum = np.cumsum(kp, dtype=np.float32)[-1]
    target = f32(u * kept_sum)
    idx = np.nonzero(kept)[0]
    cum = np.cumsum(kp, dtype=np.float32)
    hit = np.nonzero(cum >= target)[0]
    return int(idx[hit[0]]) if hit.size else int(idx[-1]), kept


def main():
    binp = sys.argv[1] if len(sys.argv) > 1 else "build/test_sample"
    rng = np.random.default_rng(11)
    cases = [
        # vocab, seed, draws, temp, topp, logits
        (1000, 42, 4000, 0.8, 0.95, rng.normal(0, 3, 1000)),
        (1000, 7, 4000, 1.0, 1.0, rng.normal(0, 1, 1000)),      # full CDF
        (37, 1, 4000, 0.5, 0.5, rng.normal(0, 2, 37)),          # odd vocab, tight cutoff
        (151936, 1337, 64, 0.7, 0.9, rng.normal(0, 4, 151936)),  # Qwen3 vocab
        (5, 99, 2000, 2.0, 0.99999, np.array([1, 2, 3, 2, 1.0])),
        (3, 5, 50, 0.01, 0.95, np.array([0.0, 10.0, 9.99])),     # near-greedy
    ]
    payload = b""
    for v, seed, n, t, p, lg in cases:
        payload += np.array([v, seed, n], "<u8").tobytes() + np.array([t, p], "<f4").tobytes()
        payload += lg.astype("<f4").tobytes()
    payload += np.zeros(1, "<u8").tobytes()
    raw = subprocess.run([binp], input=payload, capture_output=True, check=True).stdout

    off, ok = 0, True
    for v, seed, n, t, p, lg in cases:
        toks = np.frombuffer(raw, "<u4", n, off).astype(np.int64); off += 4 * n
        state = int(np.frombuffer(raw, "<u8", 1, off)[0]); off += 8
        probs = np.frombuffer(raw, "<f4", v, off).copy(); off += 4 * v

        # logits * (1/temp) rounded to float32 exactly as the kernel (and x86) do;
        # the rest is exp in float64 vs fast_expf + a float32 sum over the vocab
        x = (lg.astype(np.float32) * (np.float32(1) / np.float32(t))).astype(np.float64)
        ref = np.exp(x - x.max()); ref /= ref.sum()
        big = ref > 1e-3
        p_rel = float(np.max(np.abs(probs[big] - ref[big]) / ref[big]))
        p_abs = float(np.max(np.abs(probs - ref)))

        s, bits = seed, []
        for _ in range(n):
            s, b = xorshift(s)
            bits.append(b)
        exp_toks, kept = [], None
        for b in bits:
            tk, kept = select(probs, b, p)
            exp_toks.append(tk)
        mism = int(np.sum(np.array(exp_toks) != toks))

        w = probs * (kept if kept is not None else 1)
        w = w / w.sum()
        hist = np.bincount(toks, minlength=v) / n
        tv = 0.5 * float(np.abs(hist - w).sum())
        support = int(np.count_nonzero(w > 1e-4))
        tv_gate = 0.08 if n >= 50 * support else 1.0  # only meaningful with many draws per token
        good = p_rel < 5e-5 and p_abs < 2e-5 and state == s and mism == 0 and tv < tv_gate
        ok &= good
        print(f"vocab={v:6d} temp={t:<5} topp={p:<7} draws={n:4d}  probs rel={p_rel:.1e} abs={p_abs:.1e}  "
              f"rng {'ok' if state == s else 'BAD'}  token mismatches={mism}  "
              f"TV={tv:.3f}  {'PASS' if good else 'FAIL'}")
    print("test_sample:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
