#!/usr/bin/env python3
"""Check the AArch64 softmax / RoPE / vec_add / argmax / dot / saxpy kernels
(build/test_ops) against NumPy. Protocol: see tests/test_ops.S."""
import subprocess
import sys

import numpy as np


def main():
    binp = sys.argv[1] if len(sys.argv) > 1 else "build/test_ops"
    rng = np.random.default_rng(7)
    sm = np.concatenate([rng.normal(0, 8, 250), [60.0, -80.0, 0.0, 30.0, -30.0, 59.9]]).astype(np.float32)
    rope = rng.normal(0, 1, 512).astype(np.float32)
    pos = 31337
    a = rng.normal(0, 1, 64).astype(np.float32)
    b = rng.normal(0, 1, 64).astype(np.float32)
    am = rng.normal(0, 1, 1000).astype(np.float32)
    am[613] = am[877] = 9.0  # tie: first index wins
    p = rng.normal(0, 1, 128).astype(np.float32)
    q = rng.normal(0, 1, 128).astype(np.float32)
    alpha = np.float32(-0.375)
    CAN = np.float32(-12345.5)
    segs = [rng.normal(0, 4, n).astype(np.float32) for n in (1, 3, 5, 257)]
    r_sm = np.concatenate([np.append(g, CAN) for g in segs]).astype(np.float32)
    r_gate = rng.normal(0, 30, 7).astype(np.float32)
    r_up = rng.normal(0, 2, 7).astype(np.float32)
    r_a, r_b = rng.normal(0, 1, 7).astype(np.float32), rng.normal(0, 1, 7).astype(np.float32)
    r_p, r_q = rng.normal(0, 1, 131).astype(np.float32), rng.normal(0, 1, 131).astype(np.float32)
    r_dst, r_src = rng.normal(0, 1, 7).astype(np.float32), rng.normal(0, 1, 7).astype(np.float32)
    r_alpha = np.float32(1.75)
    rag = (r_sm.tobytes() + np.append(r_gate, CAN).tobytes() + r_up.tobytes() + np.append(r_a, CAN).tobytes()
           + r_b.tobytes() + r_p.tobytes() + r_q.tobytes() + np.append(r_dst, CAN).tobytes() + r_src.tobytes()
           + r_alpha.tobytes())
    payload = (sm.tobytes() + rope.tobytes() + np.uint64(pos).tobytes() + a.tobytes() + b.tobytes()
               + am.tobytes() + p.tobytes() + q.tobytes() + alpha.tobytes() + rag)
    raw = subprocess.run([binp], input=payload, capture_output=True, check=True).stdout

    off = 0

    def take(dt, n):
        nonlocal off
        v = np.frombuffer(raw, dt, n, off)
        off += n * np.dtype(dt).itemsize
        return v

    o_sm, o_cos, o_sin = take("<f4", 256), take("<f4", 64), take("<f4", 64)
    o_rope, o_add = take("<f4", 512), take("<f4", 64)
    o_am, o_dot, o_sax = int(take("<u8", 1)[0]), float(take("<f4", 1)[0]), take("<f4", 128)
    g_sm, g_silu, g_add = take("<f4", 270), take("<f4", 8), take("<f4", 8)
    g_dot, g_sax = float(take("<f4", 1)[0]), take("<f4", 8)
    assert off == len(raw)

    e = np.exp(sm.astype(np.float64) - sm.max())
    r_sm = e / e.sum()
    inv = 1.0 / (1e6 ** (np.arange(0, 128, 2) / 128.0))
    ang = pos * inv
    r_cos, r_sin = np.cos(ang), np.sin(ang)
    v = rope.astype(np.float64).reshape(4, 128)
    c, s = o_cos.astype(np.float64), o_sin.astype(np.float64)  # apply check uses the kernel's own cos/sin
    r_rope = np.concatenate([v[:, :64] * c - v[:, 64:] * s, v[:, 64:] * c + v[:, :64] * s], axis=1).reshape(512)

    checks = [
        ("softmax       max_abs_err", np.max(np.abs(o_sm - r_sm)), 1e-6),
        ("rope cos      max_abs_err", np.max(np.abs(o_cos - r_cos)), 1e-6),
        ("rope sin      max_abs_err", np.max(np.abs(o_sin - r_sin)), 1e-6),
        ("rope_apply    max_abs_err", np.max(np.abs(o_rope - r_rope)), 1e-5),
        ("vec_add       max_abs_err", np.max(np.abs(o_add - (a + b))), 0.0),
        ("argmax        index      ", float(o_am != 613), 0.0),
        ("dot_f32       rel_err    ", abs(o_dot - float(p.astype(np.float64) @ q)) / abs(float(p @ q)), 1e-5),
        ("saxpy_f32     max_abs_err", np.max(np.abs(o_sax - (q + alpha * p))), 1e-6),
    ]
    def sm_ref(v):
        e = np.exp(v.astype(np.float64) - v.max())
        return e / e.sum()
    rag_sm, o = [], 0
    for g in segs:
        rag_sm.append(np.append(sm_ref(g), CAN))
        o += g.size + 1
    rag_sm = np.concatenate(rag_sm)
    g64 = r_gate.astype(np.float64)
    silu_ref = np.append(g64 / (1 + np.exp(-g64)) * r_up, CAN)
    checks += [
        ("ragged softmax n=1,3,5,257 + canaries", np.max(np.abs(g_sm - rag_sm)), 1e-6),
        ("ragged silu_mul n=7 + canary         ", np.max(np.abs(g_silu - silu_ref) / np.maximum(np.abs(silu_ref), 1)), 1e-6),
        ("ragged vec_add n=7 + canary          ", np.max(np.abs(g_add - np.append(r_a + r_b, CAN))), 0.0),
        ("ragged dot_f32 n=131 rel_err         ", abs(g_dot - float(r_p.astype(np.float64) @ r_q)) / abs(float(r_p @ r_q)), 1e-5),
        ("ragged saxpy n=7 + canary            ", np.max(np.abs(g_sax - np.append(r_dst + r_alpha * r_src, CAN))), 1e-6),
    ]
    ok = True
    for name, err, tol in checks:
        good = err <= tol
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {name} = {err:.3e}  (target <= {tol:g})")
    print("ALL OPS PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
