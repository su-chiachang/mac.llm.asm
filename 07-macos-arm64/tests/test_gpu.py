#!/usr/bin/env python3
"""Metal kernels (kernels/gpu.metal via engine/metal.S) vs NumPy and the NEON
--exact kernel, through build/test_gpu.

  smoke : out[tid] == tid*3 + base for n not a multiple of the group width
  matvec: Q8_0 (fp16 scales) x f32 at real Qwen3-0.6B shapes, incl. the LM head;
          GPU and CPU each within rel 1e-5 of the float64 reference
          (rel = max|err| / max|ref|), and GPU vs CPU within rel 1e-5.
  attn  : attn_part + attn_merge (split-t GQA attention, causal over B tokens
          at positions pos0..pos0+B-1) vs float64, rel 1e-5; part lengths
          chosen like engine/forward_gpu.S Lg_attn, incl. part-boundary n.
"""
import struct
import subprocess
import sys

import numpy as np


def run(binp, hdr, payload=b""):
    p = subprocess.run([binp], input=struct.pack("<QQQQ", *hdr) + payload, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode(errors="replace"))
        raise SystemExit("test_gpu failed")
    return p.stdout


def smoke(binp, n, base):
    out = np.frombuffer(run(binp, (0, n, base, 0)), np.uint32)
    ok = out.size == n and np.array_equal(out, (np.arange(n, dtype=np.uint64) * 3 + base).astype(np.uint32))
    print(f"[{'PASS' if ok else 'FAIL'}] smoke n={n} base={base}")
    return ok


def matvec(binp, M, K, rng):
    w = (rng.standard_normal((M, K)) * 0.05).astype(np.float32)
    x = rng.standard_normal(K).astype(np.float32)
    x[rng.integers(0, K, 4)] *= 300
    wb = w.reshape(M, K // 32, 32)
    ws = (np.max(np.abs(wb), axis=2) / 127.0).astype(np.float16)
    wq = np.clip(np.rint(wb / np.where(ws == 0, 1, ws).astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
    rows = np.concatenate([wq.reshape(M, K).view(np.uint8), ws.view(np.uint8).reshape(M, K // 16)], axis=1)
    o = run(binp, (1, M, K, 0), x.tobytes() + rows.tobytes())
    gpu = np.frombuffer(o, np.float32, M, 0)
    cpu = np.frombuffer(o, np.float32, M, 4 * M)
    ref = np.einsum("mbj,bj->mb", wq.astype(np.float64), x.reshape(-1, 32).astype(np.float64))
    ref = (ref * ws.astype(np.float64)).sum(axis=1)
    scale = np.abs(ref).max()
    eg, ec, gc = (np.abs(gpu - ref).max() / scale, np.abs(cpu - ref).max() / scale, np.abs(gpu - cpu).max() / scale)
    ok = eg < 1e-5 and ec < 1e-5 and gc < 1e-5
    print(f"[{'PASS' if ok else 'FAIL'}] matvec M={M:6d} K={K:5d}  gpu rel={eg:.2e}  cpu rel={ec:.2e}  gpu-cpu rel={gc:.2e}")
    return ok


def argmax(binp, name, x):
    o = np.frombuffer(run(binp, (4, x.size, 0, 0), x.astype(np.float32).tobytes()), np.uint32)
    ref = int(np.argmax(x))                       # first index of the maximum
    ok = int(o[0]) == ref and int(o[1]) == ref
    print(f"[{'PASS' if ok else 'FAIL'}] argmax {name:22s} n={x.size:6d} gpu={int(o[0])} cpu={int(o[1])} ref={ref}")
    return ok


def q8_rows(M, K, rng):
    w = (rng.standard_normal((M, K)) * 0.05).astype(np.float32)
    wb = w.reshape(M, K // 32, 32)
    ws = (np.max(np.abs(wb), axis=2) / 127.0).astype(np.float16)
    wq = np.clip(np.rint(wb / np.where(ws == 0, 1, ws).astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
    rows = np.concatenate([wq.reshape(M, K).view(np.uint8), ws.view(np.uint8).reshape(M, K // 16)], axis=1)
    deq = (wq.astype(np.float64) * ws.astype(np.float64)[:, :, None]).reshape(M, K)
    return rows, deq


def matmul(binp, M, K, B, rng):
    rows, deq = q8_rows(M, K, rng)
    x = rng.standard_normal((B, K)).astype(np.float32)
    x[:, rng.integers(0, K, 4)] *= 300
    o = run(binp, (3, M, K, B), x.tobytes() + rows.tobytes())
    out = np.frombuffer(o, np.float32).reshape(B, M)
    ref = x.astype(np.float64) @ deq.T
    rel = np.abs(out - ref).max() / np.abs(ref).max()
    ok = rel < 1e-5
    print(f"[{'PASS' if ok else 'FAIL'}] matmul M={M:5d} K={K:5d} B={B:3d}  rel={rel:.2e}")
    return ok


GPU_NP, GPU_AT = 16, 64


def attn(binp, hd, nkv, group, pos0, B, rng, ctx=None, kern=0):
    nh = nkv * group
    nmax = pos0 + B
    ctx = ctx or nmax
    at, npmax = (16, GPU_NP) if B == 1 else (GPU_AT, 4)   # engine/forward_gpu.S Lg_attn
    plen = at * -(-nmax // (at * npmax))
    np_ = -(-nmax // plen)
    scale = np.float32(1 / np.sqrt(hd))
    q = rng.standard_normal((B, nh, hd)).astype(np.float32)
    K = (rng.standard_normal((nkv, ctx, hd)) * 2).astype(np.float32)
    V = rng.standard_normal((nkv, ctx, hd)).astype(np.float32)
    hdr2 = struct.pack("<QQQQQIIQQ", ctx, pos0, B, plen, np_, scale.view(np.uint32), 0, kern, 0)
    o = run(binp, (2, hd, nkv, group), hdr2 + q.tobytes() + K.tobytes() + V.tobytes())
    out = np.frombuffer(o, np.float32).reshape(B, nh, hd)
    ref = np.empty((B, nh, hd))
    for b in range(B):
        n = pos0 + b + 1
        for h in range(nh):
            kv = h // group
            s = K[kv, :n].astype(np.float64) @ q[b, h].astype(np.float64) * float(scale)
            p = np.exp(s - s.max())
            ref[b, h] = p @ V[kv, :n].astype(np.float64) / p.sum()
    rel = np.abs(out - ref).max() / np.abs(ref).max()
    ok = rel < 1e-5
    print(f"[{'PASS' if ok else 'FAIL'}] {('attn_part', 'attn_prefill')[kern]:12s} hd={hd} nkv={nkv} group={group} pos0={pos0:5d} B={B:3d} "
          f"plen={plen} np={np_}  rel={rel:.2e}")
    return ok


def main():
    binp = sys.argv[1] if len(sys.argv) > 1 else "build/test_gpu"
    rng = np.random.default_rng(7)
    ok = smoke(binp, 11, 7) and smoke(binp, 1000003, 123456)
    for M, K in [(1, 1024), (3, 64), (9, 1024), (15, 2048), (1001, 1024), (2048, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (1024, 3072), (151936, 1024)]:
        ok = matvec(binp, M, K, rng) and ok
    v = rng.standard_normal(151936).astype(np.float32)
    ties = v.copy(); ties[[5000, 77, 150000, 1024]] = v.max() + 1  # max at several places
    late = v.copy(); late[151935] = v.max() + 1
    for name, x in [("random vocab", v), ("ties (first wins)", ties), ("all equal", np.zeros(151936, np.float32)),
                    ("last element", late), ("n=1", v[:1]), ("n=1000 negative", -np.abs(v[:1000]) - 1),
                    ("n=1025 ties at ends", np.r_[np.float32(3), np.zeros(1023, np.float32), np.float32(3)])]:
        ok = argmax(binp, name, x) and ok
    for M, K, B in [(64, 64, 1), (1024, 1024, 1), (1000, 1024, 33), (2048, 1024, 128),
                    (1024, 3072, 128), (3072, 1024, 77), (8, 64, 5)]:
        ok = matmul(binp, M, K, B, rng) and ok
    for hd, nkv, group, pos0, B in [(128, 8, 2, 0, 1), (128, 8, 2, 14, 1), (128, 8, 2, 15, 1), (128, 8, 2, 16, 1),
                                    (128, 8, 2, 62, 1), (128, 8, 2, 63, 1), (128, 8, 2, 255, 1), (128, 8, 2, 256, 1),
                                    (128, 8, 2, 64, 1), (128, 8, 2, 1023, 1), (128, 8, 2, 1024, 1),
                                    (128, 8, 2, 1500, 1), (128, 4, 4, 300, 1), (64, 2, 1, 77, 1),
                                    (128, 8, 2, 0, 33), (128, 8, 2, 100, 128), (128, 2, 4, 1000, 40)]:
        ok = attn(binp, hd, nkv, group, pos0, B, rng) and ok
    for hd, nkv, group, pos0, B in [(128, 8, 2, 0, 2), (128, 8, 2, 0, 33), (128, 8, 2, 31, 17),
                                    (128, 8, 2, 100, 128), (128, 8, 2, 1000, 128), (128, 2, 4, 1000, 40),
                                    (64, 2, 1, 77, 50), (128, 4, 4, 63, 9), (128, 4, 8, 63, 9), (128, 8, 1, 5, 70), (128, 8, 2, 2000, 7)]:
        ok = attn(binp, hd, nkv, group, pos0, B, rng, kern=1) and ok
    print("ALL GPU PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
