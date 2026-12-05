#!/usr/bin/env python3
"""Q8_0 x Q8_0 matmul (the default fast path) at real Qwen3 shapes, via
build/test_q4 with wtype = 0 (fp16 scales, row stride K + K/16).

scripts/test_math.py only covers K = 160, M = 8. Here K = 1024..16384:
  - activation codes / scales must equal the NumPy emulation exactly,
  - out must match sum_b f32(idot_b) * (ws_b * xs_b) (float64) to rel < 1e-5,
  - a 2-call row split must be bit-identical to one call.
"""
import struct
import subprocess
import sys

import numpy as np


def quant_x(x):
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.max(np.abs(b), axis=1).astype(np.float32)
    xs = (amax * np.float32(0.007874015748031496)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint((b * inv[:, None]).astype(np.float32)), -127, 127).astype(np.int8)
    return q, xs


def case(binp, M, K, split, rng):
    w = (rng.standard_normal((M, K)) * 0.05).astype(np.float32)
    w[:, rng.integers(0, K, 3)] *= 10
    x = rng.standard_normal(K).astype(np.float32)
    x[rng.integers(0, K, 4)] *= 300          # Qwen-style massive activations
    wb = w.reshape(M, K // 32, 32)
    ws = (np.max(np.abs(wb), axis=2) / 127.0).astype(np.float16)
    wq = np.clip(np.rint(wb / np.where(ws == 0, 1, ws).astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
    rows = np.concatenate([wq.reshape(M, K).view(np.uint8), ws.view(np.uint8).reshape(M, K // 16)], axis=1).tobytes()
    o = subprocess.run([binp], input=struct.pack("<QQQQ", M, K, split, 0) + x.tobytes() + rows,
                       capture_output=True, check=True).stdout
    out1 = np.frombuffer(o, np.float32, M, 0)
    out2 = np.frombuffer(o, np.float32, M, 4 * M)
    xs = np.frombuffer(o, np.float32, K // 32, 8 * M)
    xq = np.frombuffer(o, np.int8, K, 8 * M + K // 4)
    q_ref, xs_ref = quant_x(x)
    ok_q = np.array_equal(xq, q_ref.reshape(K)) and np.array_equal(xs, xs_ref)
    idot = np.einsum("mbj,bj->mb", wq.astype(np.int64), q_ref.astype(np.int64)).astype(np.float64)
    ref = np.sum(idot * (ws.astype(np.float64) * xs_ref.astype(np.float64)[None, :]), axis=1)
    rel = np.max(np.abs(out1 - ref)) / (np.max(np.abs(ref)) + 1e-30)
    ok_split = np.array_equal(out1.view(np.uint32), out2.view(np.uint32))
    ok = ok_q and rel < 1e-5 and ok_split
    print(f"[{'PASS' if ok else 'FAIL'}] Q8_0 M={M:6d} K={K:5d} split={split:5d}  xq/xs exact={ok_q}  "
          f"rel_err={rel:.2e}  split bit-exact={ok_split}")
    return ok


def main():
    binp = sys.argv[1] if len(sys.argv) > 1 else "build/test_q4"
    rng = np.random.default_rng(99)
    shapes = [(64, 1024, 7), (61, 3072, 30), (33, 2048, 17), (5, 16384, 2), (129, 1056, 64), (300, 1024, 151)]
    ok = all([case(binp, M, K, s, rng) for M, K, s in shapes])
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
