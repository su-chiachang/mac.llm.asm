#!/usr/bin/env python3
"""Fabricated Qwen3.5 .asmbin v3 file (scripts/ASMBIN_V3.md) with random
weights, for checking the engine's v3 loader and forward pass (forward35.S)
against tests/ref_qwen35_asmbin.py before / without the real checkpoint.

Small hybrid shape: dim 256, hidden 512, 4 layers (DeltaNet, DeltaNet,
DeltaNet, full attention; or --layers N, every 4th full), 4 heads / 2 kv of
head_dim 64, rot_dim 16, output gate, 2 DeltaNet heads of 128, conv 4. The
tokenizer section is copied from a Qwen3 .asmbin (the chat ids in the header
are then the Qwen3 ones, argmax limit 151669).

usage: make_synth35.py QWEN3.asmbin OUT.asmbin [--layers N] [--seed S]
"""
import argparse
import struct

import numpy as np

A64 = lambda n: (n + 63) & ~63  # noqa: E731


def q8(w):
    """[M, K] f32 -> row-split Q8_0 bytes: K int8 then K/32 fp16 scales per row."""
    M, K = w.shape
    b = w.reshape(M, K // 32, 32)
    d = (np.abs(b).max(-1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(df[..., None] > 0, np.rint(b / df[..., None]), 0)
    q = np.clip(q, -127, 127).astype(np.int8).reshape(M, K)
    return np.concatenate([q.view(np.uint8), d.view(np.uint8).reshape(M, -1)], 1).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    src = open(a.src, "rb").read()
    vocab, = struct.unpack_from("<I", src, 32)
    off_tok, off_emb = struct.unpack_from("<QQ", src, 64)
    tok = src[off_tok:off_emb]

    dim, hid, nl, nh, nkv, hd, rot = 256, 512, a.layers, 4, 2, 64, 16
    H, D, conv = 2, 128, 4
    qd, kvd, convd, vald = nh * hd, nkv * hd, 3 * H * D, H * D
    types = [0 if (l + 1) % 4 == 0 else 1 for l in range(nl)]

    def mat(M, K, s=None):
        return (rng.standard_normal((M, K)) * (s or 1.0 / np.sqrt(K))).astype(np.float32)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)  # baked 1+w

    out = bytearray(256 + nl * 136)
    o_tok = A64(len(out))
    out += b"\0" * (o_tok - len(out)) + tok
    o_emb = A64(len(out))
    out += b"\0" * (o_emb - len(out)) + q8(mat(vocab, dim, 0.5))
    o_layers = A64(len(out))
    desc = []

    def put(blob):
        nonlocal out
        p = A64(len(out))
        out += b"\0" * (p - len(out)) + blob
        return p

    for l in range(nl):
        s = [0] * 16
        s[0] = put(norm(dim).tobytes())
        if types[l] == 0:
            s[6] = put(norm(hd).tobytes())
            s[7] = put(norm(hd).tobytes())
        else:
            s[6] = put((0.5 * rng.standard_normal((conv, convd))).astype(np.float32).tobytes())
            s[7] = put((-np.exp(rng.uniform(-1, 1, H))).astype(np.float32).tobytes())
            s[8] = put((0.3 * rng.standard_normal(H)).astype(np.float32).tobytes())
            s[9] = put((1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32).tobytes())
            s[10] = put(mat(H, dim).tobytes())
            s[11] = put(mat(H, dim).tobytes())
        s[1] = put(norm(dim).tobytes())
        rows = qd + 2 * kvd + qd if types[l] == 0 else convd + vald
        s[2] = put(q8(mat(rows, dim)))
        s[3] = put(q8(mat(dim, qd if types[l] == 0 else vald)))
        s[4] = put(q8(mat(2 * hid, dim)))
        s[5] = put(q8(mat(dim, hid)))
        desc.append((types[l], s))
    o_fn = put(norm(dim).tobytes())
    size = A64(len(out))
    out += b"\0" * (size - len(out))
    mask = sum(1 << l for l in range(nl) if types[l] == 1)
    struct.pack_into("<4sIIIIIIIIIffIIIIQQQQQQ", out, 0, b"ASML", 3, dim, hid, nl, nh, nkv, hd, vocab, 512,
                     1e-6, 1e7, 151645, 151643, 0x7FFFF, 7, o_tok, o_emb, o_layers, 0, o_fn, size)
    struct.pack_into("<QQ7I", out, 128, 256, mask, H, H, D, D, conv, rot, 3)
    struct.pack_into("<10I", out, 176, 151643, 151644, 151645, 151667, 151668, 872, 77091, 198, 271, 151669)
    for l, (t, s) in enumerate(desc):
        struct.pack_into("<II16Q", out, 256 + l * 136, t, 0, *s)
    open(a.out, "wb").write(out)
    print(f"make_synth35: {nl} layers {types}, {size:,} bytes")


if __name__ == "__main__":
    main()
