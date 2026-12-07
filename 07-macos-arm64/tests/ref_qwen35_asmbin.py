#!/usr/bin/env python3
"""NumPy reference of the Qwen3.5 forward pass that reads the .asmbin v3 file
itself (header + layer descriptor table, scripts/ASMBIN_V3.md): the same math
as scripts/qwen35/ref_numpy.py (which reads the HF checkpoint), on the
engine's own Q8_0 weights, so that `llm-asm --dump-layers` can be compared
layer by layer and position by position.

  act="f32": Q8_0 weights x f32 activations (the engine's --exact mode)
  act="q8":  activations of every Q8 matmul rounded to Q8_0 blocks first, as
             the engine's default mode does (_quantize_x_q8_0)

Layer by layer over the whole sequence (each layer's weights dequantized once);
returns x after every layer [T][L][dim] and the logits of the last position.

usage: ref_qwen35_asmbin.py MODEL.asmbin ID,ID,... [--act f32|q8]
"""
import argparse
import mmap
import struct

import numpy as np

DESC = 136


class V3:
    def __init__(self, path):
        f = open(path, "rb")
        self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        b = self.buf
        (magic, ver, self.dim, self.hid, self.nl, self.nh, self.nkv, self.hd, self.vocab, self.maxseq,
         self.eps, self.theta) = struct.unpack_from("<4sIIIIIIIIIff", b, 0)
        assert magic == b"ASML" and ver == 3, "needs a .asmbin v3"
        self.off_emb, = struct.unpack_from("<Q", b, 72)
        self.off_fn, = struct.unpack_from("<Q", b, 96)
        self.ltab, self.tmask = struct.unpack_from("<QQ", b, 128)
        self.lh, _lvh, self.ld, _lvd, self.convk, self.rot, self.flags2 = struct.unpack_from("<7I", b, 144)
        self.npick, = struct.unpack_from("<I", b, 212)
        self.gate = self.nh * self.hd if self.flags2 & 1 else 0
        self.types, self.slots = [], []
        for l in range(self.nl):
            t, = struct.unpack_from("<I", b, self.ltab + l * DESC)
            self.types.append(t)
            self.slots.append(struct.unpack_from("<16Q", b, self.ltab + l * DESC + 8))

    def f32(self, off, n):
        return np.frombuffer(self.buf, "<f4", n, off).astype(np.float32)

    def q8(self, off, M, K):
        rs = K + K // 16
        raw = np.frombuffer(self.buf, np.uint8, M * rs, off).reshape(M, rs)
        codes = raw[:, :K].view(np.int8).astype(np.float32).reshape(M, K // 32, 32)
        sc = raw[:, K:].copy().view("<f2").astype(np.float32).reshape(M, K // 32, 1)
        return (codes * sc).reshape(M, K)


def q8act(x):
    """x rounded to Q8_0 blocks of 32, as kernels/matmul.S _quantize_x_q8_0."""
    xb = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(xb).max(1, keepdims=True)
    sx = amax * np.float32(1.0 / 127.0)
    with np.errstate(divide="ignore"):
        inv = np.where(amax > 0, np.float32(127.0) / amax, np.float32(0))
    q = np.clip(np.rint(xb * inv), -127, 127)
    return (q * sx).reshape(x.shape).astype(np.float32)


def rmsnorm(x, w, eps):
    x = x.astype(np.float32)
    return (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)) * w


def silu(x):
    return x / (np.float32(1) + np.exp(-x))


def sigmoid(x):
    return np.float32(1) / (np.float32(1) + np.exp(-x))


def forward(m, ids, act="f32"):
    A = q8act if act == "q8" else (lambda v: v)
    T, dim = len(ids), m.dim
    emb_rs = dim + dim // 16
    x = np.stack([m.q8(m.off_emb + i * emb_rs, 1, dim)[0] for i in ids])  # [T, dim]
    half = m.rot // 2
    inv = np.exp(-np.log(np.float64(m.theta)) * (2 * np.arange(half)) / m.rot)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)  # [T, half]
    qd, kvd, H, D = m.nh * m.hd, m.nkv * m.hd, m.lh, m.ld
    convd, vald = 3 * H * D, H * D
    per_layer = np.empty((T, m.nl, dim), np.float32)
    for l in range(m.nl):
        s = m.slots[l]
        n = rmsnorm(x, m.f32(s[0], dim), m.eps)
        if m.types[l] == 0:
            W = m.q8(s[2], qd + 2 * kvd + m.gate, dim)
            P = A(n) @ W.T
            q = P[:, :qd].reshape(T, m.nh, m.hd)
            k = P[:, qd:qd + kvd].reshape(T, m.nkv, m.hd)
            v = P[:, qd + kvd:qd + 2 * kvd].reshape(T, m.nkv, m.hd)
            g = P[:, qd + 2 * kvd:]
            q = rmsnorm(q, m.f32(s[6], m.hd), m.eps)
            k = rmsnorm(k, m.f32(s[7], m.hd), m.eps)

            def rope(z):
                z = z.copy()
                c, sn = cos[:, None, :], sin[:, None, :]
                z1, z2 = z[..., :half].copy(), z[..., half:m.rot].copy()
                z[..., :half] = z1 * c - z2 * sn
                z[..., half:m.rot] = z2 * c + z1 * sn
                return z
            q, k = rope(q), rope(k)
            o = np.empty((T, m.nh, m.hd), np.float32)
            grp = m.nh // m.nkv
            for t in range(T):
                for h in range(m.nh):
                    sc = (k[:t + 1, h // grp] @ q[t, h]) * np.float32(1 / np.sqrt(m.hd))
                    p = np.exp(sc - sc.max())
                    p /= p.sum()
                    o[t, h] = p @ v[:t + 1, h // grp]
            o = o.reshape(T, qd)
            if m.gate:
                o = o * sigmoid(g)
            x = x + A(o) @ m.q8(s[3], dim, qd).T
        else:
            W = m.q8(s[2], convd + vald, dim)
            P = A(n) @ W.T
            Wb = m.f32(s[10], H * dim).reshape(H, dim)
            Wa = m.f32(s[11], H * dim).reshape(H, dim)
            conv = m.f32(s[6], 4 * convd).reshape(4, convd)
            negA, dtb, gw = m.f32(s[7], H), m.f32(s[8], H), m.f32(s[9], D)
            hist = np.zeros((3, convd), np.float32)
            S = np.zeros((H, D, D), np.float32)
            out = np.empty((T, vald), np.float32)
            qs = np.float32(1.0 / np.sqrt(np.float64(D)))
            for t in range(T):
                mixed, z = P[t, :convd], P[t, convd:].reshape(H, D)
                a, b = Wa @ n[t], Wb @ n[t]
                y = ((hist[0] * conv[0] + hist[1] * conv[1]) + hist[2] * conv[2]) + mixed * conv[3]
                hist = np.stack([hist[1], hist[2], mixed])
                y = silu(y)
                qh, kh, vh = y[:vald].reshape(H, D), y[vald:2 * vald].reshape(H, D), y[2 * vald:].reshape(H, D)
                qh = qh / np.sqrt((qh * qh).sum(-1, keepdims=True) + np.float32(1e-6)) * qs
                kh = kh / np.sqrt((kh * kh).sum(-1, keepdims=True) + np.float32(1e-6))
                sp = a.astype(np.float64) + dtb.astype(np.float64)
                soft = np.where(sp > 20, sp, np.log1p(np.exp(np.minimum(sp, 20))))
                dec = np.exp(soft * negA.astype(np.float64)).astype(np.float32)
                beta = (1.0 / (1.0 + np.exp(-b.astype(np.float64)))).astype(np.float32)
                o = np.empty((H, D), np.float32)
                for h in range(H):
                    kv = dec[h] * (S[h].T @ kh[h])
                    delta = (vh[h] - kv) * beta[h]
                    S[h] = dec[h] * S[h] + np.outer(kh[h], delta)
                    o[h] = S[h].T @ qh[h]
                o = rmsnorm(o, gw, m.eps)
                out[t] = (silu(z) * o).reshape(-1)
            x = x + A(out) @ m.q8(s[3], dim, vald).T
        n = rmsnorm(x, m.f32(s[1], dim), m.eps)
        GU = A(n) @ m.q8(s[4], 2 * m.hid, dim).T
        h = silu(GU[:, :m.hid]) * GU[:, m.hid:]
        x = x + A(h) @ m.q8(s[5], dim, m.hid).T
        per_layer[:, l] = x
    xn = A(rmsnorm(x[-1], m.f32(m.off_fn, dim), m.eps))
    logits = np.empty(m.vocab, np.float32)
    for r in range(0, m.vocab, 16384):
        M = min(16384, m.vocab - r)
        logits[r:r + M] = m.q8(m.off_emb + r * emb_rs, M, dim) @ xn
    return per_layer, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ids")
    ap.add_argument("--act", default="f32", choices=("f32", "q8"))
    a = ap.parse_args()
    m = V3(a.model)
    _, lg = forward(m, [int(i) for i in a.ids.split(",")], a.act)
    top = np.argsort(-lg[:m.npick])[:5]
    print("top5:", [(int(i), round(float(lg[i]), 4)) for i in top])


if __name__ == "__main__":
    main()
