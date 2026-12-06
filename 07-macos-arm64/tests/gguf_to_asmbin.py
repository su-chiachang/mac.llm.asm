#!/usr/bin/env python3
"""Reference for the engine's GGUF loader (engine/gguf.S): converts an official
Qwen3 Q8_0 GGUF (e.g. Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf) into the
.asmbin v2 image the engine builds in memory, byte for byte.

  - header as scripts/export_weights.py writes it (max_seq_len = min(4096,
    qwen3.context_length), EOS 151645 / 151643, merge table 2^19 slots);
  - tokenizer blob as export_weights.build_tokenizer_blob: NORMAL tokens are
    byte-unicode decoded, CONTROL / USER_DEFINED kept as UTF-8, other types
    (UNUSED padding, UNKNOWN, BYTE) empty; merges inserted in rank order;
  - every Q8_0 tensor (GGUF block = fp16 d + 32 int8) re-laid row-split:
    [K int8][K/32 fp16]; F32 norms copied; layers 64-byte aligned, uniform
    stride; output.weight (if present) is the untied LM head.

Only GGUF v2/v3 little-endian, architecture qwen3, Q8_0 matrices and F32
norms are accepted, as in the engine. Also usable as a standalone converter.

usage: gguf_to_asmbin.py MODEL.gguf OUT.asmbin
"""
import mmap
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import export_weights as ew  # noqa: E402

GGML_F32, GGML_Q8_0 = 0, 8
TT_NORMAL, TT_CONTROL, TT_USER = 1, 3, 4
SUFFIX = ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm",
          "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


class Refuse(Exception):
    pass


def read_gguf(path, where=None):
    """-> (buffer, {key: value}, {name: (dims, type, offset)}, data start).
    where (a dict), if given, receives field positions for tests:
    where[key] = (type pos, value pos), where[name] = n_dims pos."""
    f = open(path, "rb")
    buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    pos = 0

    def take(n):
        nonlocal pos
        if pos + n > len(buf):
            raise Refuse("truncated")
        r = buf[pos:pos + n]
        pos += n
        return r

    def u32():
        return struct.unpack("<I", take(4))[0]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    def gstr():
        return take(u64())

    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}

    def value(t):
        if t == 8:
            return gstr()
        if t == 9:
            et, n = u32(), u64()
            if et in widths:
                return ("arr", et, np.frombuffer(take(widths[et] * n), dtype=fmts[et]))
            return ("arr", et, [value(et) for _ in range(n)])
        if t not in fmts:
            raise Refuse(f"bad kv type {t}")
        return struct.unpack(fmts[t], take(widths[t]))[0]

    if take(4) != b"GGUF":
        raise Refuse("not GGUF")
    ver = u32()
    if ver not in (2, 3):
        raise Refuse(f"GGUF version {ver}")
    nt, nkv = u64(), u64()
    kv = {}
    for _ in range(nkv):
        k = gstr().decode()
        tpos = pos
        t = u32()
        if where is not None:
            where[k] = (tpos, pos)
        kv[k] = value(t)
    tensors = {}
    for _ in range(nt):
        name = gstr().decode()
        if where is not None:
            where[name] = pos
        nd = u32()
        dims = [u64() for _ in range(nd)]
        tensors[name] = (dims, u32(), u64())
    align = kv.get("general.alignment", 32)
    data = (pos + align - 1) // align * align
    return buf, kv, tensors, data


def convert(path):
    buf, kv, T, data = read_gguf(path)
    if kv.get("general.architecture") != b"qwen3":
        raise Refuse("architecture is not qwen3")
    if kv.get("tokenizer.ggml.model") != b"gpt2":
        raise Refuse("tokenizer is not gpt2 (byte-level BPE)")
    g = lambda k: int(kv["qwen3." + k])  # noqa: E731
    nl, dim, hid, nh, nkv = g("block_count"), g("embedding_length"), g("feed_forward_length"), \
        g("attention.head_count"), g("attention.head_count_kv")
    hd = g("attention.key_length")
    eps, theta = float(kv["qwen3.attention.layer_norm_rms_epsilon"]), float(kv["qwen3.rope.freq_base"])
    maxseq = min(4096, g("context_length"))
    qd, kvd = nh * hd, nkv * hd

    def tensor(name, shape, typ):
        if name not in T:
            raise Refuse(f"missing tensor {name}")
        dims, t, off = T[name]
        if t != typ:
            raise Refuse(f"{name}: type {t}")
        if dims != list(shape):
            raise Refuse(f"{name}: dims {dims}, expected {list(shape)}")
        n = int(np.prod(shape))
        nbytes = n * 4 if typ == GGML_F32 else n // 32 * 34
        if data + off + nbytes > len(buf):
            raise Refuse(f"{name}: outside the file")
        return buf[data + off:data + off + nbytes]

    def q8(name, M, K):
        raw = np.frombuffer(tensor(name, (K, M), GGML_Q8_0), dtype=np.uint8).reshape(M, K // 32, 34)
        return np.concatenate([raw[:, :, 2:].reshape(M, K), raw[:, :, :2].reshape(M, K // 16)], axis=1).tobytes()

    vocab = T["token_embd.weight"][0][1] if "token_embd.weight" in T else 0
    tied = "output.weight" not in T
    if vocab <= ew.TOK_THINK_END:
        raise Refuse("vocab too small")

    # ---- tokenizer blob ----
    toks = kv["tokenizer.ggml.tokens"][2]
    types = kv["tokenizer.ggml.token_type"][2]
    merges = kv["tokenizer.ggml.merges"][2]
    if len(toks) > vocab or len(types) != len(toks):
        raise Refuse("token table does not match the embedding")
    u2b = {v: k for k, v in ew.bytes_to_unicode().items()}
    b2u = ew.bytes_to_unicode()
    ids = {t: i for i, t in enumerate(toks)}
    raw = [b""] * vocab
    for i, (t, ty) in enumerate(zip(toks, types)):
        if ty == TT_NORMAL:
            raw[i] = bytes(u2b[c] for c in t.decode())
        elif ty in (TT_CONTROL, TT_USER):
            raw[i] = t
    b2t = np.array([ids[b2u[b].encode()] for b in range(256)], dtype="<u4")
    offs = np.zeros(vocab + 1, dtype="<u4")
    offs[1:] = np.cumsum([len(r) for r in raw])
    tb = b"".join(raw)
    ht = np.zeros(ew.HT_SIZE, dtype=[("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")])
    ht["rank"] = 0xFFFFFFFF
    for rank, m in enumerate(merges):
        a, b = m.split(b" ")
        ia, ib, ic = ids[a], ids[b], ids[a + b]
        key = ia << 32 | ib
        s = ((key * ew.FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - ew.HT_BITS)
        while ht["rank"][s] != 0xFFFFFFFF:
            s = (s + 1) & ew.HT_MASK
        ht[s] = (key, ic, rank)
    a64 = ew.align64
    o_b2t = 64
    o_offs = a64(o_b2t + 1024)
    o_bytes = a64(o_offs + offs.nbytes)
    o_ht = a64(o_bytes + len(tb))
    tok = bytearray(a64(o_ht + ht.nbytes))
    struct.pack_into("<QQQQ", tok, 0, o_b2t, o_offs, o_bytes, o_ht)
    tok[o_b2t:o_b2t + 1024] = b2t.tobytes()
    tok[o_offs:o_offs + offs.nbytes] = offs.tobytes()
    tok[o_bytes:o_bytes + len(tb)] = tb
    tok[o_ht:o_ht + ht.nbytes] = ht.tobytes()

    # ---- image ----
    out = bytearray(128)

    def pad():
        out.extend(b"\0" * (a64(len(out)) - len(out)))
        return len(out)

    off_tok = pad()
    out += tok
    off_emb = pad()
    out += q8("token_embd.weight", vocab, dim)
    off_layers = pad()
    shapes = {"attn_q": (qd, dim), "attn_k": (kvd, dim), "attn_v": (kvd, dim), "attn_output": (dim, qd),
              "ffn_gate": (hid, dim), "ffn_up": (hid, dim), "ffn_down": (dim, hid)}
    norms = {"attn_norm": dim, "attn_q_norm": hd, "attn_k_norm": hd, "ffn_norm": dim}
    stride = 0
    for l in range(nl):
        start = pad()
        for s in SUFFIX[:4]:
            out += tensor(f"blk.{l}.{s}.weight", (norms[s],), GGML_F32)
        for i, s in enumerate(SUFFIX[4:]):
            before = len(out)
            if pad() != before and i in (1, 2, 5):
                raise Refuse("padding would break the fused q|k|v or gate|up matmul")
            out += q8(f"blk.{l}.{s}.weight", *shapes[s])
        st = pad() - start
        if l == 0:
            stride = st
    off_fn = pad()
    out += tensor("output_norm.weight", (dim,), GGML_F32)
    off_head = 0
    if not tied:
        off_head = pad()
        out += q8("output.weight", vocab, dim)
    size = pad()
    flags = (ew.FLAG_TIED_EMB if tied else 0) | ew.FLAG_QK_NORM | ew.FLAG_FP16_SCALES
    out[:128] = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQQI4s", b"ASML", 2, dim, hid, nl, nh, nkv, hd, vocab, maxseq,
                            eps, theta, 151645, 151643, ew.HT_MASK, flags, off_tok, off_emb, off_layers, stride,
                            off_fn, size, off_head, 0, b"\0" * 4)
    return bytes(out)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        img = convert(sys.argv[1])
    except Refuse as e:
        sys.exit(f"gguf_to_asmbin: {e}")
    with open(sys.argv[2], "wb") as f:
        f.write(img)
    print(f"gguf_to_asmbin: {len(img):,} bytes")


if __name__ == "__main__":
    main()
