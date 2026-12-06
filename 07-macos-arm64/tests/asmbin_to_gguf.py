#!/usr/bin/env python3
"""Round-trip fixture for the GGUF loader: writes a .asmbin v2 (Q8_0, fp16
scales; from scripts/export_weights.py) back out as a Qwen3 GGUF v3, so that
`llm-asm -m X.gguf --write-asmbin` can be checked byte for byte against the
exporter's own file. Used on the fabricated checkpoints of tests/make_synth.py
to reach what the official 0.6B GGUF does not: an untied head (output.weight)
and Qwen3-4B row strides (32-byte multiples, padding between matrices).

  - each row [K int8][K/32 fp16] -> K/32 GGUF Q8_0 blocks {fp16 d, 32 int8},
    tensor dims [K, M]; norms F32; output.weight when off_lm_head != 0;
  - tokenizer from the file's own tables: a token with bytes is a NORMAL piece
    (bytes_to_unicode of its bytes: decodes back to the same bytes), an empty
    one an UNUSED "[PAD<id>]"; merges "a b" from the hash table, by rank;
  - tensors in the data section in reverse order, to exercise offsets.

usage: asmbin_to_gguf.py IN.asmbin OUT.gguf
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import export_weights as ew  # noqa: E402

SUFFIX = ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm",
          "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def gstr(b):
    return struct.pack("<Q", len(b)) + b


def main():
    src, dst = sys.argv[1:3]
    buf = open(src, "rb").read()
    h = struct.unpack_from("<4s9I2f4I6Q", buf)
    (magic, ver, dim, hid, nl, nh, nkv, hd, vocab, maxseq, eps, theta, _e1, _e2, htmask, flags,
     off_tok, off_emb, off_layers, stride, off_fn, size) = h
    off_head = struct.unpack_from("<Q", buf, 112)[0]
    assert magic == b"ASML" and ver == 2 and flags & 4 and htmask == ew.HT_MASK, "needs a .asmbin v2"
    qd, kvd = nh * hd, nkv * hd

    # ---- tokenizer from the blob ----
    o_b2t, o_offs, o_bytes, o_ht = struct.unpack_from("<4Q", buf, off_tok)
    offs = np.frombuffer(buf, "<u4", vocab + 1, off_tok + o_offs)
    tb = off_tok + o_bytes
    b2u = ew.bytes_to_unicode()
    toks, types = [], []
    for i in range(vocab):
        raw = buf[tb + offs[i]:tb + offs[i + 1]]
        if raw:
            toks.append("".join(b2u[c] for c in raw).encode())
            types.append(1)
        else:
            toks.append(f"[PAD{i}]".encode())
            types.append(5)
    ht = np.frombuffer(buf, [("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")], ew.HT_SIZE, off_tok + o_ht)
    used = ht[ht["rank"] != 0xFFFFFFFF]
    used = used[np.argsort(used["rank"])]
    assert np.array_equal(used["rank"], np.arange(len(used))), "merge ranks not 0..n-1"
    merges = [toks[int(k >> 32)] + b" " + toks[int(k & 0xFFFFFFFF)] for k in used["key"]]

    # ---- tensors ----
    def q8(off, M, K):
        rows = np.frombuffer(buf, np.uint8, M * (K + K // 16), off).reshape(M, K + K // 16)
        out = np.empty((M, K // 32, 34), np.uint8)
        out[:, :, 2:] = rows[:, :K].reshape(M, K // 32, 32)
        out[:, :, :2] = rows[:, K:].reshape(M, K // 32, 2)
        return out.tobytes(), [K, M], 8

    def f32(off, n):
        return buf[off:off + n * 4], [n], 0

    tensors = [("token_embd.weight", q8(off_emb, vocab, dim)), ("output_norm.weight", f32(off_fn, dim))]
    if off_head:
        tensors.append(("output.weight", q8(off_head, vocab, dim)))
    mats = {"attn_q": (qd, dim), "attn_k": (kvd, dim), "attn_v": (kvd, dim), "attn_output": (dim, qd),
            "ffn_gate": (hid, dim), "ffn_up": (hid, dim), "ffn_down": (dim, hid)}
    for l in range(nl):
        base = off_layers + l * stride
        pos = base
        for s, n in zip(SUFFIX[:4], (dim, hd, hd, dim)):
            tensors.append((f"blk.{l}.{s}.weight", f32(pos, n)))
            pos += n * 4
        for s in SUFFIX[4:]:
            pos = ew.align64(pos)
            M, K = mats[s]
            tensors.append((f"blk.{l}.{s}.weight", q8(pos, M, K)))
            pos += M * (K + K // 16)

    # ---- GGUF ----
    def kv_u32(k, v):
        return gstr(k.encode()) + struct.pack("<II", 4, v)

    def kv_f32(k, v):
        return gstr(k.encode()) + struct.pack("<If", 6, v)

    def kv_str(k, v):
        return gstr(k.encode()) + struct.pack("<I", 8) + gstr(v)

    def kv_arr_str(k, vs):
        return gstr(k.encode()) + struct.pack("<IIQ", 9, 8, len(vs)) + b"".join(gstr(v) for v in vs)

    kvs = [kv_str("general.architecture", b"qwen3"), kv_u32("general.alignment", 32),
           kv_u32("qwen3.block_count", nl), kv_u32("qwen3.context_length", 40960),
           kv_u32("qwen3.embedding_length", dim), kv_u32("qwen3.feed_forward_length", hid),
           kv_u32("qwen3.attention.head_count", nh), kv_u32("qwen3.attention.head_count_kv", nkv),
           kv_f32("qwen3.rope.freq_base", theta), kv_f32("qwen3.attention.layer_norm_rms_epsilon", eps),
           kv_u32("qwen3.attention.key_length", hd), kv_u32("qwen3.attention.value_length", hd),
           kv_str("tokenizer.ggml.model", b"gpt2"), kv_str("tokenizer.ggml.pre", b"qwen2"),
           kv_arr_str("tokenizer.ggml.tokens", toks),
           gstr(b"tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, vocab) + np.array(types, "<i4").tobytes(),
           kv_arr_str("tokenizer.ggml.merges", merges)]
    offsets, data = {}, bytearray()
    for name, (blob, _dims, _t) in reversed(tensors):
        data.extend(b"\0" * (-len(data) % 32))
        offsets[name] = len(data)
        data.extend(blob)
    infos = b"".join(gstr(n.encode()) + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d)
                     + struct.pack("<IQ", t, offsets[n]) for n, (_b, d, t) in tensors)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * (-len(head) % 32)
    with open(dst, "wb") as f:
        f.write(head)
        f.write(data)
    print(f"asmbin_to_gguf: {len(tensors)} tensors, {len(merges)} merges, {len(head) + len(data):,} bytes")


if __name__ == "__main__":
    main()
