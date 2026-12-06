#!/usr/bin/env python3
"""Compare llm-asm on a Q4 model (.asmbin v4: Q4_0 / Q4_K projections, optional
Q4_0 tied embedding) against a NumPy reference of the same arithmetic.

scripts/verify_ref.py reads v1/v2 only and upstream has no end-to-end Q4
reference (scripts/test_q4.py checks the kernels; scripts/eval_quant.py scores
quality against BF16). This one reuses verify_ref.AsmBinModel (tokenizer,
norms, RoPE, attention) and tests/verify_q8act.Q8ActModel (Q8_0 x Q8_0 matvec
for the projections that stay Q8_0), and adds the v4 layout rules of
scripts/export_weights.py / shared/transformer.asm:
  - header flags Q4_LAYERS 8, Q4_EMBED 16, Q4K 32; u32 mask at offset 120,
    bit i = projection q,k,v,o,gate,up,down (0 = all seven);
  - a Q4 row is K/2 + K/16 bytes; a Q4 tensor is dequantized once with the
    exporter's own decoders (dequantize_q4_0_rows / dequantize_q4k_rows);
  - Q4 matvec = W_deq . (xq * xs), i.e. the dequantized weights times the Q8_0
    activations the kernel sees. Q4_0 (sum_b d*xs*idot) and Q4_K (with the
    dmin*m*xsum term) are this product exactly, up to float rounding;
  - a Q4_0 embedding is also the (tied) LM head.
Gate (as verify_q8act.py): prompt ids equal, logits cos > 0.999, top-5 equal,
greedy prefix >= 8 tokens. Top-5 is tie-tolerant: at each rank the engine's
token must have a reference logit within 0.01 of the reference's own pick
(random-weight test models have near-flat logits, e.g. ranks 5/6 0.0002 apart).

--f32-act (for --gpu: Metal computes Q4 / Q8_0 weights x FP32 activations):
the reference keeps activations in FP32 (Q8_0 tensors: verify_ref's matvec;
Q4: W_deq . x), the engine runs with the extra flags given by --flag (e.g.
--flag=--gpu), and the gate is that of verify_ref --compare-asm against --exact
/ --gpu: every greedy token equal and cos > 0.99999.

usage: verify_q4.py BIN --model M.asmbin [--prompt P] [--max-tokens N] [--threads T]
                    [--f32-act] [--flag=F ...]
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, HERE)
import export_weights as ew  # noqa: E402
import verify_ref as vr  # noqa: E402
from verify_q8act import Q8ActModel  # noqa: E402

FLAG_Q4_LAYERS, FLAG_Q4_EMBED, FLAG_Q4K = 8, 16, 32
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Q4Model(Q8ActModel):
    """Q8ActModel that also reads .asmbin v4. A Q4 tensor is held as
    (float32 [M, K] dequantized weights, None); Q8_0 ones stay (int8, scales)."""

    def __init__(self, path):
        # verify_ref asserts version in (1, 2): present v4 to it as v2 (same
        # header layout; v4 is fp16-scale only), then lay out the weights here.
        with open(path, "rb") as f:
            hdr = f.read(128)
        self.v4 = struct.unpack_from("<I", hdr, 4)[0] == 4
        if self.v4:
            orig = vr.struct.unpack_from

            def unpack_from(fmt, buf, off=0):
                r = orig(fmt, buf, off)
                if off == 0 and fmt.startswith("<4sI") and r[1] == 4:
                    r = (r[0], 2) + r[2:]
                return r

            vr.struct.unpack_from = unpack_from
            try:
                super().__init__(path)
            finally:
                vr.struct.unpack_from = orig
        else:
            super().__init__(path)

    def _load_weights(self):
        if not getattr(self, "v4", False):
            return super()._load_weights()
        flags = self.flags
        mask = struct.unpack_from("<I", self.buf, 120)[0] & 0x7F if flags & FLAG_Q4_LAYERS else 0
        if flags & FLAG_Q4_LAYERS and mask == 0:
            mask = 0x7F
        q4k = bool(flags & FLAG_Q4K)
        self.q4_mask, self.q4k, self.q4_embed = mask, q4k, bool(flags & FLAG_Q4_EMBED)
        print(f"[verify_q4] mask=0x{mask:02x} type={'Q4_K' if q4k else 'Q4_0'} "
              f"embed={'Q4_0' if self.q4_embed else 'Q8_0'}", file=sys.stderr)

        def q4_view(off, rows, cols, k_type):
            nbytes = rows * (cols // 2 + cols // 16)
            raw = bytes(self.buf[off : off + nbytes])
            dq = ew.dequantize_q4k_rows if k_type else ew.dequantize_q4_0_rows
            return dq(raw, rows, cols).astype(np.float32), None

        if self.q4_embed:
            self.emb_q, _ = q4_view(self.off_embed, self.vocab_size, self.dim, False)
            self.emb_s = np.ones((self.vocab_size, self.dim // 32), np.float32)
        else:
            self.emb_q, self.emb_s = self._view_q8_0(self.off_embed, self.vocab_size, self.dim)
        self.final_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=self.off_final_norm)
        shapes = (
            (self.q_dim, self.dim), (self.kv_dim, self.dim), (self.kv_dim, self.dim), (self.dim, self.q_dim),
            (self.hidden_dim, self.dim), (self.hidden_dim, self.dim), (self.dim, self.hidden_dim),
        )
        self.layers = []
        for l in range(self.n_layers):
            pos = self.off_layers + l * self.layer_stride
            L = {}
            for name, n in (("in_norm", self.dim), ("q_norm", self.head_dim),
                            ("k_norm", self.head_dim), ("post_norm", self.dim)):
                L[name] = np.frombuffer(self.buf, dtype="<f4", count=n, offset=pos)
                pos += n * 4
            for i, (name, (rows, cols)) in enumerate(zip(PROJ, shapes)):
                pos = vr.align64(pos)
                if mask >> i & 1:
                    L[name] = q4_view(pos, rows, cols, q4k)
                    pos += rows * (cols // 2 + cols // 16)
                else:
                    L[name] = self._view_q8_0(pos, rows, cols)
                    pos += rows * (cols + cols // 16)
            assert pos <= self.off_layers + (l + 1) * self.layer_stride, "layer tensors exceed the stride"
            self.layers.append(L)

    f32_act = False

    def matvec_q8_f32(self, wq, ws, x):
        if self.f32_act:  # FP32 activations (Metal)
            if wq.dtype != np.float32:
                return vr.AsmBinModel.matvec_q8_f32(wq, ws, x)
            return wq @ x.astype(np.float32)
        if wq.dtype != np.float32:  # Q8_0 tensor: int8 codes + block scales
            return Q8ActModel.matvec_q8_f32(wq, ws, x)
        # Q4 tensor (or the Q4_0 embedding as LM head): W_deq . Q8_0(x)
        K = x.size
        xq, xs = quant_x(x)
        xd = (xq.reshape(K // 32, 32).astype(np.float32) * xs[:, None]).reshape(K)
        return wq @ xd


def quant_x(x):
    """Q8_0 activations exactly as the kernels (= scripts/test_q4.py quant_x_ref)."""
    K = x.size
    b = x.reshape(K // 32, 32).astype(np.float32)
    amax = np.max(np.abs(b), axis=1).astype(np.float32)
    xs = (amax * np.float32(0.007874015748031496)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint((b * inv[:, None]).astype(np.float32)), -127, 127).astype(np.int8)
    return q.reshape(K), xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Explain how a CPU cache works in 3 concise sentences.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--f32-act", action="store_true")
    ap.add_argument("--flag", action="append", default=[])
    a = ap.parse_args()

    m = Q4Model(a.model)
    m.f32_act = a.f32_act
    ids = m.format_chat_prompt(a.prompt)
    ref_logits, ref_gen = m.generate_greedy(ids, a.max_tokens)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump = tf.name
    try:
        p = subprocess.run([a.bin, "-m", a.model, "-p", a.prompt, "-n", str(a.max_tokens), "-t", str(a.threads),
                            "--dump-logits", dump, "--print-tokens", *a.flag], capture_output=True, check=True)
        got = np.fromfile(dump, dtype="<f4")
        stderr = p.stderr.decode("utf-8", "replace")  # random-weight models print arbitrary bytes
    finally:
        os.unlink(dump)
    lines = {l.split(":", 1)[0]: l.split(":", 1)[1] for l in stderr.splitlines() if ":" in l and l[0].isupper()}
    asm_ids = [int(t) for t in lines.get("PROMPT_TOKENS", "").split(",") if t]
    asm_gen = [int(t) for t in lines.get("GEN_TOKENS", "").split(",") if t]

    d = np.abs(got - ref_logits)
    cos = float(np.dot(got.astype(np.float64), ref_logits) / (np.linalg.norm(got) * np.linalg.norm(ref_logits)))
    top5 = all(ref_logits[a] >= ref_logits[r] - 0.01
               for a, r in zip(np.argsort(got)[-5:][::-1], np.argsort(ref_logits)[-5:][::-1]))
    prefix = 0
    for x, y in zip(asm_gen, ref_gen):
        if x != y:
            break
        prefix += 1
    print(f"prompt_tok_match : {asm_ids == ids}")
    print(f"logits max_abs   : {d.max():.6f}   mean_abs: {d.mean():.7f}")
    print(f"cosine_similarity: {cos:.9f}")
    print(f"top5_match       : {top5}")
    print(f"greedy prefix    : {prefix}/{len(ref_gen)} (asm generated {len(asm_gen)})")
    print("ref text         :", repr(m.decode(ref_gen)[:120]))
    print("\n".join(l for l in stderr.splitlines() if l.startswith("[llm-asm]")))
    if a.f32_act:
        ok = asm_ids == ids and cos > 0.99999 and asm_gen == ref_gen
    else:
        ok = asm_ids == ids and cos > 0.999 and top5 and prefix >= 8
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
