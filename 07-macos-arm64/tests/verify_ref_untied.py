#!/usr/bin/env python3
"""scripts/verify_ref.py with untied-LM-head support (Qwen3-8B), unchanged otherwise.

verify_ref.py reads the .asmbin header only up to offset 112 and always uses
embed_tokens as the LM head. Qwen3-8B (`tie_word_embeddings: false`) stores a
separate Q8_0 [vocab, dim] lm_head whose offset is the u64 at header offset 112
(scripts/export_weights.py). This wrapper loads it and routes the final logits
matvec (the only matvec_q8_f32 call that receives the embedding) through it;
the token lookup keeps using the embedding. Tied models behave exactly as with
the original script. Same command-line interface as scripts/verify_ref.py.
"""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_ref as vr  # noqa: E402

_init = vr.AsmBinModel.__init__
_close = vr.AsmBinModel.close
_matvec = vr.AsmBinModel.matvec_q8_f32


def _patched_init(self, path):
    _init(self, path)
    off = struct.unpack_from("<Q", self.buf, 112)[0]
    if off:
        self.head_q, self.head_s = self._view_q8_0(off, self.vocab_size, self.dim)

        def matvec(wq, ws, x):
            if wq is self.emb_q:  # the LM head call in forward_token
                return _matvec(self.head_q, self.head_s, x)
            return _matvec(wq, ws, x)

        self.matvec_q8_f32 = matvec
        print(f"[verify_ref_untied] untied lm_head at offset {off}", file=sys.stderr)


def _patched_close(self):
    for attr in ("head_q", "head_s", "matvec_q8_f32"):
        self.__dict__.pop(attr, None)  # release mmap views before the mmap closes
    _close(self)


vr.AsmBinModel.__init__ = _patched_init
vr.AsmBinModel.close = _patched_close

if __name__ == "__main__":
    vr.main()
