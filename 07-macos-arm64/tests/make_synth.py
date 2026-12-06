#!/usr/bin/env python3
"""Fabricated Qwen3 checkpoints for the 07 loader/forward checks (M5.2), built
with scripts/make_synth_hf.py (random weights, real Qwen3 vocab and specials):
  u256  dim 256, hidden 512, 2 layers, untied lm_head (Qwen3-8B style head)
  q4x2  Qwen3-4B dims (2560 / 9728, 32 heads, 8 kv), 2 layers: v2 row strides
        2720 / 10336 are 32-byte multiples only (unaligned rows)
Usage: make_synth.py --out DIR --shape u256|q4x2 [make_synth_hf options]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import make_synth_hf as m  # noqa: E402

m.SHAPES["u256"] = dict(dim=256, hidden=512, layers=2, heads=4, kv_heads=2, head_dim=64)
m.SHAPES["q4x2"] = dict(dim=2560, hidden=9728, layers=2, heads=32, kv_heads=8, head_dim=128)
sys.argv = ["make_synth_hf.py"] + sys.argv[1:]
m.main()
