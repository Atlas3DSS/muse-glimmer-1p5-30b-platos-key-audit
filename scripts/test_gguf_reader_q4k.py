#!/usr/bin/env python3
"""Strict -B -W error tests for GgufReader & exact ggml Q4_K/Q6_K/Q8_0/BF16 dequantizers."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader_q4k as gr


class TestGgufReaderQ4K(unittest.TestCase):
    def test_q4k_scale_unpack_and_dequant_exact(self) -> None:
        # Construct one synthetic 144-byte Q4_K super-block with known d=1.0, dmin=0.5, scales & nibbles
        blk = bytearray(144)
        blk[0:2] = np.float16(1.0).tobytes()
        blk[2:4] = np.float16(0.5).tobytes()
        # Set sc[0..3]=2, mn[0..3]=1 -> bytes 4..7 = 2, bytes 8..11 = 1, bytes 12..15 = 0
        for j in range(4):
            blk[4 + j] = 2
            blk[8 + j] = 1
        # First 32 bytes of qs: low nibble = 3, high nibble = 5 -> byte = (5 << 4) | 3 = 0x53
        for k in range(32):
            blk[16 + k] = 0x53
        vals = gr.dequantize_bytes(memoryview(blk), gr.GGML_TYPE_Q4_K, 256)
        self.assertEqual(vals.shape, (256,))
        # Sub-block 0 (0..31): d*sc[0]*3 - dmin*mn[0] = 1*2*3 - 0.5*1 = 5.5
        np.testing.assert_allclose(vals[0:32], 5.5, rtol=1e-5)
        # Sub-block 1 (32..63): d*sc[1]*5 - dmin*mn[1] = 1*2*5 - 0.5*1 = 9.5
        np.testing.assert_allclose(vals[32:64], 9.5, rtol=1e-5)

    def test_synthetic_gguf_v3_parse_and_real_q4k_file(self) -> None:
        # Build minimal valid GGUF v3 file with one 2x256 Q4_K tensor
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini.gguf"
            buf = bytearray()
            buf += b"GGUF"
            buf += struct.pack("<IQQ", 3, 1, 1)  # version=3, n_tensors=1, n_kv=1
            # KV: general.architecture = "test"
            k = b"general.architecture"
            v = b"test"
            buf += struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v
            # Tensor info: "w" dims=(256, 2) Q4_K offset=0
            tn = b"w"
            buf += struct.pack("<Q", len(tn)) + tn + struct.pack("<IQQIQ", 2, 256, 2, gr.GGML_TYPE_Q4_K, 0)
            while len(buf) % 32 != 0:
                buf += b"\x00"
            # Two Q4_K blocks (288 bytes)
            blk = bytearray(144)
            blk[0:2] = np.float16(2.0).tobytes()
            blk[4] = 3
            blk[16:48] = bytes([0x04] * 32)
            buf += blk + blk
            p.write_bytes(buf)

            with gr.GgufReader(p) as r:
                self.assertEqual(r.metadata["general.architecture"], "test")
                w = r.read_tensor_f32("w")
                self.assertEqual(w.shape, (2, 256))
                np.testing.assert_allclose(w[0, :32], 24.0, rtol=1e-5)

        # Also smoke-test against real local Qwen3.5-0.8B-Q4_K_M.gguf if present
        real_gguf = Path("/mnt/storage/models/gguf/Qwen3.5-0.8B-Q4_K_M.gguf")
        if real_gguf.exists():
            with gr.GgufReader(real_gguf) as r:
                self.assertGreater(len(r.tensors), 50)
                q4k_names = [n for n, t in r.tensors.items() if t.qtype == gr.GGML_TYPE_Q4_K]
                self.assertGreater(len(q4k_names), 5)
                st = r.extract_q4k_scale_stats(q4k_names[0])
                self.assertIsNotNone(st)
                arr = r.read_tensor_f32(q4k_names[0])
                self.assertTrue(np.all(np.isfinite(arr)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
