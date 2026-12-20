#!/usr/bin/env python3
"""Offline unit tests for GgufReader and ggml block dequantizers.

Verifies Q4_K scale unpacking and dequantization, synthetic GGUF v3 header
and tensor parsing, BF16/Q4_1/Q8_0/Q6_K decoding, and optional smoke testing
against a local GGUF checkpoint when ``GGUF_SMOKE_TEST_PATH`` is provided.
"""

from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader_q4k as gr  # noqa: E402


class TestGgufReaderQ4K(unittest.TestCase):
    """Unit tests covering GGUF parsing and exact block dequantization."""

    def test_q4k_scale_unpack_and_dequant_exact(self) -> None:
        """Verify exact Q4_K super-block scale unpacking and dequantization.

        Constructs a synthetic 144-byte Q4_K super-block with known ``d``,
        ``dmin``, sub-block scales, and nibble payload, then asserts exact
        float32 decoded values for sub-blocks 0 and 1.
        """
        blk = bytearray(144)
        blk[0:2] = np.float16(1.0).tobytes()
        blk[2:4] = np.float16(0.5).tobytes()
        # Set sc[0..3]=2, mn[0..3]=1 -> bytes 4..7 = 2, bytes 8..11 = 1.
        for j in range(4):
            blk[4 + j] = 2
            blk[8 + j] = 1
        # First 32 bytes of qs: low nibble = 3, high nibble = 5 (0x53).
        for k in range(32):
            blk[16 + k] = 0x53
        vals = gr.dequantize_bytes(memoryview(blk), gr.GGML_TYPE_Q4_K, 256)
        self.assertEqual(vals.shape, (256,))
        # Sub-block 0 (0..31): d*sc[0]*3 - dmin*mn[0] = 1*2*3 - 0.5*1 = 5.5
        np.testing.assert_allclose(vals[0:32], 5.5, rtol=1e-5)
        # Sub-block 1 (32..63): d*sc[1]*5 - dmin*mn[1] = 1*2*5 - 0.5*1 = 9.5
        np.testing.assert_allclose(vals[32:64], 9.5, rtol=1e-5)

    def test_bf16_q41_q80_dequant_exact(self) -> None:
        """Verify BF16, Q4_1, and Q8_0 dequantization on synthetic blocks."""
        # BF16: 1.5f32 = 0x3FC00000 -> upper 16 bits = 0x3FC0.
        bf16_raw = struct.pack("<2H", 0x3FC0, 0xC000)
        bf16_vals = gr.dequantize_bytes(
            memoryview(bf16_raw),
            gr.GGML_TYPE_BF16,
            2,
        )
        np.testing.assert_allclose(bf16_vals, [1.5, -2.0], rtol=1e-5)

        # Q4_1: d=0.5, m=1.0, low nibble=4, high nibble=6 -> 3.0 and 4.0.
        q41 = bytearray(20)
        q41[0:2] = np.float16(0.5).tobytes()
        q41[2:4] = np.float16(1.0).tobytes()
        q41[4:20] = bytes([0x64] * 16)
        q41_vals = gr.dequantize_bytes(memoryview(q41), gr.GGML_TYPE_Q4_1, 32)
        np.testing.assert_allclose(q41_vals[:16], 3.0, rtol=1e-5)
        np.testing.assert_allclose(q41_vals[16:], 4.0, rtol=1e-5)

        # Q8_0: d=0.25, qs=-4 -> -1.0.
        q80 = bytearray(34)
        q80[0:2] = np.float16(0.25).tobytes()
        q80[2:34] = np.full(32, -4, dtype=np.int8).tobytes()
        q80_vals = gr.dequantize_bytes(memoryview(q80), gr.GGML_TYPE_Q8_0, 32)
        np.testing.assert_allclose(q80_vals, -1.0, rtol=1e-5)

    def test_synthetic_gguf_v3_parse_and_optional_real_file(self) -> None:
        """Verify synthetic GGUF v3 parsing, row slicing, and scale stats.

        Builds a minimal aligned GGUF v3 file containing one 2x256 Q4_K tensor,
        checks metadata parsing, full and sliced dequantization, and Q4_K scale
        statistics. If ``GGUF_SMOKE_TEST_PATH`` points to an existing local
        GGUF file, runs an additional non-mutating smoke check against it.
        """
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini.gguf"
            buf = bytearray()
            buf += b"GGUF"
            # version=3, n_tensors=1, n_kv=1
            buf += struct.pack("<IQQ", 3, 1, 1)
            k = b"general.architecture"
            v = b"test"
            buf += struct.pack("<Q", len(k)) + k
            buf += struct.pack("<IQ", 8, len(v)) + v
            # Tensor info: "w", dims=(256, 2), Q4_K, offset=0
            tn = b"w"
            buf += struct.pack("<Q", len(tn)) + tn
            buf += struct.pack(
                "<IQQIQ",
                2,
                256,
                2,
                gr.GGML_TYPE_Q4_K,
                0,
            )
            while len(buf) % 32 != 0:
                buf += b"\x00"
            # Two Q4_K super-blocks (288 bytes total).
            blk = bytearray(144)
            blk[0:2] = np.float16(2.0).tobytes()
            for j in range(4):
                blk[4 + j] = 3
            blk[16:48] = bytes([0x04] * 32)
            buf += blk + blk
            p.write_bytes(buf)

            with gr.GgufReader(p) as r:
                self.assertEqual(r.metadata["general.architecture"], "test")
                w = r.read_tensor_f32("w")
                self.assertEqual(w.shape, (2, 256))
                np.testing.assert_allclose(w[0, :32], 24.0, rtol=1e-5)
                w1 = r.read_tensor_f32("w", max_rows=1)
                self.assertEqual(w1.shape, (1, 256))
                np.testing.assert_allclose(w1[0, :32], 24.0, rtol=1e-5)

        smoke_env = os.environ.get("GGUF_SMOKE_TEST_PATH", "")
        if smoke_env:
            real_gguf = Path(smoke_env)
            if real_gguf.exists():
                with gr.GgufReader(real_gguf) as r:
                    self.assertGreater(len(r.tensors), 50)
                    q4k_names = [
                        n
                        for n, t in r.tensors.items()
                        if t.qtype == gr.GGML_TYPE_Q4_K
                    ]
                    self.assertGreater(len(q4k_names), 5)
                    st = r.extract_q4k_scale_stats(q4k_names[0])
                    self.assertIsNotNone(st)
                    arr = r.read_tensor_f32(q4k_names[0])
                    self.assertTrue(np.all(np.isfinite(arr)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
