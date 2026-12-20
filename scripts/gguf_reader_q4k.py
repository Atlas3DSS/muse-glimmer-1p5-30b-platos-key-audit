#!/usr/bin/env python3
"""Zero-dependency GGUF v2/v3 reader and vectorized ggml block dequantizer.

Parses GGUF v2/v3 metadata and tensor headers via memory mapping and
dequantizes F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, and Q6_K tensors.
Also extracts raw Q4_K super-block scale statistics (d, dmin, and 6-bit
sub-block scales) for Quantization-Aware Distillation (QAD) versus
Post-Training Quantization (PTQ) outlier-kurtosis audits.
"""

from __future__ import annotations

from dataclasses import dataclass
import mmap
from pathlib import Path
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

# Mapping from GGML type ID to (block_elements, block_bytes).
GGML_BLOCK_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
}


@dataclass(frozen=True)
class GgufTensorInfo:
    """Immutable descriptor for a single tensor entry inside a GGUF file.

    Attributes:
        name: Tensor identifier string stored in the GGUF header.
        dims: Tensor dimensions in ggml order (ne[0] fastest, then ne[1]).
        qtype: Integer GGML quantization or scalar type identifier.
        offset: Byte offset relative to the start of the tensor data section.
    """

    name: str
    dims: Tuple[int, ...]
    qtype: int
    offset: int

    @property
    def type_name(self) -> str:
        """Return the human-readable GGML type name for this tensor.

        Returns:
            Type string such as ``"Q4_K"`` or ``"TYPE_<id>"`` if unknown.
        """
        return GGML_TYPE_NAMES.get(self.qtype, f"TYPE_{self.qtype}")

    @property
    def numel(self) -> int:
        """Return the total number of scalar elements in the tensor.

        Returns:
            Product of all dimensions in ``dims``.
        """
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def shape_rowmajor(self) -> Tuple[int, ...]:
        """Return the PyTorch/NumPy row-major shape for this tensor.

        Returns:
            Tuple with ``dims`` reversed from ggml column-major order.
        """
        return tuple(reversed(self.dims))


class GgufReader:
    """Memory-mapped GGUF v2/v3 reader with zero copy of tensor payloads.

    Attributes:
        path: Filesystem path to the opened GGUF file.
        version: Parsed GGUF container format version (2 or 3).
        metadata: Key-value metadata dictionary parsed from the header.
        tensors: Mapping of tensor names to ``GgufTensorInfo`` descriptors.
        data_offset: Aligned byte offset where tensor payloads begin.
    """

    def __init__(self, path: Path) -> None:
        """Open a GGUF file via read-only mmap and parse its header.

        Args:
            path: Path to a valid GGUF v2 or v3 file on disk.

        Raises:
            ValueError: If the file does not start with the GGUF magic header
                or contains an unsupported metadata value type.
        """
        self.path = Path(path)
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.version: int = 0
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, GgufTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()

    def close(self) -> None:
        """Close the memory map and underlying binary file handle."""
        self._mm.close()
        self._fh.close()

    def __enter__(self) -> GgufReader:
        """Enter the context manager and return this reader instance.

        Returns:
            The open ``GgufReader`` instance.
        """
        return self

    def __exit__(self, *_exc: object) -> None:
        """Exit the context manager and release OS file resources.

        Args:
            *_exc: Standard context manager exception tuple (ignored).
        """
        self.close()

    def _read_u32(self, pos: int) -> Tuple[int, int]:
        """Unpack a little-endian unsigned 32-bit integer at ``pos``.

        Args:
            pos: Byte offset into the memory-mapped buffer.

        Returns:
            Tuple of ``(value, next_pos)``.
        """
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        """Unpack a little-endian unsigned 64-bit integer at ``pos``.

        Args:
            pos: Byte offset into the memory-mapped buffer.

        Returns:
            Tuple of ``(value, next_pos)``.
        """
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> Tuple[str, int]:
        """Read a length-prefixed UTF-8 GGUF string at ``pos``.

        Args:
            pos: Byte offset into the memory-mapped buffer.

        Returns:
            Tuple of ``(decoded_string, next_pos)``.
        """
        ln, pos = self._read_u64(pos)
        s = self._mm[pos : pos + ln].decode("utf-8", errors="replace")
        return s, pos + ln

    def _read_value(
        self,
        vtype: int,
        pos: int,
        skip_large_arrays: bool = True,
    ) -> Tuple[Any, int]:
        """Decode a single typed GGUF metadata value starting at ``pos``.

        Args:
            vtype: GGUF metadata value type code (0 through 12).
            pos: Byte offset into the memory-mapped buffer.
            skip_large_arrays: When True, replace arrays larger than 256
                elements (such as tokenizer tables) with summary placeholders.

        Returns:
            Tuple of ``(decoded_value, next_pos)``.

        Raises:
            ValueError: If ``vtype`` is not a recognized GGUF value type.
        """
        # GGUF types: 0=u8,1=i8,2=u16,3=i16,4=u32,5=i32,6=f32,7=bool,
        # 8=str,9=arr,10=u64,11=i64,12=f64.
        fmts = {
            0: ("<B", 1),
            1: ("<b", 1),
            2: ("<H", 2),
            3: ("<h", 2),
            4: ("<I", 4),
            5: ("<i", 4),
            6: ("<f", 4),
            7: ("<?", 1),
            10: ("<Q", 8),
            11: ("<q", 8),
            12: ("<d", 8),
        }
        if vtype in fmts:
            fmt, sz = fmts[vtype]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + sz
        if vtype == 8:
            return self._read_str(pos)
        if vtype == 9:
            elem_type, pos = self._read_u32(pos)
            n_elems, pos = self._read_u64(pos)
            if skip_large_arrays and n_elems > 256:
                # Fast-skip large vocabulary arrays cleanly.
                if elem_type in fmts:
                    skip_bytes = n_elems * fmts[elem_type][1]
                    tag = f"<array[{n_elems}] type={elem_type}>"
                    return tag, pos + skip_bytes
                if elem_type == 8:
                    for _ in range(n_elems):
                        ln, pos = self._read_u64(pos)
                        pos += ln
                    return f"<str_array[{n_elems}]>", pos
            arr = []
            for _ in range(n_elems):
                v, pos = self._read_value(
                    elem_type,
                    pos,
                    skip_large_arrays=skip_large_arrays,
                )
                arr.append(v)
            return arr, pos
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

    def _parse_header(self) -> None:
        """Parse GGUF magic, version, metadata table, and tensor headers.

        Raises:
            ValueError: If the file magic does not equal ``b"GGUF"``.
        """
        if self._mm[:4] != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {self.path}")
        pos = 4
        self.version, pos = self._read_u32(pos)
        n_tensors, pos = self._read_u64(pos)
        n_kv, pos = self._read_u64(pos)

        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_value(vtype, pos, skip_large_arrays=True)
            self.metadata[key] = val

        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims.append(int(d))
            qtype, pos = self._read_u32(pos)
            offset, pos = self._read_u64(pos)
            self.tensors[name] = GgufTensorInfo(
                name=name,
                dims=tuple(dims),
                qtype=int(qtype),
                offset=int(offset),
            )

        alignment = int(self.metadata.get("general.alignment", 32))
        self.data_offset = ((pos + alignment - 1) // alignment) * alignment

    def raw_tensor_bytes(self, name: str) -> memoryview:
        """Return a zero-copy ``memoryview`` over the raw tensor payload.

        Args:
            name: Tensor name present in ``self.tensors``.

        Returns:
            Read-only ``memoryview`` spanning the tensor's quantized blocks.

        Raises:
            KeyError: If ``name`` is not found in ``self.tensors``.
            ValueError: If the tensor's quantization type is unsupported or
                its element count is not divisible by the block size.
        """
        ti = self.tensors[name]
        if ti.qtype not in GGML_BLOCK_INFO:
            raise ValueError(
                f"Unsupported qtype {ti.type_name} ({ti.qtype}) "
                f"for tensor {name}"
            )
        blk_el, blk_b = GGML_BLOCK_INFO[ti.qtype]
        if ti.numel % blk_el != 0:
            raise ValueError(
                f"Tensor {name} numel {ti.numel} not divisible "
                f"by block size {blk_el}"
            )
        nbytes = (ti.numel // blk_el) * blk_b
        start = self.data_offset + ti.offset
        return memoryview(self._mm)[start : start + nbytes]

    def read_tensor_f32(
        self,
        name: str,
        max_rows: Optional[int] = None,
    ) -> np.ndarray:
        """Dequantize a tensor to a float32 NumPy array in row-major order.

        Args:
            name: Tensor name present in ``self.tensors``.
            max_rows: Optional leading-row cap for 2D tensors. When aligned
                with the quantization block boundary, only the requested prefix
                is read and dequantized.

        Returns:
            Float32 ``np.ndarray`` shaped as ``shape_rowmajor`` (or truncated
            to ``(max_rows, cols)`` when ``max_rows`` applies).

        Raises:
            KeyError: If ``name`` is not found in ``self.tensors``.
            ValueError: If the tensor's qtype cannot be dequantized.
        """
        ti = self.tensors[name]
        shape = ti.shape_rowmajor
        raw = self.raw_tensor_bytes(name)
        if max_rows is not None and len(shape) == 2 and shape[0] > max_rows:
            # Slice only the leading rows on a raw block boundary.
            cols = shape[1]
            blk_el, blk_b = GGML_BLOCK_INFO[ti.qtype]
            if (max_rows * cols) % blk_el == 0:
                nbytes = ((max_rows * cols) // blk_el) * blk_b
                raw = raw[:nbytes]
                shape = (max_rows, cols)
        arr = dequantize_bytes(raw, ti.qtype, int(np.prod(shape)))
        return arr.reshape(shape)

    def extract_q4k_scale_stats(self, name: str) -> Optional[Dict[str, float]]:
        """Extract raw Q4_K super-block scale statistics for a tensor.

        Computes excess kurtosis, median, and tail ratios over the effective
        sub-block scales ``d * sc[j]`` and super-block scales ``d`` for QAD
        versus PTQ outlier audits (MG-H4).

        Args:
            name: Tensor name present in ``self.tensors``.

        Returns:
            Dictionary of summary statistics, or ``None`` if the tensor is not
            ``Q4_K`` or has fewer than 16 positive effective scales.

        Raises:
            KeyError: If ``name`` is not found in ``self.tensors``.
        """
        ti = self.tensors[name]
        if ti.qtype != GGML_TYPE_Q4_K:
            return None
        raw = np.frombuffer(
            self.raw_tensor_bytes(name),
            dtype=np.uint8,
        ).reshape(-1, 144)
        d = raw[:, 0:2].view(np.float16).reshape(-1).astype(np.float64)
        dmin = raw[:, 2:4].view(np.float16).reshape(-1).astype(np.float64)
        sc_bytes = raw[:, 4:16]  # (N_blocks, 12)
        sc = _unpack_q4k_scales(sc_bytes)[0].astype(np.float64)
        eff_scales = np.abs(d[:, None] * sc).reshape(-1)
        eff_pos = eff_scales[eff_scales > 0]
        if eff_pos.size < 16:
            return None
        mu = float(np.mean(eff_pos))
        sd = float(np.std(eff_pos))
        med = float(np.median(eff_pos))
        p99 = float(np.percentile(eff_pos, 99.0))
        p999 = float(np.percentile(eff_pos, 99.9))
        mx = float(np.max(eff_pos))
        kurt = float(np.mean(((eff_pos - mu) / max(sd, 1e-12)) ** 4) - 3.0)
        d_abs = np.abs(d[d != 0])
        d_mu = float(np.mean(d_abs))
        d_sd = float(np.std(d_abs))
        d_kurt = float(np.mean(((d_abs - d_mu) / max(d_sd, 1e-12)) ** 4) - 3.0)
        return {
            "n_superblocks": int(raw.shape[0]),
            "d_mean": round(d_mu, 6),
            "d_excess_kurtosis": round(d_kurt, 4),
            "eff_scale_median": round(med, 6),
            "eff_scale_p99_over_med": round(p99 / max(med, 1e-12), 4),
            "eff_scale_p999_over_med": round(p999 / max(med, 1e-12), 4),
            "eff_scale_max_over_med": round(mx / max(med, 1e-12), 4),
            "eff_scale_excess_kurtosis": round(kurt, 4),
            "dmin_mean": round(float(np.mean(np.abs(dmin))), 6),
        }


def _unpack_q4k_scales(sc_bytes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack 6-bit Q4_K sub-block scales and mins from 12 packed bytes.

    Matches ggml ``get_scale_min_k4`` bit layout across ``N`` super-blocks.

    Args:
        sc_bytes: ``uint8`` array of shape ``(N, 12)`` holding packed scales.

    Returns:
        Tuple ``(sc, mn)`` of ``uint8`` arrays, each of shape ``(N, 8)``.
    """
    n = sc_bytes.shape[0]
    sc = np.empty((n, 8), dtype=np.uint8)
    mn = np.empty((n, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = sc_bytes[:, j] & 63
        mn[:, j] = sc_bytes[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (sc_bytes[:, j + 4] & 0x0F) | (
            (sc_bytes[:, j - 4] >> 6) << 4
        )
        mn[:, j] = (sc_bytes[:, j + 4] >> 4) | ((sc_bytes[:, j] >> 6) << 4)
    return sc, mn


def dequantize_bytes(raw: memoryview, qtype: int, numel: int) -> np.ndarray:
    """Dequantize a raw ggml byte buffer into a flat float32 NumPy vector.

    Args:
        raw: Contiguous byte buffer containing quantized ggml blocks.
        qtype: Integer GGML tensor type ID.
        numel: Expected total number of decoded float32 elements.

    Returns:
        1D ``np.float32`` array of length ``numel``.

    Raises:
        ValueError: If ``qtype`` is not implemented by this dequantizer.
    """
    if qtype == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if qtype == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if qtype == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)
    if qtype == GGML_TYPE_Q8_0:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = blk[:, 0:2].view(np.float16).astype(np.float32)
        qs = blk[:, 2:34].view(np.int8).astype(np.float32)
        return (d * qs).reshape(numel)
    if qtype == GGML_TYPE_Q4_0:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = blk[:, 0:2].view(np.float16).astype(np.float32)
        qs = blk[:, 2:18]
        lo = (qs & 0x0F).astype(np.int8) - 8
        hi = (qs >> 4).astype(np.int8) - 8
        # ggml Q4_0 layout: 16 low nibbles followed by 16 high nibbles.
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (d * vals).reshape(numel)
    if qtype == GGML_TYPE_Q4_1:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
        d = blk[:, 0:2].view(np.float16).astype(np.float32)
        m = blk[:, 2:4].view(np.float16).astype(np.float32)
        qs = blk[:, 4:20]
        lo = (qs & 0x0F).astype(np.float32)
        hi = (qs >> 4).astype(np.float32)
        vals = np.concatenate([lo, hi], axis=1)
        return (d * vals + m).reshape(numel)
    if qtype == GGML_TYPE_Q4_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
        d = blk[:, 0:2].view(np.float16).astype(np.float32)
        dmin = blk[:, 2:4].view(np.float16).astype(np.float32)
        sc, mn = _unpack_q4k_scales(blk[:, 4:16])
        d_sc = d * sc.astype(np.float32)
        d_mn = dmin * mn.astype(np.float32)
        qs = blk[:, 16:144].reshape(-1, 4, 32)
        out = np.empty((blk.shape[0], 8, 32), dtype=np.float32)
        for c in range(4):
            q_chunk = qs[:, c, :]
            s_lo = d_sc[:, 2 * c : 2 * c + 1]
            m_lo = d_mn[:, 2 * c : 2 * c + 1]
            s_hi = d_sc[:, 2 * c + 1 : 2 * c + 2]
            m_hi = d_mn[:, 2 * c + 1 : 2 * c + 2]
            out[:, 2 * c, :] = s_lo * (q_chunk & 0x0F) - m_lo
            out[:, 2 * c + 1, :] = s_hi * (q_chunk >> 4) - m_hi
        return out.reshape(numel)
    if qtype == GGML_TYPE_Q6_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
        ql = blk[:, 0:128].reshape(-1, 2, 64)
        qh = blk[:, 128:192].reshape(-1, 2, 32)
        sc = blk[:, 192:208].view(np.int8).astype(np.float32)
        d = blk[:, 208:210].view(np.float16).astype(np.float32)
        out = np.empty((blk.shape[0], 256), dtype=np.float32)
        for half in range(2):
            ql_h = ql[:, half, :]
            qh_h = qh[:, half, :]
            sc_off = 8 * half
            out_off = 128 * half
            q1 = (
                (ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)
            ).astype(np.int16) - 32
            q2 = (
                (ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)
            ).astype(np.int16) - 32
            q3 = (
                (ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)
            ).astype(np.int16) - 32
            q4 = (
                (ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)
            ).astype(np.int16) - 32
            # Each 32-element group uses 2 scales (16 elements per scale).
            for idx, qg in enumerate((q1, q2, q3, q4)):
                s_lo = sc[:, sc_off + 2 * idx : sc_off + 2 * idx + 1]
                s_hi = sc[:, sc_off + 2 * idx + 1 : sc_off + 2 * idx + 2]
                lo_start = out_off + 32 * idx
                hi_start = lo_start + 16
                out[:, lo_start:hi_start] = d * s_lo * qg[:, :16]
                out[:, hi_start : hi_start + 16] = d * s_hi * qg[:, 16:]
        return out.reshape(numel)
    raise ValueError(f"Dequantization not implemented for GGML type {qtype}")
