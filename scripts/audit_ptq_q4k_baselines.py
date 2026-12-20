#!/usr/bin/env python3
"""Audit external PTQ Q4_K GGUF baselines for scale kurtosis and SwiGLU rank.

Computes Q4_K super-block scale excess kurtosis (MG-H4 comparison baseline)
and sampled SwiGLU gate/up row cosine and SVD effective rank (MG-H8 Family
Tree Delta) using the zero-dependency ``gguf_reader_q4k.py`` parser.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gguf_reader_q4k import GGML_TYPE_Q4_K, GgufReader  # noqa: E402


def effective_rank(s: np.ndarray) -> float:
    """Compute normalized Roy-Vetterli exponential Shannon effective rank.

    Args:
        s: 1D array of singular values.

    Returns:
        Normalized effective rank ratio in ``[0.0, 1.0]``.
    """
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / np.sum(s)
    ent = -float(np.sum(p * np.log(p)))
    return float(np.exp(ent) / len(s))


def audit_one_gguf(label: str, path: str, max_q4k: int = 84) -> Dict[str, Any]:
    """Audit a single external GGUF checkpoint for Q4_K kurtosis and SwiGLU.

    Args:
        label: Human-readable model identifier recorded in the output report.
        path: Filesystem path to the target GGUF file.
        max_q4k: Maximum number of 2D Q4_K tensors to sample evenly across
            the checkpoint for scale-kurtosis statistics.

    Returns:
        Dictionary containing architecture metadata, Q4_K scale-kurtosis
        aggregates, sampled SwiGLU gate/up metrics, and elapsed runtime.
    """
    t0 = time.time()
    p = Path(path)
    out: Dict[str, Any] = {
        "label": label,
        "file": p.name,
        "size_gb": round(p.stat().st_size / (1024**3), 3),
    }
    with GgufReader(p) as r:
        arch = str(r.metadata.get("general.architecture", "unknown"))
        n_layers = int(r.metadata.get(f"{arch}.block_count", 0))
        d_model = int(r.metadata.get(f"{arch}.embedding_length", 0))
        d_ff = int(r.metadata.get(f"{arch}.feed_forward_length", 0))
        n_heads = int(r.metadata.get(f"{arch}.attention.head_count", 0))
        n_kv = int(r.metadata.get(f"{arch}.attention.head_count_kv", 0))
        type_counts: Dict[str, int] = {}
        q4k_2d = []
        for t in r.tensors.values():
            type_counts[t.type_name] = type_counts.get(t.type_name, 0) + 1
            if (
                t.qtype == GGML_TYPE_Q4_K
                and len(t.dims) == 2
                and t.numel >= 262144
            ):
                q4k_2d.append(t.name)
        q4k_2d.sort()
        step = max(1, len(q4k_2d) // max_q4k) if q4k_2d else 1
        sampled = q4k_2d[::step][:max_q4k]

        eff_kurts, d_kurts, p999_meds = [], [], []
        for name in sampled:
            st = r.extract_q4k_scale_stats(name)
            if st is None:
                continue
            eff_kurts.append(st["eff_scale_excess_kurtosis"])
            d_kurts.append(st["d_excess_kurtosis"])
            p999_meds.append(st["eff_scale_p999_over_med"])

        # Sample up to 4 SwiGLU layers for gate/up row cosine + SVD erank.
        swiglu_samples = []
        cand_layers = sorted(
            {
                int(name.split(".")[1])
                for name in r.tensors
                if name.startswith("blk.")
                and name.endswith(".ffn_gate.weight")
                and f"blk.{name.split('.')[1]}.ffn_up.weight" in r.tensors
                and len(r.tensors[name].dims) == 2
            }
        )
        if cand_layers:
            picks = sorted(
                {
                    cand_layers[0],
                    cand_layers[len(cand_layers) // 3],
                    cand_layers[(2 * len(cand_layers)) // 3],
                    cand_layers[-1],
                }
            )
            for li in picks:
                g_name = f"blk.{li}.ffn_gate.weight"
                u_name = f"blk.{li}.ffn_up.weight"
                tg = r.tensors[g_name]
                try:
                    gs = r.read_tensor_f32(g_name, max_rows=2048)
                    us = r.read_tensor_f32(u_name, max_rows=2048)
                except Exception:
                    continue
                gn = np.linalg.norm(gs, axis=1) + 1e-12
                un = np.linalg.norm(us, axis=1) + 1e-12
                gu_cos = float(np.mean(np.sum(gs * us, axis=1) / (gn * un)))
                s_g = np.linalg.svd(gs, compute_uv=False)
                s_u = np.linalg.svd(us, compute_uv=False)
                swiglu_samples.append(
                    {
                        "layer": li,
                        "full_shape": list(tg.shape_rowmajor),
                        "type": tg.type_name,
                        "gu_row_cos_mean": round(gu_cos, 5),
                        "gate_er_sub2048": round(effective_rank(s_g), 5),
                        "up_er_sub2048": round(effective_rank(s_u), 5),
                    }
                )

        iqr = (
            [
                round(float(np.percentile(eff_kurts, 25)), 4),
                round(float(np.percentile(eff_kurts, 75)), 4),
            ]
            if eff_kurts
            else None
        )
        out.update(
            {
                "arch": arch,
                "n_layers": n_layers,
                "d_model": d_model,
                "d_ff": d_ff,
                "n_heads": n_heads,
                "n_kv": n_kv,
                "n_tensors": len(r.tensors),
                "tensor_types": type_counts,
                "q4k_2d_total": len(q4k_2d),
                "q4k_audited_tensors": len(eff_kurts),
                "q4k_median_eff_kurtosis": (
                    round(float(np.median(eff_kurts)), 4)
                    if eff_kurts
                    else None
                ),
                "q4k_mean_eff_kurtosis": (
                    round(float(np.mean(eff_kurts)), 4) if eff_kurts else None
                ),
                "q4k_iqr_eff_kurtosis": iqr,
                "q4k_median_p999_over_med": (
                    round(float(np.median(p999_meds)), 4)
                    if p999_meds
                    else None
                ),
                "q4k_median_d_kurtosis": (
                    round(float(np.median(d_kurts)), 4) if d_kurts else None
                ),
                "swiglu_samples": swiglu_samples,
                "elapsed_s": round(time.time() - t0, 2),
            }
        )
    return out


def main() -> None:
    """Parse CLI arguments, audit requested PTQ baselines, and write JSON."""
    ap = argparse.ArgumentParser(
        description="Audit external PTQ Q4_K GGUF baselines."
    )
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="Label=/path/to/model.gguf",
    )
    ap.add_argument(
        "--merge-json",
        default=None,
        help="Optional existing baseline JSON to preserve.",
    )
    ap.add_argument("--out", required=True, help="Output JSON file path.")
    args = ap.parse_args()

    results: Dict[str, Any] = {}
    if args.merge_json and Path(args.merge_json).exists():
        results.update(
            json.loads(Path(args.merge_json).read_text(encoding="utf-8"))
        )

    for spec in args.model:
        label, path = spec.split("=", 1)
        print(f"[PTQ_BASE] Auditing {label} ...", flush=True)
        res = audit_one_gguf(label, path)
        results[label] = res
        print(
            f"  -> arch={res['arch']} "
            f"q4k={res['q4k_audited_tensors']}/{res['q4k_2d_total']} "
            f"med_eff_kurt={res['q4k_median_eff_kurtosis']} "
            f"p999/med={res['q4k_median_p999_over_med']} "
            f"swiglu={len(res['swiglu_samples'])} ({res['elapsed_s']}s)",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[PTQ_BASE_DONE] {out_p}", flush=True)


if __name__ == "__main__":
    main()
