#!/usr/bin/env python3
"""Full S=0 weight-geometry, QAD, DFlash-2, mmproj, and tokenizer audit.

Evaluates ``meta-models/Muse-Glimmer-1.5-30B-GGUF`` against immutable
pre-weights hypotheses frozen in Commit #1 (``cfb8537``). Uses PyTorch GPU
eigendecomposition and randomized SVD over tensors dequantized by the
zero-dependency ``gguf_reader_q4k.py`` parser.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader_q4k as gr  # noqa: E402


def effective_rank_from_svals(s: np.ndarray) -> Dict[str, float]:
    """Compute Roy-Vetterli effective rank and spectral decay metrics.

    Args:
        s: 1D array of singular values in descending order.

    Returns:
        Dictionary with ``erank``, ``erank_ratio``, ``top10_energy``,
        ``top64_energy``, ``s1_over_smed``, and ``power_slope``.
    """
    s = s[s > 1e-12]
    if s.size == 0:
        return {
            "erank": 0.0,
            "erank_ratio": 0.0,
            "top10_energy": 0.0,
            "top64_energy": 0.0,
            "s1_over_smed": 0.0,
            "power_slope": 0.0,
        }
    p = s / np.sum(s)
    ent = -float(np.sum(p * np.log(p + 1e-30)))
    erank = math.exp(ent)
    e2 = s * s
    tot_e2 = float(np.sum(e2)) + 1e-30
    top10 = float(np.sum(e2[: min(10, s.size)]) / tot_e2)
    top64 = float(np.sum(e2[: min(64, s.size)]) / tot_e2)
    smed = float(np.median(s)) + 1e-12
    # Log-log spectral decay slope over 5%..70% singular indices.
    lo = max(1, int(0.05 * s.size))
    hi = max(lo + 4, int(0.70 * s.size))
    xs = np.log(np.arange(lo, hi, dtype=np.float64))
    ys = np.log(s[lo:hi].astype(np.float64) + 1e-12)
    slope = float(np.polyfit(xs, ys, 1)[0]) if xs.size >= 4 else 0.0
    return {
        "erank": round(erank, 2),
        "erank_ratio": round(erank / float(s.size), 5),
        "top10_energy": round(top10, 5),
        "top64_energy": round(top64, 5),
        "s1_over_smed": round(float(s[0]) / smed, 4),
        "power_slope": round(slope, 4),
    }


def gpu_svdvals(mat_np: np.ndarray, device: torch.device) -> np.ndarray:
    """Compute exact singular values on GPU (or CPU) using Gram eigvalsh.

    For matrices with ``min(shape) > 1024``, computes eigenvalues of the
    smaller Gram matrix for a ~25x speedup over dense SVD on 19968x6656 blocks.

    Args:
        mat_np: 2D float32 NumPy weight matrix.
        device: Target PyTorch device (CUDA or CPU).

    Returns:
        1D NumPy array of descending singular values.
    """
    t = torch.from_numpy(mat_np).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        if min(t.shape) <= 1024:
            s = torch.linalg.svdvals(t)
        else:
            gram = (t.T @ t) if t.shape[0] >= t.shape[1] else (t @ t.T)
            lam = torch.linalg.eigvalsh(gram).clamp_min(0.0)
            s = torch.sqrt(lam).flip(0)
        out = s.cpu().numpy()
    del t
    return out


def gpu_top_right_subspace(
    mat_np: np.ndarray,
    k: int,
    device: torch.device,
) -> np.ndarray:
    """Estimate the top-k right singular subspace via randomized SVD.

    Args:
        mat_np: 2D float32 NumPy matrix of shape ``(rows, cols)``.
        k: Number of leading right singular vectors to return.
        device: Target PyTorch device (CUDA or CPU).

    Returns:
        Float32 NumPy array of shape ``(k, cols)`` containing ``Vh[:k]``.
    """
    t = torch.from_numpy(mat_np).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        q = min(k + 16, min(t.shape) - 1)
        _u, _s, v = torch.svd_lowrank(t, q=q, niter=4)
        vk = v[:, :k].T.contiguous().cpu().numpy()
    del t
    return vk


def principal_angle_overlap(u1: np.ndarray, u2: np.ndarray) -> float:
    """Compute mean squared cosine of principal angles between two subspaces.

    Args:
        u1: Row-basis matrix of shape ``(k, d)`` for the first subspace.
        u2: Row-basis matrix of shape ``(k, d)`` for the second subspace.

    Returns:
        Scalar overlap in ``[0.0, 1.0]`` equal to mean ``cos^2(theta_i)``.
    """
    q1, _ = np.linalg.qr(u1.T)
    q2, _ = np.linalg.qr(u2.T)
    s = np.linalg.svd(q1.T @ q2, compute_uv=False)
    return float(np.mean(s * s))


def cohens_d_and_mwu(
    a: Sequence[float],
    b: Sequence[float],
) -> Dict[str, float]:
    """Compute Cohen's d effect size and two-sided Mann-Whitney U p-value.

    Uses a pure NumPy/math normal approximation so no SciPy dependency is
    required on minimal GPU hosts.

    Args:
        a: First numeric sample (for example Global-NoPE layers).
        b: Second numeric sample (for example Local-RoPE layers).

    Returns:
        Dictionary with ``cohens_d``, ``mwu_p_approx``, ``mean_a``, and
        ``mean_b``.
    """
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size < 2 or xb.size < 2:
        return {
            "cohens_d": 0.0,
            "mwu_p_approx": 1.0,
            "mean_a": float(np.mean(xa)) if xa.size else 0.0,
            "mean_b": float(np.mean(xb)) if xb.size else 0.0,
        }
    dof = max(1, xa.size + xb.size - 2)
    var_p = (
        (xa.size - 1) * np.var(xa, ddof=1)
        + (xb.size - 1) * np.var(xb, ddof=1)
    ) / dof
    d = float((np.mean(xa) - np.mean(xb)) / math.sqrt(max(var_p, 1e-18)))
    diff = xa[:, None] - xb[None, :]
    u = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    mu_u = 0.5 * xa.size * xb.size
    sd_u = math.sqrt(xa.size * xb.size * (xa.size + xb.size + 1) / 12.0)
    z = abs(u - mu_u) / max(sd_u, 1e-12)
    p = math.erfc(z / math.sqrt(2.0))
    return {
        "cohens_d": round(d, 4),
        "mwu_p_approx": float(f"{p:.3e}"),
        "mean_a": round(float(np.mean(xa)), 5),
        "mean_b": round(float(np.mean(xb)), 5),
    }


def tensor_rms_and_frob(mat_np: np.ndarray) -> Tuple[float, float]:
    """Compute root-mean-square magnitude and Frobenius norm of a tensor.

    Args:
        mat_np: Input NumPy array of arbitrary shape.

    Returns:
        Tuple ``(rms, frobenius_norm)``.
    """
    frob = float(np.linalg.norm(mat_np))
    rms = frob / math.sqrt(max(1, mat_np.size))
    return rms, frob


def audit_swiglu_family_profile_gguf(
    gguf_path: Path,
    device: torch.device,
    sample_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract a standardized SwiGLU weight-geometry profile from a GGUF file.

    Args:
        gguf_path: Path to the target GGUF checkpoint.
        device: PyTorch device used for singular value calculation.
        sample_layers: Optional maximum number of evenly spaced layers to
            audit; audits all SwiGLU layers when ``None``.

    Returns:
        Dictionary of architecture metadata, mean effective rank ratios,
        gate-up cosine alignment, attention/FFN Frobenius ratios, and depth
        effective-rank curve.
    """
    with gr.GgufReader(gguf_path) as r:
        arch = str(r.metadata.get("general.architecture", "unknown"))
        pat = re.compile(r"^blk\.(\d+)\.ffn_gate\.weight$")
        layer_ids = sorted(
            int(m.group(1)) for name in r.tensors if (m := pat.match(name))
        )
        if not layer_ids:
            return {
                "present": True,
                "arch": arch,
                "n_layers_swiglu": 0,
                "error": "no blk.*.ffn_gate.weight",
            }
        if sample_layers and len(layer_ids) > sample_layers:
            idxs = np.linspace(0, len(layer_ids) - 1, sample_layers, dtype=int)
            eval_layers = sorted(set(layer_ids[i] for i in idxs))
        else:
            eval_layers = layer_ids

        gate_er: List[float] = []
        up_er: List[float] = []
        down_er: List[float] = []
        gu_cos: List[float] = []
        attn_ffn_ratio: List[float] = []
        down_rms: List[float] = []
        for layer_idx in eval_layers:
            wg = r.read_tensor_f32(f"blk.{layer_idx}.ffn_gate.weight")
            wu = r.read_tensor_f32(f"blk.{layer_idx}.ffn_up.weight")
            wd = r.read_tensor_f32(f"blk.{layer_idx}.ffn_down.weight")
            sg = effective_rank_from_svals(gpu_svdvals(wg, device))
            su = effective_rank_from_svals(gpu_svdvals(wu, device))
            sd = effective_rank_from_svals(gpu_svdvals(wd, device))
            gate_er.append(sg["erank_ratio"])
            up_er.append(su["erank_ratio"])
            down_er.append(sd["erank_ratio"])
            # Row-wise cosine coupling between W_gate and W_up.
            ng = np.linalg.norm(wg, axis=1) + 1e-12
            nu = np.linalg.norm(wu, axis=1) + 1e-12
            cos_rows = np.sum(wg * wu, axis=1) / (ng * nu)
            gu_cos.append(float(np.mean(np.abs(cos_rows))))
            rms_d, frob_d = tensor_rms_and_frob(wd)
            down_rms.append(rms_d)
            q_name = f"blk.{layer_idx}.attn_q.weight"
            if q_name in r.tensors:
                wq = r.read_tensor_f32(q_name)
                _, frob_q = tensor_rms_and_frob(wq)
                attn_ffn_ratio.append(frob_q / max(frob_d, 1e-12))

        attn_mean = (
            round(float(np.mean(attn_ffn_ratio)), 5)
            if attn_ffn_ratio
            else None
        )
        rms_ratio = down_rms[-1] / max(down_rms[0], 1e-12)
        return {
            "present": True,
            "file": gguf_path.name,
            "arch": arch,
            "n_layers_total": len(layer_ids),
            "n_layers_audited": len(eval_layers),
            "mean_gate_erank_ratio": round(float(np.mean(gate_er)), 5),
            "mean_up_erank_ratio": round(float(np.mean(up_er)), 5),
            "mean_down_erank_ratio": round(float(np.mean(down_er)), 5),
            "mean_swiglu_erank_ratio": round(
                float(np.mean(gate_er + up_er + down_er)),
                5,
            ),
            "mean_gate_up_abs_cos": round(float(np.mean(gu_cos)), 5),
            "mean_attn_q_to_ffn_down_frob": attn_mean,
            "down_rms_early_to_late_ratio": round(float(rms_ratio), 4),
            "depth_profile_erank": [round(x, 4) for x in gate_er],
        }


def audit_tokenizer_monolith_seams(tokenizer_json: Path) -> Dict[str, Any]:
    """Audit BPE tokenizer fragmentation on English, French, Greek, and JSON.

    Args:
        tokenizer_json: Path to a Hugging Face ``tokenizer.json`` file.

    Returns:
        Dictionary containing vocabulary size, per-probe token counts and
        tokens-per-word ratios, and case-split flags.
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    probes = {
        "english_pip_lower": "They put you on a pip",
        "english_pip_upper": "They put you on a PIP",
        "english_pizza_normal": "Keep the pizza party buddy",
        "english_pizza_allcaps": "Keep the PIZZA! party buddy",
        "french_traps": (
            "beaucoup oiseaux monsieur femme printemps "
            "aujourd'hui château août vingt français"
        ),
        "french_elision": (
            "l'utilisation du système métrique et l'absolutisme"
        ),
        "greek_seikilos_polytonic": (
            "Ὅσον ζῇς φαίνου μηδὲν ὅλως σὺ λυποῦ πρὸς ὀλίγον "
            "ἐστὶ τὸ ζῆν τὸ τέλος ὁ χρόνος ἀπαιτεῖ"
        ),
        "greek_seikilos_romanized": (
            "Hoson zes phainou meden holos su lypou pros oligon "
            "esti to zen to telos ho khronos apaitei"
        ),
        "verified_ledger_frame": (
            'CALL {"op":"rebalance","amount":"1/3","currency":"USD"}\n'
            "END_CALL"
        ),
    }
    rows: Dict[str, Any] = {}
    for key, txt in probes.items():
        enc = tok.encode(txt)
        words = max(1, len(txt.split()))
        rows[key] = {
            "n_tokens": len(enc.ids),
            "tokens_per_word": round(len(enc.ids) / words, 3),
            "tokens": enc.tokens[:28],
        }
    return {
        "vocab_size": tok.get_vocab_size(),
        "probes": rows,
        "bpe_case_split_pip": (
            rows["english_pip_upper"]["tokens"]
            != rows["english_pip_lower"]["tokens"]
        ),
        "bpe_case_split_pizza": (
            rows["english_pizza_allcaps"]["n_tokens"]
            != rows["english_pizza_normal"]["n_tokens"]
        ),
    }


def main() -> None:
    """Run the end-to-end S=0 weight, QAD, DFlash-2, mmproj, and BPE audit."""
    ap = argparse.ArgumentParser(
        description="Full S=0 Audit of Muse-Glimmer-1.5-30B-GGUF"
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path("<models_dir>/Muse-Glimmer-1.5-30B-GGUF"),
        help="Directory containing the three Muse-Glimmer GGUF files.",
    )
    ap.add_argument(
        "--ptq-baselines-json",
        type=Path,
        default=None,
        help="Optional JSON generated by audit_ptq_q4k_baselines.py.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for muse_glimmer_1p5_30b_s0_audit_full.json.",
    )
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    )
    print(f"[MG_AUDIT] Starting on {device} ({dev_name})", flush=True)

    main_gguf = args.model_dir / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    dflash_gguf = args.model_dir / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    mmproj_gguf = args.model_dir / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
    tok_json = args.model_dir / "base_meta" / "tokenizer.json"

    # -------------------------------------------------------------------------
    # 1. MAIN 52-LAYER DENSE CORE AUDIT (MG-H1, MG-H2, MG-H3, MG-H4, MG-H5)
    # -------------------------------------------------------------------------
    layers_data: List[Dict[str, Any]] = []
    q4k_stats_all: List[Dict[str, Any]] = []
    target_late_subspace: Optional[np.ndarray] = None
    unembed_subspace: Optional[np.ndarray] = None

    with gr.GgufReader(main_gguf) as r:
        meta_clean = {
            k: v
            for k, v in r.metadata.items()
            if not (isinstance(v, str) and v.startswith("<"))
        }
        all_names = sorted(r.tensors.keys())
        tensor_types: Dict[str, int] = {}
        for ti in r.tensors.values():
            tensor_types[ti.type_name] = tensor_types.get(ti.type_name, 0) + 1

        blk0_names = [n for n in all_names if n.startswith("blk.0.")]
        blk3_names = [n for n in all_names if n.startswith("blk.3.")]
        arch_name = r.metadata.get("general.architecture")
        print(
            f"[MG_AUDIT] Main GGUF arch={arch_name} "
            f"tensors={len(all_names)} types={tensor_types}",
            flush=True,
        )
        print(f"[MG_AUDIT] blk.0 tensors: {blk0_names}", flush=True)
        print(f"[MG_AUDIT] blk.3 tensors: {blk3_names}", flush=True)

        gated_attn_names = [
            n for n in blk0_names if "gate" in n and "ffn" not in n
        ]
        # Random Gaussian null for |cos(gate, up)| in R^6656: sqrt(2/(pi*d)).
        rand_gu_cos = math.sqrt(2.0 / (math.pi * 6656.0))

        for layer_idx in range(52):
            is_global = layer_idx % 4 == 3
            row: Dict[str, Any] = {
                "layer": layer_idx,
                "type": "global_nope" if is_global else "local_rope2048",
            }

            wg = r.read_tensor_f32(f"blk.{layer_idx}.ffn_gate.weight")
            wu = r.read_tensor_f32(f"blk.{layer_idx}.ffn_up.weight")
            wd = r.read_tensor_f32(f"blk.{layer_idx}.ffn_down.weight")
            sg = effective_rank_from_svals(gpu_svdvals(wg, device))
            su = effective_rank_from_svals(gpu_svdvals(wu, device))
            sd = effective_rank_from_svals(gpu_svdvals(wd, device))

            ng = np.linalg.norm(wg, axis=1) + 1e-12
            nu = np.linalg.norm(wu, axis=1) + 1e-12
            row_cos = np.sum(wg * wu, axis=1) / (ng * nu)
            gu_cos = float(np.mean(np.abs(row_cos)))
            gu_signed = float(np.mean(row_cos))

            rms_g, _ = tensor_rms_and_frob(wg)
            rms_u, _ = tensor_rms_and_frob(wu)
            rms_d, _ = tensor_rms_and_frob(wd)

            row.update(
                {
                    "ffn_gate_erank_ratio": sg["erank_ratio"],
                    "ffn_up_erank_ratio": su["erank_ratio"],
                    "ffn_down_erank_ratio": sd["erank_ratio"],
                    "ffn_gate_slope": sg["power_slope"],
                    "ffn_down_slope": sd["power_slope"],
                    "ffn_gate_top64_e": sg["top64_energy"],
                    "ffn_down_top64_e": sd["top64_energy"],
                    "ffn_gate_up_abs_cos": round(gu_cos, 5),
                    "ffn_gate_up_signed_cos": round(gu_signed, 5),
                    "ffn_gate_rms": round(rms_g, 6),
                    "ffn_up_rms": round(rms_u, 6),
                    "ffn_down_rms": round(rms_d, 6),
                }
            )

            # Retain layer 51 W_down column subspace in R^6656 for MG-H6.
            if layer_idx == 51:
                target_late_subspace = gpu_top_right_subspace(
                    wd.T,
                    32,
                    device,
                )

            attn_specs = [
                ("attn_q", f"blk.{layer_idx}.attn_q.weight"),
                ("attn_k", f"blk.{layer_idx}.attn_k.weight"),
                ("attn_v", f"blk.{layer_idx}.attn_v.weight"),
                ("attn_o", f"blk.{layer_idx}.attn_output.weight"),
            ]
            for key, tname in attn_specs:
                if tname in r.tensors:
                    w = r.read_tensor_f32(tname)
                    sv = effective_rank_from_svals(gpu_svdvals(w, device))
                    rms_w, frob_w = tensor_rms_and_frob(w)
                    row[f"{key}_erank_ratio"] = sv["erank_ratio"]
                    row[f"{key}_rms"] = round(rms_w, 6)
                    row[f"{key}_frob"] = round(frob_w, 3)
                    row[f"{key}_shape"] = list(w.shape)

            for gname in gated_attn_names:
                lname = gname.replace("blk.0.", f"blk.{layer_idx}.")
                if lname in r.tensors:
                    wga = r.read_tensor_f32(lname)
                    if wga.ndim == 2:
                        sva = effective_rank_from_svals(
                            gpu_svdvals(wga, device)
                        )
                        rms_a, _ = tensor_rms_and_frob(wga)
                        row["attn_gate_erank_ratio"] = sva["erank_ratio"]
                        row["attn_gate_rms"] = round(rms_a, 6)
                        row["attn_gate_shape"] = list(wga.shape)

            # Q4_K super-block scale statistics (MG-H4).
            q4k_targets = [
                f"blk.{layer_idx}.ffn_gate.weight",
                f"blk.{layer_idx}.ffn_up.weight",
                f"blk.{layer_idx}.ffn_down.weight",
                f"blk.{layer_idx}.attn_q.weight",
                f"blk.{layer_idx}.attn_output.weight",
            ]
            for tname in q4k_targets:
                if (
                    tname in r.tensors
                    and r.tensors[tname].qtype == gr.GGML_TYPE_Q4_K
                ):
                    st = r.extract_q4k_scale_stats(tname)
                    if st:
                        st["tensor"] = tname
                        st["layer"] = layer_idx
                        st["is_global"] = is_global
                        q4k_stats_all.append(st)
                        if tname.endswith("ffn_down.weight"):
                            row["q4k_ffn_down_kurtosis"] = st[
                                "eff_scale_excess_kurtosis"
                            ]
                            row["q4k_ffn_down_p999_med"] = st[
                                "eff_scale_p999_over_med"
                            ]

            layers_data.append(row)
            if layer_idx % 13 == 12 or layer_idx == 0:
                tag = "GLOB" if is_global else "LOC "
                print(
                    f"  [L{layer_idx:02d} {tag}] "
                    f"swiglu_er={row['ffn_gate_erank_ratio']:.4f}/"
                    f"{row['ffn_down_erank_ratio']:.4f} "
                    f"gu_cos={row['ffn_gate_up_abs_cos']:.4f} "
                    f"q_er={row.get('attn_q_erank_ratio')} "
                    f"k_er={row.get('attn_k_erank_ratio')}",
                    flush=True,
                )

        # MG-H5: muP 1/sqrt(26) unembedding and untied orthogonality audit.
        emb_name = "token_embd.weight"
        out_name = "output.weight"
        mgh5: Dict[str, Any] = {
            "emb_present": emb_name in r.tensors,
            "out_present": out_name in r.tensors,
        }
        if emb_name in r.tensors and out_name in r.tensors:
            w_emb = r.read_tensor_f32(emb_name, max_rows=16384)
            w_out = r.read_tensor_f32(out_name, max_rows=16384)
            rms_emb, _ = tensor_rms_and_frob(w_emb)
            rms_out, _ = tensor_rms_and_frob(w_out)
            n_e = np.linalg.norm(w_emb, axis=1) + 1e-12
            n_o = np.linalg.norm(w_out, axis=1) + 1e-12
            cos_eo = np.sum(w_emb * w_out, axis=1) / (n_e * n_o)
            unembed_subspace = gpu_top_right_subspace(w_out, 32, device)
            mgh5.update(
                {
                    "sampled_rows": int(w_emb.shape[0]),
                    "emb_shape_full": list(
                        r.tensors[emb_name].shape_rowmajor
                    ),
                    "out_shape_full": list(
                        r.tensors[out_name].shape_rowmajor
                    ),
                    "emb_qtype": r.tensors[emb_name].type_name,
                    "out_qtype": r.tensors[out_name].type_name,
                    "rms_emb": round(rms_emb, 6),
                    "rms_out": round(rms_out, 6),
                    "rms_out_over_emb": round(
                        rms_out / max(rms_emb, 1e-12),
                        4,
                    ),
                    "mean_abs_cos_emb_out": round(
                        float(np.mean(np.abs(cos_eo))),
                        5,
                    ),
                    "mean_signed_cos_emb_out": round(
                        float(np.mean(cos_eo)),
                        5,
                    ),
                }
            )

    # -------------------------------------------------------------------------
    # 2. DFLASH-2 DRAFTER SUBSPACE ALIGNMENT AUDIT (MG-H6)
    # -------------------------------------------------------------------------
    mgh6: Dict[str, Any] = {"present": dflash_gguf.exists()}
    if dflash_gguf.exists():
        with gr.GgufReader(dflash_gguf) as dr:
            d_names = sorted(dr.tensors.keys())
            rng = np.random.default_rng(20261218)
            rand_sub = rng.standard_normal((32, 6656)).astype(np.float32)
            rand_overlap_late = (
                principal_angle_overlap(rand_sub, target_late_subspace)
                if target_late_subspace is not None
                else 0.0
            )
            rand_overlap_unemb = (
                principal_angle_overlap(rand_sub, unembed_subspace)
                if unembed_subspace is not None
                else 0.0
            )

            overlaps = []
            for n in d_names:
                ti = dr.tensors[n]
                sh = ti.shape_rowmajor
                if (
                    len(sh) == 2
                    and 6656 in sh
                    and ti.qtype in gr.GGML_BLOCK_INFO
                ):
                    w = dr.read_tensor_f32(n)
                    mat = w if w.shape[1] == 6656 else w.T
                    if mat.shape[0] < 32:
                        continue
                    sub = gpu_top_right_subspace(mat, 32, device)
                    ov_late = (
                        principal_angle_overlap(sub, target_late_subspace)
                        if target_late_subspace is not None
                        else 0.0
                    )
                    ov_unemb = (
                        principal_angle_overlap(sub, unembed_subspace)
                        if unembed_subspace is not None
                        else 0.0
                    )
                    sv = effective_rank_from_svals(gpu_svdvals(w, device))
                    overlaps.append(
                        {
                            "tensor": n,
                            "shape": list(sh),
                            "qtype": ti.type_name,
                            "erank_ratio": sv["erank_ratio"],
                            "overlap_target_L51_down": round(ov_late, 5),
                            "ratio_vs_rand_L51": round(
                                ov_late / max(rand_overlap_late, 1e-9),
                                3,
                            ),
                            "overlap_target_unembed": round(ov_unemb, 5),
                            "ratio_vs_rand_unembed": round(
                                ov_unemb / max(rand_overlap_unemb, 1e-9),
                                3,
                            ),
                        }
                    )
            max_ratio = max(
                [
                    max(x["ratio_vs_rand_L51"], x["ratio_vs_rand_unembed"])
                    for x in overlaps
                ],
                default=0.0,
            )
            mgh6.update(
                {
                    "arch": dr.metadata.get("general.architecture"),
                    "n_tensors": len(d_names),
                    "sample_tensor_names": d_names[:25],
                    "rand_control_overlap_L51": round(rand_overlap_late, 5),
                    "rand_control_overlap_unembed": round(
                        rand_overlap_unemb,
                        5,
                    ),
                    "d6656_projections": overlaps,
                    "max_subspace_ratio_vs_random": round(max_ratio, 3),
                }
            )

    # -------------------------------------------------------------------------
    # 3. MMPROJ 50-LAYER ViT-G/14 VISION-TEXT STRATIFIED SEAM AUDIT (MG-H7)
    # -------------------------------------------------------------------------
    mgh7: Dict[str, Any] = {"present": mmproj_gguf.exists()}
    if mmproj_gguf.exists():
        with gr.GgufReader(mmproj_gguf) as vr:
            v_names = sorted(vr.tensors.keys())
            v_pat = re.compile(r"^v\.blk\.(\d+)\.attn_q\.weight$")
            v_lids = sorted(
                int(m.group(1)) for n in v_names if (m := v_pat.match(n))
            )
            v_win_er: List[float] = []
            v_full_er: List[float] = []
            v_win_rms: List[float] = []
            v_full_rms: List[float] = []
            v_layers_rows: List[Dict[str, Any]] = []
            # Per config.json: full_attention at l % 4 == 3 and l == 49.
            for lid in v_lids:
                is_full = (lid % 4 == 3) or (lid == 49)
                wq = vr.read_tensor_f32(f"v.blk.{lid}.attn_q.weight")
                svq = effective_rank_from_svals(gpu_svdvals(wq, device))
                rmsq, _ = tensor_rms_and_frob(wq)
                (v_full_er if is_full else v_win_er).append(svq["erank_ratio"])
                (v_full_rms if is_full else v_win_rms).append(rmsq)
                v_layers_rows.append(
                    {
                        "layer": lid,
                        "type": "full" if is_full else "window",
                        "attn_q_erank_ratio": svq["erank_ratio"],
                        "attn_q_rms": round(rmsq, 6),
                    }
                )

            proj_tensors = [
                n
                for n in v_names
                if ("mm." in n or "proj" in n) and n.endswith(".weight")
            ]
            proj_audit = []
            for pn in proj_tensors:
                ti = vr.tensors[pn]
                if (
                    len(ti.shape_rowmajor) == 2
                    and ti.qtype in gr.GGML_BLOCK_INFO
                ):
                    wp = vr.read_tensor_f32(pn)
                    svp = effective_rank_from_svals(gpu_svdvals(wp, device))
                    rmsp, _ = tensor_rms_and_frob(wp)
                    ov_late = None
                    if 6656 in wp.shape and target_late_subspace is not None:
                        mat = wp if wp.shape[1] == 6656 else wp.T
                        if mat.shape[0] >= 32:
                            sub_p = gpu_top_right_subspace(mat, 32, device)
                            ov_late = round(
                                principal_angle_overlap(
                                    sub_p,
                                    target_late_subspace,
                                ),
                                5,
                            )
                    proj_audit.append(
                        {
                            "tensor": pn,
                            "shape": list(wp.shape),
                            "qtype": ti.type_name,
                            "erank_ratio": svp["erank_ratio"],
                            "top64_energy": svp["top64_energy"],
                            "rms": round(rmsp, 6),
                            "overlap_target_L51_down": ov_late,
                        }
                    )

            mgh7.update(
                {
                    "n_tensors": len(v_names),
                    "n_vision_layers_audited": len(v_lids),
                    "sample_non_blk_tensors": [
                        n for n in v_names if not n.startswith("v.blk.")
                    ][:25],
                    "vision_sawtooth_erank": cohens_d_and_mwu(
                        v_full_er,
                        v_win_er,
                    ),
                    "vision_sawtooth_rms": cohens_d_and_mwu(
                        v_full_rms,
                        v_win_rms,
                    ),
                    "projectors": proj_audit,
                    "vision_layers": v_layers_rows,
                }
            )

    # -------------------------------------------------------------------------
    # 4. TOKENIZER MONOLITH SEAM AUDIT
    # -------------------------------------------------------------------------
    tok_audit = (
        audit_tokenizer_monolith_seams(tok_json)
        if tok_json.exists()
        else {"present": False}
    )

    # -------------------------------------------------------------------------
    # 5. MODEL FAMILY TREE DELTA PROFILES (MG-H8)
    # -------------------------------------------------------------------------
    ffn_scale = math.sqrt(6656 * 19968)
    mg_family_profile = {
        "file": main_gguf.name,
        "arch": "muse_glimmer",
        "n_layers_total": 52,
        "n_layers_audited": 52,
        "mean_gate_erank_ratio": round(
            float(np.mean([x["ffn_gate_erank_ratio"] for x in layers_data])),
            5,
        ),
        "mean_up_erank_ratio": round(
            float(np.mean([x["ffn_up_erank_ratio"] for x in layers_data])),
            5,
        ),
        "mean_down_erank_ratio": round(
            float(np.mean([x["ffn_down_erank_ratio"] for x in layers_data])),
            5,
        ),
        "mean_swiglu_erank_ratio": round(
            float(
                np.mean(
                    [x["ffn_gate_erank_ratio"] for x in layers_data]
                    + [x["ffn_up_erank_ratio"] for x in layers_data]
                    + [x["ffn_down_erank_ratio"] for x in layers_data]
                )
            ),
            5,
        ),
        "mean_gate_up_abs_cos": round(
            float(np.mean([x["ffn_gate_up_abs_cos"] for x in layers_data])),
            5,
        ),
        "mean_attn_q_to_ffn_down_frob": round(
            float(
                np.mean(
                    [
                        x["attn_q_frob"]
                        / max(x["ffn_down_rms"] * ffn_scale, 1e-12)
                        for x in layers_data
                        if "attn_q_frob" in x
                    ]
                )
            ),
            5,
        ),
        "down_rms_early_to_late_ratio": round(
            float(
                layers_data[-1]["ffn_down_rms"]
                / max(layers_data[0]["ffn_down_rms"], 1e-12)
            ),
            4,
        ),
    }
    family_tree: Dict[str, Any] = {
        "Muse-Glimmer-1.5-30B-Q4_K": mg_family_profile
    }
    optional_baselines = [
        (
            "TranslateGemma-27B-Q8_0",
            args.model_dir.parent / "translategemma-27b-it-Q8_0.gguf",
        ),
        (
            "DeepSeek-V4.1-Flash-MTP-Q8_0",
            args.model_dir.parent / "DeepSeek-V4.1-Flash-1017-MTP-Q8_0.gguf",
        ),
    ]
    for label, bpath in optional_baselines:
        if bpath.exists():
            print(
                f"[MG_AUDIT] Profiling Family Tree baseline: {label}...",
                flush=True,
            )
            try:
                family_tree[label] = audit_swiglu_family_profile_gguf(
                    bpath,
                    device,
                    sample_layers=12,
                )
            except Exception as exc:
                family_tree[label] = {"present": True, "error": str(exc)}

    # -------------------------------------------------------------------------
    # 6. AGGREGATE S=0 KILL-GATE VERDICTS (EVERY WIN AND FAIL LOGGED RAW)
    # -------------------------------------------------------------------------
    loc = [x for x in layers_data if x["type"] == "local_rope2048"]
    glob = [x for x in layers_data if x["type"] == "global_nope"]

    sawtooth_metrics = (
        "attn_q_erank_ratio",
        "attn_k_erank_ratio",
        "attn_v_erank_ratio",
        "attn_o_erank_ratio",
        "attn_q_rms",
        "attn_k_rms",
        "attn_v_rms",
        "attn_o_rms",
        "ffn_gate_erank_ratio",
        "ffn_down_rms",
    )
    sawtooth_tests = {}
    for metric in sawtooth_metrics:
        ga = [x[metric] for x in glob if metric in x]
        la = [x[metric] for x in loc if metric in x]
        if ga and la:
            sawtooth_tests[metric] = cohens_d_and_mwu(ga, la)

    attn_saw_metrics = [
        v for k, v in sawtooth_tests.items() if k.startswith("attn_")
    ]
    best_attn_saw = max(
        attn_saw_metrics,
        key=lambda v: abs(v["cohens_d"]),
        default={"cohens_d": 0.0, "mwu_p_approx": 1.0},
    )

    kv_higher_count = sum(
        1
        for x in layers_data
        if "attn_k_erank_ratio" in x
        and "attn_v_erank_ratio" in x
        and "attn_q_erank_ratio" in x
        and 0.5 * (x["attn_k_erank_ratio"] + x["attn_v_erank_ratio"])
        > x["attn_q_erank_ratio"]
    )
    kv_higher_frac = kv_higher_count / max(1, len(layers_data))

    mg_q4k_summary = {
        "q4k_audited_tensors": len(q4k_stats_all),
        "q4k_median_eff_kurtosis": (
            round(
                float(
                    np.median(
                        [
                            x["eff_scale_excess_kurtosis"]
                            for x in q4k_stats_all
                        ]
                    )
                ),
                4,
            )
            if q4k_stats_all
            else None
        ),
        "q4k_mean_eff_kurtosis": (
            round(
                float(
                    np.mean(
                        [
                            x["eff_scale_excess_kurtosis"]
                            for x in q4k_stats_all
                        ]
                    )
                ),
                4,
            )
            if q4k_stats_all
            else None
        ),
        "q4k_median_p999_over_med": (
            round(
                float(
                    np.median(
                        [x["eff_scale_p999_over_med"] for x in q4k_stats_all]
                    )
                ),
                4,
            )
            if q4k_stats_all
            else None
        ),
        "q4k_median_d_kurtosis": (
            round(
                float(
                    np.median([x["d_excess_kurtosis"] for x in q4k_stats_all])
                ),
                4,
            )
            if q4k_stats_all
            else None
        ),
    }
    ptq_baselines = (
        json.loads(args.ptq_baselines_json.read_text(encoding="utf-8"))
        if (args.ptq_baselines_json and args.ptq_baselines_json.exists())
        else {}
    )

    mgh1_pass = bool(
        mg_family_profile["mean_swiglu_erank_ratio"] < 0.72
        and mg_family_profile["mean_gate_up_abs_cos"] > 3.0 * rand_gu_cos
    )
    mgh2_pass = bool(
        abs(best_attn_saw["cohens_d"]) >= 0.50
        and best_attn_saw["mwu_p_approx"] < 0.05
    )
    mgh3_pass = bool(kv_higher_frac >= 0.80 and len(gated_attn_names) > 0)
    mgh5_pass = bool(
        mgh5.get("rms_out_over_emb", 0.0) >= 1.25
        and mgh5.get("mean_abs_cos_emb_out", 1.0) < 0.15
    )
    mgh6_pass = bool(mgh6.get("max_subspace_ratio_vs_random", 0.0) > 1.5)
    proj_ers = [
        p["erank_ratio"]
        for p in mgh7.get("projectors", [])
        if 6656 in p["shape"]
    ]
    v_saw_d = max(
        abs(mgh7.get("vision_sawtooth_erank", {}).get("cohens_d", 0.0)),
        abs(mgh7.get("vision_sawtooth_rms", {}).get("cohens_d", 0.0)),
    )
    mgh7_pass = bool(
        v_saw_d >= 0.40 and (bool(proj_ers) and min(proj_ers) < 0.65)
    )

    ptq_kurts = [
        v["q4k_median_eff_kurtosis"]
        for v in ptq_baselines.values()
        if v.get("q4k_median_eff_kurtosis") is not None
    ]
    mgh4_pass: Optional[bool] = None
    if ptq_kurts and mg_q4k_summary["q4k_median_eff_kurtosis"] is not None:
        ref_kurt = float(np.median(ptq_kurts))
        mgh4_pass = bool(
            mg_q4k_summary["q4k_median_eff_kurtosis"] <= 0.85 * ref_kurt
        )

    mgh4_verdict = (
        ("WIN" if mgh4_pass else "FAIL")
        if mgh4_pass is not None
        else "PENDING_PTQ_BASELINE"
    )
    full_report = {
        "schema_version": "muse_glimmer_1p5_30b_s0_weight_audit_v1",
        "elapsed_s": round(time.time() - t0, 2),
        "device": dev_name,
        "main_gguf_metadata": meta_clean,
        "main_gguf_tensor_types": tensor_types,
        "blk0_tensors": blk0_names,
        "blk3_tensors": blk3_names,
        "gated_attention_tensor_names": gated_attn_names,
        "rand_gaussian_gate_up_cos_control": round(rand_gu_cos, 6),
        "mg_h1_swiglu_summary": {
            "mean_swiglu_erank_ratio": mg_family_profile[
                "mean_swiglu_erank_ratio"
            ],
            "mean_gate_up_abs_cos": mg_family_profile["mean_gate_up_abs_cos"],
            "ratio_vs_random_control": round(
                mg_family_profile["mean_gate_up_abs_cos"] / rand_gu_cos,
                3,
            ),
            "verdict": "WIN" if mgh1_pass else "FAIL",
        },
        "mg_h2_3to1_sawtooth": {
            "tests": sawtooth_tests,
            "best_attn_sawtooth": best_attn_saw,
            "verdict": "WIN" if mgh2_pass else "FAIL",
        },
        "mg_h3_16to1_gqa_and_gated_attn": {
            "kv_higher_erank_frac": round(kv_higher_frac, 4),
            "kv_higher_layers": kv_higher_count,
            "gated_attn_tensors_found": gated_attn_names,
            "verdict": "WIN" if mgh3_pass else "FAIL",
        },
        "mg_h4_qad_vs_ptq_q4k": {
            "muse_glimmer_qad": mg_q4k_summary,
            "ptq_baselines": ptq_baselines,
            "verdict": mgh4_verdict,
        },
        "mg_h5_mup_unembedding": {
            **mgh5,
            "verdict": "WIN" if mgh5_pass else "FAIL",
        },
        "mg_h6_dflash2_subspace": {
            **mgh6,
            "verdict": "WIN" if mgh6_pass else "FAIL",
        },
        "mg_h7_mmproj_vision_seam": {
            **mgh7,
            "verdict": "WIN" if mgh7_pass else "FAIL",
        },
        "tokenizer_monolith_audit": tok_audit,
        "family_tree_profiles": family_tree,
        "layers_52": layers_data,
    }

    out_path = args.out_dir / "muse_glimmer_1p5_30b_s0_audit_full.json"
    out_path.write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        "elapsed_s": full_report["elapsed_s"],
        "MG-H1": full_report["mg_h1_swiglu_summary"]["verdict"],
        "MG-H2": full_report["mg_h2_3to1_sawtooth"]["verdict"],
        "MG-H3": full_report["mg_h3_16to1_gqa_and_gated_attn"]["verdict"],
        "MG-H4": full_report["mg_h4_qad_vs_ptq_q4k"]["verdict"],
        "MG-H5": full_report["mg_h5_mup_unembedding"]["verdict"],
        "MG-H6": full_report["mg_h6_dflash2_subspace"]["verdict"],
        "MG-H7": full_report["mg_h7_mmproj_vision_seam"]["verdict"],
    }
    print("[MG_AUDIT_SUMMARY]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
