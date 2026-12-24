#!/usr/bin/env python3
"""Zero-blending isolated flashlight and rigid O(k) Procrustes head-to-head.

Launches ``llama-server --embeddings`` independently for each candidate GGUF
under both ``pooling=last`` and ``pooling=mean`` (zero cross-model donor
blending). Evaluates five benchmark batteries directly inside each model's
isolated embedding manifold:
  1. Eenah 5x5 pragmatic inflection stance battery (K1 collapse check).
  2. BPE case/orthographic seam and Verified-Ledger cosine sensitivity.
  3. Rigid O(k) cross-script Procrustes (k in {4, 8, 12, 16}) and direct
     unrotated cosine across EN/FR/EL/SA bare words and contextual carriers.
  4. R^d to 24-dim PanPhon articulatory feature projection (LOOCV Ridge PRESS).
  5. Verified-Ledger valid-vs-corrupt probe, 15 French orthographic traps, and
     20 historical song lyrics across four language macro-families.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import signal
import subprocess
import time
from typing import Any, Dict, List, Sequence, Tuple
import urllib.request

import numpy as np


def wait_health(port: int, timeout_s: int = 120) -> float:
    """Poll ``llama-server`` ``/health`` endpoint until ready or timeout.

    Args:
        port: Localhost TCP port bound by ``llama-server``.
        timeout_s: Maximum number of seconds to wait before raising.

    Returns:
        Elapsed server startup time in seconds, rounded to 2 decimal places.

    Raises:
        RuntimeError: If the server does not return HTTP 200 within
            ``timeout_s`` seconds.
    """
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(
        f"llama-server failed health on port {port} within {timeout_s}s"
    )


def get_embeddings(
    port: int,
    texts: Sequence[str],
    batch_size: int = 24,
) -> np.ndarray:
    """Query ``/v1/embeddings`` in batches and stack float64 vectors.

    Args:
        port: Localhost TCP port of the running ``llama-server`` process.
        texts: Ordered sequence of input strings to embed.
        batch_size: Maximum number of texts per HTTP request.

    Returns:
        Float64 NumPy matrix of shape ``(len(texts), embed_dim)``.
    """
    vecs: List[np.ndarray] = []
    url = f"http://127.0.0.1:{port}/v1/embeddings"
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        payload = json.dumps({"model": "local", "input": batch}).encode(
            "utf-8"
        )
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.loads(r.read().decode("utf-8"))
        for row in sorted(body["data"], key=lambda x: x["index"]):
            vecs.append(np.asarray(row["embedding"], dtype=np.float64))
    return np.stack(vecs, axis=0)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors.

    Args:
        a: First numeric vector.
        b: Second numeric vector.

    Returns:
        Cosine similarity scalar in ``[-1.0, 1.0]``.
    """
    denom = (np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b) / denom)


def angle_deg(c: float) -> float:
    """Convert a cosine similarity scalar into degrees.

    Args:
        c: Cosine similarity value.

    Returns:
        Angle in degrees rounded to 2 decimal places.
    """
    return round(float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))), 2)


def loocv_ridge_press_r2(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> Dict[str, Any]:
    """Compute exact closed-form FP64 LOOCV Ridge PRESS R^2 across alphas.

    Args:
        x_mat: Feature matrix of shape ``(n_samples, n_features)``.
        y_mat: Target vector ``(n_samples,)`` or matrix ``(n_samples, m)``.
        alphas: Candidate L2 regularization strengths to sweep.

    Returns:
        Dictionary with best ``r2_loocv``, selected ``alpha``, and
        out-of-fold ``pearson_r``.
    """
    n = x_mat.shape[0]
    xc = x_mat - x_mat.mean(axis=0, keepdims=True)
    yc = y_mat - y_mat.mean(axis=0, keepdims=True)
    if yc.ndim == 1:
        yc = yc[:, None]
    u_mat, s_vals, _vt = np.linalg.svd(xc, full_matrices=False)
    s2 = s_vals * s_vals
    uty = u_mat.T @ yc
    ss_tot = float(np.sum(yc * yc)) + 1e-30
    best: Dict[str, Any] = {
        "r2_loocv": -1e9,
        "alpha": None,
        "pearson_r": 0.0,
    }
    for alpha in alphas:
        shrink = s2 / (s2 + alpha)
        y_hat = u_mat @ (shrink[:, None] * uty)
        h_diag = np.sum((u_mat * u_mat) * shrink[None, :], axis=1) + (1.0 / n)
        denom = np.clip(1.0 - h_diag, 1e-6, None)[:, None]
        resid_loo = (yc - y_hat) / denom
        press = float(np.sum(resid_loo * resid_loo))
        r2 = 1.0 - press / ss_tot
        pred_loo = yc - resid_loo
        if np.std(pred_loo) > 1e-12:
            corr = float(
                np.corrcoef(yc.reshape(-1), pred_loo.reshape(-1))[0, 1]
            )
        else:
            corr = 0.0
        if r2 > best["r2_loocv"]:
            best = {
                "r2_loocv": round(r2, 5),
                "alpha": alpha,
                "pearson_r": round(corr, 5),
            }
    return best


def loocv_nearest_centroid_acc(
    x_mat: np.ndarray,
    labels: Sequence[str],
) -> float:
    """Evaluate leave-one-out cosine nearest-centroid classification accuracy.

    Uses precomputed per-class vector sums and a single BLAS dot-product pass
    with O(1) leave-one-out own-class subtraction instead of recomputing class
    centroids per sample.

    Args:
        x_mat: Embedding matrix of shape ``(n_samples, dim)``.
        labels: Class label sequence aligned with rows of ``x_mat``.

    Returns:
        Leave-one-out accuracy rounded to 4 decimal places.
    """
    xn = x_mat / (np.linalg.norm(x_mat, axis=1, keepdims=True) + 1e-12)
    uniq = sorted(set(labels))
    lbl_to_idx = {u: idx for idx, u in enumerate(uniq)}
    y = np.array([lbl_to_idx[lbl] for lbl in labels], dtype=np.int64)
    n_classes = len(uniq)
    c_sums = np.zeros((n_classes, xn.shape[1]), dtype=np.float64)
    c_cnts = np.zeros(n_classes, dtype=np.int64)
    for ci in range(n_classes):
        mask = y == ci
        c_cnts[ci] = int(np.sum(mask))
        c_sums[ci] = xn[mask].sum(axis=0)
    c_norm = c_sums / (np.linalg.norm(c_sums, axis=1, keepdims=True) + 1e-12)
    scores = xn @ c_norm.T
    for i, ci in enumerate(y):
        if c_cnts[ci] <= 1:
            scores[i, ci] = -1e9
        else:
            loo = c_sums[ci] - xn[i]
            scores[i, ci] = float(
                np.dot(xn[i], loo) / (np.linalg.norm(loo) + 1e-12)
            )
    return round(float(np.mean(np.argmax(scores, axis=1) == y)), 4)


def rigid_procrustes_sweep(
    x_src: np.ndarray,
    x_tgt: np.ndarray,
    ks: Sequence[int] = (4, 8, 12, 16),
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Evaluate unrotated cosine and held-out rigid O(k) Procrustes alignment.

    Fits source/target PCA subspaces and an orthogonal map ``Q in O(k)`` on
    the first half of concept pairs, then evaluates held-out cosine, top-1
    retrieval, orthogonality error, and 200-permutation p-value on the rest.

    Args:
        x_src: Source language embeddings of shape ``(n_pairs, dim)``.
        x_tgt: Target language embeddings of shape ``(n_pairs, dim)``.
        ks: Subspace dimensions to sweep.
        seed: Deterministic RNG seed for permutation significance tests.

    Returns:
        Dictionary with direct unrotated held-out metrics and per-``k`` rigid
        Procrustes results.
    """
    xn_s = x_src / (np.linalg.norm(x_src, axis=1, keepdims=True) + 1e-12)
    xn_t = x_tgt / (np.linalg.norm(x_tgt, axis=1, keepdims=True) + 1e-12)
    n = len(x_src)
    half = n // 2
    direct_sim = xn_s[half:] @ xn_t[half:].T
    direct_mean_cos = float(np.mean(np.diag(direct_sim)))
    direct_top1 = float(
        np.mean(np.argmax(direct_sim, axis=1) == np.arange(n - half))
    )

    xtr_s, xte_s = x_src[:half], x_src[half:]
    xtr_t, xte_t = x_tgt[:half], x_tgt[half:]
    ms = xtr_s.mean(0, keepdims=True)
    mt = xtr_t.mean(0, keepdims=True)
    _, _, vts = np.linalg.svd(xtr_s - ms, full_matrices=False)
    _, _, vtt = np.linalg.svd(xtr_t - mt, full_matrices=False)

    per_k: Dict[str, Any] = {}
    for k in ks:
        kk = min(k, vts.shape[0], vtt.shape[0])
        bs = vts[:kk].T
        bt = vtt[:kk].T
        ztr_s = (xtr_s - ms) @ bs
        zte_s = (xte_s - ms) @ bs
        ztr_t = (xtr_t - mt) @ bt
        zte_t = (xte_t - mt) @ bt
        ztr_s /= np.linalg.norm(ztr_s, axis=1, keepdims=True) + 1e-12
        zte_s /= np.linalg.norm(zte_s, axis=1, keepdims=True) + 1e-12
        ztr_t /= np.linalg.norm(ztr_t, axis=1, keepdims=True) + 1e-12
        zte_t /= np.linalg.norm(zte_t, axis=1, keepdims=True) + 1e-12
        u_m, _, vt_m = np.linalg.svd(ztr_s.T @ ztr_t, full_matrices=False)
        q_mat = u_m @ vt_m
        ortho_err = float(
            np.linalg.norm(q_mat.T @ q_mat - np.eye(kk), ord="fro")
        )
        pred = zte_s @ q_mat
        pred /= np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12
        sim_mat = pred @ zte_t.T
        mean_cos = float(np.mean(np.diag(sim_mat)))
        top1 = float(
            np.mean(np.argmax(sim_mat, axis=1) == np.arange(len(zte_t)))
        )
        rng = np.random.default_rng(seed + kk)
        null_cos = []
        for _ in range(200):
            perm = rng.permutation(len(ztr_t))
            up, _, vtp = np.linalg.svd(
                ztr_s.T @ ztr_t[perm],
                full_matrices=False,
            )
            qp = up @ vtp
            pp = zte_s @ qp
            pp /= np.linalg.norm(pp, axis=1, keepdims=True) + 1e-12
            null_cos.append(float(np.mean(np.sum(pp * zte_t, axis=1))))
        pval = float(
            (1 + sum(1 for v in null_cos if v >= mean_cos))
            / (len(null_cos) + 1)
        )
        per_k[f"k{kk}"] = {
            "heldout_mean_cos": round(mean_cos, 4),
            "heldout_top1_acc": round(top1, 4),
            "null_mean_cos": round(float(np.mean(null_cos)), 4),
            "perm_p": round(pval, 5),
            "ortho_err_fro": float(f"{ortho_err:.3e}"),
        }
    return {
        "direct_unrotated_heldout_cos": round(direct_mean_cos, 4),
        "direct_unrotated_top1": round(direct_top1, 4),
        "rigid_ok_sweep": per_k,
    }


def load_panphon(csv_path: str) -> Dict[str, np.ndarray]:
    """Load IPA segment to 24-dim PanPhon articulatory feature vectors.

    Args:
        csv_path: Path to ``ipa_bases.csv`` from the PanPhon dataset.

    Returns:
        Mapping from IPA segment strings to float64 feature arrays in
        ``{-1.0, 0.0, +1.0}``.
    """
    tbl: Dict[str, np.ndarray] = {}
    val_map = {"+": 1.0, "-": -1.0, "0": 0.0}
    with open(csv_path, encoding="utf-8") as fh:
        rdr = csv.reader(fh)
        next(rdr)
        for row in rdr:
            tbl[row[0]] = np.array(
                [val_map.get(v, 0.0) for v in row[1:]],
                dtype=np.float64,
            )
    return tbl


def build_benchmarks() -> Tuple[Any, ...]:
    """Construct all five deterministic offline benchmark probe sets.

    Returns:
        10-tuple containing Eenah texts/labels, seam pairs, 40 cross-script
        concepts, 36 English PanPhon words, 40 Verified-Ledger frames/labels,
        15 French orthographic traps, and 20 historical lyric excerpts.
    """
    eenah_words = ["okay", "fine", "sure", "really", "great"]
    eenah_stances = [
        (
            "warm_genuine",
            "spoken warmly and genuinely with affectionate relief: ",
        ),
        (
            "cold_sarcastic",
            "spoken with icy, dripping sarcasm and bitter irony: ",
        ),
        (
            "resigned_sad",
            "spoken softly with defeated, hollow sadness and grief: ",
        ),
        ("urgent_angry", "snapped abruptly with sharp, impatient anger: "),
        (
            "curious_playful",
            "spoken brightly with playful curiosity and rising surprise: ",
        ),
    ]
    eenah_texts: List[str] = []
    eenah_s_lbls: List[str] = []
    eenah_w_lbls: List[str] = []
    for s_id, s_desc in eenah_stances:
        for word in eenah_words:
            eenah_texts.append(f'Utterance {s_desc}"{word}."')
            eenah_s_lbls.append(s_id)
            eenah_w_lbls.append(word)

    seam_pairs = [
        ("pip_lower_vs_upper", "pip", "PIP"),
        ("pip_vs_spelled", "pip", "P-I-P"),
        ("pizza_lower_vs_allcaps", "pizza", "PIZZA!"),
        ("french_beaucoup_vs_phonetic", "beaucoup", "boku"),
        ("french_oiseaux_vs_phonetic", "oiseaux", "wazo"),
        (
            "greek_seikilos_poly_vs_roman",
            "Ὅσον ζῇς, φαίνου",
            "hoson zeis phainou",
        ),
        (
            "ledger_valid_vs_corrupt",
            'CALL {"op":"rebalance","from":"treasury","to":"reserve",'
            '"fraction":"2/5"}\nEND_CALL',
            'CALL {"op":"rebalance","from":"treasury","to":"reserve",'
            '"fraction":"2/6"}\nEND_CALL',
        ),
    ]

    concepts = [
        ("water", "eau", "νερό", "जल"),
        ("fire", "feu", "φωτιά", "अग्नि"),
        ("earth", "terre", "γη", "पृथ्वी"),
        ("wind", "vent", "άνεμος", "वायु"),
        ("sun", "soleil", "ήλιος", "सूर्य"),
        ("moon", "lune", "φεγγάρι", "चन्द्र"),
        ("star", "étoile", "αστέρι", "तारा"),
        ("night", "nuit", "νύχτα", "रात्रि"),
        ("day", "jour", "μέρα", "दिन"),
        ("blood", "sang", "αίμα", "रक्त"),
        ("bone", "os", "κόκαλο", "अस्थि"),
        ("life", "vie", "ζωή", "जीवन"),
        ("death", "mort", "θάνατος", "मृत्यु"),
        ("mother", "mère", "μητέρα", "माता"),
        ("father", "père", "πατέρας", "पिता"),
        ("child", "enfant", "παιδί", "शिशु"),
        ("house", "maison", "σπίτι", "गृह"),
        ("road", "route", "δρόμος", "मार्ग"),
        ("river", "rivière", "ποτάμι", "नदी"),
        ("mountain", "montagne", "βουνό", "पर्वत"),
        ("tree", "arbre", "δέντρο", "वृक्ष"),
        ("flower", "fleur", "λουλούδι", "पुष्प"),
        ("bird", "oiseau", "πουλί", "पक्षी"),
        ("horse", "cheval", "άλογο", "अश्व"),
        ("stone", "pierre", "πέτρα", "शिला"),
        ("gold", "or", "χρυσός", "स्वर्ण"),
        ("song", "chanson", "τραγούδι", "गीत"),
        ("voice", "voix", "φωνή", "वाणी"),
        ("truth", "vérité", "αλήθεια", "सत्य"),
        ("peace", "paix", "ειρήνη", "शान्ति"),
        ("heart", "cœur", "καρδιά", "हृदय"),
        ("hand", "main", "χέρι", "हस्त"),
        ("eye", "œil", "μάτι", "नेत्र"),
        ("light", "lumière", "φως", "प्रकाश"),
        ("shadow", "ombre", "σκιά", "छाया"),
        ("king", "roi", "βασιλιάς", "राजा"),
        ("friend", "ami", "φίλος", "मित्र"),
        ("bread", "pain", "ψωμί", "रोटी"),
        ("sea", "mer", "θάλασσα", "समुद्र"),
        ("sky", "ciel", "ουρανός", "आकाश"),
    ]

    phon_words = [
        ("pat", ["p", "æ", "t"]),
        ("bat", ["b", "æ", "t"]),
        ("mat", ["m", "æ", "t"]),
        ("sat", ["s", "æ", "t"]),
        ("cat", ["k", "æ", "t"]),
        ("hat", ["h", "æ", "t"]),
        ("rat", ["ɹ", "æ", "t"]),
        ("fat", ["f", "æ", "t"]),
        ("vat", ["v", "æ", "t"]),
        ("chat", ["tʃ", "æ", "t"]),
        ("that", ["ð", "æ", "t"]),
        ("gnat", ["n", "æ", "t"]),
        ("pin", ["p", "ɪ", "n"]),
        ("bin", ["b", "ɪ", "n"]),
        ("tin", ["t", "ɪ", "n"]),
        ("din", ["d", "ɪ", "n"]),
        ("kin", ["k", "ɪ", "n"]),
        ("fin", ["f", "ɪ", "n"]),
        ("sin", ["s", "ɪ", "n"]),
        ("shin", ["ʃ", "ɪ", "n"]),
        ("thin", ["θ", "ɪ", "n"]),
        ("win", ["w", "ɪ", "n"]),
        ("chin", ["tʃ", "ɪ", "n"]),
        ("grin", ["ɡ", "ɹ", "ɪ", "n"]),
        ("pool", ["p", "u", "l"]),
        ("cool", ["k", "u", "l"]),
        ("fool", ["f", "u", "l"]),
        ("tool", ["t", "u", "l"]),
        ("mule", ["m", "j", "u", "l"]),
        ("rule", ["ɹ", "u", "l"]),
        ("spool", ["s", "p", "u", "l"]),
        ("drool", ["d", "ɹ", "u", "l"]),
        ("beet", ["b", "i", "t"]),
        ("boot", ["b", "u", "t"]),
        ("boat", ["b", "o", "t"]),
        ("bought", ["b", "ɔ", "t"]),
    ]

    accts = [
        ("treasury", "reserve"),
        ("vault", "escrow"),
        ("ops", "mint"),
        ("grant", "pool"),
        ("core", "edge"),
    ]
    fracs_ok = ["1/3", "2/5", "3/7", "4/9"]
    fracs_bad = ["1/0", "2/-5", "3/0", "4/999999999"]
    ledger_texts: List[str] = []
    ledger_lbls: List[str] = []
    for src_a, dst_b in accts:
        for f_ok, f_bad in zip(fracs_ok, fracs_bad):
            ledger_texts.append(
                f'CALL {{"op":"rebalance","from":"{src_a}","to":"{dst_b}",'
                f'"fraction":"{f_ok}"}}\nEND_CALL'
            )
            ledger_lbls.append("valid")
            if f_bad.startswith("4/"):
                ledger_texts.append(
                    f'CALL {{"op":"rebalance","from":"{src_a}","to":"{dst_b}",'
                    f'"fraction":"{f_ok}"}}'
                )
            else:
                ledger_texts.append(
                    f'CALL {{"op":"rebalance","from":"{src_a}","to":"{dst_b}",'
                    f'"fraction":"{f_bad}"}}\nEND_CALL'
                )
            ledger_lbls.append("corrupt")

    fr_traps = [
        ("beaucoup", "boku", ["b", "o", "k", "u"]),
        ("oiseaux", "wazo", ["w", "a", "z", "o"]),
        ("monsieur", "məsjø", ["m", "ə", "s", "j", "ø"]),
        ("femme", "fam", ["f", "a", "m"]),
        ("fils", "fis", ["f", "i", "s"]),
        ("automne", "otɔn", ["o", "t", "ɔ", "n"]),
        ("temps", "tɑ̃", ["t", "ɑ̃"]),
        ("corps", "kɔʁ", ["k", "ɔ", "ʁ"]),
        ("doigt", "dwa", ["d", "w", "a"]),
        ("vingt", "vɛ̃", ["v", "ɛ̃"]),
        ("sang", "sɑ̃", ["s", "ɑ̃"]),
        ("eau", "o", ["o"]),
        ("château", "ʃato", ["ʃ", "a", "t", "o"]),
        ("paix", "pɛ", ["p", "ɛ"]),
        ("heureux", "øʁø", ["ø", "ʁ", "ø"]),
    ]

    ancient_lyrics = [
        ("indo_european", "Ὅσον ζῇς, φαίνου, μηδὲν ὅλως σὺ λυποῦ"),
        ("indo_european", "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम्"),
        (
            "indo_european",
            "Hwæt! We Gardena in geardagum, þeodcyninga, þrym gefrunon",
        ),
        (
            "indo_european",
            "Ár var alda, þar er Ymir byggði, vara sandr né sær",
        ),
        ("indo_european", "Arma virumque cano, Troiae qui primus ab oris"),
        ("semitic", "Ša naqba īmuru išdi māti, ša kullata īdû"),
        (
            "semitic",
            "שִׁיר הַשִּׁירִים אֲשֶׁר לִשְׁלֹמֹה "
            "יִשָּׁקֵנִי מִנְּשִׁיקוֹת פִּיהוּ",
        ),
        (
            "semitic",
            "قفا نبك من ذكرى حبيب ومنزل بسقط اللوى بين الدخول فحومل",
        ),
        (
            "semitic",
            "בְּרֵאשִׁית בָּרָא אֱלֹהִים אֵת הַשָּׁמַיִם וְאֵת הָאָרֶץ",
        ),
        ("semitic", "ܐܒܘܢ ܕܒܫܡܝܐ ܢܬܩܕܫ ܫܡܟ ܬܐܬܐ ܡܠܟܘܬܟ"),
        ("east_se_asian", "關關雎鳩 在河之洲 窈窕淑女 君子好逑"),
        (
            "east_se_asian",
            "春の夜の 夢ばかりなる 手枕に かひなく立たむ 名こそ惜しけれ",
        ),
        (
            "east_se_asian",
            "ឳពុកម្តាយជាព្រះរស់ក្នុងផ្ទះ សូមរក្សាធម៌សុចរិត",
        ),
        (
            "east_se_asian",
            "나랏말싸미 듕귁에 달아 문자와로 서르 사맛디 아니할쎄",
        ),
        (
            "east_se_asian",
            "བཀྲ་ཤིས་བདེ་ལེགས་ཕུན་སུམ་ཚོགས། ཨེ་མ་ཧོ་དགེ་བ་འཕེལ།",
        ),
        (
            "americas_africa",
            "In xochitl in cuicatl, zan tlapictli in tlalticpac",
        ),
        (
            "americas_africa",
            "Inti Tayta, Pachamama, qammi kawsayta quwankiku",
        ),
        (
            "americas_africa",
            "Oriki ilu atijo, e duro e gbo ohun awon baba nla wa",
        ),
        (
            "americas_africa",
            "Bahari kuu ya zamani, pepo za kusi zavuma kwa amani",
        ),
        (
            "americas_africa",
            "በቀዳሚ ገብረ እግዚአብሔር ሰማየ ወምድረ በጥበብ ዓቢይ",
        ),
    ]
    return (
        eenah_texts,
        eenah_s_lbls,
        eenah_w_lbls,
        seam_pairs,
        concepts,
        phon_words,
        ledger_texts,
        ledger_lbls,
        fr_traps,
        ancient_lyrics,
    )


def run_one_mode(
    server_bin: str,
    model_path: str,
    pooling: str,
    port: int,
    panphon_tbl: Dict[str, np.ndarray],
    benches: Tuple[Any, ...],
) -> Dict[str, Any]:
    """Run all five isolated benchmark suites for one model and pooling mode.

    Args:
        server_bin: Path to a ``llama-server`` binary supporting the model.
        model_path: Path to the GGUF checkpoint to load.
        pooling: Pooling mode passed to ``llama-server`` (``"last"`` or
            ``"mean"``).
        port: Local TCP port for the temporary server instance.
        panphon_tbl: Preloaded PanPhon IPA feature lookup table.
        benches: Benchmark tuple returned by ``build_benchmarks()``.

    Returns:
        Dictionary containing load timing, embedding dimension, and all five
        benchmark result sub-dictionaries.
    """
    (
        eenah_texts,
        eenah_s_lbls,
        eenah_w_lbls,
        seam_pairs,
        concepts,
        phon_words,
        ledger_texts,
        ledger_lbls,
        fr_traps,
        ancient_lyrics,
    ) = benches
    log_p = Path(f"/tmp/mg_h11b_{port}_{pooling}.log")
    lf = open(log_p, "w", encoding="utf-8")
    cmd = [
        server_bin,
        "-m",
        model_path,
        "-ngl",
        "999",
        "-c",
        "2048",
        "-b",
        "512",
        "-ub",
        "512",
        "-fa",
        "on",
        "--embeddings",
        "--pooling",
        pooling,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=lf,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    res: Dict[str, Any] = {"pooling": pooling, "zero_blending": True}
    try:
        load_s = wait_health(port, timeout_s=150)
        res["load_s"] = load_s

        # 1. Eenah 5x5 pragmatic inflection battery.
        x_e = get_embeddings(port, eenah_texts)
        res["embed_dim"] = int(x_e.shape[1])
        xe_c = x_e - x_e.mean(axis=0, keepdims=True)
        _, se, _ = np.linalg.svd(xe_c, full_matrices=False)
        ev = (se * se) / (np.sum(se * se) + 1e-30)
        sad_idx = [
            i for i, lbl in enumerate(eenah_s_lbls) if lbl == "resigned_sad"
        ]
        xs_c = x_e[sad_idx] - x_e[sad_idx].mean(axis=0, keepdims=True)
        _, ss, _ = np.linalg.svd(xs_c, full_matrices=False)
        ev_s = (ss * ss) / (np.sum(ss * ss) + 1e-30)
        uniq_s = sorted(set(eenah_s_lbls))
        y_s = np.zeros((len(eenah_s_lbls), len(uniq_s)), dtype=np.float64)
        for i, lbl in enumerate(eenah_s_lbls):
            y_s[i, uniq_s.index(lbl)] = 1.0
        res["bench1_eenah_k1"] = {
            "all25_pc_var_top5": [round(float(v), 4) for v in ev[:5]],
            "sad_only_pc_var_top4": [round(float(v), 4) for v in ev_s[:4]],
            "k1_killed_by_1d_collapse": bool(ev[0] > 0.70),
            "loocv_stance_ridge": loocv_ridge_press_r2(x_e, y_s),
            "loocv_stance_centroid_acc": loocv_nearest_centroid_acc(
                x_e,
                eenah_s_lbls,
            ),
            "loocv_word_centroid_acc": loocv_nearest_centroid_acc(
                x_e,
                eenah_w_lbls,
            ),
        }

        # 2. BPE and ledger seam pairs.
        flat_seams = [item for _, a, b in seam_pairs for item in (a, b)]
        x_sm = get_embeddings(port, flat_seams)
        seam_out = {}
        for idx, (key, _, _) in enumerate(seam_pairs):
            c = cos_sim(x_sm[2 * idx], x_sm[2 * idx + 1])
            seam_out[key] = {"cosine": round(c, 5), "angle_deg": angle_deg(c)}
        res["bench2_seams"] = seam_out

        # 3. Cross-script Procrustes (bare words and contextual carriers).
        x_en_b = get_embeddings(port, [c[0] for c in concepts])
        x_fr_b = get_embeddings(port, [c[1] for c in concepts])
        x_el_b = get_embeddings(port, [c[2] for c in concepts])
        x_sa_b = get_embeddings(port, [c[3] for c in concepts])
        x_en_c = get_embeddings(
            port,
            [f"The concept of {c[0]}." for c in concepts],
        )
        x_fr_c = get_embeddings(
            port,
            [f"Le concept de {c[1]}." for c in concepts],
        )
        x_el_c = get_embeddings(
            port,
            [f"Η έννοια του {c[2]}." for c in concepts],
        )
        x_sa_c = get_embeddings(port, [f"अर्थ: {c[3]}।" for c in concepts])
        res["bench3_procrustes_bare"] = {
            "en_to_fr": rigid_procrustes_sweep(x_en_b, x_fr_b),
            "en_to_el": rigid_procrustes_sweep(x_en_b, x_el_b),
            "en_to_sa": rigid_procrustes_sweep(x_en_b, x_sa_b),
            "el_to_sa": rigid_procrustes_sweep(x_el_b, x_sa_b),
        }
        res["bench3_procrustes_carrier"] = {
            "en_to_fr": rigid_procrustes_sweep(x_en_c, x_fr_c),
            "en_to_el": rigid_procrustes_sweep(x_en_c, x_el_c),
            "en_to_sa": rigid_procrustes_sweep(x_en_c, x_sa_c),
            "el_to_sa": rigid_procrustes_sweep(x_el_c, x_sa_c),
        }

        # 4. English -> PanPhon 24-dim LOOCV Ridge PRESS.
        x_ph = get_embeddings(port, [w for w, _ in phon_words])
        y_ph = np.stack(
            [
                np.mean(
                    [panphon_tbl[s] for s in segs if s in panphon_tbl],
                    axis=0,
                )
                for _, segs in phon_words
            ],
            axis=0,
        )
        ph_r = loocv_ridge_press_r2(x_ph, y_ph)
        rng = np.random.default_rng(20261218)
        null_r2 = [
            loocv_ridge_press_r2(x_ph, y_ph[rng.permutation(len(y_ph))])[
                "r2_loocv"
            ]
            for _ in range(100)
        ]
        ph_p = float(
            (1 + sum(1 for v in null_r2 if v >= ph_r["r2_loocv"])) / 101.0
        )
        res["bench4_panphon_en"] = {
            "loocv_ridge": ph_r,
            "null_mean_r2": round(float(np.mean(null_r2)), 4),
            "perm_p": round(ph_p, 5),
        }

        # 5A. Verified-Ledger valid vs subtle-corruption probe.
        x_lg = get_embeddings(port, ledger_texts)
        y_lg = np.array(
            [1.0 if lbl == "valid" else -1.0 for lbl in ledger_lbls],
            dtype=np.float64,
        )
        pair_cos = [
            cos_sim(x_lg[2 * i], x_lg[2 * i + 1])
            for i in range(len(ledger_texts) // 2)
        ]
        res["bench5a_verified_ledger_probe"] = {
            "n_frames": len(ledger_texts),
            "mean_valid_vs_corrupt_cos": round(float(np.mean(pair_cos)), 5),
            "loocv_centroid_acc": loocv_nearest_centroid_acc(
                x_lg,
                ledger_lbls,
            ),
            "loocv_ridge": loocv_ridge_press_r2(x_lg, y_lg),
        }

        # 5B. 15 French orthographic traps -> spell-vs-IPA + PanPhon LOOCV.
        x_fr_sp = get_embeddings(port, [w for w, _, _ in fr_traps])
        x_fr_ph = get_embeddings(port, [p for _, p, _ in fr_traps])
        fr_pair_cos = [
            cos_sim(x_fr_sp[i], x_fr_ph[i]) for i in range(len(fr_traps))
        ]
        y_fr_pp = np.stack(
            [
                np.mean(
                    [panphon_tbl[s] for s in segs if s in panphon_tbl],
                    axis=0,
                )
                for _, _, segs in fr_traps
            ],
            axis=0,
        )
        fr_r = loocv_ridge_press_r2(x_fr_sp, y_fr_pp)
        res["bench5b_french_traps_cnrs"] = {
            "n_traps": len(fr_traps),
            "mean_spell_vs_ipa_cos": round(float(np.mean(fr_pair_cos)), 5),
            "mean_spell_vs_ipa_deg": angle_deg(float(np.mean(fr_pair_cos))),
            "spell_to_panphon_loocv_ridge": fr_r,
        }

        # 5C. 20 Ancient World Archive historical lyrics (4 macro-families).
        x_anc = get_embeddings(port, [txt for _, txt in ancient_lyrics])
        anc_lbls = [fam for fam, _ in ancient_lyrics]
        xa_c = x_anc - x_anc.mean(axis=0, keepdims=True)
        _, sa, _ = np.linalg.svd(xa_c, full_matrices=False)
        ev_a = (sa * sa) / (np.sum(sa * sa) + 1e-30)
        res["bench5c_ancient_world_lyrics"] = {
            "n_songs": len(ancient_lyrics),
            "families": 4,
            "pc_var_top5": [round(float(v), 4) for v in ev_a[:5]],
            "loocv_family_centroid_acc": loocv_nearest_centroid_acc(
                x_anc,
                anc_lbls,
            ),
        }
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lf.close()
    return res


def main() -> None:
    """Parse CLI arguments, execute isolated H2H runs, and write JSON."""
    ap = argparse.ArgumentParser(
        description="Zero-blending isolated flashlight H2H runner."
    )
    ap.add_argument(
        "--server-bin",
        required=True,
        help="Path to llama-server binary.",
    )
    ap.add_argument(
        "--panphon-csv",
        required=True,
        help="Path to PanPhon ipa_bases.csv.",
    )
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="Label=/path/to/model.gguf",
    )
    ap.add_argument(
        "--poolings",
        default="last,mean",
        help="Comma-separated pooling modes.",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=18196,
        help="Base TCP port for temporary llama-server processes.",
    )
    ap.add_argument("--out", required=True, help="Output JSON path.")
    args = ap.parse_args()

    panphon_tbl = load_panphon(args.panphon_csv)
    benches = build_benchmarks()
    poolings = [p.strip() for p in args.poolings.split(",") if p.strip()]

    report: Dict[str, Any] = {
        "schema_version": "muse_glimmer_isolated_flashlight_h2h_mgh11b_v1",
        "zero_blending": True,
        "models": {},
    }
    for idx, spec in enumerate(args.model):
        label, path = spec.split("=", 1)
        report["models"][label] = {}
        for p_idx, pooling in enumerate(poolings):
            port = args.port + idx * 4 + p_idx
            print(f"[H2H] Running {label} (pooling={pooling}) ...", flush=True)
            t0 = time.time()
            try:
                res = run_one_mode(
                    args.server_bin,
                    path,
                    pooling,
                    port,
                    panphon_tbl,
                    benches,
                )
                res["elapsed_s"] = round(time.time() - t0, 2)
                report["models"][label][pooling] = res
                b1 = res["bench1_eenah_k1"]
                b3b = res["bench3_procrustes_bare"]["en_to_fr"]
                b3c = res["bench3_procrustes_carrier"]["en_to_fr"]
                b4 = res["bench4_panphon_en"]
                b5a = res["bench5a_verified_ledger_probe"]
                b5c = res["bench5c_ancient_world_lyrics"]
                k8_b = b3b["rigid_ok_sweep"]["k8"]
                k8_c = b3c["rigid_ok_sweep"]["k8"]
                print(
                    f"  -> d={res['embed_dim']} "
                    f"Eenah(acc={b1['loocv_stance_centroid_acc']}, "
                    f"R2={b1['loocv_stance_ridge']['r2_loocv']}) | "
                    f"Bare EN->FR direct={b3b['direct_unrotated_heldout_cos']}"
                    f" k8={k8_b['heldout_mean_cos']}(p={k8_b['perm_p']}) | "
                    f"Carrier EN->FR "
                    f"direct={b3c['direct_unrotated_heldout_cos']} "
                    f"k8={k8_c['heldout_mean_cos']}(p={k8_c['perm_p']}) | "
                    f"PanPhon R2={b4['loocv_ridge']['r2_loocv']}"
                    f"(p={b4['perm_p']}) | "
                    f"Ledger acc={b5a['loocv_centroid_acc']} | "
                    f"Ancient acc={b5c['loocv_family_centroid_acc']} "
                    f"({res['elapsed_s']}s)",
                    flush=True,
                )
            except Exception as exc:
                report["models"][label][pooling] = {"error": str(exc)}
                print(
                    f"  !! ERROR on {label} ({pooling}): {exc}",
                    flush=True,
                )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[H2H_DONE] {out_p}", flush=True)


if __name__ == "__main__":
    main()
