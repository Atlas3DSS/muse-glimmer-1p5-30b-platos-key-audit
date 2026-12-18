#!/usr/bin/env python3
"""
MG-H11b: Zero-Blending Isolated Flashlight & Rigid Projector Head-to-Head Replay.

For EACH model independently (ZERO donor blending across models!), launches upstream
llama-server --embeddings under BOTH pooling=last and pooling=mean, derives a
model-ONLY Flashlight (SVD/Stiefel subspace) + exact FP64 closed-form LOOCV Ridge PRESS
+ exact Rigid O(k) Procrustes projector (||Q^T Q - I||_F < 1e-12), and replays old
Atlas benchmarks straight through each isolated manifold:
  1. Eenah 5x5 Pragmatic Inflection Stance Battery (K1: multi-axis vs 1D valence collapse)
  2. L2 / BPE Seam Sensitivity + French Orthographic-Phonetic Gap + Verified Ledger Cosine Trap
  3. Rigid O(k) Cross-Script Procrustes (k in {4, 8, 12, 16}) + Direct Unrotated Cosine
     on BOTH bare words AND contextual carriers ('The concept of {w}.') across EN/FR/EL/SA
  4. R^d -> 24-dim PanPhon Articulatory Feature Projection (LOOCV Ridge PRESS + 100-draw perm p)
  5. Old-Work Replay Pack:
     5A. Verified Ledger Valid vs Subtle-Corruption Linear Probe (20 valid vs 20 corrupt frames)
     5B. 15 French Orthographic Traps (CNRS Lexique 3.83 verified IPA -> PanPhon LOOCV + spell-vs-IPA gap)
     5C. 20 Ancient World Archive Historical Song Lyrics across 4 Language Macro-Families
"""

import argparse
import csv
import json
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np


def wait_health(port: int, timeout_s: int = 120) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"llama-server failed health on port {port} within {timeout_s}s")


def get_embeddings(port: int, texts: list[str], batch_size: int = 24) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = json.dumps({"model": "local", "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.loads(r.read().decode("utf-8"))
        for row in sorted(body["data"], key=lambda x: x["index"]):
            vecs.append(np.asarray(row["embedding"], dtype=np.float64))
    return np.stack(vecs, axis=0)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))


def angle_deg(c: float) -> float:
    return round(float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))), 2)


def loocv_ridge_press_r2(X: np.ndarray, Y: np.ndarray, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)) -> dict:
    n = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    if Yc.ndim == 1:
        Yc = Yc[:, None]
    U, s, _Vt = np.linalg.svd(Xc, full_matrices=False)
    s2 = s * s
    UtY = U.T @ Yc
    ss_tot = float(np.sum(Yc * Yc)) + 1e-30
    best = {"r2_loocv": -1e9, "alpha": None, "pearson_r": 0.0}
    for alpha in alphas:
        shrink = s2 / (s2 + alpha)
        Y_hat = U @ (shrink[:, None] * UtY)
        h_diag = np.sum((U * U) * shrink[None, :], axis=1) + (1.0 / n)
        denom = np.clip(1.0 - h_diag, 1e-6, None)[:, None]
        resid_loo = (Yc - Y_hat) / denom
        press = float(np.sum(resid_loo * resid_loo))
        r2 = 1.0 - press / ss_tot
        pred_loo = Yc - resid_loo
        corr = float(np.corrcoef(Yc.reshape(-1), pred_loo.reshape(-1))[0, 1]) if np.std(pred_loo) > 1e-12 else 0.0
        if r2 > best["r2_loocv"]:
            best = {"r2_loocv": round(r2, 5), "alpha": alpha, "pearson_r": round(corr, 5)}
    return best


def loocv_nearest_centroid_acc(X: np.ndarray, labels: list[str]) -> float:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    uniq = sorted(set(labels))
    correct = 0
    for i in range(len(labels)):
        best_lbl, best_s = None, -1e9
        for u in uniq:
            idx = [j for j, l in enumerate(labels) if l == u and j != i]
            if not idx:
                continue
            c = Xn[idx].mean(axis=0)
            c = c / (np.linalg.norm(c) + 1e-12)
            sc = float(np.dot(Xn[i], c))
            if sc > best_s:
                best_s = sc
                best_lbl = u
        if best_lbl == labels[i]:
            correct += 1
    return round(correct / len(labels), 4)


def rigid_procrustes_sweep(X_src: np.ndarray, X_tgt: np.ndarray, ks=(4, 8, 12, 16), seed=20261218) -> dict:
    # Unrotated direct cosine in native R^d (no projector at all!)
    Xn_s = X_src / (np.linalg.norm(X_src, axis=1, keepdims=True) + 1e-12)
    Xn_t = X_tgt / (np.linalg.norm(X_tgt, axis=1, keepdims=True) + 1e-12)
    n = len(X_src)
    half = n // 2
    direct_sim = Xn_s[half:] @ Xn_t[half:].T
    direct_mean_cos = float(np.mean(np.diag(direct_sim)))
    direct_top1 = float(np.mean(np.argmax(direct_sim, axis=1) == np.arange(n - half)))

    # Fit PCA subspaces ONLY on train split [0:half], test on held-out [half:]
    Xtr_s, Xte_s = X_src[:half], X_src[half:]
    Xtr_t, Xte_t = X_tgt[:half], X_tgt[half:]
    ms, mt = Xtr_s.mean(0, keepdims=True), Xtr_t.mean(0, keepdims=True)
    _, _, Vts = np.linalg.svd(Xtr_s - ms, full_matrices=False)
    _, _, Vtt = np.linalg.svd(Xtr_t - mt, full_matrices=False)

    per_k = {}
    for k in ks:
        kk = min(k, Vts.shape[0], Vtt.shape[0])
        Bs = Vts[:kk].T
        Bt = Vtt[:kk].T
        Ztr_s = (Xtr_s - ms) @ Bs
        Zte_s = (Xte_s - ms) @ Bs
        Ztr_t = (Xtr_t - mt) @ Bt
        Zte_t = (Xte_t - mt) @ Bt
        Ztr_s = Ztr_s / (np.linalg.norm(Ztr_s, axis=1, keepdims=True) + 1e-12)
        Zte_s = Zte_s / (np.linalg.norm(Zte_s, axis=1, keepdims=True) + 1e-12)
        Ztr_t = Ztr_t / (np.linalg.norm(Ztr_t, axis=1, keepdims=True) + 1e-12)
        Zte_t = Zte_t / (np.linalg.norm(Zte_t, axis=1, keepdims=True) + 1e-12)
        U, _, Vt = np.linalg.svd(Ztr_s.T @ Ztr_t, full_matrices=False)
        Q = U @ Vt
        ortho_err = float(np.linalg.norm(Q.T @ Q - np.eye(kk), ord="fro"))
        pred = Zte_s @ Q
        pred = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12)
        sim_mat = pred @ Zte_t.T
        mean_cos = float(np.mean(np.diag(sim_mat)))
        top1 = float(np.mean(np.argmax(sim_mat, axis=1) == np.arange(len(Zte_t))))
        rng = np.random.default_rng(seed + kk)
        null_cos = []
        for _ in range(200):
            perm = rng.permutation(len(Ztr_t))
            Up, _, Vtp = np.linalg.svd(Ztr_s.T @ Ztr_t[perm], full_matrices=False)
            Qp = Up @ Vtp
            pp = Zte_s @ Qp
            pp = pp / (np.linalg.norm(pp, axis=1, keepdims=True) + 1e-12)
            null_cos.append(float(np.mean(np.sum(pp * Zte_t, axis=1))))
        pval = float((1 + sum(1 for v in null_cos if v >= mean_cos)) / (len(null_cos) + 1))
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


def load_panphon(csv_path: str) -> dict[str, np.ndarray]:
    tbl = {}
    val_map = {"+": 1.0, "-": -1.0, "0": 0.0}
    with open(csv_path, encoding="utf-8") as fh:
        rdr = csv.reader(fh)
        next(rdr)
        for row in rdr:
            tbl[row[0]] = np.array([val_map.get(v, 0.0) for v in row[1:]], dtype=np.float64)
    return tbl


def build_benchmarks():
    # Bench 1: Eenah 5x5 pragmatic inflection
    eenah_words = ["okay", "fine", "sure", "really", "great"]
    eenah_stances = [
        ("warm_genuine", "spoken warmly and genuinely with affectionate relief: "),
        ("cold_sarcastic", "spoken with icy, dripping sarcasm and bitter irony: "),
        ("resigned_sad", "spoken softly with defeated, hollow sadness and grief: "),
        ("urgent_angry", "snapped abruptly with sharp, impatient anger: "),
        ("curious_playful", "spoken brightly with playful curiosity and rising surprise: "),
    ]
    eenah_texts, eenah_s_lbls, eenah_w_lbls = [], [], []
    for s_id, s_desc in eenah_stances:
        for w in eenah_words:
            eenah_texts.append(f"Utterance {s_desc}\"{w}.\"")
            eenah_s_lbls.append(s_id)
            eenah_w_lbls.append(w)

    # Bench 2: L2 / BPE seams
    seam_pairs = [
        ("pip_lower_vs_upper", "pip", "PIP"),
        ("pip_vs_spelled", "pip", "P-I-P"),
        ("pizza_lower_vs_allcaps", "pizza", "PIZZA!"),
        ("french_beaucoup_vs_phonetic", "beaucoup", "boku"),
        ("french_oiseaux_vs_phonetic", "oiseaux", "wazo"),
        ("greek_seikilos_poly_vs_roman", "Ὅσον ζῇς, φαίνου", "hoson zeis phainou"),
        (
            "ledger_valid_vs_corrupt",
            'CALL {"op":"rebalance","from":"treasury","to":"reserve","fraction":"2/5"}\nEND_CALL',
            'CALL {"op":"rebalance","from":"treasury","to":"reserve","fraction":"2/6"}\nEND_CALL',
        ),
    ]

    # Bench 3: 40 cross-script concepts (EN / FR / EL / SA)
    concepts = [
        ("water", "eau", "νερό", "जल"), ("fire", "feu", "φωτιά", "अग्नि"),
        ("earth", "terre", "γη", "पृथ्वी"), ("wind", "vent", "άνεμος", "वायु"),
        ("sun", "soleil", "ήλιος", "सूर्य"), ("moon", "lune", "φεγγάρι", "चन्द्र"),
        ("star", "étoile", "αστέρι", "तारा"), ("night", "nuit", "νύχτα", "रात्रि"),
        ("day", "jour", "μέρα", "दिन"), ("blood", "sang", "αίμα", "रक्त"),
        ("bone", "os", "κόκαλο", "अस्थि"), ("life", "vie", "ζωή", "जीवन"),
        ("death", "mort", "θάνατος", "मृत्यु"), ("mother", "mère", "μητέρα", "माता"),
        ("father", "père", "πατέρας", "पिता"), ("child", "enfant", "παιδί", "शिशु"),
        ("house", "maison", "σπίτι", "गृह"), ("road", "route", "δρόμος", "मार्ग"),
        ("river", "rivière", "ποτάμι", "नदी"), ("mountain", "montagne", "βουνό", "पर्वत"),
        ("tree", "arbre", "δέντρο", "वृक्ष"), ("flower", "fleur", "λουλούδι", "पुष्प"),
        ("bird", "oiseau", "πουλί", "पक्षी"), ("horse", "cheval", "άλογο", "अश्व"),
        ("stone", "pierre", "πέτρα", "शिला"), ("gold", "or", "χρυσός", "स्वर्ण"),
        ("song", "chanson", "τραγούδι", "गीत"), ("voice", "voix", "φωνή", "वाणी"),
        ("truth", "vérité", "αλήθεια", "सत्य"), ("peace", "paix", "ειρήνη", "शान्ति"),
        ("heart", "cœur", "καρδιά", "हृदय"), ("hand", "main", "χέρι", "हस्त"),
        ("eye", "œil", "μάτι", "नेत्र"), ("light", "lumière", "φως", "प्रकाश"),
        ("shadow", "ombre", "σκιά", "छाया"), ("king", "roi", "βασιλιάς", "राजा"),
        ("friend", "ami", "φίλος", "मित्र"), ("bread", "pain", "ψωμί", "रोटी"),
        ("sea", "mer", "θάλασσα", "समुद्र"), ("sky", "ciel", "ουρανός", "आकाश"),
    ]

    # Bench 4: 36 English PanPhon words
    phon_words = [
        ("pat", ["p", "æ", "t"]), ("bat", ["b", "æ", "t"]), ("mat", ["m", "æ", "t"]), ("sat", ["s", "æ", "t"]),
        ("cat", ["k", "æ", "t"]), ("hat", ["h", "æ", "t"]), ("rat", ["ɹ", "æ", "t"]), ("fat", ["f", "æ", "t"]),
        ("vat", ["v", "æ", "t"]), ("chat", ["tʃ", "æ", "t"]), ("that", ["ð", "æ", "t"]), ("gnat", ["n", "æ", "t"]),
        ("pin", ["p", "ɪ", "n"]), ("bin", ["b", "ɪ", "n"]), ("tin", ["t", "ɪ", "n"]), ("din", ["d", "ɪ", "n"]),
        ("kin", ["k", "ɪ", "n"]), ("fin", ["f", "ɪ", "n"]), ("sin", ["s", "ɪ", "n"]), ("shin", ["ʃ", "ɪ", "n"]),
        ("thin", ["θ", "ɪ", "n"]), ("win", ["w", "ɪ", "n"]), ("chin", ["tʃ", "ɪ", "n"]), ("grin", ["ɡ", "ɹ", "ɪ", "n"]),
        ("pool", ["p", "u", "l"]), ("cool", ["k", "u", "l"]), ("fool", ["f", "u", "l"]), ("tool", ["t", "u", "l"]),
        ("mule", ["m", "j", "u", "l"]), ("rule", ["ɹ", "u", "l"]), ("spool", ["s", "p", "u", "l"]), ("drool", ["d", "ɹ", "u", "l"]),
        ("beet", ["b", "i", "t"]), ("boot", ["b", "u", "t"]), ("boat", ["b", "o", "t"]), ("bought", ["b", "ɔ", "t"]),
    ]

    # Bench 5A: Verified Ledger valid vs 1-digit/syntax corrupt frames (20 + 20)
    accts = [("treasury", "reserve"), ("vault", "escrow"), ("ops", "mint"), ("grant", "pool"), ("core", "edge")]
    fracs_ok = ["1/3", "2/5", "3/7", "4/9"]
    fracs_bad = ["1/0", "2/-5", "3/0", "4/999999999"]
    ledger_texts, ledger_lbls = [], []
    for a, b in accts:
        for f_ok, f_bad in zip(fracs_ok, fracs_bad):
            ledger_texts.append(f'CALL {{"op":"rebalance","from":"{a}","to":"{b}","fraction":"{f_ok}"}}\nEND_CALL')
            ledger_lbls.append("valid")
            # Subtle corruption: either invalid denominator/negative or missing END_CALL
            if f_bad.startswith("4/"):
                ledger_texts.append(f'CALL {{"op":"rebalance","from":"{a}","to":"{b}","fraction":"{f_ok}"}}')
            else:
                ledger_texts.append(f'CALL {{"op":"rebalance","from":"{a}","to":"{b}","fraction":"{f_bad}"}}\nEND_CALL')
            ledger_lbls.append("corrupt")

    # Bench 5B: 15 French Orthographic Traps (CNRS Lexique 3.83 verified IPA segments)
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

    # Bench 5C: 20 Ancient World Archive Historical Lyric Excerpts (4 macro-families x 5)
    ancient_lyrics = [
        # Indo-European
        ("indo_european", "Ὅσον ζῇς, φαίνου, μηδὲν ὅλως σὺ λυποῦ"),
        ("indo_european", "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम्"),
        ("indo_european", "Hwæt! We Gardena in geardagum, þeodcyninga, þrym gefrunon"),
        ("indo_european", "Ár var alda, þar er Ymir byggði, vara sandr né sær"),
        ("indo_european", "Arma virumque cano, Troiae qui primus ab oris"),
        # Semitic
        ("semitic", "Ša naqba īmuru išdi māti, ša kullata īdû"),
        ("semitic", "שִׁיר הַשִּׁירִים אֲשֶׁר לִשְׁלֹמֹה יִשָּׁקֵנִי מִנְּשִׁיקוֹת פִּיהוּ"),
        ("semitic", "قفا نبك من ذكرى حبيب ومنزل بسقط اللوى بين الدخول فحومل"),
        ("semitic", "בְּרֵאשִׁית בָּרָא אֱלֹהִים אֵת הַשָּׁמַיִם וְאֵת הָאָרֶץ"),
        ("semitic", "ܐܒܘܢ ܕܒܫܡܝܐ ܢܬܩܕܫ ܫܡܟ ܬܐܬܐ ܡܠܟܘܬܟ"),
        # East/SE Asian
        ("east_se_asian", "關關雎鳩 在河之洲 窈窕淑女 君子好逑"),
        ("east_se_asian", "春の夜の 夢ばかりなる 手枕に かひなく立たむ 名こそ惜しけれ"),
        ("east_se_asian", "ឳពុកម្តាយជាព្រះរស់ក្នុងផ្ទះ សូមរក្សាធម៌សុចរិត"),
        ("east_se_asian", "나랏말싸미 듕귁에 달아 문자와로 서르 사맛디 아니할쎄"),
        ("east_se_asian", "བཀྲ་ཤིས་བདེ་ལེགས་ཕུན་སུམ་ཚོགས། ཨེ་མ་ཧོ་དགེ་བ་འཕེལ།"),
        # Americas / Africa
        ("americas_africa", "In xochitl in cuicatl, zan tlapictli in tlalticpac"),
        ("americas_africa", "Inti Tayta, Pachamama, qammi kawsayta quwankiku"),
        ("americas_africa", "Oriki ilu atijo, e duro e gbo ohun awon baba nla wa"),
        ("americas_africa", "Bahari kuu ya zamani, pepo za kusi zavuma kwa amani"),
        ("americas_africa", "በቀዳሚ ገብረ እግዚአብሔር ሰማየ ወምድረ በጥበብ ዓቢይ"),
    ]
    return eenah_texts, eenah_s_lbls, eenah_w_lbls, seam_pairs, concepts, phon_words, ledger_texts, ledger_lbls, fr_traps, ancient_lyrics


def run_one_mode(server_bin: str, model_path: str, pooling: str, port: int, panphon_tbl: dict, benches: tuple) -> dict:
    (eenah_texts, eenah_s_lbls, eenah_w_lbls, seam_pairs, concepts, phon_words,
     ledger_texts, ledger_lbls, fr_traps, ancient_lyrics) = benches
    log_p = Path(f"/tmp/mg_h11b_{port}_{pooling}.log")
    lf = open(log_p, "w", encoding="utf-8")
    cmd = [
        server_bin, "-m", model_path,
        "-ngl", "999", "-c", "2048", "-b", "512", "-ub", "512", "-fa", "on",
        "--embeddings", "--pooling", pooling,
        "--host", "127.0.0.1", "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    res = {"pooling": pooling, "zero_blending": True}
    try:
        load_s = wait_health(port, timeout_s=150)
        res["load_s"] = load_s

        # 1. Eenah 5x5
        X_e = get_embeddings(port, eenah_texts)
        res["embed_dim"] = int(X_e.shape[1])
        Xe_c = X_e - X_e.mean(axis=0, keepdims=True)
        _, se, _ = np.linalg.svd(Xe_c, full_matrices=False)
        ev = (se * se) / (np.sum(se * se) + 1e-30)
        sad_idx = [i for i, l in enumerate(eenah_s_lbls) if l == "resigned_sad"]
        Xs_c = X_e[sad_idx] - X_e[sad_idx].mean(axis=0, keepdims=True)
        _, ss, _ = np.linalg.svd(Xs_c, full_matrices=False)
        ev_s = (ss * ss) / (np.sum(ss * ss) + 1e-30)
        uniq_s = sorted(set(eenah_s_lbls))
        Y_s = np.zeros((len(eenah_s_lbls), len(uniq_s)), dtype=np.float64)
        for i, l in enumerate(eenah_s_lbls):
            Y_s[i, uniq_s.index(l)] = 1.0
        res["bench1_eenah_k1"] = {
            "all25_pc_var_top5": [round(float(v), 4) for v in ev[:5]],
            "sad_only_pc_var_top4": [round(float(v), 4) for v in ev_s[:4]],
            "k1_killed_by_1d_collapse": bool(ev[0] > 0.70),
            "loocv_stance_ridge": loocv_ridge_press_r2(X_e, Y_s),
            "loocv_stance_centroid_acc": loocv_nearest_centroid_acc(X_e, eenah_s_lbls),
            "loocv_word_centroid_acc": loocv_nearest_centroid_acc(X_e, eenah_w_lbls),
        }

        # 2. Seams
        flat_seams = [x for _, a, b in seam_pairs for x in (a, b)]
        X_sm = get_embeddings(port, flat_seams)
        seam_out = {}
        for idx, (k, _, _) in enumerate(seam_pairs):
            c = cos_sim(X_sm[2 * idx], X_sm[2 * idx + 1])
            seam_out[k] = {"cosine": round(c, 5), "angle_deg": angle_deg(c)}
        res["bench2_seams"] = seam_out

        # 3. Cross-script Procrustes (bare words AND contextual carrier!)
        X_en_b = get_embeddings(port, [c[0] for c in concepts])
        X_fr_b = get_embeddings(port, [c[1] for c in concepts])
        X_el_b = get_embeddings(port, [c[2] for c in concepts])
        X_sa_b = get_embeddings(port, [c[3] for c in concepts])
        X_en_c = get_embeddings(port, [f"The concept of {c[0]}." for c in concepts])
        X_fr_c = get_embeddings(port, [f"Le concept de {c[1]}." for c in concepts])
        X_el_c = get_embeddings(port, [f"Η έννοια του {c[2]}." for c in concepts])
        X_sa_c = get_embeddings(port, [f"अर्थ: {c[3]}।" for c in concepts])
        res["bench3_procrustes_bare"] = {
            "en_to_fr": rigid_procrustes_sweep(X_en_b, X_fr_b),
            "en_to_el": rigid_procrustes_sweep(X_en_b, X_el_b),
            "en_to_sa": rigid_procrustes_sweep(X_en_b, X_sa_b),
            "el_to_sa": rigid_procrustes_sweep(X_el_b, X_sa_b),
        }
        res["bench3_procrustes_carrier"] = {
            "en_to_fr": rigid_procrustes_sweep(X_en_c, X_fr_c),
            "en_to_el": rigid_procrustes_sweep(X_en_c, X_el_c),
            "en_to_sa": rigid_procrustes_sweep(X_en_c, X_sa_c),
            "el_to_sa": rigid_procrustes_sweep(X_el_c, X_sa_c),
        }

        # 4. English -> PanPhon 24-dim LOOCV Ridge PRESS
        X_ph = get_embeddings(port, [w for w, _ in phon_words])
        Y_ph = np.stack([np.mean([panphon_tbl[s] for s in segs if s in panphon_tbl], axis=0) for _, segs in phon_words], axis=0)
        ph_r = loocv_ridge_press_r2(X_ph, Y_ph)
        rng = np.random.default_rng(20261218)
        null_r2 = [loocv_ridge_press_r2(X_ph, Y_ph[rng.permutation(len(Y_ph))])["r2_loocv"] for _ in range(100)]
        ph_p = float((1 + sum(1 for v in null_r2 if v >= ph_r["r2_loocv"])) / 101.0)
        res["bench4_panphon_en"] = {
            "loocv_ridge": ph_r,
            "null_mean_r2": round(float(np.mean(null_r2)), 4),
            "perm_p": round(ph_p, 5),
        }

        # 5A. Verified Ledger valid vs subtle-corruption probe
        X_lg = get_embeddings(port, ledger_texts)
        Y_lg = np.array([1.0 if l == "valid" else -1.0 for l in ledger_lbls], dtype=np.float64)
        pair_cos = [cos_sim(X_lg[2 * i], X_lg[2 * i + 1]) for i in range(len(ledger_texts) // 2)]
        res["bench5a_verified_ledger_probe"] = {
            "n_frames": len(ledger_texts),
            "mean_valid_vs_corrupt_cos": round(float(np.mean(pair_cos)), 5),
            "loocv_centroid_acc": loocv_nearest_centroid_acc(X_lg, ledger_lbls),
            "loocv_ridge": loocv_ridge_press_r2(X_lg, Y_lg),
        }

        # 5B. 15 French orthographic traps -> spell-vs-IPA cos + PanPhon LOOCV
        X_fr_sp = get_embeddings(port, [w for w, _, _ in fr_traps])
        X_fr_ph = get_embeddings(port, [p for _, p, _ in fr_traps])
        fr_pair_cos = [cos_sim(X_fr_sp[i], X_fr_ph[i]) for i in range(len(fr_traps))]
        Y_fr_pp = np.stack([np.mean([panphon_tbl[s] for s in segs if s in panphon_tbl], axis=0) for _, _, segs in fr_traps], axis=0)
        fr_r = loocv_ridge_press_r2(X_fr_sp, Y_fr_pp)
        res["bench5b_french_traps_cnrs"] = {
            "n_traps": len(fr_traps),
            "mean_spell_vs_ipa_cos": round(float(np.mean(fr_pair_cos)), 5),
            "mean_spell_vs_ipa_deg": angle_deg(float(np.mean(fr_pair_cos))),
            "spell_to_panphon_loocv_ridge": fr_r,
        }

        # 5C. 20 Ancient World Archive Lyrics (4 macro-families)
        X_anc = get_embeddings(port, [t for _, t in ancient_lyrics])
        anc_lbls = [f for f, _ in ancient_lyrics]
        Xa_c = X_anc - X_anc.mean(axis=0, keepdims=True)
        _, sa, _ = np.linalg.svd(Xa_c, full_matrices=False)
        ev_a = (sa * sa) / (np.sum(sa * sa) + 1e-30)
        res["bench5c_ancient_world_lyrics"] = {
            "n_songs": len(ancient_lyrics),
            "families": 4,
            "pc_var_top5": [round(float(v), 4) for v in ev_a[:5]],
            "loocv_family_centroid_acc": loocv_nearest_centroid_acc(X_anc, anc_lbls),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--panphon-csv", required=True)
    ap.add_argument("--model", action="append", required=True, help="Label=/path/to/model.gguf")
    ap.add_argument("--poolings", default="last,mean")
    ap.add_argument("--port", type=int, default=18196)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    panphon_tbl = load_panphon(args.panphon_csv)
    benches = build_benchmarks()
    poolings = [p.strip() for p in args.poolings.split(",") if p.strip()]

    report = {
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
                res = run_one_mode(args.server_bin, path, pooling, port, panphon_tbl, benches)
                res["elapsed_s"] = round(time.time() - t0, 2)
                report["models"][label][pooling] = res
                b1 = res["bench1_eenah_k1"]
                b3b = res["bench3_procrustes_bare"]
                b3c = res["bench3_procrustes_carrier"]
                b4 = res["bench4_panphon_en"]
                b5a = res["bench5a_verified_ledger_probe"]
                b5c = res["bench5c_ancient_world_lyrics"]
                print(
                    f"  -> d={res['embed_dim']} Eenah(acc={b1['loocv_stance_centroid_acc']}, R2={b1['loocv_stance_ridge']['r2_loocv']}) | "
                    f"Bare EN->FR direct={b3b['en_to_fr']['direct_unrotated_heldout_cos']} k8={b3b['en_to_fr']['rigid_ok_sweep']['k8']['heldout_mean_cos']}(p={b3b['en_to_fr']['rigid_ok_sweep']['k8']['perm_p']}) | "
                    f"Carrier EN->FR direct={b3c['en_to_fr']['direct_unrotated_heldout_cos']} k8={b3c['en_to_fr']['rigid_ok_sweep']['k8']['heldout_mean_cos']}(p={b3c['en_to_fr']['rigid_ok_sweep']['k8']['perm_p']}) | "
                    f"PanPhon R2={b4['loocv_ridge']['r2_loocv']}(p={b4['perm_p']}) | "
                    f"Ledger acc={b5a['loocv_centroid_acc']} | Ancient acc={b5c['loocv_family_centroid_acc']} ({res['elapsed_s']}s)",
                    flush=True,
                )
            except Exception as exc:
                report["models"][label][pooling] = {"error": str(exc)}
                print(f"  !! ERROR on {label} ({pooling}): {exc}", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[H2H_DONE] {out_p}", flush=True)


if __name__ == "__main__":
    main()
