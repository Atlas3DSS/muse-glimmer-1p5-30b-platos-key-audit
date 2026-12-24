# Muse-Glimmer-1.5-30B-GGUF: S=0 Plato's Key, QAD, DFlash-2, mmproj & Isolated Flashlight Audit

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

**Upstream Acknowledgements (Thank First):** We give explicit First-Finder attribution to **Stanford Hazy Research** (**Vivien Cheng, Jerry Liu, Morris Yau & Chris Ré, 2026**, *Plato's Key*) for the titular *Plato's Key* framework. We gratefully thank **Meta Superintelligence Labs** for releasing [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (revision `916bf4e6737f6e99751310a7d4c569f21da516aa`, bundling `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, and `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`) and the **`ggml-org/llama.cpp`** contributors (PR `#35153` merged upstream) for native SM70/CUDA serving support. Full upstream attributions are pinned in [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md). Zero model weights are redistributed in this repository, and all 30B checkpoint inspections are strictly read-only (zero weight/activation edits).

## Plain Overview

- **What breaks without it:** Auditing a newly released 30B quantized checkpoint after inspecting its weights invites post-hoc cherry-picking, hides where QAD quantization behaves opposite to PTQ, and masks dense-prior failures on exact symbolic lookup or non-phonetic orthography.
- **What it does:** Locks `11` pre-weights hypotheses in [`PRIORS_AND_HYPOTHESES_PRE_WEIGHTS.json`](PRIORS_AND_HYPOTHESES_PRE_WEIGHTS.json) (`Commit #1 = cfb8537`, SHA-256 prefix `1f7834f16d1b`, untouched after download) and publishes the exact **7 WINS and 4 HONEST FAILS** across `Muse-Glimmer-1.5-30B-INT4-Q4_K` + `DFlash-2` + `mmproj` on a single 32 GB V100 (`19.4 GB` VRAM, `123.52 tok/s` speculative decode, `6.58x` higher QAD scale kurtosis than PTQ, and zero-blending isolated flashlight comparisons against `Tess-4.5-27B` and `MiniCPM-V-4.7-35B-A3B`).
- **How to use it:** Run `python3 -B -W error -m unittest discover -s scripts -p 'test_*.py'` and `sha256sum -c SHA256SUMS.txt` offline (`33/33` files), or inspect [`FAILS_AND_WINS_LEDGER.json`](FAILS_AND_WINS_LEDGER.json) and the four summary plots below.

### Opt-In Integration Hooks

Every file in this repository is plain Python, JSON, Markdown, PNG/GIF, or SHA-256 text with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -W error -m unittest discover -s scripts -p 'test_*.py'` (`3/3` tests) and `sha256sum -c SHA256SUMS.txt` (`33` tracked files) with zero stock weights required.
- **Optional local inference (`atlas-ingine`):** Readers evaluating native Apache-2.0 C++/CUDA serving or comparing against `llama.cpp` + `DFlash-2` can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine); optional and independent of this audit.
- **Optional verification and omni-modal tools (`omni`):** Readers inspecting the Verified-Ledger rational framing contract (`CALL {"op":"rebalance",...}\nEND_CALL`) or modular local decision/authorization primitives can review [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); standalone and opt-in with zero forced workflow.

---

## Visual Summary

### 1. Live 52-Layer Geometry Scan (3:1 Local-RoPE / Global-NoPE Sawtooth + SwiGLU Gate-Up Alignment)
![52-layer animated geometry scan of Muse-Glimmer-1.5-30B](figures/muse_glimmer_52layer_sawtooth.gif)

### 2. Plato's Key, QAD Scale Kurtosis Surprise (6.6x Higher Than PTQ), DFlash-2 Subspace (26.5x Random) & mmproj BF16 Seam
![Four-panel audit of sawtooth, QAD vs PTQ kurtosis, DFlash-2 alignment, and mmproj vision seam](figures/platos_key_qad_dflash_mmproj.png)

### 3. Zero-Blending Isolated Flashlight Head-to-Head (3 Model Families), Family Tree Delta & Tokenizer Seam Tax
![Isolated zero-blending flashlight head-to-head, family tree delta, and tokenizer seam fragmentation](figures/isolated_flashlight_h2h_and_family_tree.png)

### 4. Immutable Pre-Weights Scorecard (`7 WINS`, `4 HONEST FAILS` vs `Commit #1 = cfb8537`)
![S=0 predictions scorecard showing 7 wins and 4 honest fails](figures/s0_predictions_scorecard.png)

---

## Hard Math, Complete Evidence Tables & Raw Ledgers

### Headline Measured Facts (Single 32 GB V100, Zero Weights Blended)
1. **Fits All 3 Bundled GGUFs in `19.4 GB` VRAM (`19,872 MiB`, `9.13s` load):** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15.69 GB`) + `dflash` (`1.88 GB`) + `mmproj` (`1.66 GB`) run concurrently on a single 2017 V100 (or single 24 GB consumer GPU). `llama-bench` (`FA=1`): **`pp512 = 844.87 +/- 6.92 tok/s`**, **`tg128 = 40.43 +/- 0.02 tok/s`**.
2. **DFlash-2 Speculative Decode Hits `3.16x` (`123.52 tok/s`) via `26.45x` Unembedding Subspace Alignment (`MG-H6`/`MG-H9` WIN):** Final drafter block `blk.4.ffn_down.weight` aligns `26.452x` above random `R^6656` null with the 30B target unembedding subspace (`blk.4.ffn_conv_proj` = `11.68x`). Emitted byte-exact Verified-Ledger `CALL {"op":"rebalance",...}\nEND_CALL` frames at `96.37` to `123.52 tok/s`.
3. **3:1 Hybrid Attention Produces an Opposite-Phase K/V Spectral Sawtooth (`MG-H2`/`MG-H3` WIN):** Across 52 layers, `16:1` GQA forces `0.5*(K_erank + V_erank) > Q_erank` on **52/52 layers (100%)**. Every 4th Global-NoPE layer expands Key effective rank (`0.9418` vs `0.9056`, `Cohen d = +1.015`, `p = 3.70e-4`) while Local-RoPE layers expand Value effective rank (`0.9764` vs `0.9634`, `Cohen d = -1.047`, `p = 0.0138`). FFN layers show zero sawtooth (`p = 0.992`).
4. **Biggest Pre-Weights Falsification (`MG-H4` INVERTED FAIL):** We predicted QAD `INT4-Q4_K` would flatten super-block scale kurtosis below PTQ (`<= 0.85x`). Measured reality inverted the sign completely: `Muse-Glimmer` QAD `Q4_K` median effective-scale excess kurtosis is **`33.86`** (`mean 191.17`, `ffn_down > 1,400`), **`6.58x` higher** than matched 27B PTQ `Tess-4.5-27B-Q4_K_M` (`5.15`), `Qwen3.5-0.8B` (`5.53`), and `MiniCPM-V-4.7-35B-A3B` (`10.47`), while keeping `p99.9/median = 2.46x` tight. QAD concentrates outlier headroom into rare salient super-blocks instead of smoothing them.
5. **Other 3 Honest Fails (`MG-H1`, `MG-H5`, `MG-H7`):**
   - `MG-H1`: SwiGLU `|cos(gate, up)| = 0.0931` (`9.52x` random `0.0098`, peaking at `0.2642 = 27.0x` on Layer 3 with signed mean `0.0010`), **but** mean SwiGLU effective rank ratio is **`0.9198`** (near-maximal full-rank 4-bit packing, falsifying `< 0.72`).
   - `MG-H5`: `token_embd` and `output` are orthogonal (`|cos| = 0.00988`, signed `-0.00006`), **but** RMS parity is within `0.32%` (`0.06290 / 0.06311 = 0.9968x`, falsifying `>= 1.25x`). All `muP` width scaling sits explicitly in `output_multiplier = 1/sqrt(26) = 0.19611613513818404`, and all 52 hidden layers hold uniform RMS `0.00617`.
   - `MG-H7`: The 50 ViT-G/14 vision blocks (`200 Q4_1 + 100 Q8_0`, zero `Q4_K`) show **no** full-vs-window sawtooth (`d = 0.099`, `p = 0.903`), **but** the final BF16 projector `mm.2.weight` (`6656x4096`) forms a sharp `erank = 0.4666` bottleneck RMS-matched (`0.0625`) to `token_embd` (`0.0631`).
6. **Zero-Blending Isolated Flashlight Head-to-Head Across 3 Model Families (`MG-H11` WIN):** Deriving each model's own flashlight and rigid `O(8)` Procrustes projector in strict isolation (zero donor blending):

| Model (Isolated, Zero Blending) | Dim | Eenah K1 R2 (`mean`) | O(8) EN->FR (`mean`) | O(8) EN->EL (`last`) | O(8) EN->SA (`last`) | O(8) EL->SA (`last`) | PanPhon EN R2 | Ancient Lyrics Acc | French Traps -> PanPhon R2 | Ledger Corrupt Probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B (`Q4_K`)** | `6656` | **`0.9988`** | **`0.324`** (`p=0.005`) | **`0.180`** (`p=0.030`) | **`0.504`** (`p=0.005`) | **`0.261`** (`p=0.010`) | **`0.275`** (`p=0.010`) | **`75.0%`** | **`-0.148` (FAIL)** | `67.5%` (FAIL) |
| Tess-4.5-27B (`Q4_K_M`) | `5120` | `0.9969` | `0.315` (`p=0.005`) | `0.130` (`p=0.114`) | `0.170` (`p=0.055`) | `0.185` (`p=0.015`) | `0.262` (`p=0.010`) | `55.0%` | **`-0.124` (FAIL)** | `62.5%` (FAIL) |
| MiniCPM-V-4.7-35B-A3B (`Q4_K_M`) | `2048` | `0.9972` | `0.277` (`p=0.005`) | `0.053` (`p=0.274`) | `0.425` (`p=0.005`) | `0.205` (`p=0.025`) | `0.238` (`p=0.010`) | `60.0%` | **`-0.148` (FAIL)** | `62.5%` (FAIL) |

7. **Dense-Prior Seam Boundary Proof (`MG-H10` + `MG-H11`):** Even though `Muse-Glimmer-1.5-30B` wins every isolated geometry test and correctly identifies a bamboo *bansuri* flute zero-shot via `mmproj`, **all three 27B to 35B models fail French orthographic-to-PanPhon projection (`R2 < 0`), all three fail 1-digit Verified-Ledger rational corruption probing (`2/5` vs `2/6` cosine `0.9863` / `9.49 deg`), and `Muse-Glimmer` burned `1,200` thinking tokens returning empty `content=""` on a simple French/Greek IPA query.** Dense cores belong paired with flat deterministic microkernels, never asked to simulate exact flat lookups or exact symbolic ledgers.

---

## Engineering Specification & Reproducibility

### Target System & Hardware

- **Offline Unit Tests & GGUF Parser (`scripts/test_gguf_reader_q4k.py`):** Linux, macOS, or Windows (`x86_64` / `arm64`), Python `>= 3.10`, `< 512 MB` RAM, zero GPU required. Dependencies are pinned in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt) (`numpy>=1.26.0,<3.0.0` for offline tests; optional `torch`, `tokenizers`, `matplotlib`, `pillow` for full GPU re-audits and figure rendering).
- **Live GPU Weight & Serving Audits (`results/*.json`):** Recorded on a single NVIDIA `Tesla V100-PCIE-32GB` (`SM70`, `19.4 GB` VRAM for all 3 bundled GGUFs simultaneously).

### Data Provenance & Known Limitations

- **Upstream Weights (Not Redistributed):** Derived strictly from public `meta-models/Muse-Glimmer-1.5-30B-GGUF` (revision `916bf4e6737f6e99751310a7d4c569f21da516aa`) and public GGUF PTQ baselines (`Tess-4.5-27B`, `MiniCPM-V-4.7-35B-A3B`, `Qwen3.5-0.8B`). Zero model weights are stored in this repository.
- **Known Limitations (`certifies_zero_unknowns: false`):** Running the offline test suite verifies GGUF v2/v3 parsing, Q4_K/Q8_0/BF16 dequantization math, and SHA-256 integrity of the immutable pre-weights predictions and audit JSONs; regenerating live GPU SVD/serving logs requires local copies of the upstream GGUF checkpoints and `llama.cpp` SM70 build. Statistical scope limits apply: isolated flashlight and probe benchmarks use small finite sample sizes (e.g., `n=15` French orthographic traps, `n=20` ancient lyrics, `n=40` ledger corruption probes), a single evaluation seed, and unadjusted multi-hypothesis p-values across the 11 hypotheses and cross-model comparisons. All 30B checkpoint inspections are strictly read-only (`>= 27B` frozen; zero weight or activation intervention).

### Step-by-Step How to Install & Reproduce

```bash
git clone https://github.com/Atlas3DSS/muse-glimmer-1p5-30b-platos-key-audit.git
cd muse-glimmer-1p5-30b-platos-key-audit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python3 -B -W error -m unittest discover -s scripts -p "test_*.py" -v
sha256sum -c SHA256SUMS.txt
```

## Audit Artifacts & Reproduction

| File | Role |
|---|---|
| [`PRIORS_AND_HYPOTHESES_PRE_WEIGHTS.json`](PRIORS_AND_HYPOTHESES_PRE_WEIGHTS.json) | Immutable pre-weights predictions frozen in `Commit #1` (`cfb8537`, untouched) |
| [`FAILS_AND_WINS_LEDGER.json`](FAILS_AND_WINS_LEDGER.json) | Complete machine-readable ledger of all `7 WINS` and `4 HONEST FAILS` |
| [`ATOMICS_EXTRACTED.md`](ATOMICS_EXTRACTED.md) | Surviving optional atomics extracted (`Thank -> Break -> Remake`) |
| [`results/muse_glimmer_1p5_30b_s0_audit_full.json`](results/muse_glimmer_1p5_30b_s0_audit_full.json) | Full 52-layer SwiGLU + attention + QAD + DFlash-2 + 50-layer `mmproj` + tokenizer JSON |
| [`results/muse_glimmer_isolated_flashlight_h2h_mgh11b.json`](results/muse_glimmer_isolated_flashlight_h2h_mgh11b.json) | 3-model zero-blending isolated flashlight & rigid `O(k)` Procrustes head-to-head JSON |
| [`results/external_ptq_q4k_baselines.json`](results/external_ptq_q4k_baselines.json) | 3 external PTQ `Q4_K` baselines (`Tess-4.5-27B`, `MiniCPM-V-4.7-35B-A3B`, `Qwen3.5-0.8B`) |
| [`results/muse_glimmer_live_mgh9_bench.json`](results/muse_glimmer_live_mgh9_bench.json) | Single-V100 `llama-bench` + `DFlash-2` live serving JSON |
| [`results/muse_glimmer_live_mgh9b_full_and_vision.json`](results/muse_glimmer_live_mgh9b_full_and_vision.json) | Verified-Ledger exact framing, thinking-trap catch, and live `mmproj` vision JSON |
| [`scripts/gguf_reader_q4k.py`](scripts/gguf_reader_q4k.py) | Zero-dependency GGUF v2/v3 parser + `Q4_K`/`Q4_1`/`Q6_K`/`Q8_0`/`BF16` dequantizer |
| [`scripts/audit_muse_glimmer_full.py`](scripts/audit_muse_glimmer_full.py) | Full GPU weight-geometry, QAD, DFlash-2, `mmproj`, and tokenizer auditor |
| [`scripts/isolated_flashlight_projector_h2h.py`](scripts/isolated_flashlight_projector_h2h.py) | 3-model zero-blending isolated flashlight and rigid `O(k)` Procrustes runner |
| [`scripts/generate_visuals_and_gifs.py`](scripts/generate_visuals_and_gifs.py) | Deterministic figure and 52-layer animated GIF generator |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | Full SHA-256 verification manifest over 100% of tracked repository files (`33` files) |

```bash
python3 -B -W error -m unittest discover -s scripts -p 'test_*.py'
sha256sum -c SHA256SUMS.txt
```
