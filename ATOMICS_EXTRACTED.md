# Surviving Atomics Extracted (Thank -> Break -> Remake)

Every atomic below survived S=0 falsification against immutable pre-weights predictions (`Commit #1 = cfb8537`). All are offered strictly as **optional** modules for downstream engine and UX integration, with zero forced coupling.

## 1. DFlash-2 Unembedding-Aligned Drafter Contract (MG-H6 / MG-H9 WIN)
- **What we measured:** The 5-layer `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.884 GB`, 36 `Q4_K` + 32 `F32` + 13 `BF16` tensors) aligns its final FFN projection (`blk.4.ffn_down.weight`) at **26.45x random null** with the 30B target unembedding subspace (`blk.4.ffn_conv_proj` at `11.68x`, `blk.4.ffn_gate` at `10.93x`).
- **Live single-GPU payoff:** `39.07 -> 123.52 tok/s` (**3.16x**) on structured Verified-Ledger generation inside **19.4 GB total VRAM** (all 3 GGUFs loaded together on a single 32 GB V100, fits a single 24 GB 3090/4090).
- **Remake rule for engine:** Optional `--draft-speculative-dflash2` serving lane with automatic draft-acceptance telemetry; disable/bypass drafting when reasoning-mode acceptance drops below 15% (observed 12.3% on open-ended thinking traps).

## 2. 3:1 [Local-RoPE x 3, Global-NoPE] Opposite-Phase K/V Cache Policy (MG-H2 / MG-H3 WIN)
- **What we measured:** Across all 52 layers, `16:1` GQA forces `0.5*(K_erank + V_erank) > Q_erank` on **52/52 layers (100%)**, while the 3:1 hybrid attention rhythm induces an opposite-phase spectral split: **Global-NoPE layers expand K effective rank (`d=+1.015, p=3.70e-4`)** whereas **Local-RoPE layers expand V effective rank (`d=-1.047, p=0.0138`)**.
- **Remake rule for engine:** Optional hybrid KV cache quantization (`Q4_1` on Local-RoPE sliding-window layers, `FP16` on the 13 Global-NoPE layers), protecting high-rank Global-NoPE keys from quantization aliasing while saving ~75% KV memory.

## 3. Zero-Dependency GGUF v2/v3 + Q4_K / Q4_1 / Q6_K / Q8_0 / BF16 Scale-Kurtosis Inspector (MG-H4 / MG-H7)
- **Module:** `scripts/gguf_reader_q4k.py` (+ `scripts/test_gguf_reader_q4k.py`, pure NumPy, zero external runtime deps).
- **Key catch:** Discovered that `Muse-Glimmer` QAD `Q4_K` has **6.58x higher** median effective-scale kurtosis than matched 27B PTQ (`33.86` vs `5.15`) by concentrating outlier capacity into rare salient super-blocks (`p99.9/med = 2.46x`), and discovered `mmproj` uses `200 Q4_1 + 100 Q8_0 + 3 BF16` tensors with a sharp `0.467` rank bottleneck at `mm.2.weight`.
- **Remake rule for engine / UX:** Optional pre-flight weight inspector card (flagging QAD vs PTQ scale-kurtosis regimes, exact quant mixes, and projector bottlenecks before loading a checkpoint).

## 4. Isolated Zero-Blending R^6656 Dense Core + Mandatory Microkernel Seam Router (MG-H10 / MG-H11 WIN)
- **What we measured:** In 3-model zero-blending head-to-head tests, `Muse-Glimmer-1.5-30B` beat both `Tess-4.5-27B` and `MiniCPM-V-4.7-35B-A3B` on pragmatic stance (`Eenah R2=0.9988`), cross-script rigid `O(8)` Procrustes (`EN->SA 0.504 p=0.005`, `EL->SA 0.261 p=0.010`, `EN->EL 0.180 p=0.030`, `EN->FR 0.324 p=0.005`), English PanPhon (`R2=0.275`), and ancient lyrics (`75%`).
- **Hard seam boundary proved across all 3 families:** ALL THREE 27B to 35B models scored **negative `R2` (`-0.148` to `-0.124`)** projecting French orthographic traps onto PanPhon articulatory features, ALL THREE failed 1-digit Verified-Ledger rational corruption probing (`47.5%` to `67.5%`), and `Muse-Glimmer` burned `1,200` thinking tokens returning empty content on a simple French/Greek IPA query.
- **Remake rule for engine / UX:** Strong local dense core candidate (`19.4 GB` VRAM with vision + drafter), strictly paired with external deterministic microkernels for flat IPA lookup, exact rational ledger verification, and thinking-budget caps (`reasoning_budget` + fail-closed content guard).

## 5. BF16 Vision Projector Bottleneck & Live Multimodal Guard (`mmproj`, MG-H7 / MG-H9)
- **What we measured:** `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.664 GB`) runs live at `48.86 tok/s` (`416 tok/s` image prefill) and correctly distinguishes fine-grained historical instruments (`bansuri` bamboo flute vs plucked lute) zero-shot. Its `mm.2.weight` (`BF16`) compresses vision into an `erank=0.467` seam RMS-matched (`0.0625`) to `token_embd` (`0.0631`).
- **Remake rule for engine / UX:** Optional local multimodal visual QA / `AV_LOCK` critic hook inside the same 19.4 GB single-GPU footprint.
