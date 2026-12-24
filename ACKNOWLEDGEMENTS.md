# Acknowledgements

We thank the authors and open-weight maintainers whose work makes independent S=0 falsification and atomic systems research possible:

- **Stanford Hazy Research (First-Finder — *Plato's Key*):** We give explicit First-Finder attribution to **Vivien Cheng, Jerry Liu, Morris Yau, and Chris Ré (2026)** (*Plato's Key*, Stanford Hazy Research) for originating the *Plato's Key* framework and naming lineage referenced in this repository (`README.md`, `PRIORS_AND_HYPOTHESES_PRE_WEIGHTS.json`).
- **Meta Superintelligence Labs** for releasing [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) and [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (`916bf4e6737f6e99751310a7d4c569f21da516aa`) under **Apache 2.0**, including the QAD INT4 `Q4_K` checkpoint, the 1.8B ViT-G/14 perception encoder (`mmproj`, arXiv:2504.13181), and the INT4 `DFlash-2` speculative drafter.
- **ggml-org / llama.cpp** maintainers for the GGUF container format, `Q4_K` quantization kernels, and draft Muse Glimmer 1.5 support (PRs #35153 and #35154).
- **Upstream open-weight model families** used as empirical comparison baselines in our Model Family Tree Delta: **Qwen** (Qwen3.5 / Qwen3.8), **Google** (Gemma / TranslateGemma), **DeepSeek** (DeepSeek-V4.1-Flash), **Inkling-2-Mini**, **Mistral**, **AllenAI** (OLMo-2), **Microsoft** (Phi-4), **Zhipu** (GLM-4), **IBM** (Granite-3.1), and **HuggingFace** (SmolLM3).
- **SGLang** and **vLLM** communities for documenting hybrid SWA / NVFP4 KV-cache and DFlash-2 serving mechanics.

All audits, scripts, figures, and falsification ledgers in this repository are released under **Apache-2.0** with the Axiom-0 / **`MITNC-1.0` exclusion** (`SPDX-License-Identifier: LicenseRef-Apache-2.0-WITH-MITNC-1.0`; see [`LICENSE`](LICENSE)). No third-party model weights are redistributed in this repository; all 30B checkpoint inspections are strictly read-only.
