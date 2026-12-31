<div align="center">

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hiperbaronic_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/hiperbaronic_wordmark_light.svg" />
  <img alt="Hiperbaronic Research Lab" src="./assets/hiperbaronic_wordmark_dark.svg" width="340" />
</picture>

<br/><br/>

# MCT — Continuous Tropical Memory

**Constant-State (`O(1)`) Recurrent & Hybrid Language Modeling**  
*Memória Contínua Tropical · Hiperbaronic Research Lab*

[![Português (BR)](https://img.shields.io/badge/Idioma-Português%20(BR)-1e293b?style=flat-square)](./README.md)
[![English](https://img.shields.io/badge/Lang-English-0f172a?style=flat-square)](./README.en.md)
[![Report](https://img.shields.io/badge/Type-Technical%20Report-111827?style=flat-square)](#1-overview-mct-mct-hybrid-and-hpx)
[![License](https://img.shields.io/badge/License-Proprietary-111827?style=flat-square)](./LICENSE)

<br/>

[Overview](#1-overview-mct-mct-hybrid-and-hpx) · [Maturation](#2-progressive-maturation-of-the-mct-family) · [1:1 Study (31M)](#3-controlled-11-study-31m-scale) · [310M Evaluation](#4-intermediate-scale-evaluation-310m--350m-class) · [Limitations](#5-methodological-caveats-and-scientific-limitations) · [Roadmap & API](#6-roadmap-api-access--intellectual-property)

</div>

---

<p align="center">
  <img src="./assets/en/mct_64k_extrapolation_yarn.png" alt="Controlled 1:1 4K to 64K Extrapolation vs Transformer FA2 + YaRN/NTK" width="100%" />
</p>

---

## 1. Overview: MCT, MCT Hybrid, and HPX

### MCT — Continuous Tropical Memory (*Memória Contínua Tropical*)
Traditional attention-based models store explicit representations of every prior token in the KV-cache, causing inference memory to grow linearly with context length (`O(L)`) while attention compute scales quadratically (`O(L²)`). At long contexts (`32K`, `64K`, `128K+`), this imposes severe VRAM and memory-bandwidth bottlenecks.

**MCT (Continuous Tropical Memory / *Memória Contínua Tropical*)** is a continuous recurrent neural architecture developed at **Hiperbaronic Research Lab** (an independent single-researcher AI research lab) designed to operate with **strictly constant inference state (`O(1)`)**, independent of sequence length, preserving numerical stability over long streams with native GPU acceleration (`ROCm/HIP`, `CUDA`, and `Vulkan`).

### MCT Hybrid
**MCT Hybrid** integrates the **Continuous Tropical Memory** core with bounded local window attention. This combines short-range local precision with the constant-size persistent memory of the MCT core. Because both components operate within fixed memory bounds, **total inference state remains strictly `O(1)`** at any sequence length.

### HPX Optimizer
**HPX** is a proprietary optimizer developed in-house to ensure numerical stability (`0 NaNs` across pretraining, SFT, and RL) and convergence efficiency across continuous, recurrent, and hybrid architectures. In controlled 40-step SFT experiments at the `~350M` class, **HPX** reached lower validation perplexity (`4.84 PPL` vs `5.26–5.82 PPL` for `AdamW`) with lower base-distribution drift. To maintain methodological rigor, the controlled `1:1` study (§3) applied **HPX** identically to **both MCT Hybrid and Transformer FlashAttention-2**.

---

## 2. Progressive Maturation of the MCT Family

The **MCT** family has been developed through staged engineering, empirical auditing, and controlled validation prior to broad public release:

1. **Exploratory Phase (consumer hardware and CPU):** initial validation of constant-state `O(1)` continuous memory, native kernels for legacy consumer GPUs (`AMD RX 580`), and baseline numerical stability verification.
2. **Data-Center Accelerator Engineering Phase:** fused `BF16` kernels, training throughput optimization, and removal of quadratic prefill bottlenecks at long sequence lengths.
3. **Controlled Scientific Validation Phase (current stage):**
   - Strictly paired `1:1` architectural comparisons matching tokens, data order, seed, and optimizer across competing architectures;
   - Deterministic evaluation across full official public benchmark splits without subjective LLM-judge scoring;
   - Intermediate-scale validation in the **`~350M` class** (`309.19M` bilingual EN/PT parameters) alongside a `10×`-reduced controlled `1:1` study (`31M`) against `Transformer FlashAttention-2`, including modern context-extension methods (`YaRN` and `NTK-RoPE`);
   - End-to-end portability verified from training on `AMD Instinct MI300X` to native local `Vulkan FP16` inference on an `AMD Radeon RX 580` (`~114 tok/s`).

The latest and highest-evaluated model will continue through this maturation cycle toward initial availability **via a dedicated server API**, preceding eventual full weight release.

---

## 3. Controlled `1:1` Study (`31M` Scale)

Because the `310M` model does not yet have a paired `Transformer FA2 310M` baseline trained on the exact same `7.69B` tokens, we conducted a **`10×`-reduced controlled `1:1` study** (`32.1M` parameters, `768.93M` tokens) to strictly isolate architecture:

- **Methodological parity:** `MCT Hybrid = 32.097M` vs `Transformer FA2 (RoPE) = 32.130M` (`+0.10%` delta), trained on the **exact same `768.93M` tokens in identical order**, under the **same `seed=2026`**, the **same `HPX` optimizer**, and identical two-phase SFT and 60-step RL pipelines.
- **RL selection criterion:** both arms were evaluated at their best validation checkpoint (`best.pt`) under the same composite metric within the 60-step budget (`MCT: step 60/60`; `FA2: step 40/60`).

### 3.1 Zero-Shot `4K → 64K` Extrapolation (Including `NTK-RoPE` and `YaRN`)

To ensure fair evaluation against modern context-extension methods, the same `Transformer FA2` checkpoints (Base and Post-RL) were also evaluated with **NTK-Aware RoPE (`s=16`)** and **YaRN (`s=16`, Peng et al., ICLR 2024)** under warmed-up zero-shot streaming (`65,536` continuous held-out tokens, excluding cold compilation):

| Model / Configuration (`31M`, zero-shot warmed-up) | 4K PPL | 8K PPL | 16K PPL | 32K PPL | 64K PPL | State @ 64K | Time @ 64K (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MCT Hybrid Base (Native `O(1)`)** | **3.96** | **70.73** | **16.72** | **9.02** | **18.19** | **3.4 MB** | **0.67s** (`97.7k`) | **0.986 GB** |
| Transformer FA2 Base (Standard RoPE) | 3.86 | 377.85 | 728.33 | 975.62 | 5437.71 | 384.0 MB | 1.00s (`65.5k`) | 1.900 GB |
| Transformer FA2 Base (+ NTK-RoPE `s=16`) | 9.62 | 152.60 | 73.88 | 33.57 | 283.92 | 384.0 MB | 1.00s (`65.4k`) | 2.275 GB |
| Transformer FA2 Base (+ YaRN `s=16`) | 4.86 | 113.02 | 24.56 | 13.89 | 23.33 | 384.0 MB | 1.00s (`65.4k`) | 2.275 GB |
| **MCT Hybrid Post-RL (Native `O(1)`)** | **4.19** | **75.80** | **18.20** | **9.54** | **20.04** | **3.4 MB** | **0.57s** (`114.6k`) | **1.360 GB** |
| Transformer FA2 Post-RL (Standard RoPE) | 4.09 | 410.25 | 932.79 | 1074.13 | 4783.48 | 384.0 MB | 1.01s (`65.1k`) | 2.276 GB |
| Transformer FA2 Post-RL (+ NTK-RoPE `s=16`) | 10.61 | 166.41 | 79.22 | 40.01 | 307.31 | 384.0 MB | 1.01s (`64.9k`) | 2.277 GB |
| Transformer FA2 Post-RL (+ YaRN `s=16`) | 5.53 | 127.61 | 27.90 | 16.09 | 25.91 | 384.0 MB | 1.01s (`64.9k`) | 2.277 GB |

<sub>Non-monotonic variation across `4K → 8K → 32K → 64K` reflects document difficulty across isolated 2,048-token slices of the continuous evaluation stream, appearing identically at `31M` and `310M`.</sub>

**`64K` analysis:** zero-shot `YaRN` prevented `FA2` collapse (`5,438 → 23.33` Base PPL; `4,783 → 25.91` Post-RL), but degraded the native `4K` window (`3.86 → 4.86`) and remained higher in perplexity than **MCT Hybrid** across every tested length. At `64K`, structural efficiency advantages remain unaffected by RoPE scaling: **`3.4 MB` vs `384 MB` (`113×` smaller state)**, **`1.5×–1.8×` higher throughput**, and **`1.7×–2.3×` lower peak VRAM**.

### 3.2 Full Public Benchmark Suite (`31M`, `17` Official Suites, Base and Post-RL)

<p align="center">
  <img src="./assets/en/mct_31m_1to1_benchmarks.png" alt="Controlled 1:1 Benchmarks (31M)" width="96%" />
</p>

| Metric / Official Suite (`31M`, `1:1`) | n | MCT Hybrid 31M | Transformer FA2 31M | Comparative Analysis |
|---|---:|---:|---:|---|
| Training Throughput (`4K`, MI300X) | — | `414.1k tok/s` | **`459.8k tok/s`** | FA2 `~10%` faster at `4K` |
| Pretraining Val CE / Held-Out `4K` PPL | — | `2.898` / `16.23` | **`2.886` / `15.88`** | FA2 `~0.4%–2.2%` lower PPL at `4K` |
| SFT Validation CE (`PPL`) | — | `2.459` (`11.74`) | **`2.457` (`11.72`)** | Technical tie (`0.002` nat) |
| **Base Core-5 Avg** *(HS, PIQA, ARC-E/C, WG)* | 16,695 | **38.50%** | 37.71% | MCT `+0.79 pp` |
| **Base EN-8 Avg** *(BoolQ norm: `62.08` vs `62.17%`)* | 26,118 | 39.91% | **40.61%** | FA2 `+0.70 pp` *(BoolQ raw prior)* |
| **Post-RL Core-5 Avg** | 16,695 | 37.75% | **38.05%** | Technical tie (FA2 `+0.30 pp`) |
| **Post-RL SciQ** | 1,000 | **63.20%** | 61.40% | MCT `+1.80 pp` |
| **Post-RL Belebele PT** | 900 | 27.11% | **29.33%** | FA2 `+2.22 pp` |
| **MMLU 0-shot** *(Post-RL)* | 14,042 | 23.13% | 23.32% | Chance floor (`< 25%`) |
| **MMLU 5-shot** *(Post-RL)* | 14,042 | 25.33% | **26.85%** | **FA2 `+1.52 pp`** *(stronger few-shot)* |
| **TruthfulQA MC1 / MC2** *(Post-RL)* | 817 | **27.05% / 45.14%** | 25.58% / 42.45% | **MCT `+1.47 / +2.69 pp`** |
| **IFEval Prompt Strict / Loose** *(Post-RL)* | 541 | **11.09% / 12.94%** | 9.61% / 10.35% | **MCT `+1.48 / +2.59 pp`** |
| **IFEval Inst Strict / Loose** *(Post-RL)* | 834 | **20.74% / 23.26%** | 19.18% / 21.70% | **MCT `+1.56 / +1.56 pp`** |
| **GSM8K Strict / Flexible** *(Post-RL)* | 1,319 | 0.23% / 1.44% | 0.30% / 1.52% | `31M` scale floor |
| **HumanEval / MBPP `pass@1`** *(Post-RL)* | 164 / 257 | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `31M` scale floor |
| **ENEM PT / ASSIN2 F1** *(Post-RL)* | 393 / 2,448 | `21.88%` / `33.33%` | `21.37%` / `35.46%` | Chance floor / single-class collapse |

### 3.3 Turn-Boundary (`<|eot|>`) and Repetition Mechanistic Ablation (`31M`)

In dedicated held-out validation (`48` unseen validation conversations, `63` true turn boundaries, `32` greedy generations, and controlled repetition probes):

- **`<|eot|>` calibration and repetition:** `Transformer FA2` achieved higher turn-boundary F1 (`58.0%` vs `54.3%` SFT; `54.7%` vs `52.4%` RL) and lower 4-gram loop rate across `32` greedy generations (`31.2%` vs `37.5%` RL). MCT's higher `<|eot|>` rate on `IFEval` (`64.9%` vs `61.9%`) and RL rollouts resulted from higher recall (`85.7%` vs `74.6%`) alongside lower precision (`37.8%` vs `43.1%`), consistent with a larger RL policy shift (`KL = 0.0153` vs `0.0087`).
- **Causal functional division in MCT Hybrid (`31M` Post-RL):** disabling the **MCT Continuous Core** collapsed the model (`ΔCE +8.52`, `EOT F1 = 0.0%`); disabling **Bounded Local Attention** collapsed stop recall (`85.7% → 15.9%`); and disabling the **Auxiliary State Pathway** nearly doubled premature false-positive stops (`89 → 163`), evidencing distinct complementary roles.

---

## 4. Intermediate-Scale Evaluation (`310M` / `~350M` Class)

The current reference model has **`309.19M` exact parameters** (`~310M–350M` class, weight-tied bilingual `32,768` BPE vocabulary).

### 4.1 Training Configuration & Efficiency

| Attribute | Measured Value |
|---|---|
| Architecture | **MCT Hybrid** (strictly `O(1)` inference state) |
| Exact parameters | **`309.19M`** *(`~350M` class, bilingual 50% EN / 50% PT)* |
| Per-user inference state | **`13.3 MB` constant (`O(1)`)** — independent of context length |
| Pretraining corpus | **`7.69B` tokens** (`~3.85B` EN + `~3.85B` PT, `1.00` epoch) |
| Numerical stability | **`0 NaNs`** across pretraining, SFT, RL, and `64K` streaming |
| Training (`1× AMD MI300X`) | `77.3k tok/s` average (`~86k tok/s` peak) |
| `4K` Perplexity (Val / Held-Out Test) | `Val PPL = 8.48` · `Test PPL = 7.77` |
| Local inference (`AMD RX 580`, Vulkan FP16) | `~114 tok/s` native on an `8 GB` GPU |

### 4.2 Full Official Public Suite (`17` Benchmarks, `~47,000` Deterministic Evaluations)

All scores cover **100% of official splits** (loaded directly via Hugging Face Parquet), using exact `lm-eval`-style log-likelihood scoring and deterministic verifiers (`25/25` official `google/IFEval` strict/loose checkers and isolated Python sandboxes for `HumanEval` and `MBPP`).

<p align="center">
  <img src="./assets/en/mct_310m_overview.png" alt="MCT Hybrid 310M Alignment Tax and Causal Ablation" width="100%" />
</p>

#### Table 4A — Post-Training Retention / Alignment Tax (`27,018` Official Items)

| Benchmark (Official Split) | n | Base | Post-SFT | Post-RL |
|---|---:|---:|---:|---:|
| HellaSwag (`acc_norm`) | 10,042 | 33.91% | 34.33% | **34.45%** |
| PIQA (`acc_norm`) | 1,838 | 61.64% | **62.02%** | 61.97% |
| ARC-Easy (`acc_norm`) | 2,376 | **43.39%** | 42.76% | 42.63% |
| ARC-Challenge (`acc_norm`) | 1,172 | 25.60% | 26.19% | **26.37%** |
| WinoGrande XL (`acc_raw`) | 1,267 | 49.72% | 50.43% | **50.75%** |
| BoolQ (`acc_raw`) | 3,270 | **61.68%** | 60.70% | 60.15% |
| SciQ (`acc_raw`) | 1,000 | 75.30% | 76.80% | **76.90%** |
| LAMBADA OpenAI (`acc_exact` / PPL) | 5,153 | 32.12% (`44.86`) | **35.16% (`37.12`)** | 34.15% (`39.52`) |
| Belebele PT-BR (`acc_norm`) | 900 | 30.56% | **31.33%** | 30.78% |
| **Core-5 Average** *(HS, PIQA, ARC-E/C, WG)* | **16,695** | **42.85%** | **43.15%** | **43.23%** |
| **EN-8 Average** *(all EN)* | **26,118** | **47.92%** | **48.55%** | **48.42%** |
| Held-Out `4K` PPL | — | **7.77** | 8.29 | 8.27 |
| Streaming `64K` PPL (`13.3 MB`, `0 NaNs`) | — | **9.16** | 10.28 | 10.29 |

#### Table 4B — Public Instruction, Knowledge, Code & Portuguese Benchmarks (`Post-SFT` vs `Post-RL`)

| Benchmark (Official Split) | n | Post-SFT | Post-RL | Delta (`RL − SFT`) |
|---|---:|---:|---:|---:|
| MMLU (0-shot) | 14,042 | **25.79%** | 25.70% | -0.09 pp |
| MMLU (5-shot) | 14,042 | **24.57%** | 24.56% | -0.01 pp |
| TruthfulQA (MC1 / MC2) | 817 | 24.97% / 40.68% | **24.97% / 41.10%** | +0.42 pp (MC2) |
| IFEval Prompt Strict / Loose | 541 | **17.01% / 19.78%** | 16.45% / 18.67% | -0.56 pp (strict) |
| IFEval Inst Strict / Loose | 834 | **29.62% / 32.01%** | 28.30% / 30.70% | -1.32 pp (strict) |
| IFEval Clean Stop (`<\|eot\|>`) | 541 | 49.2% | **72.6%** | **+23.4 pp** |
| GSM8K (Strict / Flexible) | 1,319 | **0.08% / 1.74%** | 0.00% / 1.59% | -0.15 pp (flex) |
| HumanEval (`pass@1` / valid syntax) | 164 | **3.05% (5/164) / 75.6%** | 0.61% (1/164) / 38.4% | **-2.44 pp** |
| MBPP Sanitized (`pass@1` / valid syntax) | 257 | 5.45% (14/257) / 90.7% | **7.00% (18/257) / 99.2%** | **+1.55 pp** |
| ENEM 2022–2024 PT-BR | 393 | **22.14%** | 21.37% | -0.77 pp |
| ASSIN2 RTE PT-BR (Acc / Macro-F1) | 2,448 | **59.72% / 59.30%** | 58.05% / 54.88% | **-4.42 pp (F1)** |

**Technical analysis (`~350M` class):**
- **Base retention:** post-training preserved base capability without alignment tax (`Core-5: 42.85% → 43.15% → 43.23%`; `EN-8: 47.92% → 48.55% / 48.42%`).
- **RL trade-offs:** in internal contextual memory evaluation (`512..6K`), RL raised accuracy from `23.44% → 42.19%` (`+18.75 pp`, with `6K` rising `13.3% → 26.7%`), raised `MBPP` (`5.45% → 7.00%`, `99.2%` valid syntax), `TruthfulQA MC2` (`41.10%`), and `IFEval` clean stopping (`49.2% → 72.6%`). Conversely, a conservative/concise RL bias regressed `ASSIN2` (`F1 -4.42 pp`), `HumanEval` (`3.05% → 0.61%`), and `-0.56 pp` on `IFEval`.
- **Causal ablation:** disabling the **MCT Continuous Core** without modifying weights collapsed the model (`ΔCE +7.03` Base and **`+7.55`** Post-SFT, raising PPL from `7.87 → 14,967`)—approximately `3×` larger than disabling bounded local attention (`ΔCE +2.48`) and `7×` larger than disabling the auxiliary state pathway (`ΔCE +1.05`).

### 4.3 State Memory Scaling Projection (`310M → 70B`)

<p align="center">
  <img src="./assets/en/mct_state_scaling_70b.png" alt="Inference State Scaling Projection 310M to 70B" width="96%" />
</p>

| Scale | MCT Hybrid Constant State (`O(1)`) | Transformer FA2 KV-Cache @ `32K` | Transformer FA2 KV-Cache @ `128K` | Analytical Crossover `T*` |
|---|---:|---:|---:|---:|
| `310M` *(~350M class)* | **12.9 MB** *(13.3 MB measured)* | 768 MB (`60×`) | 3.00 GiB (`238×`) | `~552` tokens |
| `1B` | **51.5 MB** | 1.53 GiB (`30×`) | 6.12 GiB (`122×`) | `~1,076` tokens |
| `7B` | **135 MB** | 4.00 GiB (`30×`) | 16.00 GiB (`121×`) | `~1,080` tokens |
| `70B` *(GQA 8:1)* | **355 MB** | 10.00 GiB (`29×`) | 40.00 GiB (`115×`) | `~1,136` tokens |

Because both MCT Hybrid's fixed state and a Transformer's per-token KV-cache scale proportionally with depth and width, the crossover `T*` stays nearly scale-invariant from `1B` to `70B` (`~1,080–1,140` tokens; with dynamic local-window allocation, `~80–120` tokens).

---

## 5. Methodological Caveats and Scientific Limitations

Seven explicit limitations apply to these results:

1. **Scale of controlled `1:1` study (`31M`):** scaling laws show architectural curves can cross between `~30M` and `1B–7B`. Parity at `31M` (consistent with earlier `42.7M` 3-seed runs) validates the architecture in this regime, but does not establish definitive proof at `≥ 1B`.
2. **Unpaired `310M` baseline:** the `310M` model (`7.69B` tokens) verifies `10×` scaling stability over `31M`, but does not yet have a paired `Transformer FA2 310M` trained on the exact same `7.69B` tokens.
3. **Emergent-task floor at current scales:** at `31M`, `GSM8K`, `HumanEval pass@1`, `MBPP pass@1`, `Needle`, `MMLU 0-shot`, `ENEM`, and `ASSIN2` sit at floor for both architectures. At `~350M` (`7.69B` bilingual tokens), `MMLU`, `ENEM`, and `GSM8K` remain constrained by pretraining token budget.
4. **Stable `64K` perplexity ≠ exact `64K` retrieval:** `0 NaN` streaming perplexity at `64K` confirms numerical stability of continuous state, not verbatim long-range retrieval (*Needle-in-a-Haystack*). Both `31M` models scored `0/24` on zero-shot Needle (`4K/16K/32K`); internal `310M` post-RL retrieval at `6K` reached `26.7%`.
5. **Zero-shot `YaRN` evaluation:** both `MCT Hybrid` and `FA2 + YaRN` were evaluated zero-shot from `4K` training. Dedicated `64K` fine-tuning would improve `FA2 + YaRN` perplexity without changing its `O(L)` memory (`384 MB` vs `3.4 MB`) or growing latency.
6. **Single-seed (`n=1`) variance at `31M` and `FA2` few-shot advantage:** small per-task differences (`< 1.5 pp`) at `n=1` contain statistical noise. The clearest global-attention advantage in the `31M` Instruct suite was `MMLU 5-shot` (`FA2 +1.52 pp` across `14,042` items).
7. **Short-context training throughput (`4K`):** at `4K`, `MCT Hybrid` trains `~10%` slower than `FA2` (`414k` vs `460k tok/s`); throughput gains emerge at longer contexts (`1.5×–1.8×` faster at warmed-up `64K` streaming).

---

## 6. Roadmap, API Access & Intellectual Property

- **Larger-scale controlled validation (`1B–3B` / `100B+` tokens):** `1:1` comparison against `Transformer FA2 + YaRN` in the emergent-capability, in-context learning, and exact long-range retrieval (`32K–128K`) regime.
- **Post-training calibration (RL):** balancing turn-boundary precision/recall and eliminating abstention regressions (`ASSIN2`, `HumanEval`).
- **Dedicated server API → full release:** following progressive maturation, the **latest and highest-evaluated model of the MCT family will initially be provided via a dedicated server API**, progressing toward eventual full release of weights and native inference runtimes (`ROCm`, `CUDA`, `Vulkan`).
- **Intellectual property:** internal equations, structural compositions, parameterizations, and internal mechanisms of **MCT**, **MCT Hybrid**, and **HPX** remain proprietary during active research and development.

---

<div align="center">

<sub>
<strong>Hiperbaronic Research Lab</strong> · <a href="https://github.com/mercury063">Mateus Floro (@mercury063)</a> · <a href="mailto:hiperbaronic@deepbass.live">hiperbaronic@deepbass.live</a> · Proprietary — All Rights Reserved (<a href="./LICENSE">LICENSE</a>)
</sub>

</div>
