<div align="center">

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hiperbaronic_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/hiperbaronic_wordmark_light.svg" />
  <img alt="Hiperbaronic Research Lab" src="./assets/hiperbaronic_wordmark_dark.svg" width="340" />
</picture>

<br/><br/>

# MCT — Memória Contínua Tropical

**Modelagem de Linguagem Recorrente e Híbrida de Estado Constante (`O(1)`)**  
*Continuous Tropical Memory · Hiperbaronic Research Lab*

[![Português (BR)](https://img.shields.io/badge/Idioma-Português%20(BR)-0f172a?style=flat-square)](./README.md)
[![English](https://img.shields.io/badge/Lang-English-1e293b?style=flat-square)](./README.en.md)
[![Relatório](https://img.shields.io/badge/Tipo-Relatório%20Técnico-111827?style=flat-square)](#1-visão-geral-mct-mct-hybrid-e-hpx)
[![Licença](https://img.shields.io/badge/Licença-Proprietária-111827?style=flat-square)](./LICENSE)

<br/>

[Visão Geral](#1-visão-geral-mct-mct-hybrid-e-hpx) · [Amadurecimento](#2-amadurecimento-progressivo-da-família-mct) · [Estudo 1:1 (31M)](#3-estudo-controlado-11-escala-31m) · [Avaliação 310M](#4-avaliação-em-escala-intermediária-310m--classe-350m) · [Limitações](#5-ressalvas-metodológicas-e-limitações-científicas) · [Roteiro & API](#6-roteiro-acesso-via-api--propriedade-intelectual)

</div>

---

<p align="center">
  <img src="./assets/pt/mct_64k_extrapolation_yarn.png" alt="Estudo 1:1 4K a 64K contra Transformer FA2 + YaRN/NTK" width="100%" />
</p>

---

## 1. Visão Geral: MCT, MCT Hybrid e HPX

### MCT — Memória Contínua Tropical (*Continuous Tropical Memory*)
Modelos baseados em atenção tradicional armazenam representações explícitas de cada token anterior no *KV-cache*, fazendo o consumo de memória crescer linearmente com o comprimento do contexto (`O(L)`) enquanto o custo de atenção cresce quadraticamente (`O(L²)`). Em sequências longas (`32K`, `64K`, `128K+`), esse padrão impõe restrições severas de VRAM e largura de banda de memória.

A **MCT (Memória Contínua Tropical / *Continuous Tropical Memory*)** é uma arquitetura neural recorrente contínua desenvolvida no **Hiperbaronic Research Lab** (laboratório independente de pesquisa em Inteligência Artificial conduzido por um único pesquisador) para operar com **estado de inferência estritamente constante (`O(1)`)**, independentemente do comprimento do contexto processado, mantendo estabilidade numérica em fluxos extensos e compatibilidade com aceleração nativa em GPUs (`ROCm/HIP`, `CUDA` e `Vulkan`).

### MCT Hybrid
O **MCT Hybrid** integra o núcleo de **Memória Contínua Tropical** a uma atenção local de janela limitada. A combinação busca preservar a precisão de curto alcance da atenção local aliada à persistência em estado fixo do núcleo MCT. Como ambos os componentes operam sob memória limitada e fixa, **o estado total na inferência permanece estritamente `O(1)`** para qualquer extensão de contexto.

### Otimizador HPX
O **HPX** é um otimizador proprietário desenvolvido no laboratório para assegurar estabilidade numérica (`0 NaNs` em pré-treino, SFT e RL) e eficiência de convergência em arquiteturas neurais contínuas, recorrentes e híbridas. Em experimentos internos controlados na classe `~350M` (`40` passos idênticos de SFT), o **HPX** alcançou menor perda de validação (`4.84 PPL` frente a `5.26–5.82 PPL` do `AdamW`) com menor esquecimento do modelo base. Para preservar rigor metodológico, o estudo controlado `1:1` (§3) aplicou o **HPX** de forma idêntica **tanto ao MCT Hybrid quanto ao Transformer FlashAttention-2**.

---

## 2. Amadurecimento Progressivo da Família MCT

O desenvolvimento da família **MCT** foi estruturado em ciclos sucessivos de engenharia, auditoria empírica e validação controlada antes de qualquer exposição pública em larga escala:

1. **Fase Exploratória (hardware de consumo e CPU):** validação inicial do princípio de memória contínua com estado constante `O(1)`, desenvolvimento de kernels nativos para GPU legada (`AMD RX 580`) e verificação de estabilidade numérica.
2. **Fase de Engenharia em Aceleradores de Data Center:** implementação de kernels fundidos em precisão reduzida (`BF16`), otimização de vazão de treinamento e eliminação de gargalos quadráticos em sequências longas.
3. **Fase de Validação Científica Controlada (estágio atual):**
   - Comparações estritamente pareadas (`1:1`), garantindo igualdade de tokens, ordem de dados, *seed* e otimizador entre arquiteturas concorrentes;
   - Avaliações determinísticas em splits completos de benchmarks públicos oficiais, sem dependência de julgamento subjetivo por outros modelos;
   - Validação em escala intermediária na **classe `~350M`** (`309.19M` parâmetros bilíngues PT/EN) e estudo controlado `1:1` em escala `10×` reduzida (`31M`) contra `Transformer FlashAttention-2`, incluindo métodos modernos de extensão de contexto (`YaRN` e `NTK-RoPE`);
   - Portabilidade comprovada de treinamento em `AMD Instinct MI300X` até inferência local nativa em `Vulkan FP16` numa `AMD Radeon RX 580` (`~114 tok/s`).

O modelo mais recente e mais bem avaliado seguirá esse ciclo de maturação até sua disponibilização inicial **via API em servidor dedicado**, etapa que antecederá a eventual liberação completa dos pesos.

---

## 3. Estudo Controlado `1:1` (Escala `31M`)

Como o modelo `310M` ainda não dispõe de um par `Transformer FA2 310M` treinado nos mesmos `7.69B` tokens, realizamos um **estudo controlado `1:1` em escala `10×` reduzida** (`32.1M` parâmetros, `768.93M` tokens) para isolar rigorosamente o fator arquitetural:

- **Paridade metodológica:** `MCT Hybrid = 32.097M` vs `Transformer FA2 (RoPE) = 32.130M` (diferença de `+0.10%`), treinados sobre exatamente os **mesmos `768.93M` tokens na mesma ordem**, sob a **mesma `seed=2026`**, o **mesmo otimizador `HPX`** e pipelines idênticos de SFT (2 fases) e RL (`60` passos).
- **Critério de seleção no RL:** ambos os modelos foram avaliados em seu respectivo melhor checkpoint de validação (`best.pt`) sob a mesma métrica composta dentro do orçamento de `60` passos (`MCT: step 60/60`; `FA2: step 40/60`).

### 3.1 Extrapolação Zero-Shot `4K → 64K` (Incluindo `NTK-RoPE` e `YaRN`)

Para assegurar comparação justa frente a técnicas modernas de extensão de contexto, o mesmo checkpoint `Transformer FA2` (Base e Pós-RL) foi avaliado também com **NTK-Aware RoPE (`s=16`)** e **YaRN (`s=16`, Peng et al., ICLR 2024)** em regime **zero-shot aquecido** (excluindo compilação inicial do cronômetro, sobre `65.536` tokens contínuos inéditos):

| Modelo / Configuração (`31M`, zero-shot aquecido) | 4K PPL | 8K PPL | 16K PPL | 32K PPL | 64K PPL | Estado `64K` | Tempo `64K` (`tok/s`) | VRAM Pico |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MCT Hybrid Base (Nativo `O(1)`)** | **3.96** | **70.73** | **16.72** | **9.02** | **18.19** | **3.4 MB** | **0.67s** (`97.7k`) | **0.986 GB** |
| Transformer FA2 Base (RoPE padrão) | 3.86 | 377.85 | 728.33 | 975.62 | 5437.71 | 384.0 MB | 1.00s (`65.5k`) | 1.900 GB |
| Transformer FA2 Base (+ NTK-RoPE `s=16`) | 9.62 | 152.60 | 73.88 | 33.57 | 283.92 | 384.0 MB | 1.00s (`65.4k`) | 2.275 GB |
| Transformer FA2 Base (+ YaRN `s=16`) | 4.86 | 113.02 | 24.56 | 13.89 | 23.33 | 384.0 MB | 1.00s (`65.4k`) | 2.275 GB |
| **MCT Hybrid Pós-RL (Nativo `O(1)`)** | **4.19** | **75.80** | **18.20** | **9.54** | **20.04** | **3.4 MB** | **0.57s** (`114.6k`) | **1.360 GB** |
| Transformer FA2 Pós-RL (RoPE padrão) | 4.09 | 410.25 | 932.79 | 1074.13 | 4783.48 | 384.0 MB | 1.01s (`65.1k`) | 2.276 GB |
| Transformer FA2 Pós-RL (+ NTK-RoPE `s=16`) | 10.61 | 166.41 | 79.22 | 40.01 | 307.31 | 384.0 MB | 1.01s (`64.9k`) | 2.277 GB |
| Transformer FA2 Pós-RL (+ YaRN `s=16`) | 5.53 | 127.61 | 27.90 | 16.09 | 25.91 | 384.0 MB | 1.01s (`64.9k`) | 2.277 GB |

<sub>O perfil não-monotônico `4K → 8K → 32K → 64K` decorre da variação de dificuldade por documento em cada fatia isolada de `2.048` tokens do fluxo contínuo de avaliação, apresentando a mesma assinatura nas escalas `31M` e `310M`.</sub>

**Análise do bloco `64K`:** o `YaRN` zero-shot eliminou o colapso do `FA2` (`5.438 → 23.33` PPL Base; `4.783 → 25.91` Pós-RL), mas introduziu penalidade na janela nativa de `4K` (`3.86 → 4.86`) e permaneceu acima da perplexidade do **MCT Hybrid** em todos os pontos medidos. Em recursos em `64K`, a diferença estrutural permanece inalterada independentemente do método de extensão de RoPE: **`3.4 MB` vs `384 MB` (`113×` menos estado)**, **`1.5×–1.8×` maior vazão** e **`1.7×–2.3×` menor pico de VRAM**.

### 3.2 Benchmarks Públicos Completos em `31M` (`17` Suítes Oficiais, Base e Pós-RL)

<p align="center">
  <img src="./assets/pt/mct_31m_1to1_benchmarks.png" alt="Estudo Controlado 1:1 (31M)" width="96%" />
</p>

| Frente / Benchmark (`31M`, `1:1`) | n | MCT Hybrid 31M | Transformer FA2 31M | Análise Comparativa |
|---|---:|---:|---:|---|
| Vazão de treinamento (`4K`, MI300X) | — | `414.1k tok/s` | **`459.8k tok/s`** | FA2 `~10%` mais rápido em `4K` |
| Validação Pré-Treino CE / PPL `4K` Inédito | — | `2.898` / `16.23` | **`2.886` / `15.88`** | FA2 `~0.4%–2.2%` menor PPL em `4K` |
| Validação SFT CE (`PPL`) | — | `2.459` (`11.74`) | **`2.457` (`11.72`)** | Empate técnico (`0.002` nat) |
| **Base Core-5 Avg** *(HS, PIQA, ARC-E/C, WG)* | 16.695 | **38.50%** | 37.71% | MCT `+0.79 pp` |
| **Base EN-8 Avg** *(BoolQ norm: `62.08` vs `62.17%`)* | 26.118 | 39.91% | **40.61%** | FA2 `+0.70 pp` *(impactado por BoolQ raw)* |
| **Pós-RL Core-5 Avg** | 16.695 | 37.75% | **38.05%** | Empate técnico (FA2 `+0.30 pp`) |
| **Pós-RL SciQ** | 1.000 | **63.20%** | 61.40% | MCT `+1.80 pp` |
| **Pós-RL Belebele PT** | 900 | 27.11% | **29.33%** | FA2 `+2.22 pp` |
| **MMLU 0-shot** *(Pós-RL)* | 14.042 | 23.13% | 23.32% | Piso aleatório (`< 25%`) |
| **MMLU 5-shot** *(Pós-RL)* | 14.042 | 25.33% | **26.85%** | **FA2 `+1.52 pp`** *(melhor few-shot)* |
| **TruthfulQA MC1 / MC2** *(Pós-RL)* | 817 | **27.05% / 45.14%** | 25.58% / 42.45% | **MCT `+1.47 / +2.69 pp`** |
| **IFEval Prompt Strict / Loose** *(Pós-RL)* | 541 | **11.09% / 12.94%** | 9.61% / 10.35% | **MCT `+1.48 / +2.59 pp`** |
| **IFEval Inst Strict / Loose** *(Pós-RL)* | 834 | **20.74% / 23.26%** | 19.18% / 21.70% | **MCT `+1.56 / +1.56 pp`** |
| **GSM8K Strict / Flex** *(Pós-RL)* | 1.319 | 0.23% / 1.44% | 0.30% / 1.52% | Piso da escala `31M` |
| **HumanEval / MBPP `pass@1`** *(Pós-RL)* | 164 / 257 | `0.00%` / `0.00%` | `0.00%` / `0.00%` | Piso da escala `31M` |
| **ENEM PT / ASSIN2 F1** *(Pós-RL)* | 393 / 2.448 | `21.88%` / `33.33%` | `21.37%` / `35.46%` | Piso / colapso de classe em ambos |

### 3.3 Ablação Mecanística de Fronteira de Turno (`<|eot|>`) e Repetições (`31M`)

Em validação local dedicada (`48` conversas inéditas do conjunto de validação, `63` fronteiras reais de turno, `32` gerações *greedy* e sondas controladas de repetição):

- **Calibração de `<|eot|>` e repetição:** o `Transformer FA2` obteve **maior F1 na fronteira de turno** (`58.0%` vs `54.3%` no SFT; `54.7%` vs `52.4%` no RL) e **menor incidência de loops** nas `32` gerações *greedy* (`31.2%` vs `37.5%` no RL). A taxa mais elevada de encerramento `<|eot|>` do MCT no `IFEval` (`64.9%` vs `61.9%`) e nos rollouts de RL decorreu de maior *recall* (`85.7%` vs `74.6%`) acompanhado de menor precisão (`37.8%` vs `43.1%`), compatível com um deslocamento mais amplo de política durante o RL (`KL = 0.0153` vs `0.0087`).
- **Divisão funcional causal no MCT Hybrid (`31M` Pós-RL):** suprimir o **Núcleo Contínuo MCT** colapsou o modelo (`ΔCE +8.52`, `EOT F1 = 0.0%`); suprimir a **Atenção Local Limitada** derrubou o *recall* de parada (`85.7% → 15.9%`); e suprimir a **Via Auxiliar de Estado** quase dobrou paradas falsas prematuras (`89 → 163`), evidenciando papéis funcionais distintos e complementares.

---

## 4. Avaliação em Escala Intermediária (`310M` / Classe `~350M`)

O modelo de referência atual da família possui **`309.19M` parâmetros exatos** (enquadrado na classe **`~310M–350M`**, vocabulário BPE bilíngue de `32.768` tokens com embeddings compartilhados).

### 4.1 Configuração de Treinamento e Eficiência

| Atributo | Valor Medido |
|---|---|
| Arquitetura | **MCT Hybrid** (estado de inferência estritamente `O(1)`) |
| Parâmetros exatos | **`309.19M`** *(classe `~350M`, bilíngue 50% EN / 50% PT)* |
| Estado de inferência por usuário | **`13.3 MB` constantes (`O(1)`)** — independente do contexto |
| Corpus de pré-treino | **`7.69B` tokens** (`~3.85B` EN + `~3.85B` PT, `1.00` época) |
| Estabilidade numérica | **`0 NaNs`** em pré-treino, SFT, RL e streaming `64K` |
| Treinamento (`1× AMD MI300X`) | `77.3k tok/s` médio (pico `~86k tok/s`) |
| Perplexidade `4K` (Validação / Teste Inédito) | `Val PPL = 8.48` · `Teste PPL = 7.77` |
| Inferência local (`AMD RX 580`, Vulkan FP16) | `~114 tok/s` nativos em GPU de `8 GB` |

### 4.2 Suíte Pública Oficial (`17` Benchmarks, `~47.000` Avaliações Determinísticas)

Todos os resultados correspondem a **100% dos splits oficiais** (carregados diretamente via Parquet do Hugging Face), utilizando pontuação exata de *log-likelihood* no padrão `lm-eval` e verificadores determinísticos oficiais (`25/25` regras do `google/IFEval` strict/loose e execução em sandbox Python isolada para `HumanEval` e `MBPP`).

<p align="center">
  <img src="./assets/pt/mct_310m_overview.png" alt="MCT Hybrid 310M Alignment Tax e Ablação Causal" width="100%" />
</p>

#### Tabela 4A — Preservação Pós-Treino / Alignment Tax (`27.018` itens oficiais)

| Benchmark (Split Oficial) | n | Base | Pós-SFT | Pós-RL |
|---|---:|---:|---:|---:|
| HellaSwag (`acc_norm`) | 10.042 | 33.91% | 34.33% | **34.45%** |
| PIQA (`acc_norm`) | 1.838 | 61.64% | **62.02%** | 61.97% |
| ARC-Easy (`acc_norm`) | 2.376 | **43.39%** | 42.76% | 42.63% |
| ARC-Challenge (`acc_norm`) | 1.172 | 25.60% | 26.19% | **26.37%** |
| WinoGrande XL (`acc_raw`) | 1.267 | 49.72% | 50.43% | **50.75%** |
| BoolQ (`acc_raw`) | 3.270 | **61.68%** | 60.70% | 60.15% |
| SciQ (`acc_raw`) | 1.000 | 75.30% | 76.80% | **76.90%** |
| LAMBADA OpenAI (`acc_exact` / PPL) | 5.153 | 32.12% (`44.86`) | **35.16% (`37.12`)** | 34.15% (`39.52`) |
| Belebele PT-BR (`acc_norm`) | 900 | 30.56% | **31.33%** | 30.78% |
| **Média Core-5** *(HS, PIQA, ARC-E/C, WG)* | **16.695** | **42.85%** | **43.15%** | **43.23%** |
| **Média EN-8** *(todos EN)* | **26.118** | **47.92%** | **48.55%** | **48.42%** |
| PPL `4K` Inédito | — | **7.77** | 8.29 | 8.27 |
| Streaming `64K` PPL (`13.3 MB`, `0 NaNs`) | — | **9.16** | 10.28 | 10.29 |

#### Tabela 4B — Benchmarks Públicos Instruct, Conhecimento, Código e PT-BR (`Pós-SFT` vs `Pós-RL`)

| Benchmark (Split Oficial) | n | Pós-SFT | Pós-RL | Variação (`RL − SFT`) |
|---|---:|---:|---:|---:|
| MMLU (0-shot) | 14.042 | **25.79%** | 25.70% | -0.09 pp |
| MMLU (5-shot) | 14.042 | **24.57%** | 24.56% | -0.01 pp |
| TruthfulQA (MC1 / MC2) | 817 | 24.97% / 40.68% | **24.97% / 41.10%** | +0.42 pp (MC2) |
| IFEval Prompt Strict / Loose | 541 | **17.01% / 19.78%** | 16.45% / 18.67% | -0.56 pp (strict) |
| IFEval Inst Strict / Loose | 834 | **29.62% / 32.01%** | 28.30% / 30.70% | -1.32 pp (strict) |
| IFEval Encerramento Limpo (`<\|eot\|>`) | 541 | 49.2% | **72.6%** | **+23.4 pp** |
| GSM8K (Strict / Flexível) | 1.319 | **0.08% / 1.74%** | 0.00% / 1.59% | -0.15 pp (flex) |
| HumanEval (`pass@1` / sintaxe) | 164 | **3.05% (5/164) / 75.6%** | 0.61% (1/164) / 38.4% | **-2.44 pp** |
| MBPP Sanitized (`pass@1` / sintaxe) | 257 | 5.45% (14/257) / 90.7% | **7.00% (18/257) / 99.2%** | **+1.55 pp** |
| ENEM 2022–2024 PT-BR | 393 | **22.14%** | 21.37% | -0.77 pp |
| ASSIN2 RTE PT-BR (Acc / Macro-F1) | 2.448 | **59.72% / 59.30%** | 58.05% / 54.88% | **-4.42 pp (F1)** |

**Análise técnica dos resultados na classe `~350M`:**
- **Preservação de capacidade base:** o pós-treino manteve estabilidade sem degradação nas métricas fundamentais (`Core-5: 42.85% → 43.15% → 43.23%`; `EN-8: 47.92% → 48.55% / 48.42%`).
- **Trade-offs do RL:** em avaliação interna dedicada de memória contextual (`512..6K`), o RL elevou a acurácia de `23.44% → 42.19%` (`+18.75 pp`, com `6K` avançando de `13.3% → 26.7%`), elevou `MBPP` (`5.45% → 7.00%`, `99.2%` sintaxe válida), `TruthfulQA MC2` (`41.10%`) e taxa de encerramento limpo no `IFEval` (`49.2% → 72.6%`). Em contrapartida, o viés conservador/conciso do RL reduziu o desempenho em `ASSIN2` (`F1 -4.42 pp`), `HumanEval` (`3.05% → 0.61%`) e `-0.56 pp` no `IFEval`.
- **Evidência causal por ablação:** ao suprimir individualmente cada via funcional sem alterar pesos, a desativação do **Núcleo Contínuo MCT** colapsou o modelo (`ΔCE +7.03` no Base e **`+7.55`** no Pós-SFT, elevando a PPL de `7.87 → 14.967`), um impacto aproximadamente `3×` superior à desativação da atenção local limitada (`ΔCE +2.48`) e `7×` superior à via auxiliar de estado (`ΔCE +1.05`).

### 4.3 Projeção de Escalabilidade da Memória de Estado (`310M → 70B`)

<p align="center">
  <img src="./assets/pt/mct_state_scaling_70b.png" alt="Escalabilidade da Memória de Estado 310M a 70B" width="96%" />
</p>

| Escala | Estado Fixo MCT Hybrid (`O(1)`) | KV-Cache FA2 @ `32K` | KV-Cache FA2 @ `128K` | Cruzamento Teórico `T*` |
|---|---:|---:|---:|---:|
| `310M` *(classe `~350M`)* | **12.9 MB** *(13.3 MB medidos)* | 768 MB (`60×`) | 3.00 GiB (`238×`) | `~552` tokens |
| `1B` | **51.5 MB** | 1.53 GiB (`30×`) | 6.12 GiB (`122×`) | `~1.076` tokens |
| `7B` | **135 MB** | 4.00 GiB (`30×`) | 16.00 GiB (`121×`) | `~1.080` tokens |
| `70B` *(GQA 8:1)* | **355 MB** | 10.00 GiB (`29×`) | 40.00 GiB (`115×`) | `~1.136` tokens |

Como tanto o estado fixo do MCT Hybrid quanto o *KV-cache* por token de um Transformer escalam proporcionalmente à profundidade e largura do modelo, o ponto de cruzamento `T*` permanece praticamente invariante de `1B` a `70B` (`~1.080–1.140` tokens; com alocação dinâmica até o limite da janela local, situa-se em `~80–120` tokens).

---

## 5. Ressalvas Metodológicas e Limitações Científicas

Uma interpretação rigorosa dos resultados apresentados exige considerar sete limitações explícitas:

1. **Escala do estudo controlado `1:1` (`31M`):** a literatura de *scaling laws* demonstra que curvas de arquiteturas distintas podem cruzar entre `~30M` e `1B–7B`. A paridade observada em `31M` (em linha com testes anteriores em `42.7M` com `3` seeds) valida a arquitetura nesse regime, mas **não estabelece prova definitiva** para escalas `≥ 1B`.
2. **Ausência de `Transformer FA2 310M` pareado:** o modelo `310M` (`7.69B` tokens) comprova estabilidade de escala `10×` sobre o `31M`, mas ainda não possui contraparte `FA2 310M` treinada sobre exatamente os mesmos `7.69B` tokens.
3. **Piso de tarefas emergentes nas escalas atuais:** em `31M`, `GSM8K`, `HumanEval pass@1`, `MBPP pass@1`, `Needle`, `MMLU 0-shot`, `ENEM` e `ASSIN2` situam-se no piso em ambas as arquiteturas. Na classe `~350M` (`7.69B` tokens bilíngues), `MMLU`, `ENEM` e `GSM8K` também permanecem limitados pelo volume de pré-treino.
4. **Perplexidade estável em `64K` ≠ recuperação literal em `64K`:** manter perplexidade estável sem `NaNs` em `64K` confirma estabilidade do estado contínuo, porém não implica recuperação exata de fatos arbitrários em longas distâncias (*Needle-in-a-Haystack*). Em `31M`, ambos os modelos pontuaram `0/24` em `Needle 4K/16K/32K`; no `310M` pós-RL, a acurácia interna de memória em `6K` alcançou `26.7%`.
5. **Avaliação zero-shot do `YaRN`:** tanto o `MCT Hybrid` quanto o `FA2 + YaRN` foram avaliados em extrapolação zero-shot a partir de treinamento em `4K`. Fine-tuning específico em `64K` aprimoraria a perplexidade do `FA2 + YaRN`, mantendo inalterada sua complexidade de memória `O(L)` (`384 MB` vs `3.4 MB`) e latência crescente.
6. **Variância de `n=1` seed em `31M` e desempenho *few-shot* do FA2:** margens individuais reduzidas (`< 1.5 pp`) em `n=1` comportam ruído estatístico. O sinal mais consistente favorável à atenção global no bloco Instruct `31M` ocorreu em `MMLU 5-shot` (`FA2 +1.52 pp` em `14.042` questões).
7. **Vazão de treinamento em janela curta (`4K`):** em `4K`, o `MCT Hybrid` treinou `~10%` mais devagar que o `FA2` (`414k` vs `460k tok/s`). A vantagem de velocidade do `MCT Hybrid` manifesta-se em contextos longos (`1.5×–1.8×` maior vazão em `64K` aquecido).

---

## 6. Roteiro, Acesso via API & Propriedade Intelectual

- **Validação controlada em escala maior (`1B–3B` / `100B+` tokens):** conduzir comparação `1:1` contra `Transformer FA2 + YaRN` em regime com capacidades emergentes, *in-context learning* e recuperação exata em `32K–128K`.
- **Aprimoramento do pós-treino (RL):** calibrar a relação precisão/recall em fronteiras de turno e eliminar regressões por abstenção excessiva (`ASSIN2`, `HumanEval`).
- **Acesso via API em servidor → liberação completa:** seguindo o amadurecimento progressivo da família, **o modelo mais recente e mais bem avaliado da família MCT será disponibilizado inicialmente por meio de API em servidor dedicado**, evoluindo progressivamente até a eventual liberação completa de pesos e runtimes de inferência (`ROCm`, `CUDA` e `Vulkan`).
- **Propriedade intelectual:** equações internas, detalhes de composição estrutural, parametrizações e mecanismos internos do núcleo **MCT**, do **MCT Hybrid** e do otimizador **HPX** permanecem proprietários durante o ciclo de pesquisa e desenvolvimento.

---

<div align="center">

<sub>
<strong>Hiperbaronic Research Lab</strong> · <a href="https://github.com/mercury063">Mateus Floro (@mercury063)</a> · <a href="mailto:hiperbaronic@deepbass.live">hiperbaronic@deepbass.live</a> · Proprietária — Todos os Direitos Reservados (<a href="./LICENSE">LICENSE</a>)
</sub>

</div>
