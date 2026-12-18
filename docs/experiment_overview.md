# Visão Geral do Experimento — FakeRecogna 2.0

Este documento resume, em alto nível, o que cada bloco do experimento faz e
onde ele vive no projeto.

## Pergunta de pesquisa

Quanto do desempenho que classificadores de texto alcançam no corpus
**FakeRecogna 2.0** (*fake news* em português brasileiro) decorre da
capacidade de distinguir notícias falsas de verdadeiras, e quanto decorre de
regularidades do próprio corpus. O trabalho responde em três eixos:
desempenho em distribuição, avaliação entre corpora (FakeRecogna 2.0 e
Fake.Br Corpus, nos dois sentidos) e experimentos que removem uma
regularidade do corpus por vez.

## Pipeline experimental (em ordem)

| Etapa | O que faz                                                  | Onde está no projeto                                     |
|------:|-------------------------------------------------------------|----------------------------------------------------------|
| 1     | Setup determinístico (seeds, logging, dirs)                | `src/fakerecogna2/{config,utils}`                        |
| 2     | Carregamento + mapeamento determinístico de colunas        | `src/fakerecogna2/data/loading.py`                       |
| 3     | Integridade: dedup, fonte, comprimento, temporal           | `src/fakerecogna2/data/integrity_checks.py`              |
| 4     | EDA lexical: log-odds (Monroe), Chi-square TF-IDF          | `src/fakerecogna2/statistics/log_odds.py`                |
| 5     | Pré-processamento textual                                  | `src/fakerecogna2/preprocessing/text_cleaning.py`        |
| 6     | Splits estratificados (train/val/test)                     | `src/fakerecogna2/data/splits.py`                        |
| 7     | Embeddings BERTimbau (token-level)                         | `src/fakerecogna2/features/embeddings.py`                |
| 8     | Baselines (LinearSVC, LogReg, MLP)                         | `src/fakerecogna2/models/baselines.py`                   |
| 9     | Deep models (CNN, LSTM, ConvLSTM) × 3 seeds → IC           | `src/fakerecogna2/models/{neural_models,training}.py`    |
| 10    | Ensembles (média e ponderado)                              | `src/fakerecogna2/models/ensembles.py`                   |
| 11    | BERTimbau fine-tuned (end-to-end)                          | `src/fakerecogna2/models/bertimbau_finetune.py`          |
| 12    | Abstrativa vs Extrativa                                    | `src/fakerecogna2/models/ensembles.py`                   |
| 13    | Bootstrap CI, McNemar+Holm, calibração (ECE/Brier), 5-CV   | `src/fakerecogna2/evaluation/{bootstrap,calibration,cross_validation}.py` + `statistics/significance_tests.py` |
| 14    | Stress tests: fonte, temporal (o mascaramento de nomes é o experimento do script 29) | `src/fakerecogna2/evaluation/stress_tests.py`            |
| 15    | LIME + erros por comprimento/fonte                         | `src/fakerecogna2/explainability/lime_explainer.py`, `evaluation/error_analysis.py` |
| 16    | Tabela consolidada + gráfico final                         | `src/fakerecogna2/reports/consolidated.py`, `evaluation/plots.py` |
| 17    | Cross-dataset OOD (FakeRecogna → Fake.br)                  | `src/fakerecogna2/evaluation/cross_dataset.py`           |
| 18    | XAI gradiente: Integrated Gradients + Attention Rollout    | `src/fakerecogna2/explainability/{integrated_gradients,attention_rollout,comparison}.py` |
| 19    | Robustez adversarial (perturbações + back-translation)     | `src/fakerecogna2/adversarial/{perturbations,back_translation,runner}.py` |
| 20    | PLMs maiores (BERTimbau-large, XLM-R, mDeBERTa)            | `src/fakerecogna2/models/plm_finetune.py`                |
| 21    | Equalização por sumarização extrativa (classe-alvo corrigida em ago/2026) | `src/fakerecogna2/preprocessing/paraphrasing.py`         |
| 22    | Métricas de deployment (latência, disco, Pareto)           | `src/fakerecogna2/deployment/benchmarks.py`              |
| 23    | Relatório consolidado (Markdown + JSON)                    | `src/fakerecogna2/reports/consolidated.py`               |
| Ablações | Pré-proc, max_len, learning curve, faixa de comprimento, equalizador linguístico, estabilidade XAI, disk size | `src/fakerecogna2/evaluation/ablations.py`, `preprocessing/equalizer.py`, `explainability/stability.py` |

Essas etapas são as de `scripts/run_all.py`. Os experimentos da versão de
defesa estão em scripts próprios, listados abaixo. Os valores de desempenho da
dissertação são médias de cinco execuções desses scripts, com as sementes de
treinamento 42, 7, 2024, 123 e 999 e a mesma partição dos dados.

## Experimentos da versão de defesa (scripts 16 a 32)

| Script | O que faz |
|-------:|-----------|
| 16 | Sondas de atalho: regressões logísticas que recebem só o número de palavras, só palavras associadas a cada classe ou só metadados |
| 17 | Avaliação do Fake.Br Corpus para o FakeRecogna 2.0 (sentido inverso) |
| 18 | *Ensemble* de três redes do FakeRecogna 2.0 para o Fake.Br Corpus e na Extrativa inteira |
| 19 | Congelamento dos insumos em `outputs/freeze/`: posições das partições, impressão digital de cada texto, versões do ambiente, revisão do corpus |
| 20 | BERTimbau ajustado com sementes independentes (42 e 7, por padrão) e avaliação do FakeRecogna 2.0 para o Fake.Br Corpus; grava os pesos em `outputs/models/` |
| 21 | Concordância entre LIME, Integrated Gradients e Attention Rollout (coeficiente de Jaccard entre as listas de vinte palavras) |
| 22 | Auditoria de sobreposição entre as versões Abstrativa e Extrativa; classe por ano no corpus inteiro |
| 23 | Janela temporal (notícias de 2020 e 2021) e amostra de controle, nas versões desbalanceada e balanceada |
| 24 | Mascaramento das pistas temporais (sensibilidade e retreino) |
| 25 | Resumo das duas classes: as notícias falsas também passam por resumo automático (TextRank) |
| 26 | Notícias que mudam de classificação com o mascaramento das pistas temporais e contexto das palavras apontadas pelo LIME |
| 27 | Classificadores principais na Extrativa, separada pelo conjunto da partição principal em que está a notícia correspondente |
| 28 | Amostras dos dois corpora (Apêndice C da dissertação) |
| 29 | Mascaramento dos nomes de pessoas, organizações e locais (spaCy), com sensibilidade e retreino |
| 30 | *Ensemble* CNN+LSTM e regressão logística do FakeRecogna 2.0 para o Fake.Br Corpus, com calibração |
| 31 | Contagem anual de publicações sobre *fake news* em português (OpenAlex e outras bases) |
| 32 | Figuras da dissertação |

## Cinco execuções e conferências (scripts 33 a 41)

Os scripts 17, 20, 21, 23, 24, 25, 27, 29, 30, 33, 37 e 39 aceitam
`--train-seed S`, que muda só a semente do treinamento. A partição continua a
da semente 42. As saídas de cada semente vão para
`outputs/metrics/<run-root>/seed_S/`, com as predições por notícia e um
manifesto por script.

| Script | O que faz |
|-------:|-----------|
| 33 | Desempenho em distribuição dos dezessete classificadores, por semente |
| 34 | Agregação das cinco execuções: média, desvio-padrão, intervalos de confiança, teste *t* pareado e teste de McNemar por execução, com correção de Holm, e conferências |
| 35 | Validação cruzada da regressão logística e do BERTimbau ajustado nas mesmas cinco divisões |
| 36 | Seis conferências em CPU: regressão logística treinada no Fake.Br Corpus, calibração e pares de notícias no Fake.Br Corpus, notícias com a mesma URL de origem, sonda do ano como categoria, janela temporal em 50 sorteios e sentido inverso com mais épocas |
| 37 | Remoção conjunta (resumo, pistas temporais e nomes no mesmo texto) e comprimento igualado, com sensibilidade e retreino |
| 38 | Sondas de atalho no Fake.Br Corpus |
| 39 | BERTimbau ajustado com o texto sem o pré-processamento |
| 40 | Explicabilidade com cem notícias: lista das notícias, agregação da concordância entre os métodos e do teste de retirada das palavras apontadas, e comparação com duas listas sorteadas |
| 41 | Desempenho por ano de publicação e por fonte nas cinco execuções |

As cadeias `run_cinco_execucoes.ps1` e `run_grupo3.ps1` rodam os scripts
semente por semente, com um registro por etapa, e podem ser retomadas.

## Métricas usadas

- **Classificação**: accuracy, precision/recall/F1 macro, ROC-AUC
- **Calibração**: ECE, Brier score, reliability diagram
- **Significância**: McNemar pairwise + correção Holm, em cada execução;
  teste *t* pareado entre as cinco execuções
- **Variação entre execuções**: desvio-padrão do F1 macro nas cinco execuções
  e intervalo de confiança de 95% das diferenças pela distribuição *t*
- **Robustez**: bootstrap CI (1000+ iterações), 5-fold CV sem leakage
- **XAI**: top-k LIME, Integrated Gradients, Attention Rollout, Jaccard de
  estabilidade
- **Deployment**: latência média/p95 com warmup, tamanho em disco, fronteira
  de Pareto F1 × latência

## Reprodutibilidade

- Seed determinística: `42` (constante `SEED` em
  `src/fakerecogna2/config.py`).
- Seeds para IC: `[42, 7, 2024]` (`SEEDS_MULTI`).
- Cinco execuções com as sementes de treinamento 42, 7, 2024, 123 e 999
  (`--train-seed`); a semente da partição é sempre 42.
- `cudnn.deterministic = True` (custo de performance assumido).
- Splits estratificados fixos sobre `text_proc` (texto preprocessado).
- Hiperparâmetros congelados em `configs/config.yaml`.
- Insumos e resultados da versão de defesa congelados em `outputs/freeze/`
  (`banca_2026-09/`, `metrics/` e as cinco pastas `cinco_execucoes_2026-12*`),
  com as somas SHA-256 dos arquivos e as predições por notícia.

## Datasets

- **FakeRecogna 2.0** — carregado do Hugging Face Hub
  (`recogna-nlp/fakerecogna2-abstrativa` e `recogna-nlp/fakerecogna2-extrativa`).
- **Fake.Br Corpus** — usado na avaliação entre corpora; espera-se cópia local
  em `data/external/Fake.br-Corpus-master` (configurável em
  `configs/config.yaml`). Download:
  https://github.com/roneysco/Fake.br-Corpus

## Modelos

| Categoria        | Modelos                                                                  |
|------------------|--------------------------------------------------------------------------|
| Baselines        | LinearSVC, LogisticRegression, MLPClassifier (sobre TF-IDF e BERT[CLS])  |
| Deep             | CNN, BiLSTM, ConvLSTM sobre embeddings BERTimbau token-level             |
| Ensembles        | Média simples e ponderado (otimizado no validation)                      |
| BERTimbau FT     | `neuralmind/bert-base-portuguese-cased` fine-tuned                       |
| PLMs maiores     | BERTimbau-large, XLM-RoBERTa-base, mDeBERTa-v3-base                      |
| Back-translation | Helsinki-NLP/opus-mt (PT↔EN)                                             |

## Mudanças de código de agosto de 2026

- **Alinhamento de rótulos entre corpora fixado de antemão** (convenção
  0 = verdadeira, 1 = falsa em todo o caminho da avaliação entre corpora); a
  verificação de polaridade apenas alerta erro de configuração, sem alterar
  predições (`evaluation/cross_dataset.py`).
- **Isolamento do codificador**: `train_bertimbau_finetune` copia o BERTimbau
  antes do ajuste, e as avaliações posteriores não reutilizam um codificador
  alterado.
- **Sementes independentes**: a semente é aplicada antes da criação de cada
  rede, e a ordem das notícias é sorteada no ajuste dos modelos de linguagem.

## Números da versão de defesa

Os arquivos de origem estão em `outputs/freeze/`; o documento
`docs/origem_dos_resultados.md` indica o arquivo de cada tabela, figura e
número da dissertação.

- **Em distribuição** (teste principal, 10.471 notícias; média de cinco
  execuções): F1 macro de 0,962 no BERTimbau ajustado, 0,962 no *ensemble*
  CNN+LSTM e 0,932 na regressão logística sobre TF-IDF.
- **Entre corpora** (F1 macro; média de cinco execuções): do FakeRecogna 2.0
  para o Fake.Br Corpus, 0,680 na regressão logística, 0,702 no *ensemble*
  CNN+LSTM e 0,684 no BERTimbau ajustado (quedas de 25,2, 25,8 e 27,8
  pontos); do Fake.Br Corpus para o FakeRecogna 2.0, 0,716 na regressão
  logística, 0,697 no *ensemble* CNN+LSTM e 0,683 no BERTimbau ajustado
  (quedas de 20,9, 23,6 e 24,4 pontos).
- **Sondas de atalho**: a sonda que recebe só a categoria da notícia alcança
  F1 macro de 0,961, contra 0,962 do *ensemble* CNN+LSTM.
- **Experimentos de remoção** (diferença média das cinco execuções): na janela
  temporal, só a regressão logística passa de meio ponto (2,2 pontos; 0,7 na
  janela balanceada). Com a alteração só no teste, passam de meio ponto o
  mascaramento dos nomes, a remoção conjunta e o comprimento igualado, nos
  três classificadores (de 0,7 a 12,9 pontos). Com retreino, passam de meio
  ponto o comprimento igualado, nos três classificadores (de 2,1 a 2,8
  pontos), e a remoção conjunta no *ensemble* CNN+LSTM (0,54 ponto).
