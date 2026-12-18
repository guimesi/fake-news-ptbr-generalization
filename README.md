# Detecção de fake news em português brasileiro: generalização, atalhos e robustez

Artefato de reprodutibilidade da dissertação de mestrado do autor (versão de
defesa, Centro Universitário FEI) sobre detecção de fake news em português
brasileiro com o dataset
[FakeRecogna 2.0](https://huggingface.co/datasets/recogna-nlp/fakerecogna2-abstrativa).
Parte dos resultados foi publicada nos **anais do ENIAC 2026** (Silva & Bianchi,
2026, p. 503-514). O repositório implementa, de ponta a ponta, o
protocolo experimental completo: carregamento e auditoria de dados,
pré-processamento, extração de features, treinamento de 17 configurações de
modelo, avaliação estatística robusta, explicabilidade (XAI), robustez a
perturbações, avaliação cross-dataset, experimentos que removem uma
regularidade do corpus por vez e, como eixo auxiliar, métricas de
custo computacional (latência e memória), com geração automática de tabelas,
figuras e relatório consolidado.

Os valores de desempenho da dissertação são médias de cinco execuções, com
sementes de treinamento diferentes e a mesma partição dos dados. As predições
de cada execução para cada notícia estão em `outputs/freeze/`.

Este README é o guia principal para entender, instalar, executar e auditar o
experimento.

## Sumário

1. [Objetivo científico](#1-objetivo-científico)
2. [Relação com o mestrado e o artigo](#2-relação-com-o-mestrado-e-o-artigo)
3. [A tarefa de classificação](#3-a-tarefa-de-classificação)
4. [Dados utilizados](#4-dados-utilizados)
5. [Estrutura do repositório](#5-estrutura-do-repositório)
6. [Principais scripts e o notebook](#6-principais-scripts-e-o-notebook)
7. [Instalação do ambiente](#7-instalação-do-ambiente)
8. [Dependências principais](#8-dependências-principais)
9. [Ordem recomendada de execução](#9-ordem-recomendada-de-execução)
10. [Como reproduzir os experimentos](#10-como-reproduzir-os-experimentos)
11. [Onde encontrar os resultados e o que cada artefato significa](#11-onde-encontrar-os-resultados-e-o-que-cada-artefato-significa)
12. [Protocolo experimental (seeds, splits, hiperparâmetros)](#12-protocolo-experimental-seeds-splits-hiperparâmetros)
13. [Checklist de reprodutibilidade](#13-checklist-de-reprodutibilidade)
14. [Limitações e ameaças à validade](#14-limitações-e-ameaças-à-validade)
15. [Troubleshooting](#15-troubleshooting)
16. [Testes](#16-testes)
17. [Citação acadêmica](#17-citação-acadêmica)
18. [Licença e uso acadêmico](#18-licença-e-uso-acadêmico)
19. [Autoria e contato](#19-autoria-e-contato)

## 1. Objetivo científico

O objetivo é avaliar, de forma rigorosa e reprodutível, o desempenho e a
**generalização** de modelos de detecção de fake news em português brasileiro.
Mais do que reportar acurácia em um único split, o projeto investiga uma questão
central: até que ponto o alto desempenho dentro da distribuição (IID) reflete
aprendizado do fenômeno "desinformação" e não **atalhos** (shortcut learning),
ou seja, correlações espúrias com a fonte, o estilo ou o metatexto de
fact-checking presente nas notícias falsas.

Para isso, o experimento combina três frentes:

1. Medição cuidadosa do desempenho IID, com intervalos de confiança e testes de
   significância pareados, para 17 configurações de modelo, em cinco execuções
   com sementes de treinamento diferentes.
2. Generalização: avaliação entre corpora nos dois sentidos (FakeRecogna 2.0 e
   Fake.Br Corpus), splits por fonte, temporais e anti-viés (categoria por
   período) e perturbações adversariais.
3. Mecanismos: experimentos que removem uma regularidade do corpus por vez
   (janela temporal, resumo das duas classes, mascaramento das pistas temporais
   e dos nomes), mais a remoção conjunta e o comprimento igualado, sondas de
   atalho nos dois corpora, auditoria lexical, auditoria de sobreposição entre
   as versões Abstrativa e Extrativa, concordância entre três métodos de
   explicabilidade (LIME, Integrated Gradients, Attention Rollout) e teste de
   retirada das palavras que eles apontam.

## 2. Relação com o mestrado e o artigo

Este código é o artefato de reprodutibilidade da dissertação de mestrado do
autor (versão de defesa), que passou pela qualificação em 24 de setembro de
2026. Parte dos resultados foi publicada nos anais do ENIAC 2026, sobre lacunas
de generalização e aprendizado por atalho em detecção de fake news em português
brasileiro. O
repositório foi organizado para que um avaliador, parecerista ou pesquisador
externo consiga reproduzir todos os experimentos relatados, inspecionar as
decisões metodológicas e auditar os artefatos gerados.

Nota: os números da dissertação vêm dos arquivos de `outputs/freeze/`,
congelados em setembro, novembro e dezembro de 2026 (ver a seção 11). Os
valores de desempenho são médias das cinco execuções de dezembro. O documento
[`docs/origem_dos_resultados.md`](docs/origem_dos_resultados.md) indica o
arquivo de origem de cada tabela, figura e número. As
pastas `outputs/metrics/` e `outputs/figures/` não são versionadas: recebem as
saídas de quem rodar os scripts. As mudanças de código de agosto de 2026
(alinhamento de rótulos fixado de antemão na avaliação entre corpora,
isolamento do codificador do BERTimbau e sementes independentes) estão em
`docs/experiment_overview.md`, junto com os números principais.

## 3. A tarefa de classificação

Classificação binária de notícias em **fake** ou **real**. O FakeRecogna 2.0
usa rótulos inteiros nativos (card oficial: 0 para notícias reais e 1 para
notícias falsas). A função `encode_labels` aplica `LabelEncoder` sobre os
rótulos convertidos para string, o que preserva esses inteiros. Portanto:

- `real` = classe 0
- `fake` = classe 1

A classe de interesse do problema (a que se deseja detectar) é a `fake`
(classe 1).

As métricas principais são reportadas em macro (precision, recall e F1 macro,
mais accuracy), de modo a não favorecer a classe majoritária.

## 4. Dados utilizados

**Dataset principal: FakeRecogna 2.0 (variante abstrativa).**

- Origem: Hugging Face Hub, id `recogna-nlp/fakerecogna2-abstrativa` (template
  `recogna-nlp/fakerecogna2-{variant}` em `configs/config.yaml`). Baixado
  automaticamente na primeira execução.
- A variante `abstrativa` é usada como dataset principal; a `extrativa` entra
  na auditoria de sobreposição entre versões (scripts 22 e 27) e na ablação C.
- Carregamento (`src/fakerecogna2/data/loading.py`): concatena todos os splits
  do Hub, normaliza o schema para as colunas canônicas (`text`, `title`,
  `category`, `author`, `date`, `url`, `label`), deriva `source` a partir do
  domínio da URL e faz o parsing de datas no formato brasileiro (dia primeiro).
- Deduplicação em duas etapas: exata (hash SHA-1 do texto normalizado) e
  near-duplicate via MinHashLSH (`datasketch`), com shingles de 5 caracteres,
  `num_perm=128` e limiar de Jaccard 0.85.

**Dataset da avaliação entre corpora: Fake.Br Corpus (opcional).**

- Usado apenas na avaliação cross-dataset. Fonte:
  [github.com/roneysco/Fake.br-Corpus](https://github.com/roneysco/Fake.br-Corpus).
- Caminho local esperado: `data/external/Fake.br-Corpus-master`
  (chave `data.fakebr_local_path` em `configs/config.yaml`).
- Loader em `src/fakerecogna2/data/fakebr_loader.py`. Por padrão usa a versão
  `size_normalized_texts` (textos reais truncados ao tamanho da fake pareada,
  evitando viés de comprimento).

Os diretórios `data/raw`, `data/processed`, `data/interim` e `data/external` são
caches locais e estão no `.gitignore`. O repositório não distribui os corpora:
o FakeRecogna 2.0 é baixado do Hub e o Fake.Br Corpus precisa ser obtido à
parte. Alguns arquivos congelados trazem títulos e trechos curtos de notícias
(ver a seção 18).

## 5. Estrutura do repositório

```
.
├── README.md                       documentação principal (este arquivo)
├── CITATION.cff, LICENSE
├── pyproject.toml, requirements.txt, .gitignore, .gitattributes
├── configs/config.yaml             parâmetros centralizados (seeds, splits, hparams, paths)
├── configs/xai_targets_100.csv     lista fixa das cem notícias da explicabilidade
├── data/{raw,processed,interim}    caches locais de dados (gitignored)
│   └── external/                   datasets externos (Fake.br-Corpus)
├── docs/experiment_overview.md     visão geral do pipeline, dos experimentos e dos números
├── docs/origem_dos_resultados.md   arquivo de origem de cada tabela, figura e número da dissertação
├── notebooks/demo.ipynb            tour curto da API (cerca de 5 min, sem treino pesado)
├── outputs/
│   ├── freeze/                     insumos e resultados congelados (versionados; origem dos números da dissertação)
│   │   ├── banca_2026-09/          tabelas, respostas por notícia e figuras dos experimentos de setembro de 2026
│   │   ├── cinco_execucoes_2026-12/              cinco execuções por semente: tabelas, respostas por notícia, manifestos e agregação
│   │   ├── cinco_execucoes_2026-12_complementos/ conferências em CPU e sentido inverso com mais épocas
│   │   ├── cinco_execucoes_2026-12_grupo3/       texto sem o pré-processamento, remoção conjunta, comprimento igualado, cem notícias
│   │   ├── cinco_execucoes_2026-12_grupo3_referencia/  concordância esperada entre duas listas sorteadas
│   │   ├── cinco_execucoes_2026-12_ano_fonte/    desempenho por ano de publicação e por fonte
│   │   ├── metrics/                cópia das tabelas do run_all.py usadas na dissertação, com conferência SHA-256
│   │   └── logs/                   registros de execução de setembro de 2026
│   ├── metrics/                    saídas de execução (não versionadas)
│   ├── figures/                    figuras de execução (não versionadas)
│   ├── logs/                       logs locais de execução (não versionados)
│   ├── models/                     pesos gravados pelo script 20 (não versionados)
│   ├── explanations/              reservado para artefatos de XAI
│   └── .cache/                     results.json e results_multiseed.json (PersistentDict)
├── scripts/                        42 executáveis numerados (00 a 41), run_all.py, 2 helpers e 3 cadeias (.ps1)
│   ├── 00_validate_environment.py  valida imports, GPU e modelo spaCy
│   ├── 01_prepare_data.py          carregamento, integridade, preprocessing, splits
│   ├── 02_preprocess_text.py       EDA lexical + embeddings BERTimbau + TF-IDF
│   ├── 03_train_baselines.py       6 baselines clássicos
│   ├── 04_train_deep_models.py     CNN/LSTM/ConvLSTM, ensembles e BERTimbau FT
│   ├── 05_evaluate_models.py       bootstrap, McNemar, calibração, CV
│   ├── 06_statistical_analysis.py  log-odds, Chi quadrado e McNemar
│   ├── 07_explainability.py        LIME, Integrated Gradients, Attention Rollout
│   ├── 08_cross_dataset.py         cross-dataset OOD (FakeRecogna para Fake.br)
│   ├── 09_adversarial_robustness.py  typos, deleção, swap, back-translation
│   ├── 10_plm_finetune.py          BERTimbau-large, XLM-R, mDeBERTa-v3
│   ├── 11_paraphrasing_equalizer.py  equalização por sumarização extrativa e remoção de metatexto
│   ├── 12_deployment_metrics.py    latência, VRAM, disco, fronteira de Pareto
│   ├── 13_ablations.py             ablações A, B, D, E e quartil curto
│   ├── 14_generate_report.py       relatório consolidado (Markdown + JSON)
│   ├── 15_xai_error_integration.py relatório standalone XAI versus erros
│   ├── 16_shortcut_probes.py       sondas de atalho (LogReg em comprimento/top-K/metadados)
│   ├── 17_cross_dataset_inverse.py cross-dataset inverso (Fake.br -> FakeRecogna), standalone
│   ├── 18_cross_dataset_direct_clean.py  cross-dataset direto do Ens3 com backbone intocado
│   ├── 19_freeze_artifacts.py      congela os insumos em outputs/freeze/
│   ├── 20_bert_ft_clean_multiseed.py  BERTimbau ajustado com sementes independentes; avaliação no Fake.Br Corpus
│   ├── 21_xai_triangulation.py     concordância entre LIME, Integrated Gradients e Attention Rollout
│   ├── 22_version_leakage_audit.py auditoria de sobreposição entre as versões Abstrativa e Extrativa
│   ├── 23_temporal_window.py       janela temporal (2020 e 2021) e amostra de controle
│   ├── 24_temporal_masking.py      mascaramento das pistas temporais
│   ├── 25_symmetric_summarization.py  resumo das duas classes (TextRank)
│   ├── 26_qualitative_examples.py  notícias que mudam com o mascaramento; contexto das palavras do LIME
│   ├── 27_extrativa_clean_eval.py  classificadores na Extrativa, por conjunto da notícia correspondente
│   ├── 28_corpus_samples.py        amostras dos dois corpora (Apêndice C da dissertação)
│   ├── 29_entity_masking.py        mascaramento dos nomes de pessoas, organizações e locais
│   ├── 30_direct_fakebr_ens2_baseline.py  ensemble CNN+LSTM e regressão logística no Fake.Br Corpus
│   ├── 31_publications_query.py    contagem anual de publicações (OpenAlex e outras bases)
│   ├── 32_figures_defesa.py        figuras da dissertação
│   ├── 33_iid_five_runs.py         desempenho em distribuição, por semente (o BERTimbau ajustado vem do script 20)
│   ├── 34_aggregate_five_runs.py   agregação das cinco execuções: média, desvio-padrão, intervalos, testes e conferências
│   ├── 35_cv_main_classifiers.py   validação cruzada da regressão logística e do BERTimbau ajustado nas mesmas divisões
│   ├── 36_limitation_checks.py     seis conferências em CPU, a partir das respostas gravadas ou com a regressão logística
│   ├── 37_joint_removal_and_length.py  remoção conjunta e comprimento igualado
│   ├── 38_fakebr_probes.py         sondas de atalho no Fake.Br Corpus
│   ├── 39_bert_ft_original_text.py BERTimbau ajustado com o texto sem o pré-processamento
│   ├── 40_xai_hundred.py           explicabilidade com cem notícias: lista, agregação e comparação com listas sorteadas
│   ├── 41_year_source_five_runs.py desempenho por ano de publicação e por fonte nas cinco execuções
│   ├── run_all.py                  pipeline completo em um único processo
│   ├── run_fechamento.ps1          executa em sequência os scripts 19, 27, 20, 17 e 21
│   ├── run_cinco_execucoes.ps1     cadeia retomável das cinco execuções (um processo por script e por semente)
│   ├── run_grupo3.ps1              cadeia retomável dos scripts 39, 21 e 37 por semente e das três agregações
│   ├── _pipeline.py                helpers de setup (não executável)
│   └── _training.py                helpers de treino (não executável)
├── src/fakerecogna2/               pacote Python instalável
│   ├── __init__.py                 expõe ExperimentContext e __version__
│   ├── _context.py                 dataclass ExperimentContext (estado compartilhado)
│   ├── config.py                   constantes lidas de config.yaml (SEED, MAX_LEN, paths, ...)
│   ├── data/                       loading, integrity_checks, splits, anti_bias_splits,
│   │                               fakebr_loader, version_leakage, pipeline
│   ├── preprocessing/              text_cleaning, paraphrasing, equalizer, temporal_masking,
│   │                               entity_masking, joint_removal, length_equalization,
│   │                               original_text, pipeline
│   ├── features/                   embeddings (BERTimbau), dataloaders, vectorization, streaming
│   ├── models/                     baselines, neural_models, training, ensembles, ensemble_reuse,
│   │                               bertimbau_finetune, plm_finetune, shortcut_probes
│   ├── evaluation/                 metrics, bootstrap, calibration, cross_validation,
│   │                               stress_tests, error_analysis, cross_dataset,
│   │                               confusion_matrices, xai_error_integration, ablations, plots,
│   │                               temporal_window, limitation_checks, joint_length,
│   │                               fakebr_probes, year_source
│   ├── statistics/                 log_odds (prior de Dirichlet), significance_tests (McNemar + Holm),
│   │                               multirun (várias execuções: desvio-padrão, intervalos, teste t pareado)
│   ├── explainability/             lime_explainer, integrated_gradients, attention_rollout,
│   │                               comparison, stability, triangulation, targets (lista fixa
│   │                               de notícias), deletion (teste de retirada)
│   ├── adversarial/                perturbations, back_translation, runner
│   ├── deployment/                 benchmarks (latência, VRAM, disco, Pareto, auditoria de parâmetros)
│   ├── reports/                    consolidated (tabela final, relatório MD e JSON), five_runs
│   │                               (agregação das execuções por semente), xai_hundred
│   └── utils/                      seed, logging_utils, io_utils (PersistentDict), memory,
│                                   runs (manifesto de execução, SHA-256, cache de textos)
└── tests/                          pytest (152 testes, cerca de 15 s, offline e sem GPU)
```

### Arquitetura em uma frase

O pacote `fakerecogna2` expõe funções e classes nomeadas; o estado dinâmico do
experimento (DataFrame, tokenizer, embeddings, modelos, predições, resultados)
circula por um objeto único, o `ExperimentContext` (`src/fakerecogna2/_context.py`).
Cada subpacote tem submódulos temáticos e, quando faz sentido, um `pipeline.py`
com `run(ctx, **flags)`. Os scripts em `scripts/` são invólucros finos sobre
esses pipelines, com `argparse` para as flags úteis.

```python
from fakerecogna2 import ExperimentContext
from fakerecogna2.data import load_and_prepare
from fakerecogna2.utils import set_global_seeds

ctx = ExperimentContext()
set_global_seeds(ctx.seed)
ctx.df, encoder, class_names = load_and_prepare("abstrativa")
# as etapas seguintes mutam ou enriquecem ctx
```

## 6. Principais scripts e o notebook

Os scripts numerados são auto-contidos: cada um refaz o setup de que precisa
(carregar dados, extrair embeddings, treinar modelos), o que é mais lento porém
consistente. Para reproduzir o experimento inteiro sem retrabalho, use o
`run_all.py`, que executa tudo em um único processo compartilhando o
`ExperimentContext`.

| Script | O que faz | Pré-requisitos | Principais saídas |
|---|---|---|---|
| `00_validate_environment.py` | Verifica imports, GPU e modelo spaCy | nenhum | apenas diagnóstico no terminal |
| `01_prepare_data.py` | Carrega, deduplica, audita integridade e gera splits | nenhum (baixa o dataset) | figuras `03_*` de integridade |
| `02_preprocess_text.py` | Preprocessing, embeddings BERTimbau, TF-IDF, análise lexical | nenhum | `04_logodds_*`, `04_chi2_top_abstrativa` |
| `03_train_baselines.py` | Treina os 6 baselines clássicos | nenhum | métricas em `RESULTS` (cache) |
| `04_train_deep_models.py` | CNN/LSTM/ConvLSTM, ensembles e BERTimbau FT | nenhum | métricas em `RESULTS` |
| `05_evaluate_models.py` | Bootstrap, McNemar, calibração, CV, NER masking, tabela final | nenhum | `13_*`, `14_ner_masking`, `16_final_results`, `16_final_comparison.png` |
| `06_statistical_analysis.py` | Log-odds de Dirichlet, Chi quadrado e McNemar | nenhum | `04_logodds_*`, `04_chi2_*`, `13_mcnemar_pairwise_holm` |
| `07_explainability.py` | LIME, Integrated Gradients, Attention Rollout, estabilidade | nenhum | `15_lime_*`, `I_lime_stability`, figuras em `figures/lime/` |
| `08_cross_dataset.py` | Cross-dataset OOD direto com alinhamento canônico de rótulos e verificação de sanidade | Fake.br-Corpus local | `17_cross_dataset_ood`, `17_polarity_audit_log` |
| `09_adversarial_robustness.py` | Typos, deleção, swap e back-translation | nenhum (baixa MarianMT) | `19_adversarial_robustness` |
| `10_plm_finetune.py` | Fine-tuning de BERTimbau-large, XLM-R, mDeBERTa-v3 | nenhum (baixa vários GB) | `20_larger_models`, matrizes por PLM |
| `11_paraphrasing_equalizer.py` | Equalização de estilo (TextRank) e de metatexto | nenhum | `21_paraphrasing_equalizer` |
| `12_deployment_metrics.py` | Latência, VRAM, disco e fronteira de Pareto | nenhum (ver aviso abaixo) | `22_deployment_metrics`, `22_pareto_f1_vs_latency.png` |
| `13_ablations.py` | Ablações A, B, D, E e quartil curto | nenhum | `preprocessing_ablation`, `seqlen_ablation`, `learning_curve`, etc. |
| `14_generate_report.py` | Relatório consolidado lendo os CSVs já gerados | rodar etapas anteriores | `outputs/relatorio_final.md`, `outputs/resultados.json` |
| `15_xai_error_integration.py` | Relatório standalone cruzando XAI e erros | CSVs de XAI e de erros já gerados | `xai_err_consolidated_standalone.md` |
| `16_shortcut_probes.py` | Sondas de atalho: LogReg usando apenas nº de tokens, top-K termos (log-odds do treino) ou metadados | nenhum | `23_shortcut_probes`, `23_test_support_by_year` |
| `17_cross_dataset_inverse.py` | Cross-dataset inverso (treina no Fake.br, avalia no FakeRecogna), standalone com backbone limpo | Fake.br-Corpus local | `17_cross_dataset_inverse_ood`, `cm_ood_inverse_*` |
| `18_cross_dataset_direct_clean.py` | Reexecução da direção direta do Ens3 com backbone intocado (regrava só linhas/CMs do Ens3) | Fake.br-Corpus local; tabelas do `08` ou do `run_all.py` | `17_cross_dataset_ood` (linhas Ens3), `cm_ood_ens3_*` |
| `19_freeze_artifacts.py` | Congela os insumos: posições das partições, impressão digital de cada texto, versões do ambiente, revisão do corpus, sobreposição entre corpora | git e rede (revisão no Hugging Face) | `outputs/freeze/` (regrava os arquivos) |
| `20_bert_ft_clean_multiseed.py` | BERTimbau ajustado com sementes independentes (42 e 7) e avaliação do FakeRecogna 2.0 para o Fake.Br Corpus e para a Extrativa inteira | Fake.br-Corpus local; tabelas do `08` ou do `run_all.py` | `bertimbau_ft_multiseed`, `17_cross_dataset_ood` (linhas do BERTimbau), `17_calibration_ood_direct_bert`, `cm_ood_bertimbau_ft_*`, `preds_bert_ft_clean_*`; pesos em `outputs/models/` |
| `21_xai_triangulation.py` | Concordância entre LIME, Integrated Gradients e Attention Rollout (Jaccard entre as listas de vinte palavras); com `--targets-from`, usa uma lista fixa de notícias, e com `--deletion-test`, faz o teste de retirada das palavras apontadas | pesos gravados pelo `20` | `24_xai_triangulation_{summary,per_example,top_tokens}`; com `--deletion-test`, `24_xai_deletion_{per_example,summary}` |
| `22_version_leakage_audit.py` | Auditoria de sobreposição entre as versões Abstrativa e Extrativa; classe por ano no corpus inteiro | nenhum (CPU) | `25_version_leakage_*`, `25_class_by_year_full`, `outputs/freeze/extrativa_eval_flags.csv` |
| `23_temporal_window.py` | Janela temporal (2020 e 2021) e amostra de controle, desbalanceadas e balanceadas | nenhum | `26_temporal_window`, `26_temporal_window_conditions`, `preds_temporal_window_*` |
| `24_temporal_masking.py` | Mascaramento das pistas temporais (sensibilidade e retreino) | nenhum | `27_temporal_masking`, `27_temporal_masking_coverage`, `preds_temporal_masking` |
| `25_symmetric_summarization.py` | Resumo das duas classes: as notícias falsas também passam por TextRank | nenhum | `28_symmetric_summarization`, `28_symmetric_summarization_lengths`, `preds_symmetric_summarization` |
| `26_qualitative_examples.py` | Notícias que mudam de classificação com o mascaramento e contexto das palavras apontadas pelo LIME | respostas gravadas pelo `24` (CPU) | `x12_flips_masking`, `x12_token_context`, `x12_token_frequency` (em `outputs/freeze/banca_2026-09/`) |
| `27_extrativa_clean_eval.py` | Classificadores principais na Extrativa, separada pelo conjunto da partição principal em que está a notícia correspondente | `outputs/freeze/extrativa_eval_flags.csv` (do `22`) | `29_extrativa_clean_eval`, `preds_extrativa_clean_eval` |
| `28_corpus_samples.py` | Amostras dos dois corpora (Apêndice C da dissertação) e contagem das fórmulas de checagem | Fake.br-Corpus local (CPU) | `outputs/freeze/banca_2026-09/apendice_c_amostras.csv` |
| `29_entity_masking.py` | Mascaramento dos nomes de pessoas, organizações e locais (spaCy), com sensibilidade e retreino | modelo spaCy `pt_core_news_sm` | `30_entity_masking`, `30_entity_masking_coverage`, `preds_entity_masking` |
| `30_direct_fakebr_ens2_baseline.py` | *Ensemble* CNN+LSTM e regressão logística do FakeRecogna 2.0 para o Fake.Br Corpus, com calibração | Fake.br-Corpus local | `31_direct_fakebr_ens2_baseline`, `31_calibration_ood_direct_ens2_baseline`, `cm_ood_{ens2,tfidf_logreg}_fakebr_*`, `preds_direct_fakebr_ens2_baseline` |
| `31_publications_query.py` | Contagem anual de publicações sobre fake news em português (OpenAlex, Crossref, Semantic Scholar, DBLP, arXiv) | rede; e-mail de contato opcional em `FAKERECOGNA_CONTACT_EMAIL` | `publicacoes_por_ano`, `publicacoes_consulta.json` (em `outputs/freeze/banca_2026-09/`) |
| `32_figures_defesa.py` | Figuras da dissertação, a partir dos arquivos congelados; as das matrizes de confusão e das diferenças nos experimentos de remoção leem as cinco execuções (`--only` gera uma figura só) | nenhum (CPU) | `outputs/figures/defesa/` e cópia em `outputs/freeze/banca_2026-09/figuras/` |
| `33_iid_five_runs.py` | Desempenho em distribuição em uma execução, com `--train-seed`: dezesseis classificadores (o BERTimbau ajustado vem do `20` da mesma semente) | nenhum | `33_iid_{baselines,deep,deep_single_trainings,plm_*}`, `preds_iid_*` |
| `34_aggregate_five_runs.py` | Agregação das execuções por semente: média, desvio-padrão, intervalos de confiança, teste t pareado e teste de McNemar por execução, com correção de Holm, e conferências | saídas das execuções por semente em `outputs/metrics/cinco_execucoes/` (CPU) | `agregado/tabela_*`, `agregado/conferencias`, `agregado/epocas_rodadas` |
| `35_cv_main_classifiers.py` | Validação cruzada da regressão logística e do BERTimbau ajustado nas mesmas cinco divisões do *ensemble* CNN+LSTM | nenhum (a coluna do *ensemble* vem de `outputs/freeze/metrics/13_cross_validation.csv`) | `validacao_cruzada/35_cv_main_classifiers`, `preds_cv_fold*` |
| `36_limitation_checks.py` | Seis conferências: regressão logística treinada no Fake.Br Corpus, calibração e pares de notícias no Fake.Br Corpus, notícias com a mesma URL de origem, sonda do ano como categoria, janela temporal em 50 sorteios e sentido inverso com mais épocas | saídas das execuções por semente; Fake.br-Corpus local (CPU) | `complementos/36_*`, `preds_inverse_logreg_*` |
| `37_joint_removal_and_length.py` | Remoção conjunta (resumo, pistas temporais e nomes no mesmo texto) e comprimento igualado, com sensibilidade e retreino; `--aggregate` reúne as sementes | modelo spaCy `pt_core_news_sm`; Fake.br-Corpus local | `37_joint_length`, `37_joint_coverage`, `37_length_equalization`, `37_length_probe`, `preds_joint_length*`; `agregado/37_*` |
| `38_fakebr_probes.py` | Sondas de atalho no Fake.Br Corpus (comprimento, palavras, categoria e ano) | Fake.br-Corpus local (CPU) | `complementos/38_fakebr_*` |
| `39_bert_ft_original_text.py` | BERTimbau ajustado com o texto sem o pré-processamento, avaliado no teste principal e no Fake.Br Corpus; `--aggregate` reúne as sementes | Fake.br-Corpus local | `39_original_text`, `39_original_text_tokens`, `preds_original_text_*`; `agregado/39_*` |
| `40_xai_hundred.py` | Explicabilidade com cem notícias: monta a lista (`--make-targets`), agrega a concordância entre os métodos e o teste de retirada (`--aggregate`) e calcula a concordância esperada entre duas listas sorteadas (`--chance-reference`) | saídas do `21` por semente (CPU) | `configs/xai_targets_100.csv`, `agregado/40_xai_*`, `referencia_sorteio/40_xai_chance_*` |
| `41_year_source_five_runs.py` | Desempenho por ano de publicação e por fonte nas cinco execuções, a partir das respostas gravadas | saídas das execuções por semente (CPU) | `41_by_year*`, `41_by_source*`, `41_single_years`, `41_coverage`, `41_test_news` |
| `run_all.py` | Pipeline completo em um processo | nenhum | todas as saídas acima |

**Execução por semente.** Os scripts 17, 20, 21, 23, 24, 25, 27, 29, 30, 33,
37 e 39 aceitam `--train-seed S` e `--run-root PASTA`. Só o sorteio do
treinamento muda: a partição continua a da semente 42. As saídas vão para
`outputs/metrics/PASTA/seed_S/`, com as tabelas, as respostas por notícia em
`predictions/` e um manifesto por script (argumentos, ambiente, soma SHA-256
dos textos e épocas rodadas). Sem a opção, os scripts gravam nos nomes de
sempre.

Diferenças importantes entre os scripts isolados e o `run_all.py` estão
documentadas nas docstrings de cada script. As mais relevantes:

- `05_evaluate_models.py` roda apenas o stress test de NER masking; os splits por
  fonte, temporal e anti-viés rodam somente no `run_all.py` (etapas 8b a 8d).
- `08_cross_dataset.py` faz apenas a direção direta (FakeRecogna para Fake.br); a
  direção inversa fica no `run_all.py` (etapa 10b) ou no standalone
  `17_cross_dataset_inverse.py`. Os números da avaliação entre corpora na
  dissertação vêm dos scripts `20` (BERTimbau ajustado), `30` (*ensemble*
  CNN+LSTM e regressão logística) e `17` (sentido inverso); o `18` dá o
  *ensemble* de três redes na Extrativa inteira.
- `10_plm_finetune.py` usa uma seed quando rodado isolado; o `run_all.py` roda
  multi-seed via `--trans-seeds`.
- `12_deployment_metrics.py`, rodado isolado, não treina o baseline TF-IDF + MLP,
  então o ponto TF-IDF + MLP no Pareto cai em um fallback aleatório (com aviso no
  log). Para o resultado correto, use o `run_all.py`.

**Notebook.** [`notebooks/demo.ipynb`](notebooks/demo.ipynb) oferece um tour de
cerca de 5 minutos pela API, sem treinar modelos pesados. É opcional e não faz
parte do fluxo de reprodução.

## 7. Instalação do ambiente

Requer Python 3.10 ou superior. GPU NVIDIA é recomendada (ver
[Recursos pesados](#recursos-pesados)).

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
python -m spacy download pt_core_news_sm
python -m nltk.downloader stopwords rslp
```

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m spacy download pt_core_news_sm
python -m nltk.downloader stopwords rslp
```

O `pip install -e .` instala o pacote `fakerecogna2` em modo editável (a partir
de `src/`) e todas as dependências declaradas em `pyproject.toml`. O modelo
spaCy `pt_core_news_sm` e os dados `stopwords` e `rslp` do NLTK precisam ser
baixados à parte (não são dependências pip comuns). Ferramentas de desenvolvimento (pytest e ruff) podem ser instaladas
com `pip install -e .[dev]`. Em seguida, valide o ambiente:

```powershell
python scripts/00_validate_environment.py
```

## 8. Dependências principais

Declaradas em `pyproject.toml` e espelhadas em `requirements.txt`:

- Numérico e científico: `numpy>=1.24,<2.0`, `pandas>=2.0`, `scipy>=1.10`,
  `scikit-learn>=1.3`, `statsmodels>=0.14`, `PyYAML>=6.0`
- Deep learning: `torch>=2.0`, `transformers>=4.35`
- NLP e texto: `nltk>=3.8`, `spacy>=3.6` (mais o modelo `pt_core_news_sm`),
  `datasets>=2.14`, `datasketch>=1.6` (deduplicação MinHashLSH),
  `sumy>=0.11` (TextRank), `sentencepiece>=0.1.99` e `protobuf>=4.21`
  (tokenizadores de XLM-R e mDeBERTa)
- Explicabilidade: `lime>=0.2.0.1`, `captum>=0.7`
- Visualização e IO: `matplotlib>=3.7`, `seaborn>=0.12`, `tabulate>=0.9`,
  `tqdm>=4.65`, `openpyxl>=3.1`
- Desenvolvimento (opcional, extra `dev`): `pytest>=7.4`, `ruff>=0.1`

<a name="recursos-pesados"></a>
**Recursos pesados.** Uma GPU com 8 GB ou mais de VRAM (linha RTX 30/40/50) é
recomendada. Sem GPU o pipeline completo ainda roda, mas leva muitas horas. Na
primeira execução, os modelos são baixados do Hugging Face e ficam em cache
(BERTimbau-base cerca de 440 MB, BERTimbau-large cerca de 1.3 GB, XLM-R cerca de
1.1 GB, mDeBERTa cerca de 700 MB, MarianMT cerca de 600 MB por direção), algo em
torno de 5 GB no total.

## 9. Ordem recomendada de execução

Há dois caminhos. O recomendado para reproduzir o artigo é o caminho único.

**Caminho único (recomendado).**

```powershell
python scripts/00_validate_environment.py
python scripts/run_all.py
```

O `run_all.py` executa todas as etapas na ordem correta, compartilhando o
contexto, e ao final escreve o relatório consolidado.

**Caminho granular (etapas isoladas).** Útil para depurar uma etapa específica.
Como cada script refaz o setup, a ordem entre `01` e `13` é em grande parte
independente; a única dependência real é que `14` e `15` leem CSVs produzidos
pelas etapas anteriores. Sequência sugerida:

```
00 (validar) -> 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10 -> 11 -> 12 -> 13 -> 14 -> 15
```

Atenção: rodar `14_generate_report.py` ou `15_xai_error_integration.py` sem ter
gerado os CSVs de entrada produz relatórios parciais (campos ausentes são
marcados como tal, sem erro). Para um relatório completo, prefira o `run_all.py`.

**Experimentos da versão de defesa (scripts 16 a 32).** Rode da raiz do
repositório, porque os caminhos de `configs/config.yaml` são relativos. Há
quatro dependências entre eles:

- `18` e `20` acrescentam as suas linhas às tabelas da avaliação entre corpora
  gravadas pelo `08` ou pelo `run_all.py`; rode um dos dois antes;
- `21` usa os pesos gravados pelo `20`;
- `27` usa `outputs/freeze/extrativa_eval_flags.csv`, gravado pelo `22`;
- `26` usa as respostas gravadas pelo `24`.

Os scripts gravam em `outputs/metrics/`. As cópias em `outputs/freeze/` foram
feitas à parte, salvo nos scripts `19`, `22`, `26`, `28`, `31` e `32`, que
gravam direto lá: rodá-los regrava arquivos congelados (o `git diff` mostra o
que mudou). O `run_fechamento.ps1` executa em sequência os scripts 19, 27, 20,
17 e 21, com um registro por etapa e um resumo no fim.

Os scripts 23, 24, 25, 27 e 29 aceitam `--skip-ensemble` e `--skip-bert`, para
execução parcial. A auditoria lexical no treinamento é o script 06 com as
opções `--logodds-only` e `--train-only`. Os dois arquivos de origem que não
têm script próprio estão na seção 8 de [`docs/origem_dos_resultados.md`](docs/origem_dos_resultados.md).

**Cinco execuções e conferências (scripts 33 a 41).** As duas cadeias rodam um
processo por script e por semente, gravam um registro por etapa e pulam o que
já tem manifesto com estado "ok", de modo que podem ser retomadas:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_cinco_execucoes.ps1 -DryRun   # mostra as etapas
powershell -ExecutionPolicy Bypass -File scripts\run_cinco_execucoes.ps1           # as cinco execuções e a agregação (GPU, 25 a 33 h)
python scripts/17_cross_dataset_inverse.py --train-seed 42 --epochs-deep 30 --epochs-bert 10 --run-root cinco_execucoes_epocas   # repetir para cada semente
python scripts/36_limitation_checks.py                                             # CPU
powershell -ExecutionPolicy Bypass -File scripts\run_grupo3.ps1                    # scripts 39, 21 e 37 e as agregações (GPU, cerca de 8 h)
python scripts/38_fakebr_probes.py                                                 # CPU
python scripts/40_xai_hundred.py --chance-reference                                # CPU
python scripts/41_year_source_five_runs.py                                         # CPU
```

A cadeia das cinco execuções roda os scripts 30, 20, 17, 29, 25, 24, 23, 27, 33
e 21 em cada semente, depois o 35 e o 34. Os scripts 34, 36, 40 e 41 leem as
saídas por semente em `outputs/metrics/`. Para refazer a agregação sem treinar,
copie `outputs/freeze/cinco_execucoes_2026-12/` para
`outputs/metrics/cinco_execucoes/` e rode o script 34: as tabelas de `agregado/`
saem iguais às congeladas, e `conferencias.csv` fica sem a linha da conferência
dos arquivos congelados. As cadeias não começam com código alterado fora do
commit (a opção `-AllowDirty` libera).

## 10. Como reproduzir os experimentos

```powershell
# Tudo (pode levar de 3 a 4 horas em GPU)
python scripts/run_all.py

# Variações úteis
python scripts/run_all.py --quick          # pula cross-dataset, PLM, adversarial, ablações e paraphrasing
python scripts/run_all.py --skip-bt        # pula back-translation (lento)
python scripts/run_all.py --skip-xai       # pula LIME, IG e Attention Rollout
python scripts/run_all.py --skip-cv        # pula a validação cruzada de 5 folds (cara)
python scripts/run_all.py --trans-seeds 42 # usa 1 seed nos Transformers (mais rápido)
```

Flags do `run_all.py`: `--quick`, `--skip-plm`, `--skip-bt`, `--skip-cross`,
`--skip-adv`, `--skip-ablations`, `--skip-xai`, `--skip-paraphr`, `--skip-cv`,
`--epochs`, `--trans-seeds`.

Para gerar uma etapa específica (métricas, matrizes de confusão, calibração,
XAI, etc.), use o script numerado correspondente. Os scripts com opções
aceitam `--help`; `00`, `03`, `15` e `32` não leem opções e, chamados com
`--help`, rodam por inteiro:

```powershell
python scripts/05_evaluate_models.py --help
python scripts/04_train_deep_models.py --epochs 5 --no-bert   # treino rápido para depuração
python scripts/15_xai_error_integration.py                    # relatório XAI versus erros a partir dos CSVs
```

Para um recomeço limpo do cache de resultados, apague `outputs/.cache/results.json`
e `outputs/.cache/results_multiseed.json` ou defina a variável de ambiente
`FAKERECOGNA_RESULTS_FRESH=1` antes de rodar.

## 11. Onde encontrar os resultados e o que cada artefato significa

Os artefatos são roteados por três funções utilitárias
(`src/fakerecogna2/utils/io_utils.py`): `save_table` grava CSV em
`outputs/metrics/`, `save_plot` grava PNG em `outputs/figures/`, e `save_json`
grava JSON em `outputs/metrics/`. Essas pastas não são versionadas: recebem
as saídas de quem rodar o pipeline.

**Arquivos congelados (`outputs/freeze/`, versionados).** São a origem dos
números da dissertação; o documento
[`docs/origem_dos_resultados.md`](docs/origem_dos_resultados.md) indica o
arquivo de cada tabela, figura e número.

- Raiz: insumos gravados pelo script 19 em 29/09/2026 (`freeze_manifest.json`,
  `split_indices_official.csv`, `dataset_fingerprint.csv`,
  `partition_distribution.csv`, `overlap_fakerecogna_fakebr.csv`,
  `checksums_fakebr.csv`, `checksums_metrics.csv`,
  `requirements.freeze.txt`), `extrativa_eval_flags.csv` (script 22) e
  `checksums_fakebr_size_normalized.csv` (SHA-256 de cada texto da versão
  truncada do Fake.Br Corpus, gravado em 28/11/2026).
- `banca_2026-09/`: tabelas e respostas por notícia dos experimentos de
  setembro de 2026 (`preds_*.csv`) e as figuras da dissertação em `figuras/`.
- `cinco_execucoes_2026-12/`: as cinco execuções de dezembro de 2026. Em
  `seed_<S>/`, as tabelas, as respostas por notícia (`predictions/`) e um
  manifesto por script, para cada semente; em `agregado/`, as médias, os
  desvios-padrão, os intervalos de confiança, os testes e as conferências; em
  `validacao_cruzada/`, os três classificadores principais nas mesmas divisões.
- `cinco_execucoes_2026-12_complementos/`, `cinco_execucoes_2026-12_grupo3/`,
  `cinco_execucoes_2026-12_grupo3_referencia/` e
  `cinco_execucoes_2026-12_ano_fonte/`: conferências e experimentos feitos a
  partir das cinco execuções (scripts 36 a 41). Cada uma das cinco pastas traz
  `SHA256.csv`, com a soma de cada arquivo, e `manifesto_congelamento.json`.
- `metrics/`: cópia das tabelas do `run_all.py` e dos demais arquivos de
  origem usados na dissertação, com a conferência das somas SHA-256 em
  `metrics/_conferencia.csv`.
- `logs/`: registros de execução citados em `docs/origem_dos_resultados.md`.

As somas SHA-256 foram tiradas dos arquivos com o fim de linha do Windows. O
`.gitattributes` guarda `outputs/freeze/` byte a byte, para que elas confiram
em qualquer sistema.

Figuras da dissertação (`outputs/freeze/banca_2026-09/figuras/`), na numeração
da versão final do texto: Figura 1 `fig_2_1_representacoes.png`; Figura 2
`fig_1_1_publicacoes.png`; Figura 3 `fig_4_1_fluxograma.png`; Figura 4
`fig_4_2_classe_ano.png`; Figura 5 `fig_4_3_configuracoes.png`; Figura 6
`fig_5_1_matrizes_ood.png`; Figura 7 `fig_5_2_controles.png`; Figura 8
`fig_5_4_exemplos_mascara.png`. O arquivo `fig_5_3_xai_celulas.png` não é
usado no texto.

Tabelas e relatórios do pipeline (gravados em `outputs/metrics/`; os usados na
dissertação têm cópia em `outputs/freeze/metrics/`):

| Artefato | Conteúdo |
|---|---|
| `16_final_results.csv` | Tabela final com Accuracy, Precision, Recall, F1 macro e latência das 17 configurações |
| `13_bootstrap_ci.csv` | Intervalos de confiança (percentil 2.5 a 97.5) de F1 e Accuracy por modelo |
| `13_mcnemar_pairwise_holm.csv` | Teste de McNemar pareado entre modelos, com correção de Holm |
| `13_calibration.csv` | ECE e Brier por modelo |
| `13_cross_validation.csv` | Acurácia e F1 por fold (5-fold estratificado) |
| `14_source_split.csv`, `14_temporal_split.csv`, `14_anti_bias_split.csv` | Desempenho nos splits OOD por fonte, temporal e anti-viés |
| `cm_<contexto>_<modelo>_cm.csv` e `_per_class.csv` | Matrizes de confusão e métricas por classe (IID, fonte, temporal, anti-viés, OOD) |
| `error_distrib_<modelo>_by_{fonte,categoria,year,confidence}.csv` | Distribuição de erros estratificada |
| `17_cross_dataset_ood.csv`, `17_cross_dataset_delta.csv`, `17_cross_dataset_inverse_ood.csv` | Cross-dataset direto, delta e inverso |
| `17_polarity_audit_log.csv` | Verificação de sanidade de polaridade no cross-dataset (auditoria; nunca altera predições) |
| `23_shortcut_probes.csv` | Sondas de atalho: F1 de LogReg usando apenas comprimento, top-K termos ou metadados |
| `23_test_support_by_year.csv` | Suporte por classe × ano no conjunto de teste oficial |
| `19_adversarial_robustness.csv` | F1 sob typos, deleção, swap e back-translation |
| `20_larger_models.csv`, `plms_multiseed.csv` | PLMs maiores (BERTimbau-large, XLM-R, mDeBERTa) |
| `22_deployment_metrics.csv`, `J_disk_sizes_corrected.csv`, `J_parameters_audit.csv` | Latência, VRAM, disco e contagem de parâmetros |
| `21_paraphrasing_equalizer.csv` | Efeito da equalização por sumarização extrativa e remoção de metatexto |
| `abstrativa_vs_extrativa.csv` | Comparação abstrativa versus extrativa (ablação C) |
| `04_logodds_*`, `04_chi2_top_abstrativa.csv` | Análise lexical por classe (log-odds e Chi quadrado) |
| `baselines_multiseed.csv`, `bertimbau_ft_multiseed.csv`, `iid_multiseed.csv` | Agregados multi-seed (média e desvio) |
| `xai_err_*` | Integração entre XAI e análise de erros |

Figuras (`outputs/figures/`): heatmaps de matrizes de confusão (`*_cm.png`),
`13_reliability.png`, `22_pareto_f1_vs_latency.png`,
`D_learning_curve.png`, `E_performance_by_length.png`, `03_length_per_class_*.png`,
`03_temporal_per_class.png`, e as explicações em `outputs/figures/lime/`
(LIME, IG e Attention Rollout por TP/TN/FP/FN).

Relatórios consolidados:

- `outputs/relatorio_final.md`: narrativa em Markdown reunindo os principais
  resultados.
- `outputs/resultados.json`: os mesmos números em formato estruturado.

Outros:

- `outputs/models/`: não versionado. Os modelos do `run_all.py` vivem em
  memória durante a execução; o script 20 grava os pesos do BERTimbau ajustado
  (`bertimbau_ft_clean_seed42.pt`), usados pelo script 21.
- `outputs/.cache/results.json` e `results_multiseed.json`: dicionários
  auto-persistentes (`PersistentDict`) com as métricas agregadas. São lidos no
  import e regravados a cada escrita.
- `outputs/logs/exp_<timestamp>.log`: log estruturado de cada execução.

## 12. Protocolo experimental (seeds, splits, hiperparâmetros)

Todos os parâmetros estão em [`configs/config.yaml`](configs/config.yaml) e são
expostos como constantes por [`src/fakerecogna2/config.py`](src/fakerecogna2/config.py).
O YAML é a fonte de verdade; os valores `default=` em `config.py` são apenas
fallbacks (mantidos idênticos ao YAML) usados caso o arquivo esteja ausente.
**Edite o YAML, não o código.**

Parâmetros críticos (não alterar a menos que esteja conduzindo um experimento
novo):

- Determinismo: `SEED=42`; multi-seed `SEEDS_MULTI=[42, 7, 2024]` (intervalos de
  confiança dos modelos neurais e baselines). O fine-tuning dos Transformers usa
  por padrão as sementes `[42, 7]` (`--trans-seeds`). As cinco execuções da
  dissertação usam as sementes de treinamento 42, 7, 2024, 123 e 999
  (`--train-seed`), sempre com a partição da semente 42.
- Splits: estratificado 70/10/20 (`test_size=0.20`, `val_size=0.10`), feito
  sobre a coluna pré-processada `text_proc` com estratificação por rótulo. Esse
  é o split usado no protocolo principal. Os splits temporal, por fonte
  (GroupShuffleSplit, sem sobreposição de fonte entre treino e teste) e
  anti-viés (estratificado por rótulo, categoria e período) são análises
  adicionais de robustez.
- Tamanho de batch: as redes neurais profundas (CNN/LSTM/ConvLSTM) usam
  `BATCH_SIZE=32` (lido do config). O BERTimbau fine-tuned e os PLMs maiores
  usam batch 16, que é o default interno de `train_bert_classifier`,
  `train_bertimbau_finetune` e `plm_finetune`.
- BERTimbau fine-tuned: `neuralmind/bert-base-portuguese-cased`, `MAX_LEN=200`,
  batch 16, `LEARNING_RATE=2e-5`, `NUM_EPOCHS=10`, `PATIENCE=3`.
- PLMs maiores (mesmos hiperparâmetros de fine-tuning, batch 16):
  `neuralmind/bert-large-portuguese-cased`, `xlm-roberta-base`,
  `microsoft/mdeberta-v3-base`.
- Avaliação: bootstrap `BOOTSTRAP_ITERS=10000`, ECE `CALIBRATION_BINS=15`,
  reliability `RELIABILITY_BINS=10`, validação cruzada `CV_FOLDS=5`.
- Adversarial: `typo_rate=0.05`, `deletion_rate=0.10`, `swap_rate=0.05`,
  amostra de perturbação 500 e amostra de back-translation 300; modelos MarianMT
  `Helsinki-NLP/opus-mt-roa-en` e `Helsinki-NLP/opus-mt-en-roa`.

As 17 configurações de modelo:

- 6 baselines: `TFIDF+LogReg`, `TFIDF+SVM`, `TFIDF+MLP`, `BERT[CLS]+LogReg`,
  `BERT[CLS]+SVM`, `BERT[CLS]+MLP`
- 3 redes neurais sobre embeddings token-level do BERTimbau: `CNN`, `LSTM`,
  `ConvLSTM`
- 4 ensembles: `Ens2 (CNN+LSTM)`, `Ens3 (CNN+LSTM+ConvLSTM)`, `WEns2` e `WEns3`
  (pesos por grid search na validação)
- 1 BERTimbau fine-tuned: `BERTimbau FT`
- 3 PLMs maiores: `PLM: bert-large-portuguese-cased`, `PLM: xlm-roberta-base`,
  `PLM: mdeberta-v3-base`

## 13. Checklist de reprodutibilidade

- [x] Seeds fixas e centralizadas (`SEED=42`, `SEEDS_MULTI`), aplicadas via
  `set_global_seeds` (numpy, random, torch, cudnn determinístico, PYTHONHASHSEED).
- [x] Hiperparâmetros e caminhos centralizados em `configs/config.yaml`.
- [x] Splits determinísticos e estratificados, com semente fixa.
- [x] Protocolo de avaliação explícito (bootstrap, McNemar com correção de Holm,
  calibração, validação cruzada).
- [x] Multi-seed com média e desvio para os modelos sensíveis a inicialização.
- [x] Cinco execuções por semente de treinamento, com um manifesto por script
  (argumentos, ambiente, soma SHA-256 dos textos, épocas rodadas) e as
  respostas de cada classificador para cada notícia.
- [x] Limites de versão das dependências em `pyproject.toml` e
  `requirements.txt`; versões exatas do ambiente usado em
  `outputs/freeze/requirements.freeze.txt`.
- [x] Insumos e resultados congelados em `outputs/freeze/`, com as somas SHA-256
  das tabelas e as respostas de cada classificador para cada notícia nos
  experimentos da versão de defesa.
- [x] Pipeline de ponta a ponta em um comando (`run_all.py`).
- [x] Geração automática de tabelas, figuras e relatório consolidado.
- [x] Testes automatizados (offline, sem GPU) cobrindo importação, config, API
  de dados, métricas e persistência.
- [ ] Pesos dos modelos treinados: não são versionados (o script 20 grava os
  do BERTimbau ajustado em `outputs/models/`; os demais são reproduzíveis ao
  rodar o pipeline).
- [ ] Dados: os corpora não são versionados (FakeRecogna 2.0 vem do Hugging
  Face; o Fake.Br Corpus precisa ser baixado à parte).
- [ ] Determinismo absoluto em GPU: pequenas variações numéricas entre hardwares
  e versões de CUDA/cuDNN são possíveis mesmo com seeds fixas.

## 14. Limitações e ameaças à validade

- **Generalização frágil.** O foco do estudo é justamente mostrar que o alto
  desempenho IID não se traduz necessariamente em generalização. Resultados
  cross-dataset e nos splits OOD (fonte, temporal, anti-viés) tendem a ser
  bem mais baixos que os IID; leia esses números em conjunto.
- **Aprendizado por atalho.** Há indícios de que parte do sinal vem da fonte e
  de metatexto de fact-checking, não do conteúdo. O equalizador linguístico e a
  remoção de metatexto (etapa 11), os splits anti-viés e a análise XAI versus
  erros existem para tornar esse efeito mensurável.
- **Determinismo em GPU.** Mesmo com seeds fixas, operações em GPU podem variar
  ligeiramente entre versões de hardware, CUDA e cuDNN.
- **Alinhamento de rótulos no cross-dataset.** O mapeamento de rótulos entre
  corpora é fixado antes de qualquer predição (convenção canônica: 0 = real,
  1 = fake, derivada da documentação e da estrutura dos corpora). Uma
  verificação de sanidade compara a acurácia direta com a de uma inversão
  hipotética e registra alerta em `17_polarity_audit_log.csv` caso indique
  erro de configuração — sem nunca alterar as predições (não há auto-flip).
- **Recursos manuais.** A lista de metatexto de fact-checking (equalizador) e o
  mapa de teclado das perturbações de typo (layout QWERTY) são heurísticas
  construídas manualmente.
- **Custo computacional.** A reprodução completa exige GPU e várias horas; as
  flags `--quick` e `--skip-*` permitem subconjuntos.

## 15. Troubleshooting

- **`ModuleNotFoundError: fakerecogna2`.** Rode `pip install -e .` na raiz do
  projeto. Os testes de persistência (que abrem subprocessos) só passam com o
  pacote instalado; alternativamente, defina `PYTHONPATH` apontando para `src/`.
- **`spaCy pt_core_news_sm AUSENTE`.** Rode
  `python -m spacy download pt_core_news_sm`.
- **`LookupError` do NLTK (`stopwords` ou `rslp`).** Rode
  `python -m nltk.downloader stopwords rslp`; sem os dados, o pacote tenta
  baixá-los na primeira chamada.
- **Código de saída -1073740791 no Windows.** Com a saída redirecionada,
  scripts que usam CUDA podem terminar com esse código depois de gravar todas
  as saídas. Os scripts 17, 20, 21, 23, 24, 25, 27, 29, 30, 33 e 35 a 41
  terminam por `os._exit`, que preserva o código real. O aborto ainda pode
  ocorrer: as cadeias leem o manifesto e marcam a etapa como
  `ok_aborto_ao_fechar` quando ele está "ok" e o código de saída não é zero.
- **Caracteres quebrados no terminal Windows.** O pacote reconfigura a saída
  para UTF-8 ao importar. Para reforçar, defina
  `$env:PYTHONIOENCODING = "utf-8"` antes de rodar.
- **Out of memory em cross-dataset ou adversarial.** Use as fábricas de predição
  em lote `make_predict_ens3(ctx, batch_size=32)` e
  `make_predict_bert_ft(ctx, batch_size=32)` (`scripts/_training.py`), que já
  fazem o batching interno.
- **mDeBERTa quebra com erro de dtype.** O checkpoint vem em FP16 e o head é
  criado em FP32; o fix (carregar com `torch_dtype=torch.float32`) já está em
  `src/fakerecogna2/models/plm_finetune.py`.
- **Cross-dataset é pulado.** O Fake.br-Corpus não foi encontrado em
  `data.fakebr_local_path`. Baixe e extraia o corpus para
  `data/external/Fake.br-Corpus-master` ou ajuste o caminho no YAML.
- **Primeira execução muito lenta.** São baixados cerca de 5 GB de modelos do
  Hugging Face; execuções seguintes usam o cache.
- **Resultados antigos persistem.** O cache `outputs/.cache/results.json`
  preserva valores entre execuções. Para um recomeço limpo, apague-o ou use
  `FAKERECOGNA_RESULTS_FRESH=1`.
- **Ponto TF-IDF + MLP sem sentido no Pareto.** Acontece ao rodar
  `12_deployment_metrics.py` isolado, que não treina o baseline MLP (um aviso é
  emitido no log). Use o `run_all.py` para o resultado correto.

## 16. Testes

```powershell
pytest tests/ -v
```

São 152 testes que rodam offline, sem GPU, em cerca de 15 segundos. Cobrem:
importabilidade dos subpacotes, carregamento de `config.py`, instanciação do
`ExperimentContext`, funções da API de `data/` com DataFrames sintéticos,
métricas básicas (`standard_report`), as sondas de atalho, os mascaramentos das
pistas temporais e dos nomes, a janela temporal, a auditoria de sobreposição
entre versões (dados sintéticos), a persistência do `PersistentDict`, a
estatística e a agregação das execuções por semente, as divisões da validação
cruzada, as conferências do script 36, a remoção conjunta e o comprimento
igualado, as sondas no Fake.Br Corpus, a explicabilidade com cem notícias e o
desempenho por ano e por fonte. Três
testes precisam dos dados `stopwords` do NLTK (ver a seção 7). Os
dois testes que abrem subprocessos exigem o pacote instalado (`pip install -e .`)
ou `PYTHONPATH` apontando para `src/`.

## 17. Citação acadêmica

O artigo associado foi publicado nos anais do ENIAC 2026 (Encontro Nacional de
Inteligência Artificial e Computacional):

> SILVA, Guilherme O.; BIANCHI, Reinaldo A. C. Desempenho alto, generalização
> frágil: lacunas de generalização e aprendizado por atalho em detecção de
> fake news em português brasileiro. In: ENCONTRO NACIONAL DE INTELIGÊNCIA
> ARTIFICIAL E COMPUTACIONAL (ENIAC), 23., 2026, Cuiabá. Anais [...]. Porto
> Alegre: Sociedade Brasileira de Computação, 2026. p. 503-514. DOI:
> https://doi.org/10.5753/eniac.2026.30035.

Para citar o software, use o `CITATION.cff` deste repositório.

## 18. Licença e uso acadêmico

O código é distribuído sob a licença MIT (ver `LICENSE`). O uso para fins
acadêmicos e de pesquisa é livre; ao reutilizar, mantenha a atribuição e cite o
trabalho associado.

Os corpora têm condições próprias. O FakeRecogna 2.0 é distribuído sob a
licença MIT no Hugging Face, e os autores do Fake.Br Corpus pedem a citação dos
seus artigos (Monteiro et al., PROPOR 2018; Silva et al., Expert Systems with
Applications, 2020). Alguns arquivos congelados trazem títulos e trechos curtos
de notícias dos dois corpora: `outputs/freeze/extrativa_eval_flags.csv`
(títulos de notícias verdadeiras do FakeRecogna 2.0, usados como chave de
correspondência), `outputs/freeze/banca_2026-09/x12_*.csv` e
`apendice_c_amostras.csv` (trechos de até 420 caracteres) e a Figura 8. Os
arquivos `24_xai_triangulation_top_tokens.csv` trazem as vinte palavras
apontadas por cada método em cada notícia explicada. Esses
textos pertencem aos veículos e às agências que os publicaram e seguem as
condições dos corpora de origem; a licença MIT deste repositório cobre o
código.

## 19. Autoria e contato

Autor: Guilherme de Oliveira Silva (`guilherme.oliveirasilva@gmail.com`).
