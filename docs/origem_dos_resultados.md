# Origem das tabelas, das figuras e dos números da dissertação

Este documento indica o arquivo de origem de cada tabela, figura e número da
dissertação. A numeração é a da versão final do texto, que é corrida: Tabelas
1 a 33, Quadros 1 a 9 e Figuras 1 a 8. As seções citadas (por exemplo, "Seção
5.3.3") são as da dissertação.

Os valores de desempenho do texto são médias de cinco execuções, que diferem
só na semente do treinamento (42, 7, 2024, 123 e 999) e usam a mesma partição
dos dados. Essas execuções e as conferências feitas a partir delas foram
rodadas em dezembro de 2026 e estão em cinco pastas de `outputs/freeze/`,
descritas na seção 1.2. Os arquivos de setembro de 2026 continuam no
repositório e seguem como origem das contagens dos corpora, das auditorias,
das sondas de atalho no FakeRecogna 2.0, das amostras do Apêndice C e de
quatro análises feitas uma vez só (seção 6.1).

Os arquivos estão em `outputs/freeze/`, e os caminhos abaixo são relativos a
essa pasta:

- `banca_2026-09/`: tabelas, predições por notícia e figuras dos experimentos
  rodados em setembro de 2026;
- `metrics/`: cópia das saídas de `scripts/run_all.py` e de outros arquivos de
  origem usados no texto;
- "(raiz)": insumo congelado, gravado direto em `outputs/freeze/` (seção 1.1);
- `logs/`: dois registros de execução de setembro de 2026;
- arquivo citado só pelo nome: resultado agregado das cinco execuções ou das
  conferências. O começo do nome indica a pasta:

| Começo do nome | Pasta |
| --- | --- |
| `tabela_`, `conferencia`, `epocas_rodadas`, `noticias_que_mudam`, `semente42_vs_congelado` | `cinco_execucoes_2026-12/agregado/` |
| `36_` | `cinco_execucoes_2026-12_complementos/complementos/` |
| `37_`, `39_`, `40_xai_` (menos `40_xai_chance_`) | `cinco_execucoes_2026-12_grupo3/agregado/` |
| `38_` | `cinco_execucoes_2026-12_grupo3/complementos/` |
| `40_xai_chance_` | `cinco_execucoes_2026-12_grupo3_referencia/referencia_sorteio/` |
| `41_` | `cinco_execucoes_2026-12_ano_fonte/ano_fonte/` |

Os arquivos de uma execução ficam em pastas `seed_<S>/`, em que `<S>` é a
semente do treinamento, e aparecem abaixo com o caminho completo.

O `README.md` relaciona cada script ao experimento que executa e aos arquivos
que produz (seção 6) e traz a ordem de execução e as dependências entre os
scripts (seção 9).

## 1. Insumos e cópias congeladas

### 1.1 Insumos

Os insumos são gravados em `outputs/freeze/` pelo script
`19_freeze_artifacts.py`, com exceção de `extrativa_eval_flags.csv`, gravado
pelo script 22. As duas últimas linhas da tabela abaixo e o arquivo
`metrics/integrity_counts_from_logs.csv`, que traz as contagens da Tabela 1,
não têm script neste repositório.

| Arquivo | Conteúdo |
| --- | --- |
| `freeze_manifest.json` | hash de commit do repositório em que o trabalho foi desenvolvido, que não é este; revisão da Abstrativa no Hugging Face (`0247b2ef…`; a da Extrativa não foi registrada, e a cópia guardada na máquina dos experimentos é a `6626f2b2…`); SHA-256 da Abstrativa preparada (`32b8b47b…`); contagens, semente e versões de ambiente |
| `split_indices_official.csv` | posição de cada notícia da Abstrativa preparada e o conjunto em que ela está (treinamento, validação, teste) |
| `dataset_fingerprint.csv` | SHA-1 de cada texto, com o conjunto e a classe |
| `partition_distribution.csv` | número de notícias, classes e comprimentos por conjunto (Tabela 23) |
| `overlap_fakerecogna_fakebr.csv` | notícias com texto idêntico ou quase idêntico entre o FakeRecogna 2.0 e o Fake.Br Corpus (duas no treinamento, uma delas idêntica; nenhuma na validação e no teste) |
| `checksums_fakebr.csv` | SHA-256 do arquivo `pre-processed.csv` distribuído com o Fake.Br Corpus, na cópia local, com o fim de linha do Windows (os experimentos usam a versão da última linha desta tabela) |
| `checksums_metrics.csv` | SHA-256 das tabelas de métricas no congelamento de setembro de 2026 |
| `requirements.freeze.txt` | versões exatas das bibliotecas do ambiente (Quadro 8) |
| `extrativa_eval_flags.csv` | para cada notícia da Extrativa, o conjunto da partição principal em que está a notícia correspondente |
| `metrics/` | cópia dos demais arquivos de origem de setembro de 2026, com a conferência contra `checksums_metrics.csv` em `metrics/_conferencia.csv` (54 iguais; 6 regravados depois) |
| `checksums_fakebr_size_normalized.csv` | SHA-256 de cada um dos 7.200 textos da versão truncada do Fake.Br Corpus, que é a usada nos experimentos |

### 1.2 Cópias congeladas das cinco execuções

Cada pasta traz `SHA256.csv`, com o tamanho e a soma SHA-256 de cada arquivo,
e `manifesto_congelamento.json`, com a data, o commit do repositório de
desenvolvimento e o que a pasta guarda.

| Pasta | Conteúdo | Scripts |
| --- | --- | --- |
| `cinco_execucoes_2026-12/` | `seed_<S>/`: tabelas, predições por notícia (`predictions/`) e um manifesto por script, para cada semente; `agregado/`: médias, desvios-padrão, intervalos de confiança, testes e conferências; `validacao_cruzada/`: os três classificadores principais nas mesmas cinco divisões; `cadeia.csv`: registro de cada etapa da cadeia | 17, 20, 21, 23, 24, 25, 27, 29, 30 e 33 com `--train-seed`; 34 (agregação); 35; `run_cinco_execucoes.ps1` |
| `cinco_execucoes_2026-12_complementos/` | `complementos/`: seis conferências feitas em CPU a partir das predições gravadas ou com a regressão logística; `cinco_execucoes_epocas/seed_<S>/`: sentido inverso repetido com os limites de 30 e de 10 épocas | 36; 17 com `--epochs-deep 30 --epochs-bert 10` |
| `cinco_execucoes_2026-12_grupo3/` | `seed_<S>/`: texto sem o pré-processamento, remoção conjunta, comprimento igualado e explicabilidade com cem notícias, para cada semente; `agregado/`: médias, intervalos e conferências; `complementos/`: sondas de atalho no Fake.Br Corpus; `cadeia.csv` | 39, 21 com `--targets-from configs/xai_targets_100.csv --deletion-test`, 37, 38 e 40; `run_grupo3.ps1` |
| `cinco_execucoes_2026-12_grupo3_referencia/` | `referencia_sorteio/`: concordância esperada entre duas listas de vinte palavras sorteadas da mesma notícia | 40 com `--chance-reference` |
| `cinco_execucoes_2026-12_ano_fonte/` | `ano_fonte/`: desempenho por ano de publicação e por fonte nas cinco execuções | 41 |

Cada manifesto de `seed_<S>/` registra os argumentos do script, a semente do
treinamento e a da partição, o ambiente, a soma SHA-256 dos textos de cada
conjunto e, nos scripts que treinam, as épocas rodadas em cada treinamento. A
seção 6.2 explica os campos `git_commit` e `codigo_sha256`.

## 2. Tabelas, figuras e quadros dos Capítulos 3, 4 e 5

As Figuras 1, 3 e 5 são esquemas, e os Quadros 1, 2, 3, 4, 5 e 7 são de texto,
sem arquivo de dados.

| Elemento | Arquivos |
| --- | --- |
| Figura 2 | `banca_2026-09/publicacoes_por_ano.csv`; termos, filtros e bases não consultadas em `banca_2026-09/publicacoes_consulta.json` |
| Tabela 1 | `metrics/integrity_counts_from_logs.csv`, `freeze_manifest.json` (raiz); teste por classe em `partition_distribution.csv` (raiz); Extrativa preparada em `banca_2026-09/25_version_leakage_overlap.csv` |
| Quadro 6 | `banca_2026-09/apendice_c_amostras.csv` |
| Tabela 2 e Figura 4 | `banca_2026-09/25_class_by_year_full.csv` |
| Tabela 3 | `tabela_03_valores.csv` |
| Tabela 4 | `tabela_04_mcnemar_resumo.csv`; o teste de cada execução em `tabela_04_mcnemar_por_execucao.csv` |
| Tabela 5 | `tabela_05_valores.csv`, `tabela_05_diferencas.csv`; regressão logística treinada no Fake.Br Corpus em `36_inverse_logreg.csv` |
| Tabela 6 | `tabela_06_por_classe.csv`; regressão logística treinada no Fake.Br Corpus em `36_inverse_logreg.csv` |
| Figura 6 | média, nas cinco execuções, de `cinco_execucoes_2026-12/seed_<S>/cm_ood_{tfidf_logreg,ens2,bertimbau_ft}_fakebr_cm.csv` e de `cm_ood_inverse_{ens2,bert_ft}_cm.csv`, na mesma pasta; regressão logística treinada no Fake.Br Corpus em `36_inverse_logreg.csv` |
| Tabela 7 | `tabela_07_calibracao.csv`; regressão logística treinada no Fake.Br Corpus em `36_inverse_logreg.csv` |
| Tabela 8 | `39_original_text.csv`, `39_original_text_differences.csv` |
| Tabela 9 | `tabela_08_valores.csv`, `tabela_08_diferencas.csv`; número de notícias de cada teste em `cinco_execucoes_2026-12/seed_<S>/26_temporal_window.csv` |
| Tabela 10 | `tabela_09_valores.csv`, `tabela_09_diferencas.csv` |
| Tabela 11 | `tabela_10_valores.csv`, `tabela_10_diferencas.csv` |
| Tabela 12 | `tabela_11_valores.csv`, `tabela_11_diferencas.csv` |
| Tabela 13 | `37_values.csv`, `37_differences.csv` |
| Tabela 14 | `37_values.csv`, `37_differences.csv`, `37_length_fakebr.csv` |
| Figura 7 | `tabela_08_diferencas.csv` a `tabela_11_diferencas.csv`, `37_differences.csv` |
| Tabela 15 | `banca_2026-09/04_logodds_abstrativa_train_n1_top_{0,1}.csv` |
| Tabela 16 | `metrics/23_shortcut_probes.csv`, `banca_2026-09/23_shortcut_probes_metadata_decomposed.csv`; ano como categoria em `36_year_probe.csv` |
| Tabela 17 | `38_fakebr_probes.csv` |
| Tabela 18 | `banca_2026-09/25_version_leakage_overlap.csv` |
| Tabela 19 | `tabela_15_valores.csv`, `tabela_15_diferencas.csv`; regressão logística na Extrativa inteira em `banca_2026-09/25_version_leakage_baseline.csv` |
| Tabela 20 | `40_xai_jaccard_summary.csv`; linha das listas sorteadas em `40_xai_chance_summary.csv` |
| Tabela 21 | `40_xai_deletion_summary.csv`, `40_xai_deletion_group_differences.csv` |
| Tabela 22 | `banca_2026-09/x12_token_frequency.csv` |
| Figura 8 | `banca_2026-09/x12_flips_masking.csv` |

Os arquivos `tabela_NN_…` de `cinco_execucoes_2026-12/agregado/` levam no
nome a numeração que o texto tinha quando as cinco execuções foram rodadas.
A correspondência com a numeração final é esta:

| Arquivo | Tabelas da versão final |
| --- | --- |
| `tabela_03_…` | 3, 24 e 25 |
| `tabela_04_…` | 4 e 27 |
| `tabela_05_…` | 5 e 32 |
| `tabela_06_…` | 6 |
| `tabela_07_…` | 7 |
| `tabela_08_…` | 9 e 33 |
| `tabela_09_…` | 10 e 33 |
| `tabela_10_…` | 11 e 33 |
| `tabela_11_…` | 12 e 33 |
| `tabela_15_…` | 19 e 32 |
| `tabela_20_…` | 26 |

Em cada arquivo `…_valores.csv`, as colunas `f1_s42` a `f1_s999` trazem o F1
macro de cada execução, e as demais, a média e o desvio-padrão de cada medida.
Em cada `…_diferencas.csv`, as colunas `dif_s42` a `dif_s999` trazem a
diferença de cada execução, seguidas da média, do intervalo de confiança de
95% pela distribuição *t* e do teste *t* pareado com a correção de Holm.

As imagens das figuras são geradas pelo script `32_figures_defesa.py` e estão
em `banca_2026-09/figuras/`. Os nomes dos arquivos vêm de uma numeração
anterior do texto:

| Figura | Imagem |
| --- | --- |
| Figura 1 | `fig_2_1_representacoes.png` |
| Figura 2 | `fig_1_1_publicacoes.png` |
| Figura 3 | `fig_4_1_fluxograma.png` |
| Figura 4 | `fig_4_2_classe_ano.png` |
| Figura 5 | `fig_4_3_configuracoes.png` |
| Figura 6 | `fig_5_1_matrizes_ood.png` |
| Figura 7 | `fig_5_2_controles.png` |
| Figura 8 | `fig_5_4_exemplos_mascara.png` |

## 3. Números citados no texto sem tabela própria

| Seção | Número citado | Arquivo |
| --- | --- | --- |
| 4.2.1 | notícias verdadeiras que terminam com "</s>"; endereço do site por classe; sites nas duas classes; campo de data preenchido | corpus na revisão registrada em `freeze_manifest.json` (raiz), com `dataset_fingerprint.csv` (raiz); contagem direta, sem arquivo próprio |
| 4.2.1 | fórmulas de checagem no começo dos textos falsos do teste | `scripts/28_corpus_samples.py` (a contagem está no Apêndice C) |
| 4.2.1 | notícias com data lida e sem data lida, por classe | `banca_2026-09/25_class_by_year_full.csv` |
| 4.2.2 | notícias do Fake.Br Corpus por classe | `checksums_fakebr_size_normalized.csv` (raiz) |
| 4.2.2 | notícias com texto idêntico ou quase idêntico entre os corpora | `overlap_fakerecogna_fakebr.csv` (raiz) |
| 4.3 a 4.8 e Quadro 9 | valores de treinamento e parâmetros do método | `configs/config.yaml`, os módulos de `src/fakerecogna2/` e `scripts/_training.py` |
| 4.4 | pesos atualizados no ajuste do BERTimbau | `src/fakerecogna2/models/bertimbau_finetune.py` (soma das camadas atualizadas; `metrics/22_deployment_metrics.csv` conta também uma camada que não é atualizada) |
| 4.6 | notícias do teste do Fake.Br Corpus | `cinco_execucoes_2026-12/seed_<S>/17_fakebr_indomain.csv` |
| 4.7.2 | notícias da janela temporal e da janela balanceada | `cinco_execucoes_2026-12/seed_<S>/26_temporal_window_conditions.csv` |
| 4.7.3 | comprimento médio por classe no treinamento, antes e depois do resumo | `cinco_execucoes_2026-12/seed_<S>/28_symmetric_summarization_lengths.csv` |
| 4.7.7 | notícias do Fake.Br Corpus com categoria e com ano lidos dos metadados | `38_fakebr_categories_by_class.csv`, `38_fakebr_years_by_class.csv` |
| 4.8 | as cem notícias explicadas, 25 de cada grupo | `configs/xai_targets_100.csv` |
| 4.8 e 5.6.1 | notícias com vinte palavras diferentes ou menos | `40_xai_news_counts.csv` |
| 4.9 e 5.1 | notícias do teste com URL de origem, por classe, e notícias com a mesma URL de alguma notícia do treinamento ou da validação | `36_shared_source_counts.csv` |
| 5.1 | F1 macro sem as notícias com a URL em comum e revocação das notícias falsas com e sem a URL em comum | `36_shared_source.csv`, `36_shared_source_differences.csv`, `36_shared_source_recall.csv` |
| 5.1 | desvio-padrão entre as execuções, ECE e escore de Brier | `tabela_03_valores.csv` |
| 5.1 | teste *t* pareado entre os classificadores e diferença para a regressão logística | `tabela_04_diferencas.csv` |
| 5.1 | pares que diferem em cada execução, entre os seis classificadores da hipótese H1 | `tabela_04_mcnemar_h1_por_execucao.csv` |
| 5.1 | validação cruzada dos três classificadores principais | `tabela_20_validacao_cruzada.csv` |
| 5.1 e nota da Tabela 24 | F1 macro de um treinamento sozinho de cada rede | `cinco_execucoes_2026-12/seed_<S>/33_iid_deep_single_trainings.csv` |
| 5.2 | acurácia, confiança média e confiança média nos erros no outro corpus | `tabela_05_valores.csv`, `tabela_07_calibracao.csv`, `36_inverse_logreg.csv` |
| 5.2 | ECE em distribuição no Fake.Br Corpus | `36_fakebr_calibration.csv` |
| 5.2 | sentido inverso com os limites de 30 e de 10 épocas | `36_inverse_epochs.csv`, `36_inverse_epochs_differences.csv`; cada execução em `cinco_execucoes_2026-12_complementos/cinco_execucoes_epocas/seed_<S>/` |
| 5.2 | notícias do teste do Fake.Br Corpus com o par no treinamento e F1 macro nessas notícias e nas demais | `36_fakebr_pairs_counts.csv`, `36_fakebr_pairs.csv`, `36_fakebr_pairs_differences.csv` |
| 5.2 | revocação por classe e ECE com o texto sem o pré-processamento | `39_original_text.csv` |
| 5.2 | notícias com o fim cortado pelo limite de 200 *tokens* | `cinco_execucoes_2026-12_grupo3/seed_<S>/39_original_text_tokens.csv` |
| 5.3.1 | diferença da janela temporal em 50 sorteios das amostras, na regressão logística | `36_window_resampling.csv`, `36_window_resampling_draws.csv` |
| 5.3.3 | notícias com pistas temporais e pistas por notícia, por classe | `cinco_execucoes_2026-12/seed_<S>/27_temporal_masking_coverage.csv` |
| 5.3.3 | pistas temporais por tipo e por classe | `banca_2026-09/27_temporal_masking_coverage_by_type.csv` |
| 5.3.3, 5.3.4 e 5.6.4 | notícias que mudam de classificação com os mascaramentos, em cada execução | `noticias_que_mudam_de_classificacao.csv` |
| 5.3.4 | notícias com nomes e nomes por notícia, por classe | `cinco_execucoes_2026-12/seed_<S>/30_entity_masking_coverage.csv` |
| 5.3.4 | revocação por classe no mascaramento dos nomes | `tabela_11_valores.csv` |
| 5.3.4 e 6.2.3 | nomes por notícia nas notícias que mudam de classificação | `cinco_execucoes_2026-12/seed_<S>/predictions/preds_entity_masking.csv` (coluna `n_entidades`) |
| 5.3.5 | queda da remoção conjunta comparada com a soma das três quedas em separado | `37_joint_vs_sum.csv`; cada execução em `37_joint_vs_sum_by_seed.csv` |
| 5.3.6 | número de palavras por classe antes e depois do corte e notícias cortadas | `cinco_execucoes_2026-12_grupo3/seed_<S>/37_length_equalization.csv` |
| 5.3.6 | sonda de comprimento com o texto original e com o comprimento igualado | `cinco_execucoes_2026-12_grupo3/seed_<S>/37_length_probe.csv` |
| 5.3.6 | queda entre o teste principal e o Fake.Br Corpus com o comprimento igualado | `37_length_fakebr.csv` |
| 5.4 | ocorrências de "circula redes sociais" e palavras mais associadas às notícias falsas | `banca_2026-09/04_logodds_abstrativa_train_n{1,2,3}_top_1.csv` |
| 5.4 | notícias do teste restrito a 2020 e 2021 | `banca_2026-09/23_shortcut_probes_metadata_decomposed.csv`, `metrics/23_test_support_by_year.csv` |
| 5.4 | notícias do teste com data lida, por classe | `36_year_probe.csv`, `metrics/23_test_support_by_year.csv` |
| 5.4 | grafias da categoria por classe e notícias sem categoria | corpus na revisão registrada; contagem direta, sem arquivo próprio |
| 5.4 | notícias do Fake.Br Corpus por ano e por classe | `38_fakebr_years_by_class.csv` |
| 5.5 | notícias da Extrativa com texto idêntico ao de uma notícia do treinamento | `banca_2026-09/25_version_leakage_overlap.csv` |
| 5.5 | diferença entre a Extrativa e o teste principal | `tabela_15_diferencas.csv` |
| 5.6.1 | notícias dos grupos de erro classificadas corretamente nas outras execuções | `40_xai_group_stability.csv` |
| 5.6.1 | diferenças do coeficiente entre os grupos de acerto e de erro | `40_xai_jaccard_group_differences.csv`, `40_xai_chance_group_differences.csv` |
| 5.6.1 | palavras em comum nas listas de vinte e valor das listas sorteadas | `40_xai_chance_summary.csv` |
| 5.6.1 | concordância entre repetições do LIME | `metrics/I_lime_stability.csv` |
| 5.6.2 | notícias em que a classe muda com a retirada das palavras e diferenças por grupo | `40_xai_deletion_summary.csv`, `40_xai_deletion_group_differences.csv` |
| 5.6.3 | palavras apontadas pelo LIME e trechos lidos | `metrics/15_lime_records.csv`, `banca_2026-09/x12_token_context.csv` |
| 5.6.4 | as 98 notícias lidas, que são as da execução de semente 42, e o comprimento delas e do teste | `banca_2026-09/x12_flips_masking.csv`, `cinco_execucoes_2026-12/seed_<S>/28_symmetric_summarization_lengths.csv` |
| 6.3 | treinamentos que foram até o limite de épocas | `epocas_rodadas.csv`; sentido inverso com mais épocas em `36_inverse_epochs_by_seed.csv` |
| 6.3 | corte do Attention Rollout depois do preenchimento | `src/fakerecogna2/explainability/attention_rollout.py` |

Os Capítulos 6 e 7 e o resumo repetem números dos Capítulos 4 e 5, e a origem
é a da seção em que o número aparece primeiro.

## 4. Tabelas e quadros dos apêndices

A última coluna dá o script que produz o arquivo ou, nas saídas de
`scripts/run_all.py`, a etapa.

| Elemento | Arquivos | Script ou etapa |
| --- | --- | --- |
| Quadro 8 | `requirements.freeze.txt` (raiz), `freeze_manifest.json` (raiz) | script 19 |
| Tabela 23 | `partition_distribution.csv` (raiz) | script 19 |
| Quadro 9 | `configs/config.yaml`, os módulos de `src/fakerecogna2/` e `scripts/_training.py` | |
| Tabela 24 | `tabela_03_valores.csv`; precisão e revocação de cada execução em `cinco_execucoes_2026-12/seed_<S>/33_iid_{baselines,deep,plm_bert_large,plm_xlm_r,plm_mdeberta}.csv` | scripts 33 e 34 |
| Tabela 25 | `tabela_03_valores.csv` (colunas `f1_s42` a `f1_s999`) | scripts 33 e 34 |
| Tabela 26 | `tabela_20_validacao_cruzada.csv`; a coluna do *ensemble* CNN+LSTM vem de `metrics/13_cross_validation.csv` | script 35; etapa 7 de `run_all.py` |
| Tabela 27 | `tabela_04_mcnemar_resumo.csv`, `tabela_04_diferencas.csv` | script 34 |
| Tabela 28 | `metrics/22_deployment_metrics.csv` | etapa 14 de `run_all.py` |
| Tabela 29 | `41_by_year.csv`; cada execução em `41_by_year_by_seed.csv` | script 41 |
| Tabela 30 | `41_by_source.csv`; cada execução em `41_by_source_by_seed.csv` | script 41 |
| Tabela 31 | `metrics/preprocessing_ablation.csv` | etapa 15 de `run_all.py` |
| Tabela 32 | `tabela_05_valores.csv`, `tabela_15_valores.csv`, `39_original_text_by_seed.csv`; regressão logística em `36_inverse_logreg.csv` e em `banca_2026-09/25_version_leakage_baseline.csv` | scripts 34, 36 e 39 |
| Tabela 33 | `tabela_08_diferencas.csv` a `tabela_11_diferencas.csv` (colunas `dif_s42` a `dif_s999`); remoção conjunta e comprimento igualado calculados de `37_values_by_seed.csv` | scripts 34 e 37 |
| Amostras do Apêndice C | `banca_2026-09/apendice_c_amostras.csv` | script 28 |

## 5. Arquivos congelados que o texto não usa

Com as cinco execuções, deixaram de ser a origem dos números do texto as
tabelas de setembro de 2026 dos experimentos que dependem do treinamento. São,
em `banca_2026-09/`, os arquivos de números 17, 24 e 26 a 31 (menos
`27_temporal_masking_coverage_by_type.csv`), `bertimbau_ft_multiseed.csv`, as
matrizes `cm_ood_…` e as predições `preds_…`; e, em `metrics/`,
`16_final_results.csv`, `13_bootstrap_ci.csv`, `13_calibration.csv`,
`13_mcnemar_pairwise_holm.csv`, os arquivos `…_multiseed.csv`, as matrizes
`cm_…` e as tabelas `error_distrib_…`. Eles continuam no repositório.
A execução de semente 42 repete o treinamento de setembro: nas doze tabelas de
predições comparadas, o rótulo e a predição de cada notícia são iguais, e a
probabilidade difere na sexta casa decimal em três delas
(`semente42_vs_congelado.csv`).

Também não são usados pelo texto:

- `tabela_16_explicabilidade_cinco_execucoes.csv` e os arquivos
  `24_xai_triangulation_…` de `cinco_execucoes_2026-12/seed_<S>/`, da
  comparação entre os métodos de explicabilidade com doze notícias. O texto
  usa a comparação com cem notícias, de `cinco_execucoes_2026-12_grupo3/`;
- `17_cross_dataset_delta.csv`, em `banca_2026-09/`, e
  `seqlen_ablation.csv` e `21_paraphrasing_equalizer.csv`, em `metrics/`;
- `41_single_years.csv`, com o desempenho por ano dos outros classificadores;
- os dois registros de `logs/`. Os treinamentos que foram até o limite de
  épocas são contados em `epocas_rodadas.csv`.

Ficaram fora da versão final do texto cinco análises de `run_all.py`:

| Análise | Arquivos |
| --- | --- |
| Treinamento e teste só com a versão Extrativa | `metrics/abstrativa_vs_extrativa.csv` |
| Curva de aprendizado | `metrics/learning_curve.csv` |
| Reparticionamentos da Abstrativa (por fonte, por período e estratificado por classe, categoria e período) | `metrics/14_{source,temporal,anti_bias}_split.csv`, `metrics/cm_{source,temporal,anti_bias}_per_class.csv` |
| Desempenho por faixa de comprimento | `metrics/performance_by_length.csv` |
| Perturbações do texto e retrotradução | `metrics/19_adversarial_robustness.csv` |

Essas cinco análises foram feitas com o codificador alterado descrito na
seção 6, e os valores delas não são comparáveis com os da dissertação.

## 6. Versões do código

### 6.1 Saídas de `run_all.py`

As saídas de `run_all.py` guardadas em `metrics/` foram geradas com uma versão
anterior do código, em que o ajuste do BERTimbau alterava o codificador usado
pelo *ensemble* e apresentava as notícias sempre na mesma ordem. Na versão
final, o ajuste não altera o codificador, a ordem das notícias é sorteada no
ajuste dos quatro modelos de linguagem, e a semente é aplicada antes da criação
de cada rede (as mudanças estão em `docs/experiment_overview.md`). Por isso a
versão final de `run_all.py` não devolve os mesmos valores.

Dessas saídas, o texto usa quatro: o custo de inferência (Tabela 28), as
variantes do pré-processamento (Tabela 31), a coluna do *ensemble* CNN+LSTM na
validação cruzada (Tabela 26) e as saídas do LIME (Seções 5.6.1 e 5.6.3). Nas
saídas do LIME e nas cinco análises da seção 5, o resultado vem do codificador
alterado. O *ensemble* de três redes da medida das repetições do LIME
(`metrics/I_lime_stability.csv`) foi treinado antes das cinco execuções e não
é o de nenhuma delas.

Em `metrics/16_final_results.csv`, linhas foram recalculadas das matrizes de
confusão da mesma execução, e em `metrics/13_mcnemar_pairwise_holm.csv`, a
correção de Holm foi refeita, por scripts que ficam fora deste repositório.

### 6.2 Código das cinco execuções

Os manifestos das cinco execuções trazem dois campos sobre o código. O campo
`git_commit` é o commit do repositório em que o trabalho foi desenvolvido, que
não é este, e não tem correspondente aqui. O campo `codigo_sha256` é uma soma
calculada sobre o conteúdo dos arquivos de `scripts/`, `src/` e `configs/`,
sem os da agregação e os das cadeias
(`fakerecogna2.utils.runs.code_fingerprint`). A agregação exige a mesma soma
nos manifestos de todas as sementes de uma etapa.

Há quatro somas nos manifestos, uma por etapa, porque cada etapa acrescentou
arquivos:

| Etapa | Começo de `codigo_sha256` | O que entrou depois da etapa anterior |
| --- | --- | --- |
| Cinco execuções, validação cruzada e sentido inverso com mais épocas | `d3f16ac5` | |
| Conferências do script 36 | `76c7b60a` | script 36 e o módulo `evaluation/limitation_checks.py` |
| Scripts 37, 38, 39 e explicabilidade com cem notícias | `6bbf1a7a` | scripts 37 a 39, os módulos que eles usam, a lista das cem notícias e a opção `--deletion-test` do script 21 |
| Desempenho por ano e por fonte | `386b86ba` | script 41, o módulo `evaluation/year_source.py` e a versão final do script 32 |

Entre a primeira etapa e a última, três arquivos que já existiam mudaram. O
script 21 ganhou a opção `--deletion-test`, desligada por padrão, e sem ela o
resultado é o de antes. O script 32 passou a ler as cinco execuções nas
Figuras 6 e 7 e teve o texto da Figura 3 atualizado. O módulo `utils/runs.py`
ganhou nomes na lista dos arquivos que ficam fora da soma. Os demais scripts e
módulos usados nas cinco execuções estão neste repositório como estavam quando
elas foram rodadas.

A soma calculada neste repositório não coincide com nenhuma das quatro. O
cálculo inclui o arquivo que traz o número da versão do pacote
(`src/fakerecogna2/__init__.py`) e, no repositório de desenvolvimento, quatro
scripts de manutenção que não fazem parte deste.

## 7. Predições dos classificadores por notícia

As cinco execuções guardam a predição de cada classificador para cada notícia
avaliada (arquivos `preds_*.csv`), em cada semente:

| Avaliação | Arquivos |
| --- | --- |
| Desempenho em distribuição dos dezessete classificadores | `cinco_execucoes_2026-12/seed_<S>/predictions/preds_iid_{baselines,deep,plm_bert_large,plm_xlm_r,plm_mdeberta}.csv` |
| Do FakeRecogna 2.0 para o Fake.Br Corpus | `preds_direct_fakebr_ens2_baseline.csv` e `preds_bert_ft_clean_ood_fakebr.csv`, na mesma pasta |
| Do Fake.Br Corpus para o FakeRecogna 2.0 | `preds_inverse_fakebr_indomain.csv` e `preds_inverse_main_test.csv`, na mesma pasta; regressão logística em `cinco_execucoes_2026-12_complementos/complementos/predictions/`; repetição com mais épocas em `cinco_execucoes_2026-12_complementos/cinco_execucoes_epocas/seed_<S>/predictions/` |
| Janela temporal, resumo das duas classes e mascaramentos | `preds_temporal_window_*.csv`, `preds_symmetric_summarization.csv`, `preds_temporal_masking.csv` e `preds_entity_masking.csv`, na pasta da primeira linha |
| Versão Extrativa | `preds_extrativa_clean_eval.csv` e `preds_bert_ft_clean_ood_extrativa.csv`, na pasta da primeira linha |
| Validação cruzada da regressão logística e do BERTimbau ajustado | `cinco_execucoes_2026-12/validacao_cruzada/predictions/preds_cv_fold<k>.csv` |
| Remoção conjunta e comprimento igualado | `cinco_execucoes_2026-12_grupo3/seed_<S>/predictions/preds_joint_length.csv` e `preds_joint_length_fakebr.csv` |
| Texto sem o pré-processamento | `preds_original_text_main_test.csv` e `preds_original_text_fakebr.csv`, na pasta da linha anterior |

Cada arquivo traz o rótulo, a predição de cada classificador em cada condição
e, quando disponível, a probabilidade da classe falsa. Nas avaliações com
notícias da Abstrativa, a coluna `pos_full` dá a posição da notícia depois da
preparação, a mesma de `split_indices_official.csv` (raiz), e a coluna
`test_pos`, a posição dentro do teste. Com esses
arquivos, as métricas, as matrizes de confusão, os testes e os intervalos de
confiança podem ser recalculados sem treinar de novo. Os scripts 34, 36 e 41
fazem isso.

As sondas de atalho não guardam as predições. A explicabilidade guarda, para
cada notícia e método, as vinte palavras apontadas
(`24_xai_triangulation_top_tokens.csv`) e a queda da probabilidade com a
retirada delas (`24_xai_deletion_per_example.csv`), em
`cinco_execucoes_2026-12_grupo3/seed_<S>/`.

## 8. Arquivos sem script próprio e opções de execução

A auditoria lexical no treinamento (Tabela 15) é executada pelo script 06 com
as opções `--logodds-only` e `--train-only`:

```powershell
python scripts/06_statistical_analysis.py --logodds-only --train-only
```

Dois arquivos de origem não têm script próprio:

- `banca_2026-09/27_temporal_masking_coverage_by_type.csv`, das pistas
  temporais por tipo e por classe, usa os padrões de
  `src/fakerecogna2/preprocessing/temporal_masking.py`;
- `banca_2026-09/23_shortcut_probes_metadata_decomposed.csv`, da sonda de
  metadados repetida só com a categoria, só com a indicação de data não lida e
  com o ano junto da indicação, usa a mesma construção de
  `src/fakerecogna2/models/shortcut_probes.py`.

Os scripts gravam em `outputs/metrics/`. A cópia de
`cinco_execucoes_2026-12/` em `outputs/freeze/` é feita pelo script 34 com a
opção `--freeze`, e as outras quatro pastas da seção 1.2 foram copiadas à
parte. Uma execução por semente usa a opção `--train-seed`, e a pasta de saída
é escolhida com `--run-root`:

```powershell
python scripts/24_temporal_masking.py --train-seed 7 --run-root cinco_execucoes
python scripts/34_aggregate_five_runs.py
```

Os scripts 23, 24, 25, 27 e 29 aceitam `--skip-ensemble` e `--skip-bert`, para
execução parcial.
