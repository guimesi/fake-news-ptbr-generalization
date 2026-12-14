# Origem das tabelas, das figuras e dos números da dissertação

Este documento indica o arquivo de origem de cada tabela, figura e número da
dissertação. A numeração é a da versão final do texto, que é corrida: Tabelas
1 a 25, Quadros 1 a 9 e Figuras 1 a 8. As seções citadas (por exemplo, "Seção
5.3.3") são as da dissertação.

Os arquivos estão em `outputs/freeze/`, e os caminhos abaixo são relativos a
essa pasta:

- arquivo sem pasta indicada: está em `banca_2026-09/`, que guarda as tabelas,
  as respostas por notícia e as figuras dos experimentos da versão de defesa;
- `metrics/`: cópia das saídas de `scripts/run_all.py` e dos demais arquivos de
  origem usados no texto;
- "(raiz)": insumo congelado, gravado direto em `outputs/freeze/` (seção 1);
- `logs/`: dois registros de execução.

O `README.md` relaciona cada script ao experimento que executa e aos arquivos
que produz (seção 6) e traz a ordem de execução e as dependências entre os
scripts (seção 9).

## 1. Insumos congelados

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
| `partition_distribution.csv` | número de notícias, classes e comprimentos por conjunto (Tabela 18) |
| `overlap_fakerecogna_fakebr.csv` | notícias com texto idêntico ou quase idêntico entre o FakeRecogna 2.0 e o Fake.Br Corpus (duas no treinamento, uma delas idêntica; nenhuma na validação e no teste) |
| `checksums_fakebr.csv` | SHA-256 do arquivo `pre-processed.csv` distribuído com o Fake.Br Corpus, na cópia local, com o fim de linha do Windows (os experimentos usam a versão da última linha desta tabela) |
| `checksums_metrics.csv` | SHA-256 das tabelas de métricas no momento do congelamento |
| `requirements.freeze.txt` | versões exatas das bibliotecas do ambiente (Quadro 8) |
| `extrativa_eval_flags.csv` | para cada notícia da Extrativa, o conjunto da partição principal em que está a notícia correspondente |
| `metrics/` | cópia dos demais arquivos de origem citados nas seções 2 a 4, com a conferência contra `checksums_metrics.csv` em `metrics/_conferencia.csv` (54 iguais; 6 regravados depois) |
| `checksums_fakebr_size_normalized.csv` | SHA-256 de cada um dos 7.200 textos da versão truncada do Fake.Br Corpus, que é a usada nos experimentos |

## 2. Tabelas, figuras e quadros dos Capítulos 3, 4 e 5

As Figuras 1, 3 e 5 são esquemas, e os Quadros 1, 2, 3, 4, 5 e 7 são de texto,
sem arquivo de dados.

| Elemento | Arquivos |
| --- | --- |
| Figura 2 | `publicacoes_por_ano.csv`; termos, filtros e bases não consultadas em `publicacoes_consulta.json` |
| Tabela 1 | `metrics/integrity_counts_from_logs.csv`, `freeze_manifest.json` (raiz); teste por classe em `partition_distribution.csv` (raiz); Extrativa preparada em `25_version_leakage_overlap.csv` |
| Quadro 6 | `apendice_c_amostras.csv` |
| Tabela 2 e Figura 4 | `25_class_by_year_full.csv` |
| Tabela 3 | `metrics/16_final_results.csv`, `metrics/13_bootstrap_ci.csv`, `metrics/13_calibration.csv`; outras execuções do BERTimbau ajustado em `bertimbau_ft_multiseed.csv` |
| Tabela 4 | `metrics/13_mcnemar_pairwise_holm.csv` |
| Tabela 5 | `31_direct_fakebr_ens2_baseline.csv`, `17_cross_dataset_ood.csv`, `17_cross_dataset_inverse_ood.csv`, `17_fakebr_indomain.csv`; valor em distribuição da regressão logística em `28_symmetric_summarization.csv` e do BERTimbau ajustado em `bertimbau_ft_multiseed.csv` |
| Tabela 6 | `cm_ood_{tfidf_logreg,ens2}_fakebr_per_class.csv`, `metrics/cm_ood_bertimbau_ft_fakebr_per_class.csv`, `metrics/cm_ood_inverse_{ens2,bert_ft}_per_class.csv` |
| Tabela 7 | `31_calibration_ood_direct_ens2_baseline.csv`, `17_calibration_ood_direct_bert.csv`, `17_calibration_ood_inverse.csv` |
| Figura 6 | `cm_ood_{tfidf_logreg,ens2}_fakebr_cm.csv`, `metrics/cm_ood_bertimbau_ft_fakebr_cm.csv`, `metrics/cm_ood_inverse_{ens2,bert_ft}_cm.csv` |
| Tabela 8 | `26_temporal_window.csv`; diferenças calculadas das predições em `preds_temporal_window_*.csv` |
| Tabela 9 | `28_symmetric_summarization.csv` |
| Tabela 10 | `27_temporal_masking.csv` |
| Tabela 11 | `30_entity_masking.csv` |
| Figura 7 | os das Tabelas 8 a 11 |
| Tabela 12 | `04_logodds_abstrativa_train_n1_top_{0,1}.csv` |
| Tabela 13 | `metrics/23_shortcut_probes.csv`, `23_shortcut_probes_metadata_decomposed.csv` |
| Tabela 14 | `25_version_leakage_overlap.csv` |
| Tabela 15 | `29_extrativa_clean_eval.csv`, `25_version_leakage_baseline.csv`, `17_cross_dataset_ood.csv` |
| Tabela 16 | `24_xai_triangulation_summary.csv` |
| Tabela 17 | `x12_token_frequency.csv` |
| Figura 8 | `x12_flips_masking.csv` |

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
| 4.2.1 | notícias com data lida e sem data lida, por classe | `25_class_by_year_full.csv` |
| 4.2.2 | notícias do Fake.Br Corpus por classe | `checksums_fakebr_size_normalized.csv` (raiz) |
| 4.2.2 | notícias com texto idêntico ou quase idêntico entre os corpora | `overlap_fakerecogna_fakebr.csv` (raiz) |
| 4.3 a 4.8 e Quadro 9 | valores de treinamento e parâmetros do método | `configs/config.yaml`, os módulos de `src/fakerecogna2/` e `scripts/_training.py` |
| 4.4 | pesos atualizados no ajuste do BERTimbau | `src/fakerecogna2/models/bertimbau_finetune.py` (soma das camadas atualizadas; `metrics/22_deployment_metrics.csv` conta também uma camada que não é atualizada) |
| 4.6 | notícias do teste do Fake.Br Corpus | `17_fakebr_indomain.csv` |
| 4.7.2 | notícias da janela temporal e da janela balanceada | `26_temporal_window_conditions.csv` |
| 4.7.3 | comprimento médio por classe no treinamento, antes e depois do resumo | `28_symmetric_summarization_lengths.csv` |
| 5.1 e nota da Tabela 19 | desvio-padrão entre as execuções de cada rede e F1 macro de uma execução | `metrics/iid_multiseed.csv` |
| 5.1 | outras duas execuções do BERTimbau ajustado | `bertimbau_ft_multiseed.csv` |
| 5.1 | menor valor de p antes da correção | `metrics/13_mcnemar_pairwise_holm.csv` |
| 5.3.3 | notícias com pistas temporais e pistas por notícia, por classe | `27_temporal_masking_coverage.csv` |
| 5.3.3 | pistas temporais por tipo e por classe | `27_temporal_masking_coverage_by_type.csv` |
| 5.3.3 e 5.6.3 | notícias que mudam de classificação com o mascaramento das pistas temporais | `preds_temporal_masking.csv`, `x12_flips_masking.csv` |
| 5.3.4 | notícias com nomes e nomes por notícia, por classe | `30_entity_masking_coverage.csv` |
| 5.3.4 | revocação por classe e notícias que mudam de classificação com o mascaramento dos nomes | `preds_entity_masking.csv` |
| 5.4 | ocorrências de "circula redes sociais" e palavras mais associadas às notícias falsas | `04_logodds_abstrativa_train_n{1,2,3}_top_1.csv` |
| 5.4 | notícias do teste restrito a 2020 e 2021 | `23_shortcut_probes_metadata_decomposed.csv`, `metrics/23_test_support_by_year.csv` |
| 5.4 | grafias da categoria por classe e notícias sem categoria | corpus na revisão registrada; contagem direta, sem arquivo próprio |
| 5.5 | notícias da Extrativa com texto idêntico ao de uma notícia do treinamento | `25_version_leakage_overlap.csv` |
| 5.6.1 | notícias com menos de vinte palavras diferentes | `24_xai_triangulation_per_example.csv`, `24_xai_triangulation_top_tokens.csv` |
| 5.6.1 | concordância entre execuções do LIME | `metrics/I_lime_stability.csv` |
| 5.6.2 | palavras apontadas pelo LIME e trechos lidos | `metrics/15_lime_records.csv`, `x12_token_context.csv` |
| 5.6.3 | comprimento das notícias que mudam de classificação e do teste | `x12_flips_masking.csv`, `28_symmetric_summarization_lengths.csv` |
| 6.3 | notícias dos testes da janela balanceada | `26_temporal_window.csv` |
| 6.3 | treinamentos que foram até o limite de épocas de treinamento | `logs/exp_20260929_021927.log`, `logs/exp_20260929_055527.log` |
| 6.3 | corte do Attention Rollout depois do preenchimento | `src/fakerecogna2/explainability/attention_rollout.py` |

## 4. Tabelas e quadros dos apêndices

A última coluna dá a etapa de `scripts/run_all.py` ou o script que produz o
arquivo.

| Elemento | Arquivos | Etapa ou script |
| --- | --- | --- |
| Quadro 8 | `requirements.freeze.txt` (raiz), `freeze_manifest.json` (raiz) | script 19 |
| Tabela 18 | `partition_distribution.csv` (raiz) | script 19 |
| Quadro 9 | `configs/config.yaml`, os módulos de `src/fakerecogna2/` e `scripts/_training.py` | |
| Tabela 19 | `metrics/16_final_results.csv`, `metrics/13_bootstrap_ci.csv`, `metrics/13_calibration.csv` | 3 a 6, 12 e 16 |
| Tabela 20 | `metrics/13_cross_validation.csv` | 7 |
| Tabela 21 | `metrics/13_mcnemar_pairwise_holm.csv` | 6 |
| Tabela 22 | `metrics/22_deployment_metrics.csv` | 14 |
| Tabela 23 | `metrics/error_distrib_ens3_by_year.csv`, `metrics/23_test_support_by_year.csv` | 12; o segundo arquivo vem de `16_shortcut_probes.py` |
| Tabela 24 | `metrics/error_distrib_ens3_by_fonte.csv` | 12 |
| Tabela 25 | `metrics/preprocessing_ablation.csv` | 15 |
| Amostras do Apêndice C | `apendice_c_amostras.csv` | script 28 |

## 5. Arquivos congelados que o texto não usa

As pastas `banca_2026-09/` e `metrics/` contêm ainda arquivos que a
dissertação não usa, entre eles `17_cross_dataset_delta.csv`,
`metrics/seqlen_ablation.csv` e `metrics/21_paraphrasing_equalizer.csv`.

Também ficaram fora da versão final do texto cinco análises de `run_all.py`:

| Análise | Arquivos |
| --- | --- |
| Treinamento e teste só com a versão Extrativa | `metrics/abstrativa_vs_extrativa.csv` |
| Curva de aprendizado | `metrics/learning_curve.csv` |
| Reparticionamentos da Abstrativa (por fonte, por período e estratificado por classe, categoria e período) | `metrics/14_{source,temporal,anti_bias}_split.csv`, `metrics/cm_{source,temporal,anti_bias}_per_class.csv` |
| Desempenho por faixa de comprimento | `metrics/performance_by_length.csv` |
| Perturbações do texto e retrotradução | `metrics/19_adversarial_robustness.csv` |

Essas cinco análises foram feitas com o codificador alterado descrito na
seção 6, e os valores delas não são comparáveis com os da dissertação.

## 6. Saídas de `run_all.py` e a versão do código

As saídas de `run_all.py` guardadas em `metrics/` foram geradas com uma versão
anterior do código, em que o ajuste do BERTimbau alterava o codificador usado
pelo *ensemble* e apresentava as notícias sempre na mesma ordem. Na versão
final, o ajuste não altera o codificador, a ordem das notícias é sorteada no
ajuste dos quatro modelos de linguagem, e a semente é aplicada antes da criação
de cada rede (as mudanças estão em `docs/experiment_overview.md`). Por isso a
versão final de `run_all.py` não devolve os mesmos valores.

Nas cinco análises da seção 5 e nas saídas do LIME (Seções 5.6.1 e 5.6.2), a
diferença vem do codificador alterado. Nas linhas das redes, dos *ensembles* e
dos modelos de linguagem ajustados das Tabelas 3 e 19, e no que se calcula a
partir delas, a diferença vem dos sorteios. A Seção 5.1 traz a variação entre
execuções das redes e do BERTimbau ajustado.

Em `metrics/16_final_results.csv`, linhas foram recalculadas das matrizes de
confusão da mesma execução, e em `metrics/13_mcnemar_pairwise_holm.csv`, a
correção de Holm foi refeita, por scripts que ficam fora deste repositório.

## 7. Predições dos classificadores por notícia

Os experimentos de remoção, a avaliação nos dois conjuntos da Extrativa (Seção
4.7.6) e a avaliação do FakeRecogna 2.0 para o Fake.Br Corpus guardam a
predição de cada classificador para cada notícia do teste (arquivos
`preds_*.csv`). No desempenho em distribuição e na Extrativa inteira, só o
BERTimbau ajustado tem as predições guardadas, e são as da execução do script
20. O sentido inverso, as sondas de atalho, a comparação entre os métodos de
explicabilidade e as análises do Apêndice B não guardam as predições.

Cada arquivo traz o rótulo, a predição de cada classificador em cada condição
e, quando disponível, a probabilidade da classe falsa. Nos experimentos de
remoção, a coluna `pos_full` dá a posição da notícia na Abstrativa depois da
preparação, a mesma de `split_indices_official.csv` (raiz). Com esses arquivos,
as métricas e as matrizes de confusão podem ser recalculadas sem treinar de
novo.

## 8. Arquivos sem script próprio e opções de execução

A auditoria lexical no treinamento (Tabela 12) é executada pelo script 06 com
as opções `--logodds-only` e `--train-only`:

```powershell
python scripts/06_statistical_analysis.py --logodds-only --train-only
```

Dois arquivos de origem não têm script próprio:

- `27_temporal_masking_coverage_by_type.csv`, das pistas temporais por tipo e
  por classe, usa os padrões de
  `src/fakerecogna2/preprocessing/temporal_masking.py`;
- `23_shortcut_probes_metadata_decomposed.csv`, da sonda de metadados repetida
  só com a categoria, só com a indicação de data não lida e com o ano junto da
  indicação, usa a mesma construção de
  `src/fakerecogna2/models/shortcut_probes.py`.

Os scripts 23, 24, 25, 27 e 29 aceitam `--skip-ensemble` e `--skip-bert`, para
execução parcial.
