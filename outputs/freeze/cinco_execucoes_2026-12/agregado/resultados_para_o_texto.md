# Resultados das cinco execuções, para a atualização do texto

Arquivo gerado por `scripts/34_aggregate_five_runs.py`. Não editar à mão: rodar o script de novo.

- Gerado em: 2026-12-16T02:50
- Pasta das execuções: `outputs/metrics/cinco_execucoes`
- Sementes de treinamento: 42, 7, 2024, 123, 999
- Reamostragens do *bootstrap*: 10000
- Commit das execuções (manifestos): 476e43874b, 89fdffc956, bb0b01ebed
- Impressão do código das execuções (SHA-256, início): d3f16ac5d87c
- Commit da agregação: 476e43874b

## Conferências

301 conferências passaram, 0 falharam e 0 ficaram sem dados.

Convenções: F1 macro com quatro casas; diferenças em pontos (100 × F1); DP é o desvio-padrão amostral entre as execuções; o IC 95% de cada valor vem do *bootstrap* no conjunto de teste (cada reamostragem tira a média das execuções); o IC 95% de cada diferença vem da distribuição t sobre as diferenças por semente; p é o do teste t pareado bilateral, com Holm dentro de cada tabela. Quando as diferenças são iguais em todas as execuções (classificadores sem sorteio no treinamento), a coluna p traz "sem variação": o teste t não se aplica, a linha fica fora da correção de Holm e vale o intervalo por *bootstrap* da tabela de diferenças. "Atual" é o valor hoje no texto (arquivos congelados de setembro de 2026).

## Tabela 3 (e Tabela 19): desempenho em distribuição no teste principal

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 | ECE | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | teste principal | TFIDF+LogReg | 0,9315 | 0,9321 | valor único | [0,9273; 0,9369] | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,062 | 0,056 |
|  | teste principal | TFIDF+SVM | 0,9402 | 0,9405 | predições iguais | [0,9360; 0,9449] | 0,9405 | 0,9405 | 0,9405 | 0,9405 | 0,9405 | 0,007 | 0,045 |
|  | teste principal | TFIDF+MLP | 0,9412 | 0,9386 | 0,0018 | [0,9345; 0,9425] | 0,9407 | 0,9385 | 0,9381 | 0,9396 | 0,9359 | 0,012 | 0,046 |
|  | teste principal | BERT[CLS]+LogReg | 0,9243 | 0,9240 | predições iguais | [0,9189; 0,9290] | 0,9240 | 0,9240 | 0,9240 | 0,9240 | 0,9240 | 0,007 | 0,055 |
|  | teste principal | BERT[CLS]+SVM | 0,9265 | 0,9265 | predições iguais | [0,9215; 0,9314] | 0,9265 | 0,9265 | 0,9265 | 0,9265 | 0,9265 | 0,009 | 0,054 |
|  | teste principal | BERT[CLS]+MLP | 0,9359 | 0,9391 | 0,0008 | [0,9351; 0,9430] | 0,9395 | 0,9380 | 0,9385 | 0,9401 | 0,9392 | 0,023 | 0,047 |
|  | teste principal | CNN | 0,9591 | 0,9585 | 0,0010 | [0,9550; 0,9619] | 0,9588 | 0,9588 | 0,9570 | 0,9581 | 0,9597 | 0,048 | 0,034 |
|  | teste principal | LSTM | 0,9598 | 0,9599 | 0,0015 | [0,9565; 0,9633] | 0,9586 | 0,9604 | 0,9598 | 0,9622 | 0,9586 | 0,047 | 0,033 |
|  | teste principal | ConvLSTM | 0,9580 | 0,9582 | 0,0011 | [0,9547; 0,9616] | 0,9565 | 0,9581 | 0,9590 | 0,9581 | 0,9592 | 0,043 | 0,034 |
|  | teste principal | Ens2 (CNN+LSTM) | 0,9611 | 0,9616 | 0,0006 | [0,9581; 0,9649] | 0,9611 | 0,9614 | 0,9612 | 0,9626 | 0,9616 | 0,052 | 0,032 |
|  | teste principal | Ens3 (CNN+LSTM+ConvLSTM) | 0,9612 | 0,9622 | 0,0005 | [0,9587; 0,9656] | 0,9620 | 0,9624 | 0,9614 | 0,9628 | 0,9624 | 0,051 | 0,032 |
|  | teste principal | WEns2 | 0,9611 | 0,9615 | 0,0005 | [0,9580; 0,9649] | 0,9610 | 0,9613 | 0,9612 | 0,9623 | 0,9616 | 0,052 | 0,032 |
|  | teste principal | WEns3 | 0,9611 | 0,9619 | 0,0006 | [0,9585; 0,9653] | 0,9616 | 0,9616 | 0,9614 | 0,9629 | 0,9621 | 0,051 | 0,032 |
|  | teste principal | BERTimbau FT | 0,9621 | 0,9618 | 0,0011 | [0,9586; 0,9650] | 0,9602 | 0,9620 | 0,9612 | 0,9628 | 0,9628 | 0,033 | 0,031 |
|  | teste principal | PLM: bert-large-portuguese-cased | 0,9597 | 0,9616 | 0,0010 | [0,9584; 0,9648] | 0,9625 | 0,9609 | 0,9628 | 0,9615 | 0,9604 | 0,037 | 0,031 |
|  | teste principal | PLM: xlm-roberta-base | 0,9443 | 0,9481 | 0,0016 | [0,9443; 0,9520] | 0,9483 | 0,9460 | 0,9478 | 0,9504 | 0,9481 | 0,031 | 0,041 |
|  | teste principal | PLM: mdeberta-v3-base | 0,9197 | 0,9530 | 0,0023 | [0,9494; 0,9565] | 0,9552 | 0,9523 | 0,9547 | 0,9535 | 0,9494 | 0,032 | 0,037 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | classificador − regressão logística | TFIDF+SVM − TFIDF+LogReg | +0,84 | 0,00 | [+0,84; +0,84] | sem variação | .. | 0/5/0 | +0,84 | +0,84 | +0,84 | +0,84 | +0,84 |
|  | classificador − regressão logística | TFIDF+MLP − TFIDF+LogReg | +0,65 | 0,18 | [+0,42; +0,87] | 0,001 | 0,001 | 0/5/0 | +0,86 | +0,64 | +0,60 | +0,75 | +0,38 |
|  | classificador − regressão logística | BERT[CLS]+LogReg − TFIDF+LogReg | −0,81 | 0,00 | [−0,81; −0,81] | sem variação | .. | 5/0/0 | −0,81 | −0,81 | −0,81 | −0,81 | −0,81 |
|  | classificador − regressão logística | BERT[CLS]+SVM − TFIDF+LogReg | −0,56 | 0,00 | [−0,56; −0,56] | sem variação | .. | 5/0/0 | −0,56 | −0,56 | −0,56 | −0,56 | −0,56 |
|  | classificador − regressão logística | BERT[CLS]+MLP − TFIDF+LogReg | +0,70 | 0,08 | [+0,59; +0,80] | < 0,001 | < 0,001 | 0/5/0 | +0,74 | +0,59 | +0,64 | +0,80 | +0,71 |
|  | classificador − regressão logística | CNN − TFIDF+LogReg | +2,64 | 0,10 | [+2,52; +2,76] | < 0,001 | < 0,001 | 0/5/0 | +2,67 | +2,67 | +2,49 | +2,60 | +2,76 |
|  | classificador − regressão logística | LSTM − TFIDF+LogReg | +2,78 | 0,15 | [+2,60; +2,96] | < 0,001 | < 0,001 | 0/5/0 | +2,66 | +2,83 | +2,77 | +3,01 | +2,66 |
|  | classificador − regressão logística | ConvLSTM − TFIDF+LogReg | +2,61 | 0,11 | [+2,48; +2,74] | < 0,001 | < 0,001 | 0/5/0 | +2,44 | +2,60 | +2,69 | +2,60 | +2,71 |
|  | classificador − regressão logística | Ens2 (CNN+LSTM) − TFIDF+LogReg | +2,95 | 0,06 | [+2,88; +3,02] | < 0,001 | < 0,001 | 0/5/0 | +2,90 | +2,93 | +2,91 | +3,05 | +2,95 |
|  | classificador − regressão logística | Ens3 (CNN+LSTM+ConvLSTM) − TFIDF+LogReg | +3,01 | 0,05 | [+2,94; +3,08] | < 0,001 | < 0,001 | 0/5/0 | +2,99 | +3,03 | +2,93 | +3,08 | +3,03 |
|  | classificador − regressão logística | WEns2 − TFIDF+LogReg | +2,94 | 0,05 | [+2,88; +3,00] | < 0,001 | < 0,001 | 0/5/0 | +2,89 | +2,92 | +2,91 | +3,02 | +2,95 |
|  | classificador − regressão logística | WEns3 − TFIDF+LogReg | +2,98 | 0,06 | [+2,91; +3,06] | < 0,001 | < 0,001 | 0/5/0 | +2,95 | +2,95 | +2,93 | +3,08 | +3,00 |
|  | classificador − regressão logística | BERTimbau FT − TFIDF+LogReg | +2,97 | 0,11 | [+2,83; +3,11] | < 0,001 | < 0,001 | 0/5/0 | +2,81 | +2,99 | +2,91 | +3,08 | +3,08 |
|  | classificador − regressão logística | PLM: bert-large-portuguese-cased − TFIDF+LogReg | +2,95 | 0,10 | [+2,83; +3,08] | < 0,001 | < 0,001 | 0/5/0 | +3,04 | +2,88 | +3,07 | +2,94 | +2,83 |
|  | classificador − regressão logística | PLM: xlm-roberta-base − TFIDF+LogReg | +1,60 | 0,16 | [+1,41; +1,80] | < 0,001 | < 0,001 | 0/5/0 | +1,62 | +1,39 | +1,57 | +1,83 | +1,60 |
|  | classificador − regressão logística | PLM: mdeberta-v3-base − TFIDF+LogReg | +2,09 | 0,23 | [+1,80; +2,38] | < 0,001 | < 0,001 | 0/5/0 | +2,31 | +2,02 | +2,26 | +2,14 | +1,73 |


## Tabela 4 (e Tabela 21): McNemar com Holm em cada execução

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | A − B (médias entre execuções) | CNN − LSTM | −0,14 | 0,21 | [−0,40; +0,12] | 0,203 | 0,812 | 3/2/0 | +0,02 | −0,15 | −0,28 | −0,41 | +0,11 |
|  | A − B (médias entre execuções) | CNN − ConvLSTM | +0,03 | 0,16 | [−0,16; +0,22] | 0,682 | 1,000 | 2/3/0 | +0,23 | +0,08 | −0,20 | −0,00 | +0,05 |
|  | A − B (médias entre execuções) | CNN − Ens2 (CNN+LSTM) | −0,31 | 0,12 | [−0,45; −0,16] | 0,004 | 0,045 | 5/0/0 | −0,23 | −0,26 | −0,42 | −0,45 | −0,19 |
|  | A − B (médias entre execuções) | CNN − Ens3 (CNN+LSTM+ConvLSTM) | −0,37 | 0,09 | [−0,48; −0,26] | < 0,001 | 0,010 | 5/0/0 | −0,32 | −0,35 | −0,44 | −0,48 | −0,27 |
|  | A − B (médias entre execuções) | CNN − BERTimbau FT | −0,33 | 0,13 | [−0,50; −0,17] | 0,005 | 0,048 | 5/0/0 | −0,13 | −0,32 | −0,42 | −0,48 | −0,32 |
|  | A − B (médias entre execuções) | CNN − TFIDF+MLP | +1,99 | 0,23 | [+1,71; +2,28] | < 0,001 | < 0,001 | 0/5/0 | +1,81 | +2,03 | +1,89 | +1,84 | +2,38 |
|  | A − B (médias entre execuções) | LSTM − ConvLSTM | +0,17 | 0,18 | [−0,04; +0,39] | 0,091 | 0,456 | 1/4/0 | +0,21 | +0,23 | +0,08 | +0,41 | −0,06 |
|  | A − B (médias entre execuções) | LSTM − Ens2 (CNN+LSTM) | −0,17 | 0,11 | [−0,30; −0,04] | 0,024 | 0,169 | 5/0/0 | −0,25 | −0,11 | −0,14 | −0,04 | −0,30 |
|  | A − B (médias entre execuções) | LSTM − Ens3 (CNN+LSTM+ConvLSTM) | −0,23 | 0,13 | [−0,38; −0,07] | 0,016 | 0,140 | 5/0/0 | −0,33 | −0,20 | −0,16 | −0,07 | −0,37 |
|  | A − B (médias entre execuções) | LSTM − BERTimbau FT | −0,19 | 0,13 | [−0,36; −0,02] | 0,035 | 0,209 | 5/0/0 | −0,15 | −0,16 | −0,14 | −0,07 | −0,42 |
|  | A − B (médias entre execuções) | LSTM − TFIDF+MLP | +2,14 | 0,20 | [+1,89; +2,38] | < 0,001 | < 0,001 | 0/5/0 | +1,80 | +2,19 | +2,17 | +2,25 | +2,27 |
|  | A − B (médias entre execuções) | ConvLSTM − Ens2 (CNN+LSTM) | −0,34 | 0,11 | [−0,48; −0,20] | 0,002 | 0,030 | 5/0/0 | −0,46 | −0,33 | −0,22 | −0,45 | −0,24 |
|  | A − B (médias entre execuções) | ConvLSTM − Ens3 (CNN+LSTM+ConvLSTM) | −0,40 | 0,12 | [−0,55; −0,25] | 0,002 | 0,025 | 5/0/0 | −0,54 | −0,43 | −0,24 | −0,48 | −0,32 |
|  | A − B (médias entre execuções) | ConvLSTM − BERTimbau FT | −0,36 | 0,09 | [−0,48; −0,25] | < 0,001 | 0,013 | 5/0/0 | −0,36 | −0,39 | −0,22 | −0,48 | −0,36 |
|  | A − B (médias entre execuções) | ConvLSTM − TFIDF+MLP | +1,96 | 0,28 | [+1,62; +2,31] | < 0,001 | 0,001 | 0/5/0 | +1,59 | +1,96 | +2,09 | +1,84 | +2,33 |
|  | A − B (médias entre execuções) | Ens2 (CNN+LSTM) − Ens3 (CNN+LSTM+ConvLSTM) | −0,06 | 0,03 | [−0,10; −0,02] | 0,017 | 0,140 | 5/0/0 | −0,09 | −0,10 | −0,02 | −0,03 | −0,08 |
|  | A − B (médias entre execuções) | Ens2 (CNN+LSTM) − BERTimbau FT | −0,02 | 0,08 | [−0,12; +0,08] | 0,559 | 1,000 | 4/1/0 | +0,10 | −0,06 | −0,00 | −0,03 | −0,12 |
|  | A − B (médias entre execuções) | Ens2 (CNN+LSTM) − TFIDF+MLP | +2,30 | 0,19 | [+2,07; +2,53] | < 0,001 | < 0,001 | 0/5/0 | +2,04 | +2,29 | +2,31 | +2,29 | +2,57 |
|  | A − B (médias entre execuções) | Ens3 (CNN+LSTM+ConvLSTM) − BERTimbau FT | +0,04 | 0,09 | [−0,07; +0,15] | 0,378 | 1,000 | 1/4/0 | +0,18 | +0,04 | +0,02 | +0,00 | −0,05 |
|  | A − B (médias entre execuções) | Ens3 (CNN+LSTM+ConvLSTM) − TFIDF+MLP | +2,36 | 0,19 | [+2,13; +2,59] | < 0,001 | < 0,001 | 0/5/0 | +2,13 | +2,39 | +2,33 | +2,32 | +2,65 |
|  | A − B (médias entre execuções) | BERTimbau FT − TFIDF+MLP | +2,32 | 0,26 | [+2,00; +2,65] | < 0,001 | < 0,001 | 0/5/0 | +1,95 | +2,35 | +2,31 | +2,32 | +2,69 |

Pares e número de execuções em que diferem (p de Holm < 0,05):

| A | B | Execuções | Em que difere | p (Holm) mínimo | p (Holm) máximo | Só A acerta (média) | Só B acerta (média) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | LSTM | 5 | 0 | 0,071 | 1,000 | 122,2 | 137,2 |
| CNN | ConvLSTM | 5 | 0 | 1,000 | 1,000 | 127,2 | 124,0 |
| CNN | Ens2 (CNN+LSTM) | 5 | 2 | < 0,001 | 0,762 | 52,2 | 84,6 |
| CNN | Ens3 (CNN+LSTM+ConvLSTM) | 5 | 3 | < 0,001 | 0,406 | 58,0 | 96,8 |
| CNN | BERTimbau FT | 5 | 0 | 0,065 | 1,000 | 138,2 | 173,0 |
| CNN | TFIDF+MLP | 5 | 5 | < 0,001 | < 0,001 | 421,4 | 212,8 |
| LSTM | ConvLSTM | 5 | 0 | 0,065 | 1,000 | 132,8 | 114,6 |
| LSTM | Ens2 (CNN+LSTM) | 5 | 0 | 0,069 | 1,000 | 52,6 | 70,0 |
| LSTM | Ens3 (CNN+LSTM+ConvLSTM) | 5 | 1 | 0,011 | 1,000 | 61,0 | 84,8 |
| LSTM | BERTimbau FT | 5 | 0 | 0,170 | 1,000 | 141,2 | 161,0 |
| LSTM | TFIDF+MLP | 5 | 5 | < 0,001 | < 0,001 | 432,2 | 208,6 |
| ConvLSTM | Ens2 (CNN+LSTM) | 5 | 2 | 0,017 | 1,000 | 88,8 | 124,4 |
| ConvLSTM | Ens3 (CNN+LSTM+ConvLSTM) | 5 | 3 | < 0,001 | 0,427 | 47,4 | 89,4 |
| ConvLSTM | BERTimbau FT | 5 | 0 | 0,067 | 1,000 | 141,2 | 179,2 |
| ConvLSTM | TFIDF+MLP | 5 | 5 | < 0,001 | < 0,001 | 427,8 | 222,4 |
| Ens2 (CNN+LSTM) | Ens3 (CNN+LSTM+ConvLSTM) | 5 | 0 | 1,000 | 1,000 | 35,0 | 41,4 |
| Ens2 (CNN+LSTM) | BERTimbau FT | 5 | 0 | 1,000 | 1,000 | 139,0 | 141,4 |
| Ens2 (CNN+LSTM) | TFIDF+MLP | 5 | 5 | < 0,001 | < 0,001 | 428,4 | 187,4 |
| Ens3 (CNN+LSTM+ConvLSTM) | BERTimbau FT | 5 | 0 | 1,000 | 1,000 | 139,2 | 135,2 |
| Ens3 (CNN+LSTM+ConvLSTM) | TFIDF+MLP | 5 | 5 | < 0,001 | < 0,001 | 430,6 | 183,2 |
| BERTimbau FT | TFIDF+MLP | 5 | 5 | < 0,001 | < 0,001 | 443,6 | 200,2 |

Segunda parte de H1 (quinze pares entre as três redes, os dois *ensembles* de média simples e o BERTimbau ajustado), por execução:

| Semente | Pares que diferem | Menor p (Holm) | Previsão confirmada |
| --- | --- | --- | --- |
| 42 | 2 | < 0,001 | não |
| 7 | 2 | 0,003 | não |
| 2024 | 2 | 0,005 | não |
| 123 | 4 | < 0,001 | não |
| 999 | 1 | 0,011 | não |

Previsão confirmada em 0 de 5 execuções.


## Tabela 5: F1 macro na avaliação entre corpora

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FakeRecogna 2.0 → Fake.Br | em distribuição | TFIDF+LogReg | 0,9321 | 0,9321 | valor único | [0,9273; 0,9369] | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,9321 |
| FakeRecogna 2.0 → Fake.Br | no outro corpus | TFIDF+LogReg | 0,6799 | 0,6799 | valor único | [0,6689; 0,6905] | 0,6799 | 0,6799 | 0,6799 | 0,6799 | 0,6799 |
| FakeRecogna 2.0 → Fake.Br | em distribuição | Ens2 (CNN+LSTM) | 0,9601 | 0,9600 | 0,0011 | [0,9566; 0,9633] | 0,9601 | 0,9598 | 0,9618 | 0,9592 | 0,9589 |
| FakeRecogna 2.0 → Fake.Br | no outro corpus | Ens2 (CNN+LSTM) | 0,6873 | 0,7017 | 0,0106 | [0,6928; 0,7106] | 0,6873 | 0,6948 | 0,7077 | 0,7051 | 0,7138 |
| FakeRecogna 2.0 → Fake.Br | em distribuição | BERTimbau FT | 0,9602 | 0,9618 | 0,0011 | [0,9586; 0,9650] | 0,9602 | 0,9620 | 0,9612 | 0,9628 | 0,9628 |
| FakeRecogna 2.0 → Fake.Br | no outro corpus | BERTimbau FT | 0,6523 | 0,6842 | 0,0286 | [0,6753; 0,6935] | 0,6523 | 0,7023 | 0,7153 | 0,6957 | 0,6556 |
| Fake.Br → FakeRecogna 2.0 | em distribuição | Ens2 (CNN+LSTM) | 0,9278 | 0,9328 | 0,0047 | [0,9216; 0,9434] | 0,9278 | 0,9403 | 0,9333 | 0,9305 | 0,9319 |
| Fake.Br → FakeRecogna 2.0 | no outro corpus | Ens2 (CNN+LSTM) | 0,6883 | 0,6970 | 0,0172 | [0,6892; 0,7045] | 0,6883 | 0,6912 | 0,6810 | 0,7255 | 0,6988 |
| Fake.Br → FakeRecogna 2.0 | em distribuição | BERTimbau FT | 0,9326 | 0,9271 | 0,0041 | [0,9151; 0,9387] | 0,9326 | 0,9215 | 0,9285 | 0,9257 | 0,9271 |
| Fake.Br → FakeRecogna 2.0 | no outro corpus | BERTimbau FT | 0,6728 | 0,6831 | 0,0068 | [0,6751; 0,6912] | 0,6728 | 0,6884 | 0,6795 | 0,6868 | 0,6882 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FakeRecogna 2.0 → Fake.Br | queda (em distribuição − no outro corpus) | TFIDF+LogReg | +25,22 | 0,00 | [+25,22; +25,22] | sem variação | .. | 0/5/0 | +25,22 | +25,22 | +25,22 | +25,22 | +25,22 |
| FakeRecogna 2.0 → Fake.Br | queda (em distribuição − no outro corpus) | Ens2 (CNN+LSTM) | +25,82 | 1,08 | [+24,49; +27,16] | < 0,001 | < 0,001 | 0/5/0 | +27,28 | +26,50 | +25,41 | +25,41 | +24,52 |
| FakeRecogna 2.0 → Fake.Br | queda (em distribuição − no outro corpus) | BERTimbau FT | +27,76 | 2,84 | [+24,23; +31,29] | < 0,001 | < 0,001 | 0/5/0 | +30,79 | +25,97 | +24,60 | +26,72 | +30,73 |
| Fake.Br → FakeRecogna 2.0 | queda (em distribuição − no outro corpus) | Ens2 (CNN+LSTM) | +23,58 | 1,88 | [+21,24; +25,92] | < 0,001 | < 0,001 | 0/5/0 | +23,95 | +24,91 | +25,23 | +20,50 | +23,31 |
| Fake.Br → FakeRecogna 2.0 | queda (em distribuição − no outro corpus) | BERTimbau FT | +24,39 | 1,06 | [+23,08; +25,70] | < 0,001 | < 0,001 | 0/5/0 | +25,98 | +23,31 | +24,90 | +23,88 | +23,89 |


## Tabela 6: revocação e precisão por classe no outro corpus

| Sentido | Classificador | Revocação da classe verdadeira (média ± DP) | Revocação da classe falsa (média ± DP) | Precisão da classe falsa (média ± DP) |
| --- | --- | --- | --- | --- |
| FakeRecogna 2.0 → Fake.Br | TFIDF+LogReg | 0,861 ± 0,000 | 0,518 ± 0,000 | 0,788 ± 0,000 |
| FakeRecogna 2.0 → Fake.Br | Ens2 (CNN+LSTM) | 0,625 ± 0,044 | 0,783 ± 0,033 | 0,677 ± 0,016 |
| FakeRecogna 2.0 → Fake.Br | BERTimbau FT | 0,558 ± 0,073 | 0,824 ± 0,029 | 0,653 ± 0,030 |
| Fake.Br → FakeRecogna 2.0 | Ens2 (CNN+LSTM) | 0,761 ± 0,041 | 0,636 ± 0,018 | 0,727 ± 0,033 |
| Fake.Br → FakeRecogna 2.0 | BERTimbau FT | 0,692 ± 0,038 | 0,675 ± 0,050 | 0,687 ± 0,011 |


## Tabela 7: calibração no outro corpus

| Sentido | Classificador | ECE (média ± DP) | Confiança média (média ± DP) | Confiança média nas predições incorretas (média ± DP) |
| --- | --- | --- | --- | --- |
| FakeRecogna 2.0 → Fake.Br | TFIDF+LogReg | 0,081 ± 0,000 | 0,771 ± 0,000 | 0,717 ± 0,000 |
| FakeRecogna 2.0 → Fake.Br | Ens2 (CNN+LSTM) | 0,088 ± 0,017 | 0,791 ± 0,011 | 0,733 ± 0,009 |
| FakeRecogna 2.0 → Fake.Br | BERTimbau FT | 0,181 ± 0,031 | 0,872 ± 0,010 | 0,836 ± 0,017 |
| Fake.Br → FakeRecogna 2.0 | Ens2 (CNN+LSTM) | 0,096 ± 0,024 | 0,794 ± 0,009 | 0,740 ± 0,013 |
| Fake.Br → FakeRecogna 2.0 | BERTimbau FT | 0,109 ± 0,006 | 0,793 ± 0,006 | 0,748 ± 0,007 |


## Tabela 8: janela temporal e amostra de controle

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| não balanceada | janela | TFIDF+LogReg | 0,8690 | 0,8690 | valor único | [0,8567; 0,8808] | 0,8690 | 0,8690 | 0,8690 | 0,8690 | 0,8690 |
| não balanceada | janela | Ens2 (CNN+LSTM) | 0,9379 | 0,9393 | 0,0021 | [0,9322; 0,9463] | 0,9379 | 0,9402 | 0,9397 | 0,9368 | 0,9421 |
| não balanceada | janela | BERTimbau FT | 0,9463 | 0,9464 | 0,0014 | [0,9396; 0,9530] | 0,9463 | 0,9449 | 0,9467 | 0,9486 | 0,9458 |
| não balanceada | amostra de controle | TFIDF+LogReg | 0,8914 | 0,8914 | valor único | [0,8803; 0,9021] | 0,8914 | 0,8914 | 0,8914 | 0,8914 | 0,8914 |
| não balanceada | amostra de controle | Ens2 (CNN+LSTM) | 0,9409 | 0,9429 | 0,0020 | [0,9359; 0,9498] | 0,9409 | 0,9441 | 0,9423 | 0,9457 | 0,9414 |
| não balanceada | amostra de controle | BERTimbau FT | 0,9508 | 0,9490 | 0,0030 | [0,9424; 0,9555] | 0,9508 | 0,9505 | 0,9437 | 0,9494 | 0,9507 |
| balanceada | janela | TFIDF+LogReg | 0,9071 | 0,9071 | valor único | [0,8948; 0,9189] | 0,9071 | 0,9071 | 0,9071 | 0,9071 | 0,9071 |
| balanceada | janela | Ens2 (CNN+LSTM) | 0,9448 | 0,9434 | 0,0030 | [0,9348; 0,9514] | 0,9448 | 0,9391 | 0,9470 | 0,9422 | 0,9439 |
| balanceada | janela | BERTimbau FT | 0,9514 | 0,9474 | 0,0029 | [0,9388; 0,9555] | 0,9514 | 0,9457 | 0,9474 | 0,9487 | 0,9439 |
| balanceada | amostra de controle | TFIDF+LogReg | 0,9145 | 0,9145 | valor único | [0,9031; 0,9264] | 0,9145 | 0,9145 | 0,9145 | 0,9145 | 0,9145 |
| balanceada | amostra de controle | Ens2 (CNN+LSTM) | 0,9457 | 0,9443 | 0,0016 | [0,9357; 0,9526] | 0,9457 | 0,9435 | 0,9439 | 0,9461 | 0,9421 |
| balanceada | amostra de controle | BERTimbau FT | 0,9500 | 0,9475 | 0,0025 | [0,9391; 0,9555] | 0,9500 | 0,9474 | 0,9435 | 0,9483 | 0,9483 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 | Leitura (IC t) | Leitura (IC bootstrap) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| não balanceada | janela − amostra de controle | TFIDF+LogReg | −2,23 | 0,00 | [−2,23; −2,23] | sem variação | .. | 5/0/0 | −2,23 | −2,23 | −2,23 | −2,23 | −2,23 | queda acima de meio ponto | queda acima de meio ponto |
| não balanceada | janela − amostra de controle | Ens2 (CNN+LSTM) | −0,36 | 0,35 | [−0,79; +0,08] | 0,086 | 0,344 | 4/1/0 | −0,30 | −0,39 | −0,26 | −0,90 | +0,07 | dentro de meio ponto, no limite | dentro de meio ponto, no limite |
| não balanceada | janela − amostra de controle | BERTimbau FT | −0,26 | 0,36 | [−0,70; +0,19] | 0,186 | 0,558 | 4/1/0 | −0,45 | −0,55 | +0,29 | −0,08 | −0,50 | dentro de meio ponto, no limite | dentro de meio ponto, no limite |
| balanceada | janela − amostra de controle | TFIDF+LogReg | −0,74 | 0,00 | [−0,74; −0,74] | sem variação | .. | 5/0/0 | −0,74 | −0,74 | −0,74 | −0,74 | −0,74 | queda acima de meio ponto | queda acima de meio ponto, no limite |
| balanceada | janela − amostra de controle | Ens2 (CNN+LSTM) | −0,09 | 0,33 | [−0,50; +0,33] | 0,588 | 1,000 | 3/2/0 | −0,09 | −0,44 | +0,31 | −0,39 | +0,18 | dentro de meio ponto, no limite | dentro de meio ponto, no limite |
| balanceada | janela − amostra de controle | BERTimbau FT | −0,01 | 0,32 | [−0,40; +0,38] | 0,956 | 1,000 | 2/3/0 | +0,13 | −0,17 | +0,40 | +0,04 | −0,44 | dentro de meio ponto | dentro de meio ponto, no limite |


## Tabela 9: resumo das duas classes

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | original | TFIDF+LogReg | 0,9321 | 0,9321 | valor único | [0,9273; 0,9369] | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,9321 |
|  | original | Ens2 (CNN+LSTM) | 0,9601 | 0,9600 | 0,0011 | [0,9566; 0,9633] | 0,9601 | 0,9598 | 0,9618 | 0,9592 | 0,9589 |
|  | original | BERTimbau FT | 0,9602 | 0,9618 | 0,0011 | [0,9586; 0,9650] | 0,9602 | 0,9620 | 0,9612 | 0,9628 | 0,9628 |
|  | sensibilidade | TFIDF+LogReg | 0,9315 | 0,9315 | valor único | [0,9267; 0,9363] | 0,9315 | 0,9315 | 0,9315 | 0,9315 | 0,9315 |
|  | sensibilidade | Ens2 (CNN+LSTM) | 0,9554 | 0,9558 | 0,0009 | [0,9523; 0,9594] | 0,9554 | 0,9560 | 0,9573 | 0,9552 | 0,9552 |
|  | sensibilidade | BERTimbau FT | 0,9567 | 0,9589 | 0,0014 | [0,9555; 0,9620] | 0,9567 | 0,9586 | 0,9592 | 0,9592 | 0,9605 |
|  | retreino | TFIDF+LogReg | 0,9318 | 0,9318 | valor único | [0,9269; 0,9366] | 0,9318 | 0,9318 | 0,9318 | 0,9318 | 0,9318 |
|  | retreino | Ens2 (CNN+LSTM) | 0,9574 | 0,9566 | 0,0008 | [0,9531; 0,9600] | 0,9574 | 0,9563 | 0,9558 | 0,9575 | 0,9559 |
|  | retreino | BERTimbau FT | 0,9576 | 0,9593 | 0,0014 | [0,9560; 0,9625] | 0,9576 | 0,9594 | 0,9591 | 0,9588 | 0,9614 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 | Leitura (IC t) | Leitura (IC bootstrap) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | sensibilidade − original | TFIDF+LogReg | −0,06 | 0,00 | [−0,06; −0,06] | sem variação | .. | 5/0/0 | −0,06 | −0,06 | −0,06 | −0,06 | −0,06 | dentro de meio ponto | dentro de meio ponto |
|  | sensibilidade − original | Ens2 (CNN+LSTM) | −0,41 | 0,04 | [−0,47; −0,36] | < 0,001 | < 0,001 | 5/0/0 | −0,47 | −0,38 | −0,45 | −0,40 | −0,37 | dentro de meio ponto | dentro de meio ponto, no limite |
|  | sensibilidade − original | BERTimbau FT | −0,30 | 0,07 | [−0,39; −0,21] | < 0,001 | 0,002 | 5/0/0 | −0,34 | −0,33 | −0,20 | −0,36 | −0,24 | dentro de meio ponto | dentro de meio ponto |
|  | retreino − original | TFIDF+LogReg | −0,03 | 0,00 | [−0,03; −0,03] | sem variação | .. | 5/0/0 | −0,03 | −0,03 | −0,03 | −0,03 | −0,03 | dentro de meio ponto | dentro de meio ponto |
|  | retreino − original | Ens2 (CNN+LSTM) | −0,34 | 0,16 | [−0,54; −0,14] | 0,009 | 0,009 | 5/0/0 | −0,27 | −0,34 | −0,60 | −0,17 | −0,31 | dentro de meio ponto, no limite | dentro de meio ponto, no limite |
|  | retreino − original | BERTimbau FT | −0,25 | 0,09 | [−0,37; −0,14] | 0,004 | 0,008 | 5/0/0 | −0,26 | −0,26 | −0,21 | −0,40 | −0,14 | dentro de meio ponto | dentro de meio ponto |


## Tabela 10: mascaramento das pistas temporais

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | original | TFIDF+LogReg | 0,9321 | 0,9321 | valor único | [0,9273; 0,9369] | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,9321 |
|  | original | Ens2 (CNN+LSTM) | 0,9601 | 0,9600 | 0,0011 | [0,9566; 0,9633] | 0,9601 | 0,9598 | 0,9618 | 0,9592 | 0,9589 |
|  | original | BERTimbau FT | 0,9602 | 0,9618 | 0,0011 | [0,9586; 0,9650] | 0,9602 | 0,9620 | 0,9612 | 0,9628 | 0,9628 |
|  | sensibilidade | TFIDF+LogReg | 0,9320 | 0,9320 | valor único | [0,9272; 0,9368] | 0,9320 | 0,9320 | 0,9320 | 0,9320 | 0,9320 |
|  | sensibilidade | Ens2 (CNN+LSTM) | 0,9558 | 0,9562 | 0,0016 | [0,9527; 0,9596] | 0,9558 | 0,9556 | 0,9586 | 0,9566 | 0,9543 |
|  | sensibilidade | BERTimbau FT | 0,9575 | 0,9589 | 0,0012 | [0,9555; 0,9621] | 0,9575 | 0,9603 | 0,9580 | 0,9597 | 0,9590 |
|  | retreino | TFIDF+LogReg | 0,9322 | 0,9322 | valor único | [0,9274; 0,9370] | 0,9322 | 0,9322 | 0,9322 | 0,9322 | 0,9322 |
|  | retreino | Ens2 (CNN+LSTM) | 0,9572 | 0,9583 | 0,0012 | [0,9550; 0,9616] | 0,9572 | 0,9593 | 0,9597 | 0,9571 | 0,9581 |
|  | retreino | BERTimbau FT | 0,9610 | 0,9611 | 0,0018 | [0,9579; 0,9644] | 0,9610 | 0,9638 | 0,9604 | 0,9588 | 0,9615 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 | Leitura (IC t) | Leitura (IC bootstrap) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | sensibilidade − original | TFIDF+LogReg | −0,01 | 0,00 | [−0,01; −0,01] | sem variação | .. | 5/0/0 | −0,01 | −0,01 | −0,01 | −0,01 | −0,01 | dentro de meio ponto | dentro de meio ponto |
|  | sensibilidade − original | Ens2 (CNN+LSTM) | −0,38 | 0,09 | [−0,49; −0,27] | < 0,001 | 0,002 | 5/0/0 | −0,43 | −0,42 | −0,32 | −0,26 | −0,47 | dentro de meio ponto | dentro de meio ponto |
|  | sensibilidade − original | BERTimbau FT | −0,29 | 0,08 | [−0,39; −0,19] | 0,001 | 0,003 | 5/0/0 | −0,27 | −0,17 | −0,32 | −0,32 | −0,38 | dentro de meio ponto | dentro de meio ponto |
|  | retreino − original | TFIDF+LogReg | +0,01 | 0,00 | [+0,01; +0,01] | sem variação | .. | 0/5/0 | +0,01 | +0,01 | +0,01 | +0,01 | +0,01 | dentro de meio ponto | dentro de meio ponto |
|  | retreino − original | Ens2 (CNN+LSTM) | −0,17 | 0,10 | [−0,29; −0,05] | 0,019 | 0,038 | 5/0/0 | −0,29 | −0,05 | −0,21 | −0,21 | −0,09 | dentro de meio ponto | dentro de meio ponto |
|  | retreino − original | BERTimbau FT | −0,07 | 0,22 | [−0,35; +0,21] | 0,520 | 0,520 | 3/2/0 | +0,09 | +0,18 | −0,09 | −0,40 | −0,13 | dentro de meio ponto | dentro de meio ponto |


## Tabela 11: mascaramento dos nomes

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | original | TFIDF+LogReg | 0,9321 | 0,9321 | valor único | [0,9273; 0,9369] | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,9321 |
|  | original | Ens2 (CNN+LSTM) | 0,9601 | 0,9600 | 0,0011 | [0,9566; 0,9633] | 0,9601 | 0,9598 | 0,9618 | 0,9592 | 0,9589 |
|  | original | BERTimbau FT | 0,9602 | 0,9618 | 0,0011 | [0,9586; 0,9650] | 0,9602 | 0,9620 | 0,9612 | 0,9628 | 0,9628 |
|  | sensibilidade | TFIDF+LogReg | 0,9248 | 0,9248 | valor único | [0,9198; 0,9298] | 0,9248 | 0,9248 | 0,9248 | 0,9248 | 0,9248 |
|  | sensibilidade | Ens2 (CNN+LSTM) | 0,9218 | 0,9359 | 0,0094 | [0,9317; 0,9400] | 0,9218 | 0,9404 | 0,9466 | 0,9383 | 0,9324 |
|  | sensibilidade | BERTimbau FT | 0,9343 | 0,9193 | 0,0217 | [0,9148; 0,9238] | 0,9343 | 0,8828 | 0,9158 | 0,9300 | 0,9336 |
|  | retreino | TFIDF+LogReg | 0,9291 | 0,9291 | valor único | [0,9242; 0,9340] | 0,9291 | 0,9291 | 0,9291 | 0,9291 | 0,9291 |
|  | retreino | Ens2 (CNN+LSTM) | 0,9596 | 0,9595 | 0,0011 | [0,9562; 0,9628] | 0,9596 | 0,9594 | 0,9603 | 0,9605 | 0,9576 |
|  | retreino | BERTimbau FT | 0,9623 | 0,9618 | 0,0021 | [0,9586; 0,9650] | 0,9623 | 0,9608 | 0,9599 | 0,9608 | 0,9651 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 | Leitura (IC t) | Leitura (IC bootstrap) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | sensibilidade − original | TFIDF+LogReg | −0,73 | 0,00 | [−0,73; −0,73] | sem variação | .. | 5/0/0 | −0,73 | −0,73 | −0,73 | −0,73 | −0,73 | queda acima de meio ponto | queda acima de meio ponto, no limite |
|  | sensibilidade − original | Ens2 (CNN+LSTM) | −2,41 | 0,89 | [−3,52; −1,30] | 0,004 | 0,015 | 5/0/0 | −3,83 | −1,94 | −1,52 | −2,10 | −2,65 | queda acima de meio ponto | queda acima de meio ponto |
|  | sensibilidade − original | BERTimbau FT | −4,25 | 2,18 | [−6,95; −1,55] | 0,012 | 0,036 | 5/0/0 | −2,59 | −7,92 | −4,54 | −3,29 | −2,92 | queda acima de meio ponto | queda acima de meio ponto |
|  | retreino − original | TFIDF+LogReg | −0,30 | 0,00 | [−0,30; −0,30] | sem variação | .. | 5/0/0 | −0,30 | −0,30 | −0,30 | −0,30 | −0,30 | dentro de meio ponto | dentro de meio ponto, no limite |
|  | retreino − original | Ens2 (CNN+LSTM) | −0,05 | 0,11 | [−0,19; +0,09] | 0,368 | 0,735 | 4/1/0 | −0,05 | −0,04 | −0,15 | +0,12 | −0,13 | dentro de meio ponto | dentro de meio ponto |
|  | retreino − original | BERTimbau FT | −0,00 | 0,21 | [−0,26; +0,25] | 0,983 | 0,983 | 3/2/0 | +0,21 | −0,12 | −0,13 | −0,20 | +0,23 | dentro de meio ponto | dentro de meio ponto |


## Tabela 15: versão Extrativa

| Bloco | Linha | Classificador | Atual | Média | DP | IC 95% | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | teste principal, versão Abstrativa | TFIDF+LogReg | 0,9321 | 0,9321 | valor único | [0,9273; 0,9369] | 0,9321 | 0,9321 | 0,9321 | 0,9321 | 0,9321 |
|  | Extrativa, correspondente no teste principal | TFIDF+LogReg | 0,9359 | 0,9359 | valor único | [0,9313; 0,9405] | 0,9359 | 0,9359 | 0,9359 | 0,9359 | 0,9359 |
|  | Extrativa, correspondente fora do treinamento e da validação | TFIDF+LogReg | 0,9359 | 0,9359 | valor único | [0,9312; 0,9406] | 0,9359 | 0,9359 | 0,9359 | 0,9359 | 0,9359 |
|  | teste principal, versão Abstrativa | Ens2 (CNN+LSTM) | 0,9601 | 0,9600 | 0,0011 | [0,9566; 0,9633] | 0,9601 | 0,9598 | 0,9618 | 0,9592 | 0,9589 |
|  | Extrativa, correspondente no teste principal | Ens2 (CNN+LSTM) | 0,9593 | 0,9609 | 0,0010 | [0,9575; 0,9642] | 0,9593 | 0,9612 | 0,9619 | 0,9616 | 0,9607 |
|  | Extrativa, correspondente fora do treinamento e da validação | Ens2 (CNN+LSTM) | 0,9594 | 0,9611 | 0,0010 | [0,9577; 0,9643] | 0,9594 | 0,9613 | 0,9621 | 0,9618 | 0,9608 |
|  | teste principal, versão Abstrativa | BERTimbau FT | 0,9602 | 0,9618 | 0,0011 | [0,9586; 0,9650] | 0,9602 | 0,9620 | 0,9612 | 0,9628 | 0,9628 |
|  | Extrativa, correspondente no teste principal | BERTimbau FT | 0,9597 | 0,9621 | 0,0015 | [0,9588; 0,9652] | 0,9597 | 0,9618 | 0,9629 | 0,9636 | 0,9623 |
|  | Extrativa, correspondente fora do treinamento e da validação | BERTimbau FT | 0,9600 | 0,9622 | 0,0014 | [0,9589; 0,9653] | 0,9600 | 0,9620 | 0,9630 | 0,9635 | 0,9623 |
|  | Extrativa inteira | BERTimbau FT | 0,9805 | 0,9813 | 0,0021 | [0,9803; 0,9822] | 0,9805 | 0,9791 | 0,9801 | 0,9844 | 0,9824 |

| Bloco | Comparação | Classificador | Dif. média (pontos) | DP (pontos) | IC 95% t (pontos) | p | p (Holm) | Sinais (−/+/0) | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | Extrativa, correspondente no teste principal − teste principal | TFIDF+LogReg | +0,38 | 0,00 | [+0,38; +0,38] | sem variação | .. | 0/5/0 | +0,38 | +0,38 | +0,38 | +0,38 | +0,38 |
|  | Extrativa, correspondente fora do treinamento e da validação − teste principal | TFIDF+LogReg | +0,38 | 0,00 | [+0,38; +0,38] | sem variação | .. | 0/5/0 | +0,38 | +0,38 | +0,38 | +0,38 | +0,38 |
|  | Extrativa, correspondente no teste principal − teste principal | Ens2 (CNN+LSTM) | +0,10 | 0,13 | [−0,06; +0,26] | 0,169 | 0,525 | 1/4/0 | −0,08 | +0,14 | +0,01 | +0,24 | +0,18 |
|  | Extrativa, correspondente fora do treinamento e da validação − teste principal | Ens2 (CNN+LSTM) | +0,11 | 0,13 | [−0,05; +0,27] | 0,131 | 0,525 | 1/4/0 | −0,07 | +0,15 | +0,03 | +0,26 | +0,19 |
|  | Extrativa, correspondente no teste principal − teste principal | BERTimbau FT | +0,02 | 0,10 | [−0,09; +0,14] | 0,600 | 0,919 | 3/2/0 | −0,05 | −0,02 | +0,17 | +0,07 | −0,05 |
|  | Extrativa, correspondente fora do treinamento e da validação − teste principal | BERTimbau FT | +0,03 | 0,09 | [−0,08; +0,15] | 0,459 | 0,919 | 3/2/0 | −0,02 | −0,00 | +0,18 | +0,06 | −0,05 |


## Tabela 16: concordância entre os métodos de explicabilidade nas cinco execuções

| Par de métodos | Atual | Média | DP | s42 | s7 | s2024 | s123 | s999 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jaccard@20: LIME (BERT FT) × Integrated Gradients | 0,46 | 0,45 | 0,02 | 0,46 | 0,41 | 0,46 | 0,45 | 0,45 |
| jaccard@20: LIME (BERT FT) × Integrated Gradients [FN] | 0,37 | 0,36 | 0,02 | 0,37 | 0,33 | 0,38 | 0,36 | 0,35 |
| jaccard@20: LIME (BERT FT) × Integrated Gradients [FP] | 0,24 | 0,26 | 0,02 | 0,24 | 0,23 | 0,27 | 0,28 | 0,28 |
| jaccard@20: LIME (BERT FT) × Integrated Gradients [TN] | 0,83 | 0,85 | 0,02 | 0,83 | 0,83 | 0,87 | 0,85 | 0,87 |
| jaccard@20: LIME (BERT FT) × Integrated Gradients [TP] | 0,40 | 0,31 | 0,05 | 0,40 | 0,26 | 0,31 | 0,31 | 0,29 |
| jaccard@20: LIME (BERT FT) × Attention Rollout | 0,42 | 0,43 | 0,01 | 0,42 | 0,44 | 0,44 | 0,42 | 0,42 |
| jaccard@20: LIME (BERT FT) × Attention Rollout [FN] | 0,30 | 0,33 | 0,03 | 0,30 | 0,31 | 0,37 | 0,32 | 0,35 |
| jaccard@20: LIME (BERT FT) × Attention Rollout [FP] | 0,18 | 0,20 | 0,04 | 0,18 | 0,26 | 0,20 | 0,20 | 0,16 |
| jaccard@20: LIME (BERT FT) × Attention Rollout [TN] | 0,89 | 0,88 | 0,02 | 0,89 | 0,89 | 0,87 | 0,85 | 0,89 |
| jaccard@20: LIME (BERT FT) × Attention Rollout [TP] | 0,32 | 0,31 | 0,02 | 0,32 | 0,29 | 0,33 | 0,32 | 0,29 |
| jaccard@20: LIME (BERT FT) × LIME (Ens3) | 0,54 | 0,53 | 0,01 | 0,54 | 0,54 | 0,54 | 0,51 | 0,52 |
| jaccard@20: LIME (BERT FT) × LIME (Ens3) [FN] | 0,45 | 0,47 | 0,03 | 0,45 | 0,50 | 0,50 | 0,43 | 0,48 |
| jaccard@20: LIME (BERT FT) × LIME (Ens3) [FP] | 0,29 | 0,29 | 0,01 | 0,29 | 0,29 | 0,30 | 0,29 | 0,30 |
| jaccard@20: LIME (BERT FT) × LIME (Ens3) [TN] | 0,91 | 0,88 | 0,03 | 0,91 | 0,87 | 0,89 | 0,83 | 0,89 |
| jaccard@20: LIME (BERT FT) × LIME (Ens3) [TP] | 0,51 | 0,48 | 0,05 | 0,51 | 0,52 | 0,45 | 0,50 | 0,40 |
| jaccard@20: Integrated Gradients × Attention Rollout | 0,51 | 0,50 | 0,02 | 0,51 | 0,48 | 0,53 | 0,48 | 0,51 |
| jaccard@20: Integrated Gradients × Attention Rollout [FN] | 0,49 | 0,43 | 0,04 | 0,49 | 0,41 | 0,43 | 0,38 | 0,42 |
| jaccard@20: Integrated Gradients × Attention Rollout [FP] | 0,29 | 0,30 | 0,04 | 0,29 | 0,26 | 0,38 | 0,28 | 0,28 |
| jaccard@20: Integrated Gradients × Attention Rollout [TN] | 0,89 | 0,89 | 0,01 | 0,89 | 0,89 | 0,89 | 0,89 | 0,91 |
| jaccard@20: Integrated Gradients × Attention Rollout [TP] | 0,40 | 0,40 | 0,03 | 0,40 | 0,37 | 0,42 | 0,38 | 0,44 |
| jaccard@20: Integrated Gradients × LIME (Ens3) | 0,46 | 0,45 | 0,02 | 0,46 | 0,43 | 0,43 | 0,47 | 0,44 |
| jaccard@20: Integrated Gradients × LIME (Ens3) [FN] | 0,40 | 0,38 | 0,03 | 0,40 | 0,35 | 0,36 | 0,41 | 0,36 |
| jaccard@20: Integrated Gradients × LIME (Ens3) [FP] | 0,19 | 0,22 | 0,05 | 0,19 | 0,24 | 0,17 | 0,29 | 0,23 |
| jaccard@20: Integrated Gradients × LIME (Ens3) [TN] | 0,85 | 0,85 | 0,01 | 0,85 | 0,87 | 0,85 | 0,85 | 0,85 |
| jaccard@20: Integrated Gradients × LIME (Ens3) [TP] | 0,40 | 0,33 | 0,05 | 0,40 | 0,27 | 0,35 | 0,34 | 0,31 |
| jaccard@20: Attention Rollout × LIME (Ens3) | 0,47 | 0,44 | 0,02 | 0,47 | 0,41 | 0,44 | 0,46 | 0,43 |
| jaccard@20: Attention Rollout × LIME (Ens3) [FN] | 0,49 | 0,40 | 0,06 | 0,49 | 0,33 | 0,40 | 0,40 | 0,39 |
| jaccard@20: Attention Rollout × LIME (Ens3) [FP] | 0,16 | 0,18 | 0,03 | 0,16 | 0,20 | 0,16 | 0,23 | 0,16 |
| jaccard@20: Attention Rollout × LIME (Ens3) [TN] | 0,91 | 0,86 | 0,04 | 0,91 | 0,81 | 0,87 | 0,85 | 0,85 |
| jaccard@20: Attention Rollout × LIME (Ens3) [TP] | 0,31 | 0,32 | 0,03 | 0,31 | 0,29 | 0,32 | 0,37 | 0,32 |


## Tabela 20: validação cruzada dos classificadores principais

| fold | n_treino | n_validacao | n_teste | f1_tfidf_logreg | acc_tfidf_logreg | f1_bert_ft | acc_bert_ft | epocas_bert_ft | f1_ens2_congelado | acc_ens2_congelado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 37693,0000 | 4188,0000 | 10471,0000 | 0,9431 | 0,9431 | 0,9664 | 0,9664 | 8,0000 | 0,9633 | 0,9633 |
| 2 | 37693,0000 | 4188,0000 | 10471,0000 | 0,9348 | 0,9348 | 0,9601 | 0,9601 | 8,0000 | 0,9575 | 0,9575 |
| 3 | 37694,0000 | 4188,0000 | 10470,0000 | 0,9358 | 0,9358 | 0,9669 | 0,9669 | 10,0000 | 0,9635 | 0,9635 |
| 4 | 37694,0000 | 4188,0000 | 10470,0000 | 0,9362 | 0,9362 | 0,9678 | 0,9678 | 10,0000 | 0,9619 | 0,9619 |
| 5 | 37694,0000 | 4188,0000 | 10470,0000 | 0,9355 | 0,9355 | 0,9644 | 0,9644 | 9,0000 | 0,9551 | 0,9551 |
| mean | .. | .. | .. | 0,9371 | 0,9371 | 0,9651 | 0,9651 | .. | 0,9603 | 0,9603 |
| std | .. | .. | .. | 0,0034 | 0,0034 | 0,0031 | 0,0031 | .. | 0,0038 | 0,0038 |


## Notícias que mudam de classificação (média das execuções)

| Tabela | Comparação | Classificador | Mudam | Acerto → erro (verdadeiras) | Acerto → erro (falsas) | Erro → acerto (verdadeiras) | Erro → acerto (falsas) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tabela_09 | sensibilidade − original | TFIDF+LogReg | 44,0 | 0,0 | 25,0 | 0,0 | 19,0 |
| tabela_09 | sensibilidade − original | Ens2 (CNN+LSTM) | 65,0 | 0,0 | 54,2 | 0,0 | 10,8 |
| tabela_09 | sensibilidade − original | BERTimbau FT | 49,8 | 0,0 | 40,4 | 0,0 | 9,4 |
| tabela_09 | retreino − original | TFIDF+LogReg | 109,0 | 11,0 | 45,0 | 18,0 | 35,0 |
| tabela_09 | retreino − original | Ens2 (CNN+LSTM) | 271,4 | 66,6 | 86,8 | 57,0 | 61,0 |
| tabela_09 | retreino − original | BERTimbau FT | 180,2 | 40,0 | 63,4 | 42,6 | 34,2 |
| tabela_10 | sensibilidade − original | TFIDF+LogReg | 73,0 | 37,0 | 0,0 | 1,0 | 35,0 |
| tabela_10 | sensibilidade − original | Ens2 (CNN+LSTM) | 89,8 | 50,8 | 14,0 | 6,6 | 18,4 |
| tabela_10 | sensibilidade − original | BERTimbau FT | 88,6 | 44,4 | 15,2 | 11,0 | 18,0 |
| tabela_10 | retreino − original | TFIDF+LogReg | 69,0 | 12,0 | 22,0 | 18,0 | 17,0 |
| tabela_10 | retreino − original | Ens2 (CNN+LSTM) | 234,8 | 52,4 | 73,8 | 59,4 | 49,2 |
| tabela_10 | retreino − original | BERTimbau FT | 198,2 | 48,0 | 54,8 | 57,0 | 38,4 |
| tabela_11 | sensibilidade − original | TFIDF+LogReg | 216,0 | 86,0 | 60,0 | 27,0 | 43,0 |
| tabela_11 | sensibilidade − original | Ens2 (CNN+LSTM) | 408,2 | 315,0 | 14,8 | 10,4 | 68,0 |
| tabela_11 | sensibilidade − original | BERTimbau FT | 634,0 | 526,4 | 11,4 | 12,4 | 83,8 |
| tabela_11 | retreino − original | TFIDF+LogReg | 255,0 | 56,0 | 87,0 | 58,0 | 54,0 |
| tabela_11 | retreino − original | Ens2 (CNN+LSTM) | 287,2 | 71,6 | 74,6 | 73,6 | 67,4 |
| tabela_11 | retreino − original | BERTimbau FT | 283,0 | 68,0 | 73,6 | 88,4 | 53,0 |

Os valores por semente estão em `noticias_que_mudam_de_classificacao.csv`.

## Treinamentos que foram até o limite de épocas

67 de 255 treinamentos registrados.

| Script | Treinamento | Parte | Sementes |
| --- | --- | --- | --- |
| 20_bert_ft_clean_multiseed | bert_ft | BERTimbau | 42, 123, 999 |
| 17_cross_dataset_inverse | ens2 | CNN | 42, 7 |
| 17_cross_dataset_inverse | bert_ft | BERTimbau | 42, 7, 2024, 123, 999 |
| 29_entity_masking | bert_ft_original | BERTimbau | 42, 123, 999 |
| 29_entity_masking | ens2_retrain | LSTM | 999 |
| 29_entity_masking | bert_ft_retrain | BERTimbau | 999 |
| 25_symmetric_summarization | ens2_retrain | LSTM | 42, 123, 999 |
| 25_symmetric_summarization | bert_ft_original | BERTimbau | 42, 123, 999 |
| 25_symmetric_summarization | bert_ft_retrain | BERTimbau | 42, 123, 999 |
| 25_symmetric_summarization | ens2_retrain | CNN | 7, 123, 999 |
| 24_temporal_masking | ens2_retrain | LSTM | 42 |
| 24_temporal_masking | bert_ft_original | BERTimbau | 42, 123, 999 |
| 24_temporal_masking | bert_ft_retrain | BERTimbau | 7, 2024, 123 |
| 23_temporal_window | bert_ft_window_balanced | BERTimbau | 42, 7, 123 |
| 23_temporal_window | bert_ft_control_unbalanced | BERTimbau | 42 |
| 23_temporal_window | ens2_control_balanced | CNN | 42, 7, 123, 999 |
| 23_temporal_window | bert_ft_control_balanced | BERTimbau | 42, 123, 999 |
| 23_temporal_window | ens2_window_balanced | CNN | 2024, 999 |
| 23_temporal_window | ens2_window_balanced | LSTM | 2024 |
| 23_temporal_window | ens2_control_unbalanced | CNN | 999 |
| 27_extrativa_clean_eval | bert_ft | BERTimbau | 42, 123, 999 |
| 33_iid_five_runs_plm_bert_large | plm_bert_large | modelo de linguagem | 42, 7, 2024, 123, 999 |
| 33_iid_five_runs_plm_xlm_r | plm_xlm_r | modelo de linguagem | 42, 7, 2024, 123, 999 |
| 33_iid_five_runs_plm_mdeberta | plm_mdeberta | modelo de linguagem | 42, 7, 2024, 123, 999 |

## Semente 42 contra os arquivos congelados de setembro

84 de 87 colunas comparadas são idênticas.

| Arquivo | Coluna | Linhas | Diferentes | Maior diferença |
| --- | --- | --- | --- | --- |
| preds_bert_ft_clean_iid.csv | p_fake | 10471 | 94 | 0,000003 |
| preds_bert_ft_clean_ood_extrativa.csv | p_fake | 52285 | 303 | 0,000003 |
| preds_bert_ft_clean_ood_fakebr.csv | p_fake | 7200 | 851 | 0,000005 |
