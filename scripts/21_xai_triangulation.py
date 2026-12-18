"""Etapa 21 — Triangulação quantitativa de explicabilidade.

Aplica LIME, Integrated Gradients e Attention Rollout aos MESMOS exemplos
(3 por célula da matriz de confusão, semente fixa) sobre o BERTimbau FT
LIMPO E INDEPENDENTE produzido por `scripts/20_bert_ft_clean_multiseed.py`,
e — salvo com `--skip-ens3` — roda o LIME também no Ens3 sobre os mesmos
exemplos (o par LIME-Ens3 × LIME-BERT isola diferença de modelo sob método
fixo; os pares intra-BERT isolam diferença de método sob modelo fixo).

DEPENDÊNCIA: requer `outputs/models/bertimbau_ft_clean_seed42.pt` (script 20).
Rodar a triangulação sobre o checkpoint de maio reproduziria exatamente o
defeito que este script existe para corrigir (quimera multi-semente).

Saídas (outputs/metrics/):
    24_xai_triangulation_per_example.csv   Jaccard@K por exemplo e par de métodos
    24_xai_triangulation_summary.csv       média/desvio/min/max por par (+ por célula)
    24_xai_triangulation_top_tokens.csv    top-K palavras por método e exemplo

Protocolo (decisões registradas em explainability/triangulation.py):
K=20 palavras, agregação de subpalavras por soma de |escore|, comparação por
magnitude absoluta, células definidas pelas predições do BERT FT limpo.

Execução por semente (`--train-seed S`): explica o BERTimbau ajustado da
semente S (`outputs/models/cinco_execucoes/bertimbau_ft_clean_seedS.pt`,
gravado pelo script 20) nas MESMAS doze notícias da execução de semente 42,
lidas de `--targets-from` (default: a tabela congelada por exemplo). Os
grupos são os dessa lista; a classe-alvo e a coluna `pred` vêm do
classificador da semente S. O sorteio do LIME fica na semente 42 em todas as
execuções, para só o classificador mudar. O ensemble de três redes do par
com o LIME é treinado com a semente S; na semente 42, com a mesma chamada
que gerou a tabela atual. Saídas em `outputs/metrics/cinco_execucoes/seed_S/`.

Teste de retirada (`--deletion-test`, desligado por padrão): depois da
triangulação, retira de cada notícia as palavras apontadas por cada método e
mede a queda da probabilidade da classe que o classificador explicado previu
no texto inteiro, ao lado da queda com o mesmo número de palavras sorteadas
(`--deletion-draws` sorteios, geradores próprios). Só com a opção ligada o
script grava duas tabelas a mais:
    24_xai_deletion_per_example.csv   uma linha por notícia e método
    24_xai_deletion_summary.csv       resumo por método e por grupo
Sem a opção, nada muda nas saídas nem no consumo dos geradores. Lista de cem
notícias e agregação entre as execuções: `scripts/40_xai_hundred.py`.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import (
    RunManifest,
    add_run_args,
    in_run_mode,
    prepare_through_features,
    run_pred_dir,
    train_seed_of,
)
from _training import make_predict_bert_ft, make_predict_ens3, train_deep_ensemble

MODELS = ROOT / "outputs" / "models"
PREDS = ROOT / "outputs" / "metrics" / "predictions"
FROZEN_TARGETS = (ROOT / "outputs" / "freeze" / "banca_2026-09"
                  / "24_xai_triangulation_per_example.csv")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, default=None,
                   help="classificador a explicar (default: o da semente 42; em execução "
                        "por semente, o da semente pedida)")
    p.add_argument("--targets-from", type=str, default=None,
                   help="CSV com colunas idx e tag que fixa as notícias (default em execução "
                        "por semente: a tabela congelada por exemplo)")
    p.add_argument("--skip-ens3", action="store_true",
                   help="não treina o Ens3 (perde o par LIME-Ens3 × LIME-BERT)")
    p.add_argument("--n-per-cell", type=int, default=3)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--deletion-test", action="store_true",
                   help="roda também o teste de retirada das palavras apontadas "
                        "(duas tabelas a mais; desligado por padrão)")
    p.add_argument("--deletion-draws", type=int, default=30,
                   help="sorteios da referência do teste de retirada (default: 30)")
    add_run_args(p)
    args = p.parse_args()

    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
    elif args.train_seed is not None:
        ckpt_path = (MODELS / args.run_root
                     / f"bertimbau_ft_clean_seed{args.train_seed}.pt")
    else:
        ckpt_path = MODELS / "bertimbau_ft_clean_seed42.pt"
    if not ckpt_path.exists():
        print(f"Checkpoint limpo não encontrado: {ckpt_path}\n"
              "Rode antes: python scripts/20_bert_ft_clean_multiseed.py")
        return 1

    import numpy as np
    import pandas as pd
    import torch

    ctx = prepare_through_features(
        fit_tfidf_vec=False, train_seed=args.train_seed, run_root=args.run_root)
    man = RunManifest(ctx, "21_xai_triangulation", args)
    run_mode = in_run_mode(ctx)
    tseed = train_seed_of(ctx)
    if run_mode:
        from fakerecogna2.data import official_split_indices

        man.check_partition(ctx.df, *official_split_indices(ctx.df, seed=ctx.seed))
        man.hash_texts("abstrativa_teste", ctx.X_test_text)
        man.note("classificador", ckpt_path.name)

    from fakerecogna2.explainability import run_triangulation
    from fakerecogna2.models import BERTClassifier

    # 1) Restaura o BERTimbau FT limpo (sem retreinar)
    ck = torch.load(ckpt_path, map_location=ctx.device)
    clf = BERTClassifier(copy.deepcopy(ctx.bert_model), 2).to(ctx.device)
    clf.load_state_dict(ck["state_dict"])
    clf.eval()
    ctx.bert_clf = clf
    print(f"[21] checkpoint restaurado: {ckpt_path.name} "
          f"(seed={ck.get('seed')}, F1 IID={ck.get('f1_iid')})")

    predict_bert = make_predict_bert_ft(ctx, batch_size=32)

    # 2) Predições IID do modelo limpo (define as células TP/TN/FP/FN):
    #    reutiliza as persistidas pelo script 20; recomputa se ausentes.
    preds_csv = (run_pred_dir() if run_mode else PREDS) / "preds_bert_ft_clean_iid.csv"
    if preds_csv.exists():
        preds_bert = pd.read_csv(preds_csv)["y_pred"].to_numpy()
        if len(preds_bert) != len(ctx.y_test):
            print("[21] preds persistidas incompatíveis — recomputando.")
            preds_bert = predict_bert(list(ctx.X_test_text)).argmax(1)
    else:
        preds_bert = predict_bert(list(ctx.X_test_text)).argmax(1)

    # 3) Ens3 para o par método-fixo × modelo-variável (opcional, custa GPU)
    predict_ens3 = None
    if not args.skip_ens3:
        if run_mode and tseed != ctx.seed:
            # Outras sementes: mesmas chamadas, com a semente da execução.
            train_deep_ensemble(
                ctx, seeds=[tseed, tseed + 100, tseed + 200], grid_seed=tseed)
        else:
            # Semente 42 (com ou sem --train-seed): a chamada que gerou a
            # tabela atual, sem alteração.
            train_deep_ensemble(ctx)
        predict_ens3 = make_predict_ens3(ctx, batch_size=32)

    # Lista fixa de notícias (execução por semente): as mesmas doze da
    # execução de semente 42.
    targets = None
    targets_csv = args.targets_from or (str(FROZEN_TARGETS) if run_mode else None)
    if targets_csv is not None:
        tdf = pd.read_csv(targets_csv)
        targets = [(int(i), str(t)) for i, t in zip(tdf["idx"], tdf["tag"])]
        man.note("noticias", {"origem": Path(targets_csv).name,
                              "posicoes_no_teste": [i for i, _ in targets],
                              "grupos": [t for _, t in targets]})

    class_names = ctx.extras.get("class_names", ["fake", "real"])
    df_ex, df_sum, df_tok = run_triangulation(
        texts=list(ctx.X_test_text),
        y_test=np.asarray(ctx.y_test),
        preds_bert=np.asarray(preds_bert),
        class_names=list(class_names),
        bert_clf=ctx.bert_clf,
        tokenizer=ctx.tokenizer,
        device=ctx.device,
        predict_bert_proba=predict_bert,
        predict_ens3_proba=predict_ens3,
        n_per_cell=args.n_per_cell,
        top_k=args.top_k,
        seed=ctx.seed,
        targets=targets,
    )
    print("\n[21] Resumo por par de métodos:")
    print(df_sum.to_string(index=False))

    # Teste de retirada (só com --deletion-test): roda depois de a triangulação
    # ter gravado as três tabelas e não consome os geradores globais.
    if args.deletion_test:
        from fakerecogna2.explainability.deletion import (
            run_deletion_test,
            summarize_deletion,
        )
        from fakerecogna2.utils import save_table

        predictors = {"bert_ft": predict_bert}
        if predict_ens3 is not None:
            predictors["ens3"] = predict_ens3
        df_del = run_deletion_test(
            texts=list(ctx.X_test_text),
            targets=list(zip(df_ex["idx"], df_ex["tag"])),
            top_tokens=df_tok,
            predictors=predictors,
            top_k=args.top_k,
            n_draws=args.deletion_draws,
            base_seed=ctx.seed,
        )
        df_del_sum = summarize_deletion(df_del, top_k=args.top_k)
        save_table(df_del, "24_xai_deletion_per_example")
        save_table(df_del_sum, "24_xai_deletion_summary")
        man.note("teste_de_retirada", {
            "palavras_apontadas": int(args.top_k),
            "sorteios": int(args.deletion_draws),
            "semente_base": int(ctx.seed),
            "linhas": int(len(df_del)),
            "noticias_com_poucas_palavras": int(
                df_del.loc[df_del["poucas_palavras"], "idx"].nunique()) if len(df_del) else 0,
        })
        print("\n[21] Teste de retirada, resumo por método e por grupo:")
        print(df_del_sum.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
