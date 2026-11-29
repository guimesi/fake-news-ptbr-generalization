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
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import prepare_through_features
from _training import make_predict_bert_ft, make_predict_ens3, train_deep_ensemble

MODELS = ROOT / "outputs" / "models"
PREDS = ROOT / "outputs" / "metrics" / "predictions"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str,
                   default=str(MODELS / "bertimbau_ft_clean_seed42.pt"))
    p.add_argument("--skip-ens3", action="store_true",
                   help="não treina o Ens3 (perde o par LIME-Ens3 × LIME-BERT)")
    p.add_argument("--n-per-cell", type=int, default=3)
    p.add_argument("--top-k", type=int, default=20)
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint limpo não encontrado: {ckpt_path}\n"
              "Rode antes: python scripts/20_bert_ft_clean_multiseed.py")
        return 1

    import numpy as np
    import pandas as pd
    import torch

    ctx = prepare_through_features(fit_tfidf_vec=False)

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
    preds_csv = PREDS / "preds_bert_ft_clean_iid.csv"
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
        train_deep_ensemble(ctx)
        predict_ens3 = make_predict_ens3(ctx, batch_size=32)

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
    )
    print("\n[21] Resumo por par de métodos:")
    print(df_sum.to_string(index=False))
    return 0


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
