"""Etapa 23 — Controle de janela temporal.

Treina e avalia os três modelos escolhidos (baseline TF-IDF + LogReg,
ensemble CNN+LSTM e BERTimbau FT) em quatro condições comparáveis:

  window_unbalanced   só notícias datadas em 2020–2021 (as duas classes
                      coexistem), proporção original (~3,3 verdadeiras por falsa)
  window_balanced     idem, verdadeiras subamostradas ao volume das falsas
  control_unbalanced  sorteio do corpus inteiro com o mesmo N e proporção
  control_balanced    idem para a versão balanceada

Cada condição recebe seu próprio split estratificado 70/10/20 (mesma
semente); os controles isolam o efeito do tamanho. A linha de referência é
o corpus inteiro no split oficial (baseline recalculado aqui; ensemble e
BERT lidos do cache `RESULTS`, quando existirem).

Saídas:
    outputs/metrics/26_temporal_window.csv                 condição × modelo
    outputs/metrics/26_temporal_window_conditions.csv      N e classes por condição
    outputs/metrics/predictions/preds_temporal_window_<cond>.csv
                                                           predições por exemplo do teste
                                                           (insumo da análise qualitativa)

GPU recomendada (~2–3 h com BERT nas 4 condições). `--skip-bert --skip-ensemble`
roda só o baseline em CPU (minutos) e serve de fumaça.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _pipeline import (
    RunManifest,
    add_run_args,
    in_run_mode,
    prepare_through_preprocessing,
    run_pred_dir,
    train_seed_of,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+", default=[2020, 2021])
    p.add_argument("--epochs", type=int, default=15, help="épocas do ensemble CNN+LSTM")
    p.add_argument("--bert-epochs", type=int, default=10, help="épocas máx. do BERT FT (early stop)")
    p.add_argument("--bert-batch", type=int, default=16)
    p.add_argument("--skip-ensemble", action="store_true")
    p.add_argument("--skip-bert", action="store_true")
    p.add_argument("--only", nargs="+", default=None,
                   help="subconjunto de condições (ex.: window_unbalanced control_unbalanced)")
    add_run_args(p)
    args = p.parse_args()

    import numpy as np
    import pandas as pd

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.evaluation.temporal_window import (
        build_conditions, describe_condition, tfidf_logreg_eval,
    )
    from fakerecogna2.utils import get_logger, save_table
    from fakerecogna2.utils.io_utils import RESULTS

    log = get_logger()
    ctx = prepare_through_preprocessing(train_seed=args.train_seed, run_root=args.run_root)
    man = RunManifest(ctx, "23_temporal_window", args)
    tseed = train_seed_of(ctx)  # semente do treinamento; partição e sorteios de dados usam ctx.seed
    if in_run_mode(ctx):
        man.check_partition(ctx.df, *official_split_indices(ctx.df, seed=ctx.seed))
    epochs: dict = {}
    text_col = "text_proc"
    years = tuple(args.years)

    conds = build_conditions(ctx.df, years=years, seed=ctx.seed)
    if args.only:
        conds = {k: v for k, v in conds.items() if k in set(args.only)}
    cond_tab = pd.DataFrame([describe_condition(d, n) for n, d in conds.items()])
    cond_tab.insert(1, "anos", [", ".join(map(str, years)) if n.startswith("window") else "todos"
                                for n in conds])
    save_table(cond_tab, "26_temporal_window_conditions")
    print("\n=== Condições ===\n" + cond_tab.to_string(index=False))

    extractor = None
    if not (args.skip_ensemble and args.skip_bert):
        from fakerecogna2.features import EmbeddingExtractor
        extractor = EmbeddingExtractor(device=ctx.device, max_seq_len=ctx.max_seq_len)

    rows: list[dict] = []

    # Referência: corpus inteiro, split oficial ---------------------------------
    ref = tfidf_logreg_eval(ctx.X_train_text, ctx.y_train, ctx.X_test_text, ctx.y_test, seed=ctx.seed)
    rows.append({"condicao": "full_official", "modelo": "TFIDF+LogReg", "N_treino": len(ctx.X_train_text),
                 "N_teste": len(ctx.X_test_text), "Accuracy": ref["Accuracy"], "F1": ref["F1"]})
    # Nas execuções por semente, as linhas de referência dos outros dois
    # classificadores não são lidas do cache (que é o da própria execução):
    # a referência vem da condição original dos scripts 24, 25, 27, 29 e 30.
    ref_models = () if in_run_mode(ctx) else (
        ("Ens2 (CNN+LSTM)", ["Ens2 (CNN+LSTM)"]),
        ("BERTimbau FT", ["BERTimbau FT", "BERTimbau FT [seed=42]"]))
    for modelo, keys in ref_models:
        r = next((RESULTS[k] for k in keys if k in RESULTS and RESULTS[k]), None)
        rows.append({"condicao": "full_official", "modelo": modelo, "N_treino": len(ctx.X_train_text),
                     "N_teste": len(ctx.X_test_text),
                     "Accuracy": r["Accuracy"] if r else np.nan, "F1": r["F1"] if r else np.nan,
                     "obs": "cache RESULTS" if r else "sem cache (rode run_all/04)"})

    # Condições -----------------------------------------------------------------
    pred_dir = run_pred_dir()
    num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))
    for name, d in conds.items():
        idx_tr, idx_vl, idx_te = official_split_indices(d, seed=ctx.seed)
        X = d[text_col].astype(str).tolist()
        y = d["label_enc"].to_numpy()
        X_tr, X_vl, X_te = [X[i] for i in idx_tr], [X[i] for i in idx_vl], [X[i] for i in idx_te]
        y_tr, y_vl, y_te = y[idx_tr], y[idx_vl], y[idx_te]
        preds = pd.DataFrame({
            "pos_full": d["pos_full"].to_numpy()[idx_te],
            "ano": d["ano"].to_numpy()[idx_te] if "ano" in d.columns else np.nan,
            "y_true": y_te,
        })
        base = dict(condicao=name, N_treino=len(idx_tr), N_teste=len(idx_te))
        for pname, txts in (("treino", X_tr), ("validacao", X_vl), ("teste", X_te)):
            man.hash_texts(f"{name}_{pname}", txts)
        man.hash_labels(f"{name}_posicoes_teste", preds["pos_full"].to_numpy())

        r = tfidf_logreg_eval(X_tr, y_tr, X_te, y_te, seed=ctx.seed)
        rows.append({**base, "modelo": "TFIDF+LogReg", "Accuracy": r["Accuracy"], "F1": r["F1"]})
        preds["pred_tfidf_logreg"] = r["y_pred"]
        preds["prob_fake_tfidf_logreg"] = r["y_prob"]
        log.info(f"[janela] {name} TFIDF+LogReg F1={r['F1']:.4f}")

        if not args.skip_ensemble:
            from fakerecogna2.features import make_loaders
            from fakerecogna2.models import TextCNN, TextLSTM, train_ensemble_on_variant
            emb_tr, emb_vl, emb_te = (extractor.extract_token_embs(s) for s in (X_tr, X_vl, X_te))
            ld_tr, ld_vl, ld_te = make_loaders(emb_tr, emb_vl, emb_te, y_tr, y_vl, y_te)
            ed = extractor.embed_dim
            man.note_rng(f"antes_ens2_{name}")
            r = train_ensemble_on_variant(
                TextCNN, TextLSTM,
                dict(embed_dim=ed, num_classes=num_classes, dropout=0.5),
                dict(embed_dim=ed, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.4),
                ld_tr, ld_vl, ld_te, y_te, device=ctx.device, epochs=args.epochs,
                suffix=f"tw_{name}", seed=tseed,
            )
            rows.append({**base, "modelo": "Ens2 (CNN+LSTM)", "Accuracy": r["Accuracy"], "F1": r["F1"]})
            preds["pred_ens2"] = np.asarray(r["y_pred"])
            preds["prob_fake_ens2"] = r["probs"].numpy()[:, 1]
            epochs[f"ens2_{name}"] = r["epochs_run"]
            del emb_tr, emb_vl, emb_te, ld_tr, ld_vl, ld_te
            log.info(f"[janela] {name} Ens2 F1={r['F1']:.4f}")

        if not args.skip_bert:
            import gc
            import torch
            from sklearn.metrics import accuracy_score, f1_score
            from fakerecogna2.models import train_bertimbau_finetune
            clf, probs = train_bertimbau_finetune(
                extractor.model, extractor.tokenizer, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                num_classes=num_classes, epochs=args.bert_epochs, batch_size=args.bert_batch,
                max_seq_len=ctx.max_seq_len, device=ctx.device, seed=tseed,
                result_key=f"BERTimbau FT [tw:{name}]",
            )
            epochs[f"bert_ft_{name}"] = getattr(clf, "epochs_run", None)
            yp = probs.argmax(1).numpy()
            rows.append({**base, "modelo": "BERTimbau FT",
                         "Accuracy": float(accuracy_score(y_te, yp)),
                         "F1": float(f1_score(y_te, yp, average="macro", zero_division=0))})
            preds["pred_bert_ft"] = yp
            preds["prob_fake_bert_ft"] = probs[:, 1].numpy() if probs.shape[1] > 1 else np.nan
            del clf; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log.info(f"[janela] {name} BERT FT F1={rows[-1]['F1']:.4f}")

        preds.to_csv(pred_dir / f"preds_temporal_window_{name}.csv", index=False)

    out = pd.DataFrame(rows)
    out[["Accuracy", "F1"]] = out[["Accuracy", "F1"]].astype(float).round(4)
    save_table(out, "26_temporal_window")
    man.note("epocas_rodadas", epochs)
    print("\n=== Janela temporal: condição × modelo ===\n" + out.to_string(index=False))
    return man.finish(0)


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
