"""Etapa 33 — Desempenho em distribuição, uma execução por semente de treinamento.

Treina, com o código final, os classificadores do desempenho em distribuição
(teste principal da Abstrativa) para UMA semente de treinamento e grava a
predição e a probabilidade por notícia de cada um. A partição é a oficial
(semente 42) em todas as execuções; só o sorteio do treinamento muda.

Partes (opção `--only`; uma ou mais):

  logreg       só a regressão logística sobre TF-IDF (CPU, conferência: o
               valor tem de ser o mesmo em todas as sementes)
  baselines    os seis classificadores de referência: regressão logística,
               SVM linear calibrada e MLP, sobre TF-IDF e sobre o [CLS] do
               BERTimbau congelado
  deep         CNN, LSTM e rede em cascata, cada uma treinada três vezes
               (sementes S, S+100 e S+200) com a probabilidade igual à média
               das três, mais os quatro ensembles
  plm_bert_large, plm_xlm_r, plm_mdeberta
               ajuste de cada modelo de linguagem adicional (um treinamento)
  plms         atalho para os três acima

O BERTimbau ajustado não é treinado aqui: vem do script 20 da mesma semente.

Saídas em `outputs/metrics/<run-root>/seed_S/`:
    33_iid_<parte>.csv                       métricas por classificador
    33_iid_deep_single_trainings.csv         cada um dos três treinamentos de cada rede
    predictions/preds_iid_<parte>.csv        predição e probabilidade por notícia
    manifest_33_iid_five_runs_<parte>.json   registro da execução

Uso:
    python scripts/33_iid_five_runs.py --train-seed 42 --only baselines deep
    python scripts/33_iid_five_runs.py --train-seed 42 --only plm_xlm_r
    python scripts/33_iid_five_runs.py --train-seed 7 --only logreg      # CPU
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
    prepare_through_features,
    run_pred_dir,
    train_seed_of,
)

PLM_PARTS = ("plm_bert_large", "plm_xlm_r", "plm_mdeberta")
PARTS = ("logreg", "baselines", "deep", *PLM_PARTS)


def _metrics_row(name: str, slug: str, y, yp, prob_fake) -> dict:
    import numpy as np
    from sklearn.metrics import (
        accuracy_score, brier_score_loss, f1_score, precision_score, recall_score,
    )
    from fakerecogna2.evaluation.calibration import expected_calibration_error

    row = {
        "Modelo": name, "slug": slug, "N": int(len(y)),
        "Accuracy": float(accuracy_score(y, yp)),
        "Precision": float(precision_score(y, yp, average="macro", zero_division=0)),
        "Recall": float(recall_score(y, yp, average="macro", zero_division=0)),
        "F1": float(f1_score(y, yp, average="macro", zero_division=0)),
    }
    if prob_fake is not None:
        P = np.column_stack([1.0 - np.asarray(prob_fake), np.asarray(prob_fake)])
        row["ECE"] = float(expected_calibration_error(P, np.asarray(y)))
        row["Brier"] = float(brier_score_loss(y, P[:, 1]))
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", default=["baselines", "deep", "plms"],
                   choices=[*PARTS, "plms"], help="partes a rodar (ver acima)")
    p.add_argument("--epochs", type=int, default=30,
                   help="limite de épocas das redes sobre embeddings (protocolo: 30)")
    p.add_argument("--plm-epochs", type=int, default=4,
                   help="limite de épocas dos modelos de linguagem adicionais (protocolo: 4)")
    p.add_argument("--plm-patience", type=int, default=2)
    add_run_args(p)
    args = p.parse_args()
    if args.train_seed is None:
        p.error("este script só roda como execução por semente: passe --train-seed S")

    parts: list[str] = []
    for part in args.only:
        for q in (PLM_PARTS if part == "plms" else (part,)):
            if q not in parts:
                parts.append(q)

    import numpy as np
    import pandas as pd

    need_emb = any(q in parts for q in ("baselines", "deep"))
    need_tfidf = any(q in parts for q in ("baselines", "logreg"))
    ctx = prepare_through_features(
        extract_embeddings=need_emb, fit_tfidf_vec=need_tfidf,
        train_seed=args.train_seed, run_root=args.run_root,
    )
    tseed = train_seed_of(ctx)

    from fakerecogna2.data import official_split_indices
    from fakerecogna2.utils import get_logger, save_table, set_seed
    from fakerecogna2.utils.runs import classifier_slug

    log = get_logger()
    idx_tr, idx_vl, idx_te = official_split_indices(ctx.df, seed=ctx.seed)
    y_te = np.asarray(ctx.y_test)
    if not np.array_equal(ctx.df["label_enc"].to_numpy()[idx_te], y_te):
        log.error("o teste do contexto não corresponde à partição oficial")
        return 1
    pred_dir = run_pred_dir()
    num_classes = len(ctx.extras.get("class_names", ["fake", "real"]))
    status = 0

    def _open(part: str) -> RunManifest:
        man = RunManifest(ctx, "33_iid_five_runs", args, part=part)
        man.check_partition(ctx.df, idx_tr, idx_vl, idx_te)
        for pname, txts in (("treino", ctx.X_train_text), ("validacao", ctx.X_val_text),
                            ("teste", ctx.X_test_text)):
            man.hash_texts(f"abstrativa_{pname}", txts)
        man.hash_labels("rotulos_teste", y_te)
        return man

    def _save(part: str, models: dict[str, tuple], extra_cols: dict | None = None) -> pd.DataFrame:
        """models: nome -> (predições, probabilidade da classe falsa ou None)."""
        preds = pd.DataFrame({"test_pos": np.arange(len(y_te)), "pos_full": idx_te, "y_true": y_te})
        rows = []
        for name, (yp, pf) in models.items():
            slug = classifier_slug(name)
            preds[f"pred_{slug}"] = np.asarray(yp)
            if pf is not None:
                preds[f"prob_fake_{slug}"] = np.asarray(pf)
            rows.append(_metrics_row(name, slug, y_te, np.asarray(yp), pf))
        for col, vals in (extra_cols or {}).items():
            preds[col] = np.asarray(vals)
        preds.to_csv(pred_dir / f"preds_iid_{part}.csv", index=False)
        tab = pd.DataFrame(rows).round(6)
        save_table(tab, f"33_iid_{part}")
        print(f"\n=== Desempenho em distribuição, semente {tseed}, parte {part} ===\n"
              + tab.to_string(index=False))
        return tab

    # ------------------------------------------------------------- logreg
    if "logreg" in parts:
        from sklearn.linear_model import LogisticRegression

        man = _open("logreg")
        set_seed(tseed)
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=tseed).fit(
            ctx.X_train_tfidf, ctx.y_train)
        tab = _save("logreg", {"TFIDF+LogReg": (clf.predict(ctx.X_test_tfidf),
                                                clf.predict_proba(ctx.X_test_tfidf)[:, 1])})
        man.note("f1", {r["slug"]: r["F1"] for _, r in tab.iterrows()})
        man.finish(0)

    # ---------------------------------------------------------- baselines
    if "baselines" in parts:
        from fakerecogna2.models import make_baseline_configs, train_baselines

        man = _open("baselines")
        # Semente fixada aqui para a parte não depender do que rodou antes no
        # mesmo processo (a SVM linear usa o gerador global).
        set_seed(tseed)
        man.note_rng("antes_baselines")
        configs = make_baseline_configs(
            ctx.X_train_tfidf, ctx.X_test_tfidf,
            ctx.cls_train.numpy(), ctx.cls_test.numpy(), seed=tseed,
        )
        trained, _ = train_baselines(configs, ctx.y_train, ctx.y_test, print_table=False)
        models = {}
        for name, _, Xte, mdl in trained:
            pf = mdl.predict_proba(Xte)[:, 1] if hasattr(mdl, "predict_proba") else None
            models[name] = (mdl.predict(Xte), pf)
        tab = _save("baselines", models)
        man.note("f1", {r["slug"]: r["F1"] for _, r in tab.iterrows()})
        man.finish(0)

    # --------------------------------------------------------------- deep
    if "deep" in parts:
        from _training import train_deep_ensemble

        man = _open("deep")
        seeds3 = [tseed, tseed + 100, tseed + 200]
        set_seed(tseed)
        man.note_rng("antes_deep")
        man.note("sementes_dos_tres_treinamentos", seeds3)
        train_deep_ensemble(ctx, seeds=seeds3, epochs=args.epochs, grid_seed=tseed)

        models, weights = {}, {}
        for name in ("CNN", "LSTM", "ConvLSTM", "Ens2 (CNN+LSTM)", "Ens3 (CNN+LSTM+ConvLSTM)"):
            models[name] = (ctx.predictions[name], ctx.probabilities[name][:, 1])
        for name in ctx.predictions:
            if name.startswith("WEns"):
                models[name] = (ctx.predictions[name], ctx.probabilities[name][:, 1])
                weights[classifier_slug(name)] = name
        if sum(1 for n in models if n.startswith("WEns")) != 2:
            log.error(f"esperados dois ensembles ponderados; encontrados: {list(weights.values())}")
            status = 1

        # Cada um dos três treinamentos de cada rede (não só a média).
        extra, single = {}, []
        for net, by_seed in ctx.extras["multiseed_probs"].items():
            slug = classifier_slug(net)
            for sd, P in by_seed.items():
                extra[f"prob_fake_{slug}_t{sd}"] = P[:, 1]
                yp = P.argmax(1)
                single.append({
                    **_metrics_row(net, slug, y_te, yp, P[:, 1]),
                    "semente_do_treinamento": int(sd),
                    "epocas_rodadas": int(ctx.extras["multiseed_epochs"][net][sd]),
                    "limite_de_epocas": int(args.epochs),
                })
        tab = _save("deep", models, extra_cols=extra)
        save_table(pd.DataFrame(single).round(6), "33_iid_deep_single_trainings")
        man.note("f1", {r["slug"]: r["F1"] for _, r in tab.iterrows()})
        man.note("ensembles_ponderados", weights)
        man.note("epocas_rodadas", ctx.extras["multiseed_epochs"])
        man.finish(status)

    # --------------------------------------------------------------- PLMs
    plm_parts = [q for q in parts if q in PLM_PARTS]
    if plm_parts:
        from fakerecogna2.config import PLM_CANDIDATES
        from fakerecogna2.models import evaluate_plm_candidates

        by_slug = {classifier_slug(f"PLM: {n.split('/')[-1]}"): n for n in PLM_CANDIDATES}
        for part in plm_parts:
            man = _open(part)
            if part not in by_slug:
                log.error(f"{part}: modelo fora de models.plm_candidates do config")
                man.finish(1)
                status = 1
                continue
            name = by_slug[part]
            short = name.split("/")[-1]
            res = evaluate_plm_candidates(
                candidates=[(name, 8 if "large" in name else 16)],
                X_train=ctx.X_train_text, y_train=ctx.y_train,
                X_val=ctx.X_val_text, y_val=ctx.y_val,
                X_test=ctx.X_test_text, y_test=ctx.y_test,
                num_classes=num_classes, max_seq_len=ctx.max_seq_len,
                epochs=args.plm_epochs, es_patience=args.plm_patience,
                device=ctx.device, seeds=[tseed], save_as=f"33_iid_{part}_treinamento",
            ).get(short)
            # evaluate_plm_candidates registra a falha e segue; aqui ela conta.
            if res is None or "y_pred" not in res:
                log.error(f"{part}: o treinamento falhou (ver o registro)")
                man.finish(1)
                status = 1
                continue
            if not np.array_equal(np.asarray(res["y_true"]), y_te):
                log.error(f"{part}: ordem do teste diferente da partição oficial")
                man.finish(1)
                status = 1
                continue
            tab = _save(part, {f"PLM: {short}": (res["y_pred"], np.asarray(res["probs"])[:, 1])})
            man.note("f1", {r["slug"]: r["F1"] for _, r in tab.iterrows()})
            man.note("epocas_rodadas", {part: res.get("epochs_run")})
            man.note("limite_de_epocas", res.get("epochs_limit"))
            man.finish(0)

    return status


if __name__ == "__main__":
    from _pipeline import exit_hard

    exit_hard(main())
