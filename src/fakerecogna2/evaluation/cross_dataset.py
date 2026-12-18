"""Avaliação OOD: FakeRecogna ↔ Fake.br-Corpus.

Encapsula a lógica reutilizável (encoding de labels externos, verificação de
sanidade de polaridade, diagnóstico de erros). Cada experimento específico
(treinar/avaliar um modelo em cada direção, montar tabela IID×OOD) é composto
pelo script `scripts/08_cross_dataset.py`.

Convenção canônica de rótulos (TODO o caminho cross-dataset):
    0 = real/verdadeira, 1 = fake
herdada do encoder do FakeRecogna 2.0 (labels crus 0/1, em que 0 = notícia
verdadeira). Corpora externos são alinhados a esta convenção ANTES de
qualquer predição/avaliação (`_DEFAULT_LABEL_MAP`). A verificação de
polaridade permanece apenas como sanidade auditável: se a acurácia sob
inversão hipotética superar a direta, isso indica erro de setup e é
reportado em log/CSV — nunca corrigido silenciosamente.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder

from ..config import SEED
from ..preprocessing.text_cleaning import preprocess_base
from ..utils.io_utils import save_table
from ..utils.logging_utils import get_logger

log = get_logger()




# -- API limpa ----------------------------------------------------------------
# Alinhado à convenção do FakeRecogna 2.0 (encoder de treino): 0=real, 1=fake.
_DEFAULT_LABEL_MAP: dict[str, int] = {
    "fake": 1, "false": 1, "mentira": 1, "falsa": 1, "1": 1,
    "true": 0, "real": 0, "verdadeira": 0, "verdade": 0, "0": 0,
}


def encode_external_labels(
    raw_labels,
    encoder: LabelEncoder | None = None,
    label_map: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tenta encoder.transform; se falhar, usa label_map.

    Returns:
        (y_codificado, mask de válidos — pra filtrar textos correspondentes)
    """
    if encoder is not None:
        try:
            y = encoder.transform(raw_labels)
            return np.asarray(y), np.ones(len(y), dtype=bool)
        except ValueError:
            pass
    label_map = label_map or _DEFAULT_LABEL_MAP
    y = np.array(
        [label_map.get(str(lbl).lower().strip(), -1) for lbl in raw_labels]
    )
    mask = y >= 0
    return y[mask], mask


def evaluate_on_external_corpus(
    corpus_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    model_name: str,
    predict_fn: Callable[[list[str]], np.ndarray],
    encoder: LabelEncoder | None = None,
    apply_preprocessing: bool = True,
    auto_detect_polarity: bool = True,
    min_text_length: int = 10,
) -> dict[str, float | str | int]:
    """Avalia `predict_fn` em corpus externo (rótulos na convenção canônica).

    `auto_detect_polarity` controla apenas a verificação de sanidade: as
    acurácias direta e sob inversão hipotética são registradas e, se a
    inversão superar a direta por >0,05, um erro de setup é logado — as
    predições NUNCA são invertidas.

    Returns:
        dict com Accuracy, Precision, Recall, F1, N, model e campos de
        auditoria de polaridade.
    """
    if apply_preprocessing:
        texts = corpus_df[text_col].astype(str).apply(preprocess_base).tolist()
    else:
        texts = corpus_df[text_col].astype(str).tolist()

    raw_labels = corpus_df[label_col].astype(str).values
    y_ext, mask = encode_external_labels(raw_labels, encoder=encoder)
    if len(texts) != len(mask):
        # encoder.transform devolveu tamanho diferente — recalibra
        texts = [t for t, m in zip(texts, mask) if m]
    else:
        texts = [t for t, m in zip(texts, mask) if m]
        y_ext = y_ext[mask] if mask.sum() != len(mask) else y_ext

    keep = [i for i, t in enumerate(texts) if len(t) >= min_text_length]
    texts = [texts[i] for i in keep]
    y_ext = y_ext[keep]

    preds = predict_fn(texts)
    yp = preds.argmax(1) if preds.ndim == 2 else preds

    polarity_alert = False
    polarity_acc_direct: float | None = None
    polarity_acc_flipped: float | None = None
    if auto_detect_polarity:
        polarity_acc_direct = float(accuracy_score(y_ext, yp))
        polarity_acc_flipped = float(accuracy_score(y_ext, 1 - yp))
        if polarity_acc_flipped > polarity_acc_direct + 0.05:
            polarity_alert = True
            log.error(
                f"[{model_name}] ALERTA de polaridade: a inversão hipotética "
                f"supera a leitura direta (direct={polarity_acc_direct:.3f}, "
                f"flipped={polarity_acc_flipped:.3f}). Isso indica erro de "
                "setup no mapeamento de rótulos — verifique o alinhamento à "
                "convenção canônica (0=real, 1=fake). Nenhum flip é aplicado."
            )

    metrics = {
        "Accuracy": accuracy_score(y_ext, yp),
        "Precision": precision_score(y_ext, yp, average="macro", zero_division=0),
        "Recall": recall_score(y_ext, yp, average="macro", zero_division=0),
        "F1": f1_score(y_ext, yp, average="macro", zero_division=0),
        "N": len(y_ext),
        "model": model_name,
        # Verificação de sanidade de polaridade (registro auditável; nunca
        # altera as predições).
        "polarity_alert": polarity_alert,
        "polarity_acc_direct": polarity_acc_direct,
        "polarity_acc_flipped": polarity_acc_flipped,
        # Predicoes para gerar matriz de confusao downstream.
        "y_true": y_ext,
        "y_pred": yp,
        # Probabilidades (quando predict_fn as fornece): insumo da calibração
        # e confiança sob mudança de distribuição.
        "y_probs": preds if preds.ndim == 2 else None,
    }
    log.info(
        f'[OOD] {metrics["model"]}: N={metrics["N"]} '
        f'Acc={metrics["Accuracy"]:.4f} F1={metrics["F1"]:.4f} '
        f'polarity_alert={polarity_alert}'
    )
    return metrics


def train_on_fakebr_eval_main(
    df_fakebr: pd.DataFrame,
    X_main_test: list[str],
    y_main_test: np.ndarray,
    extractor,
    tokenizer,
    bert_model,
    device: str = "cpu",
    epochs_deep: int = 15,
    epochs_bert: int = 5,
    seed: int = SEED,
    apply_preprocessing: bool = True,
    split_seed: int | None = None,
    predictions_out: dict | None = None,
) -> pd.DataFrame:
    """Cross-dataset INVERSO: treina Ens2(CNN+LSTM) + BERTimbau FT no Fake.br
    e avalia no test set principal (FakeRecogna abstrativa).

    Direção inversa do cross-dataset bidirecional. Salva CSV
    `17_cross_dataset_inverse_ood.csv` + CM correspondentes.

    Args:
        df_fakebr: DataFrame Fake.br com colunas 'text', 'label'.
        X_main_test, y_main_test: split de teste do FakeRecogna abstrativa
            (X_main_test já pré-processado pelo pipeline principal).
        extractor: ctx.extras['embedding_extractor'] (BERTimbau encoder).
        tokenizer: ctx.tokenizer.
        bert_model: ctx.bert_model (pre-treinado, sem head).
        device, epochs_*, seed: hiperparametros.
        split_seed: semente da divisão 70/10/20 do Fake.br. Default `None`
            = a mesma de `seed` (comportamento original). Nas execuções por
            semente de treinamento, a divisão fica fixa (42) e só `seed` muda.
        predictions_out: dicionário opcional que recebe as predições e as
            probabilidades por notícia, nas chaves "main_test" (teste do
            corpus principal) e "fakebr_indomain" (fatia interna de teste do
            Fake.br).
        apply_preprocessing: aplica `preprocess_base` aos textos do Fake.br,
            uniformizando o pré-processamento com o corpus principal
            (correção de ago/2026; antes, o treino usava texto cru e o
            teste texto pré-processado).

    Returns:
        DataFrame com [model, Accuracy, Precision, Recall, F1, N].
    """
    from sklearn.model_selection import train_test_split
    from ..features import make_loaders
    from ..models import (
        TextCNN, TextLSTM, train_ensemble_on_variant,
        train_bertimbau_finetune,
    )
    from .confusion_matrices import save_cm

    # 1) Encode labels (str -> int) na convenção canônica do experimento
    #    (a mesma do FakeRecogna 2.0: 0=real, 1=fake), pra que o modelo
    #    treinado no Fake.br produza predições no MESMO frame de y_main_test.
    df_fbr_clean = df_fakebr.dropna(subset=["text", "label"]).copy()
    df_fbr_clean["label_enc"] = (
        df_fbr_clean["label"].astype(str).str.lower().map({"real": 0, "fake": 1})
    )
    if df_fbr_clean["label_enc"].isna().any():
        raise ValueError(
            "Rótulos inesperados no Fake.br (esperado 'fake'/'real'): "
            f'{sorted(df_fbr_clean.loc[df_fbr_clean["label_enc"].isna(), "label"].unique())}'
        )
    df_fbr_clean["label_enc"] = df_fbr_clean["label_enc"].astype(int)

    # 2) Split estratificado 70/10/20 dentro do Fake.br.
    #    Pré-processamento uniformizado com o corpus principal (o split é
    #    determinístico e não muda com a transformação dos textos).
    if apply_preprocessing:
        Xfbr = df_fbr_clean["text"].astype(str).apply(preprocess_base).tolist()
    else:
        Xfbr = df_fbr_clean["text"].astype(str).tolist()
    yfbr = df_fbr_clean["label_enc"].to_numpy()
    if split_seed is None:
        split_seed = seed
    Xtr, Xtmp, ytr, ytmp = train_test_split(
        Xfbr, yfbr, test_size=0.30, stratify=yfbr, random_state=split_seed,
    )
    Xvl, Xte_fbr, yvl, yte_fbr = train_test_split(
        Xtmp, ytmp, test_size=2 / 3, stratify=ytmp, random_state=split_seed,
    )

    # 3) Extrai embeddings com o BERTimbau (mesmo backbone usado no FakeRecogna)
    log.info(
        f"[cross-inv] Extraindo embeddings Fake.br Tr={len(Xtr)} Vl={len(Xvl)} "
        f"TeFbr={len(Xte_fbr)} TeMain={len(X_main_test)}"
    )
    e_tr = extractor.extract_token_embs(Xtr)
    e_vl = extractor.extract_token_embs(Xvl)
    e_te = extractor.extract_token_embs(list(X_main_test))
    ld_tr, ld_vl, ld_te = make_loaders(e_tr, e_vl, e_te, ytr, yvl, y_main_test)
    # Fatia interna de teste do Fake.br (baseline in-domain da direção
    # inversa; antes era computada e descartada).
    e_te_fbr = extractor.extract_token_embs(Xte_fbr)
    _, _, ld_te_fbr = make_loaders(e_tr, e_vl, e_te_fbr, ytr, yvl, yte_fbr)

    embed_dim = e_tr.shape[-1] if hasattr(e_tr, "shape") else 768

    # 4) Treina Ens2 (CNN+LSTM) no Fake.br, avalia no test principal
    res_ens = train_ensemble_on_variant(
        TextCNN, TextLSTM,
        dict(embed_dim=embed_dim, num_classes=2, dropout=0.5),
        dict(embed_dim=embed_dim, hidden_dim=128, num_layers=2,
             num_classes=2, dropout=0.4),
        ld_tr, ld_vl, ld_te, y_main_test,
        device=device, epochs=epochs_deep, suffix="fbr_to_main", seed=seed,
        extra_eval={"fakebr_indomain": (ld_te_fbr, yte_fbr)},
    )
    yp_ens = res_ens["y_pred"]
    save_cm(
        y_main_test, yp_ens, model_name="Ens2 (CNN+LSTM)",
        class_names=["real", "fake"],
        save_as_prefix="cm_ood_inverse_ens2",
        title_suffix="Fake.br -> FakeRecogna",
    )

    # 5) Treina BERTimbau FT no Fake.br, avalia no test principal
    bert_clf_fbr, probs_bert = train_bertimbau_finetune(
        bert_model, tokenizer,
        Xtr, ytr, Xvl, yvl,
        list(X_main_test), y_main_test,
        num_classes=2, epochs=epochs_bert, batch_size=16,
        device=device, seed=seed,
        result_key="BERTimbau FT [Fake.br->Main]",
    )
    yp_bert = probs_bert.argmax(1).numpy()
    save_cm(
        y_main_test, yp_bert, model_name="BERTimbau FT",
        class_names=["real", "fake"],
        save_as_prefix="cm_ood_inverse_bert_ft",
        title_suffix="Fake.br -> FakeRecogna",
    )

    # 5b) Baseline in-domain do BERTimbau FT na fatia interna do Fake.br
    #     (antes de liberar o modelo).
    import torch
    from ..models.bertimbau_finetune import make_bert_loader
    ld_bert_fbr = make_bert_loader(tokenizer, Xte_fbr, yte_fbr, batch_size=16)
    bert_clf_fbr.eval()
    _chunks = []
    with torch.no_grad():
        for ids, mask, _lab in ld_bert_fbr:
            out = bert_clf_fbr(ids.to(device), mask.to(device))
            _chunks.append(torch.softmax(out, dim=1).cpu())
    probs_bert_fbr = torch.cat(_chunks)
    yp_bert_fbr = probs_bert_fbr.argmax(1).numpy()
    bert_epochs_run = getattr(bert_clf_fbr, "epochs_run", None)

    del bert_clf_fbr
    import gc; gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    # 6) Tabela
    rows = []
    for name, yp in [
        ("Ens2 (CNN+LSTM) [Fake.br->Main]", yp_ens),
        ("BERTimbau FT [Fake.br->Main]", yp_bert),
    ]:
        rows.append({
            "model": name,
            "Accuracy": float(accuracy_score(y_main_test, yp)),
            "Precision": float(precision_score(y_main_test, yp, average="macro", zero_division=0)),
            "Recall": float(recall_score(y_main_test, yp, average="macro", zero_division=0)),
            "F1": float(f1_score(y_main_test, yp, average="macro", zero_division=0)),
            "N": int(len(y_main_test)),
        })
    df_inv = pd.DataFrame(rows).round(4)
    save_table(df_inv, "17_cross_dataset_inverse_ood")
    log.info(f"[cross-inv] inverse OOD:\n{df_inv}")

    # 7) Baseline in-domain do Fake.br (fatia interna de teste): quantifica a
    #    QUEDA da direção inversa (in-domain -> OOD), e não apenas o nível OOD.
    ens_in = res_ens["extra"]["fakebr_indomain"]
    rows_in = []
    for name, yp_in in [
        ("Ens2 (CNN+LSTM) [Fake.br in-domain]", ens_in["y_pred"]),
        ("BERTimbau FT [Fake.br in-domain]", yp_bert_fbr),
    ]:
        rows_in.append({
            "model": name,
            "Accuracy": float(accuracy_score(yte_fbr, yp_in)),
            "Precision": float(precision_score(yte_fbr, yp_in, average="macro", zero_division=0)),
            "Recall": float(recall_score(yte_fbr, yp_in, average="macro", zero_division=0)),
            "F1": float(f1_score(yte_fbr, yp_in, average="macro", zero_division=0)),
            "N": int(len(yte_fbr)),
        })
    df_in = pd.DataFrame(rows_in).round(4)
    save_table(df_in, "17_fakebr_indomain")
    log.info(f"[cross-inv] Fake.br in-domain (fatia interna):\n{df_in}")

    # 8) Calibração/confiança OOD da direção inversa
    calibration_confidence_ood(
        [
            {"model": "Ens2 (CNN+LSTM) [Fake.br->Main]", "y_true": y_main_test,
             "y_probs": res_ens["probs"].numpy()},
            {"model": "BERTimbau FT [Fake.br->Main]", "y_true": y_main_test,
             "y_probs": probs_bert.numpy()},
        ],
        save_as="17_calibration_ood_inverse",
    )

    if predictions_out is not None:
        p_ens = res_ens["probs"].numpy()
        p_ens_in = ens_in["probs"].numpy()
        predictions_out["main_test"] = {
            "y_true": np.asarray(y_main_test),
            "pred_ens2": np.asarray(yp_ens),
            "prob_fake_ens2": p_ens[:, 1],
            "pred_bert_ft": np.asarray(yp_bert),
            "prob_fake_bert_ft": probs_bert.numpy()[:, 1],
        }
        predictions_out["fakebr_indomain"] = {
            "y_true": np.asarray(yte_fbr),
            "pred_ens2": np.asarray(ens_in["y_pred"]),
            "prob_fake_ens2": p_ens_in[:, 1],
            "pred_bert_ft": np.asarray(yp_bert_fbr),
            "prob_fake_bert_ft": probs_bert_fbr.numpy()[:, 1],
        }
        predictions_out["fakebr_split"] = {
            "n_train": len(Xtr), "n_val": len(Xvl), "n_test": len(Xte_fbr),
            "split_seed": int(split_seed),
            "texts_train": Xtr, "texts_val": Xvl, "texts_test": Xte_fbr,
        }
        # Épocas rodadas por treinamento (igual ao limite = foi até o limite).
        predictions_out["epochs"] = {
            "ens2": dict(res_ens.get("epochs_run", {})),
            "bert_ft": bert_epochs_run,
        }
    return df_inv


def calibration_confidence_ood(
    results: list[dict],
    save_as: str | None = "17_calibration_ood",
) -> pd.DataFrame:
    """ECE, Brier e confiança média sob mudança de distribuição.

    Aceita dicts com `model`, `y_true` e `y_probs` (formato retornado por
    `evaluate_on_external_corpus` quando o predict_fn fornece probabilidades).
    Entradas sem probabilidades 2-D binárias são ignoradas.
    """
    from sklearn.metrics import brier_score_loss
    from .calibration import expected_calibration_error

    rows = []
    for r in results:
        P, y = r.get("y_probs"), r.get("y_true")
        if P is None or y is None:
            continue
        P, y = np.asarray(P), np.asarray(y)
        if P.ndim != 2 or P.shape[1] != 2:
            continue
        pred, conf = P.argmax(1), P.max(1)
        err = pred != y
        rows.append({
            "model": r.get("model", "?"),
            "N": int(len(y)),
            "ECE": expected_calibration_error(P, y),
            "Brier": float(brier_score_loss(y, P[:, 1])),
            "mean_confidence": float(conf.mean()),
            "mean_conf_on_errors": float(conf[err].mean()) if err.any() else float("nan"),
        })
    df = pd.DataFrame(rows).round(4)
    if save_as is not None and len(df) > 0:
        save_table(df, save_as)
    return df


def error_diagnosis_cross_dataset(
    probs: np.ndarray,
    y_true: np.ndarray,
    model_name: str = "Model",
    save_as: str | None = "17_6_cross_dataset_error_diagnosis",
) -> pd.DataFrame:
    """Matriz de confusão + assimetria + confiança nos erros (cell 63).

    Espera `y_true` na convenção canônica (0=real, 1=fake). A inversão
    hipotética é registrada apenas como sanidade — nunca aplicada.
    """
    preds = probs.argmax(1)
    acc_direct = (preds == y_true).mean()
    acc_flipped = (preds == (1 - y_true)).mean()
    if acc_flipped > acc_direct + 0.05:
        log.error(
            f"[{model_name}] ALERTA de polaridade no diagnóstico de erros: "
            f"direct={acc_direct:.3f} flipped={acc_flipped:.3f} — verifique "
            "o mapeamento de rótulos (0=real, 1=fake). Nenhum flip aplicado."
        )

    cm = confusion_matrix(y_true, preds)
    real_to_fake_rate = cm[0, 1] / max(1, cm[0].sum())
    fake_to_real_rate = cm[1, 0] / max(1, cm[1].sum())
    print(f"\n=== {model_name} ===")
    print("Matriz de confusão (0=real, 1=fake):")
    print(f"                 pred=0    pred=1")
    print(f"true=0 (real)    {cm[0,0]:7d}    {cm[0,1]:7d}")
    print(f"true=1 (fake)    {cm[1,0]:7d}    {cm[1,1]:7d}")
    print(
        f"\nTaxa real→fake: {real_to_fake_rate:.1%}  |  "
        f"Taxa fake→real: {fake_to_real_rate:.1%}"
    )

    err_mask = preds != y_true
    mean_conf = (
        float(probs[err_mask].max(1).mean()) if err_mask.any() else float("nan")
    )

    row = {
        "cm_real_real": int(cm[0, 0]),
        "cm_real_fake": int(cm[0, 1]),
        "cm_fake_real": int(cm[1, 0]),
        "cm_fake_fake": int(cm[1, 1]),
        "real_to_fake_rate": float(real_to_fake_rate),
        "fake_to_real_rate": float(fake_to_real_rate),
        "mean_conf_on_errors": mean_conf,
        "acc_direct": float(acc_direct),
        "acc_flipped_hypothetical": float(acc_flipped),
    }
    df = pd.DataFrame([row])
    if save_as is not None:
        save_table(df, save_as)
    return df


def save_polarity_audit_log(
    ood_results: list[dict],
    save_as: str | None = "17_polarity_audit_log",
) -> pd.DataFrame:
    """Extrai um CSV focado na verificação de sanidade de polaridade.

    Espera receber a lista de dicts retornada por `evaluate_on_external_corpus`.
    Cada linha resume, para uma execução cross-dataset: modelo, N, acurácia
    direta, acurácia sob inversão hipotética, delta e se o alerta de setup
    disparou (nunca há flip aplicado).
    """
    rows = []
    for r in ood_results:
        if "polarity_alert" not in r:
            continue
        direct = r.get("polarity_acc_direct")
        flipped = r.get("polarity_acc_flipped")
        delta = (
            float(flipped) - float(direct)
            if direct is not None and flipped is not None
            else None
        )
        rows.append(
            {
                "model": r.get("model", "?"),
                "N": r.get("N"),
                "acc_direct": direct,
                "acc_flipped_hypothetical": flipped,
                "delta_flip_minus_direct": delta,
                "polarity_alert": r.get("polarity_alert", False),
            }
        )
    df = pd.DataFrame(rows)
    if save_as is not None and len(df) > 0:
        save_table(df, save_as)
    return df


__all__ = [
    "encode_external_labels",
    "evaluate_on_external_corpus",
    "train_on_fakebr_eval_main",
    "error_diagnosis_cross_dataset",
    "calibration_confidence_ood",
    "save_polarity_audit_log",
]
