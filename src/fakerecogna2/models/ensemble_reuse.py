"""Ensemble CNN+LSTM treinado uma vez e avaliado em vários conjuntos.

`ensembles.train_ensemble_on_variant` treina as duas redes, avalia e libera os
modelos. As avaliações adicionais têm de estar todas na memória na hora da
chamada, e cada conjunto de embeddings ocupa vários gigabytes. Aqui o
treinamento é o mesmo, com as mesmas chamadas na mesma ordem, mas as redes
treinadas são devolvidas, para quem chama avaliar um conjunto por vez e
liberar a memória entre um e outro.

`capture_cpu_rng` e `restore_cpu_rng` guardam e repõem o estado dos geradores
de CPU (random, numpy, torch), os mesmos de `utils.runs.rng_state_digest`. Os
pesos iniciais da CNN saem desses geradores no estado em que o treinamento é
chamado; repor o estado faz dois treinamentos partirem do mesmo ponto.

Cada passagem por um `DataLoader` tira um número do gerador do torch, mesmo
sem embaralhamento. Por isso cada avaliação muda o estado: `train_cnn_lstm_keep`
seguida de uma chamada de `eval_cnn_lstm` deixa os geradores no estado em que
`train_ensemble_on_variant` os deixa com uma avaliação adicional.
"""

from __future__ import annotations

import random
from typing import Any, Type

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from ..config import SEED
from .training import evaluate_model, train_model


def train_cnn_lstm_keep(
    cnn_cls: Type[nn.Module],
    lstm_cls: Type[nn.Module],
    cnn_kwargs: dict[str, Any],
    lstm_kwargs: dict[str, Any],
    tr_loader: DataLoader,
    vl_loader: DataLoader,
    te_loader: DataLoader,
    y_test: np.ndarray,
    device: str = "cpu",
    epochs: int = 15,
    suffix: str = "ext",
    seed: int = SEED,
) -> dict[str, Any]:
    """Treina CNN e LSTM como `train_ensemble_on_variant` e devolve também as redes.

    Returns:
        dict com Accuracy, F1, y_pred, probs (torch.Tensor [N, C]),
        `epochs_run`, `epochs_limit` e `models` = (cnn, lstm), já no
        dispositivo. Chame `release_models` quando terminar de avaliar.
    """
    cnn = cnn_cls(**cnn_kwargs)
    cnn, hist_cnn = train_model(
        cnn, tr_loader, vl_loader, device=device, epochs=epochs,
        model_name=f"CNN_{suffix}", seed=seed,
    )
    _, _, _, cnn_p = evaluate_model(cnn, te_loader, device=device, name=f"CNN_{suffix}")

    lstm = lstm_cls(**lstm_kwargs)
    lstm, hist_lstm = train_model(
        lstm, tr_loader, vl_loader, device=device, epochs=epochs,
        model_name=f"LSTM_{suffix}", seed=seed,
    )
    _, _, _, lstm_p = evaluate_model(lstm, te_loader, device=device, name=f"LSTM_{suffix}")

    ens_probs = (cnn_p + lstm_p) / 2
    ens_preds = ens_probs.argmax(1).numpy()
    return {
        "Accuracy": float(accuracy_score(y_test, ens_preds)),
        "F1": float(f1_score(y_test, ens_preds, average="macro", zero_division=0)),
        "y_pred": ens_preds,
        "probs": ens_probs,
        "epochs_run": {"CNN": len(hist_cnn["val_loss"]), "LSTM": len(hist_lstm["val_loss"])},
        "epochs_limit": int(epochs),
        "models": (cnn, lstm),
    }


def eval_cnn_lstm(
    models: tuple[nn.Module, nn.Module],
    loader: DataLoader,
    y: np.ndarray,
    device: str = "cpu",
    name: str = "extra",
) -> dict[str, Any]:
    """Avalia o ensemble (média das probabilidades das duas redes) em um conjunto."""
    cnn, lstm = models
    _, _, _, cp = evaluate_model(cnn, loader, device=device, name=f"CNN_{name}")
    _, _, _, lp = evaluate_model(lstm, loader, device=device, name=f"LSTM_{name}")
    p = (cp + lp) / 2
    yp = p.argmax(1).numpy()
    return {
        "Accuracy": float(accuracy_score(y, yp)),
        "F1": float(f1_score(y, yp, average="macro", zero_division=0)),
        "y_pred": yp,
        "probs": p,
    }


def release_models(result: dict[str, Any]) -> None:
    """Tira as redes do resultado e libera a memória da GPU."""
    import gc

    result.pop("models", None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def capture_cpu_rng() -> tuple:
    """Estado dos geradores de CPU (random, numpy, torch)."""
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_cpu_rng(state: tuple) -> None:
    """Repõe o estado guardado por `capture_cpu_rng`."""
    py_state, np_state, torch_state = state
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(torch_state)


__all__ = [
    "train_cnn_lstm_keep",
    "eval_cnn_lstm",
    "release_models",
    "capture_cpu_rng",
    "restore_cpu_rng",
]
