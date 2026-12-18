"""Lista fixa de notícias para a comparação entre os métodos de explicabilidade.

A triangulação (`triangulation.run_triangulation`) explica as MESMAS notícias
em todos os treinamentos do classificador. Este módulo monta essa lista com um
número fixo de notícias por grupo da matriz de confusão, a partir das predições
de um classificador de referência, e a grava em um arquivo que o script 21 lê
com `--targets-from`.

Convenção dos grupos: a mesma de `lime_explainer.select_lime_targets_4cells`,
que gerou as doze notícias da tabela congelada. A classe tabulada como positiva
é a de rótulo 0, a VERDADEIRA (rótulo 0 = verdadeira, 1 = falsa):

    TP  verdadeira classificada como verdadeira
    TN  falsa classificada como falsa
    FP  falsa classificada como verdadeira
    FN  verdadeira classificada como falsa

`idx` é a posição da notícia no conjunto de teste principal (0 a N − 1), na
ordem de `ctx.X_test_text` e da coluna `test_pos` das predições gravadas.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

CELL_ORDER: tuple[str, ...] = ("TP", "TN", "FP", "FN")

CELL_DESCRIPTIONS: dict[str, str] = {
    "TP": "verdadeira classificada como verdadeira",
    "TN": "falsa classificada como falsa",
    "FP": "falsa classificada como verdadeira",
    "FN": "verdadeira classificada como falsa",
}

TARGET_COLUMNS: tuple[str, ...] = (
    "idx", "tag", "y_true", "y_pred", "origem", "descricao",
    "n_palavras", "n_palavras_diferentes",
)


def cell_tags(y_true, y_pred, positive_class_idx: int = 0) -> np.ndarray:
    """Grupo (TP, TN, FP ou FN) de cada notícia, com `positive_class_idx` como positiva."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    if yt.shape != yp.shape:
        raise ValueError("y_true e y_pred têm tamanhos diferentes")
    pos = int(positive_class_idx)
    tags = np.empty(yt.shape, dtype=object)
    tags[(yt == pos) & (yp == pos)] = "TP"
    tags[(yt != pos) & (yp != pos)] = "TN"
    tags[(yt != pos) & (yp == pos)] = "FP"
    tags[(yt == pos) & (yp != pos)] = "FN"
    return tags


def count_words(text: str) -> tuple[int, int]:
    """Número de palavras e de palavras diferentes do texto (minúsculas, separadas por espaço)."""
    words = str(text).lower().split()
    return len(words), len(set(words))


def build_fixed_targets(
    y_true,
    y_pred,
    n_per_cell: int = 25,
    seed: int = 42,
    keep: Iterable[tuple[int, str]] | None = None,
    positive_class_idx: int = 0,
    texts: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Sorteia `n_per_cell` notícias por grupo, mantendo as de `keep`.

    O sorteio usa um gerador próprio (`np.random.default_rng(seed)`), percorre
    os grupos na ordem de `CELL_ORDER` e não toca nos geradores globais: a
    mesma entrada dá sempre a mesma lista.

    Args:
        y_true, y_pred: rótulos e predições do classificador de referência no
            teste, na ordem do conjunto de teste.
        n_per_cell: notícias por grupo. Se o grupo tiver menos, entram todas.
        keep: pares `(idx, tag)` que têm de estar na lista (as doze notícias já
            explicadas). O grupo de cada uma precisa ser o que as predições dão.
        texts: textos do teste, para gravar o número de palavras de cada notícia.

    Returns:
        DataFrame com as colunas de `TARGET_COLUMNS`. Em cada grupo vêm primeiro
        as notícias de `keep`, na ordem dada, e depois as sorteadas, em ordem
        crescente de posição.
    """
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    tags = cell_tags(yt, yp, positive_class_idx=positive_class_idx)
    if texts is not None and len(texts) != len(yt):
        raise ValueError("texts e y_true têm tamanhos diferentes")

    kept: dict[str, list[int]] = {t: [] for t in CELL_ORDER}
    seen: set[int] = set()
    for idx, tag in (keep or []):
        idx, tag = int(idx), str(tag)
        if tag not in kept:
            raise ValueError(f"grupo desconhecido em keep: {tag!r}")
        if not 0 <= idx < len(yt):
            raise ValueError(f"posição fora do teste em keep: {idx}")
        if tags[idx] != tag:
            raise ValueError(
                f"a notícia {idx} está em keep como {tag}, mas as predições dão {tags[idx]}")
        if idx in seen:
            raise ValueError(f"notícia repetida em keep: {idx}")
        seen.add(idx)
        kept[tag].append(idx)

    rng = np.random.default_rng(int(seed))
    rows: list[dict] = []
    for tag in CELL_ORDER:
        cell = np.flatnonzero(tags == tag)
        fixed = kept[tag]
        if len(fixed) > n_per_cell:
            raise ValueError(f"keep tem {len(fixed)} notícias no grupo {tag}, mais que {n_per_cell}")
        pool = np.setdiff1d(cell, np.asarray(fixed, dtype=int))
        n_draw = min(n_per_cell - len(fixed), len(pool))
        drawn = np.sort(rng.choice(pool, size=n_draw, replace=False)) if n_draw else np.array([], dtype=int)
        for idx, origin in [(i, "lista anterior") for i in fixed] + [(int(i), "sorteio") for i in drawn]:
            n_w, n_d = count_words(texts[idx]) if texts is not None else (np.nan, np.nan)
            rows.append({
                "idx": int(idx), "tag": tag, "y_true": int(yt[idx]), "y_pred": int(yp[idx]),
                "origem": origin, "descricao": CELL_DESCRIPTIONS[tag],
                "n_palavras": n_w, "n_palavras_diferentes": n_d,
            })
    out = pd.DataFrame(rows, columns=list(TARGET_COLUMNS))
    if texts is not None:
        out[["n_palavras", "n_palavras_diferentes"]] = out[
            ["n_palavras", "n_palavras_diferentes"]].astype(int)
    return out


def targets_csv_text(df: pd.DataFrame) -> str:
    """Conteúdo do arquivo da lista, com fim de linha fixo (LF)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def write_targets(df: pd.DataFrame, path: str | Path) -> Path:
    """Grava a lista em CSV (UTF-8, fim de linha LF) e devolve o caminho."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(targets_csv_text(df).encode("utf-8"))
    return path


def read_targets(path: str | Path) -> list[tuple[int, str]]:
    """Lê a lista como pares `(posição no teste, grupo)`, na ordem do arquivo."""
    tdf = pd.read_csv(path)
    return [(int(i), str(t)) for i, t in zip(tdf["idx"], tdf["tag"])]


__all__ = [
    "CELL_ORDER",
    "CELL_DESCRIPTIONS",
    "TARGET_COLUMNS",
    "cell_tags",
    "count_words",
    "build_fixed_targets",
    "targets_csv_text",
    "write_targets",
    "read_targets",
]
