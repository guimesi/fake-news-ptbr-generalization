"""Igualação do comprimento das duas classes por truncamento.

No FakeRecogna 2.0 o número de palavras difere entre as classes, e uma sonda
que recebe só esse número acerta bem acima do acaso. No Fake.Br Corpus, em
cada par de notícias a mais longa é truncada ao número de palavras da mais
curta, e o comprimento não indica a classe. Este módulo aplica ao FakeRecogna
2.0 um corte do mesmo tipo, para treinar classificadores com as duas classes
na mesma distribuição de comprimento.

Como o FakeRecogna 2.0 não tem pares, o pareamento é feito pelo quantil do
comprimento dentro de cada classe:

- em cada classe, as notícias são ordenadas pelo número de palavras (ordenação
  estável), e a notícia de posto r entre n fica no quantil q = (r + 0,5) / n;
- o alvo do quantil q é o menor entre o comprimento da própria notícia e o
  comprimento que a outra classe tem no mesmo quantil;
- a notícia fica com as primeiras `alvo` palavras. Nenhuma notícia cresce.

Depois do corte, as duas classes têm a função quantil min(Q0, Q1): com classes
do mesmo tamanho as duas distribuições são idênticas; com tamanhos diferentes,
diferem só pela grade dos quantis. O procedimento não tem sorteio.

O corte é feito em cada partição separadamente (treinamento, validação e
teste), com os rótulos da própria partição. No teste isso usa o rótulo para
montar o conjunto de avaliação, como o Fake.Br Corpus faz com seus pares; o
rótulo do teste não entra em nenhum treinamento.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

CLASS_NAMES: dict[int, str] = {0: "verdadeira", 1: "falsa"}


def word_counts(texts: Sequence[str]) -> np.ndarray:
    """Número de palavras de cada texto (separadas por espaço)."""
    return np.array([len(str(t).split()) for t in texts], dtype=int)


def equalization_targets(lengths: Sequence[int], y: Sequence[int]) -> np.ndarray:
    """Número de palavras com que cada texto deve ficar.

    Args:
        lengths: número de palavras de cada texto.
        y: classe de cada texto (exatamente duas classes).

    Returns:
        Vetor de inteiros, na ordem de entrada, com `alvo <= comprimento`.
    """
    lengths = np.asarray(lengths, dtype=int)
    y = np.asarray(y)
    if lengths.shape != y.shape:
        raise ValueError("`lengths` e `y` precisam ter o mesmo tamanho")
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"a igualação precisa de duas classes; recebeu {len(classes)}")
    sorted_len = {c: np.sort(lengths[y == c], kind="stable") for c in classes}
    target = lengths.copy()
    for c, other in ((classes[0], classes[1]), (classes[1], classes[0])):
        pos = np.flatnonzero(y == c)
        n_c, n_o = len(pos), len(sorted_len[other])
        order = np.argsort(lengths[pos], kind="stable")
        rank = np.empty(n_c, dtype=int)
        rank[order] = np.arange(n_c)
        # Quantil da notícia na sua classe e posição correspondente na outra.
        j = np.minimum(((2 * rank + 1) * n_o) // (2 * n_c), n_o - 1)
        target[pos] = np.minimum(lengths[pos], sorted_len[other][j])
    return target


def equalize_lengths(texts: Sequence[str], y: Sequence[int]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Trunca os textos para as duas classes terem a mesma distribuição de comprimento.

    Returns:
        (textos, comprimento_antes, comprimento_depois). Os textos que não
        precisam de corte voltam idênticos; a ordem das linhas é preservada.
    """
    words = [str(t).split() for t in texts]
    before = np.array([len(w) for w in words], dtype=int)
    target = equalization_targets(before, y)
    out = [str(t) if k >= len(w) else " ".join(w[:k]) for t, w, k in zip(texts, words, target)]
    return out, before, target


def equalize_lengths_by_partition(
    texts: Sequence[str],
    y: Sequence[int],
    partitions: Mapping[str, Sequence[int]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Aplica `equalize_lengths` a cada partição, com as posições preservadas.

    Args:
        texts: todos os textos do corpus, na ordem do corpus.
        y: classe de cada texto.
        partitions: nome da partição -> posições no corpus.

    Returns:
        (textos, comprimento_antes, comprimento_depois), na ordem do corpus.
        As posições que não estão em nenhuma partição ficam como estavam.
    """
    y = np.asarray(y)
    out = [str(t) for t in texts]
    before = word_counts(out)
    after = before.copy()
    seen: set[int] = set()
    for name, idx in partitions.items():
        idx = np.asarray(idx, dtype=int)
        if seen.intersection(idx.tolist()):
            raise ValueError(f"a partição '{name}' repete posições de outra partição")
        seen.update(idx.tolist())
        part, _, aft = equalize_lengths([out[i] for i in idx], y[idx])
        for i, t, k in zip(idx, part, aft):
            out[i] = t
            after[i] = k
    return out, before, after


def length_gap(lengths: Sequence[int], y: Sequence[int]) -> dict[str, float]:
    """Distância entre as distribuições de comprimento das duas classes.

    Devolve a diferença entre as médias (classe 0 menos classe 1) e a maior
    distância entre as duas funções de distribuição acumulada (estatística de
    Kolmogorov-Smirnov; 0 = distribuições idênticas).
    """
    from scipy.stats import ks_2samp

    lengths = np.asarray(lengths, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("a comparação precisa de duas classes")
    a, b = lengths[y == classes[0]], lengths[y == classes[1]]
    return {"diferenca_das_medias": float(a.mean() - b.mean()),
            "ks": float(ks_2samp(a, b).statistic)}


def length_table(
    before: Sequence[int],
    after: Sequence[int],
    y: Sequence[int],
    partitions: Mapping[str, Sequence[int]],
    class_names: Mapping[int, str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Comprimento por partição e classe, antes e depois do corte."""
    before, after, y = np.asarray(before), np.asarray(after), np.asarray(y)
    rows = []
    for pname, idx in partitions.items():
        idx = np.asarray(idx, dtype=int)
        gap_b, gap_a = length_gap(before[idx], y[idx]), length_gap(after[idx], y[idx])
        for lab in np.unique(y[idx]):
            sel = idx[y[idx] == lab]
            b, a = before[sel], after[sel]
            rows.append({
                "particao": pname, "classe": class_names.get(int(lab), str(lab)), "N": int(len(sel)),
                "palavras_media_antes": float(b.mean()), "palavras_mediana_antes": float(np.median(b)),
                "palavras_media_depois": float(a.mean()), "palavras_mediana_depois": float(np.median(a)),
                "p10_depois": float(np.percentile(a, 10)), "p90_depois": float(np.percentile(a, 90)),
                "n_cortadas": int((a < b).sum()), "pct_cortadas": float(100.0 * (a < b).mean()),
                "pct_palavras_retiradas": float(100.0 * (b.sum() - a.sum()) / max(int(b.sum()), 1)),
                "ks_entre_classes_antes": gap_b["ks"], "ks_entre_classes_depois": gap_a["ks"],
            })
    return pd.DataFrame(rows)


def length_probe(len_train, y_train, len_test, y_test, seed: int = 42) -> dict[str, float]:
    """Sonda de comprimento: regressão logística sobre o número de palavras.

    Mesma configuração da sonda de comprimento de `models.shortcut_probes`
    (padronização ajustada no treinamento e regressão logística com
    `max_iter=2000`). Perto de 0,50 de F1 macro, o comprimento não indica a
    classe.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    Xtr = np.asarray(len_train, dtype=float).reshape(-1, 1)
    Xte = np.asarray(len_test, dtype=float).reshape(-1, 1)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(Xtr), np.asarray(y_train))
    yp = clf.predict(sc.transform(Xte))
    return {"F1_macro": float(f1_score(y_test, yp, average="macro", zero_division=0)),
            "acuracia": float(accuracy_score(y_test, yp))}


__all__ = [
    "CLASS_NAMES",
    "word_counts",
    "equalization_targets",
    "equalize_lengths",
    "equalize_lengths_by_partition",
    "length_gap",
    "length_table",
    "length_probe",
]
