"""Teste de retirada das palavras apontadas pelos métodos de explicabilidade.

O coeficiente de Jaccard da triangulação mede se os métodos concordam entre
si. Este teste mede outra coisa: se as palavras que um método aponta pesam na
decisão do classificador explicado. Para cada notícia e cada método:

1. o classificador explicado dá, no texto inteiro, a classe prevista e a
   probabilidade dessa classe;
2. todas as ocorrências das K palavras apontadas são retiradas do texto
   pré-processado, e a probabilidade da MESMA classe é medida de novo: a queda
   é a probabilidade antes menos a de depois;
3. como referência, o mesmo número de palavras diferentes é retirado por
   sorteio entre as palavras diferentes da notícia, R vezes.

A diferença entre a queda com as palavras apontadas e a queda média com as
sorteadas é a medida de cada notícia. Notícias com K palavras diferentes ou
menos ficam marcadas (`poucas_palavras`): nelas a retirada esvazia o texto nos
dois casos e a diferença é nula por construção.

Retirar palavras também encurta o texto, e o classificador pode reagir só ao
comprimento: a queda sozinha mistura as duas coisas (pode ser negativa), e é a
referência sorteada que desconta o encurtamento. A tabela traz o número de
ocorrências retiradas nos dois casos, para conferir se as palavras apontadas
encurtam o texto mais do que as sorteadas. Só são retiradas palavras que estão
no texto: um pedaço de palavra cortado no limite de subpalavras do
classificador fica de fora (`n_retiradas` menor que `n_apontadas`), e o
sorteio acompanha o número de palavras de fato retiradas.

Os sorteios usam geradores próprios (`np.random.default_rng`), com semente
derivada da semente-base, da posição da notícia e do número de palavras
retiradas. Os geradores globais não são consumidos.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

Predictor = Callable[[list[str]], np.ndarray]

# Classificador que cada método da triangulação explica.
METHOD_CLASSIFIER: dict[str, str] = {
    "LIME (BERT FT)": "bert_ft",
    "Integrated Gradients": "bert_ft",
    "Attention Rollout": "bert_ft",
    "LIME (Ens3)": "ens3",
}

ALL_NEWS = "todas as notícias"
ALL_GROUPS = "todos"


def long_news_label(top_k: int) -> str:
    """Nome do recorte principal: notícias com mais de `top_k` palavras diferentes."""
    return f"mais de {int(top_k)} palavras diferentes"


def distinct_words(text: str) -> list[str]:
    """Palavras diferentes do texto, em minúsculas e em ordem alfabética."""
    return sorted(set(str(text).lower().split()))


def remove_words(text: str, words: Iterable[str]) -> str:
    """Retira do texto todas as ocorrências das palavras dadas (sem diferenciar maiúsculas)."""
    drop = {str(w).lower() for w in words}
    return " ".join(w for w in str(text).split() if w.lower() not in drop)


def draw_random_word_sets(
    vocab: Sequence[str],
    n_remove: int,
    n_draws: int,
    seed_parts: Sequence[int],
) -> list[tuple[str, ...]]:
    """Sorteia `n_draws` conjuntos de `n_remove` palavras diferentes de `vocab`.

    `seed_parts` (inteiros não negativos) forma a semente do gerador próprio;
    a mesma entrada dá sempre os mesmos conjuntos.
    """
    vocab = sorted(set(vocab))
    n = min(int(n_remove), len(vocab))
    if n <= 0 or n_draws <= 0:
        return [tuple() for _ in range(max(int(n_draws), 0))]
    rng = np.random.default_rng([int(s) for s in seed_parts])
    arr = np.asarray(vocab, dtype=object)
    return [tuple(sorted(rng.choice(arr, size=n, replace=False).tolist()))
            for _ in range(int(n_draws))]


def run_deletion_test(
    texts: Sequence[str],
    targets: Iterable[tuple[int, str]],
    top_tokens: pd.DataFrame,
    predictors: Mapping[str, Predictor],
    method_classifier: Mapping[str, str] = METHOD_CLASSIFIER,
    top_k: int = 20,
    n_draws: int = 30,
    base_seed: int = 42,
) -> pd.DataFrame:
    """Roda o teste de retirada sobre as notícias e os métodos da triangulação.

    Args:
        texts: textos pré-processados do teste, na ordem do conjunto de teste.
        targets: pares `(posição no teste, grupo)` explicados.
        top_tokens: tabela longa da triangulação (`idx`, `method`, `rank`,
            `token`), de onde saem as palavras apontadas (`rank` até `top_k`).
        predictors: função de predição de cada classificador
            (`{"bert_ft": f, "ens3": g}`), que recebe uma lista de textos e
            devolve as probabilidades por classe. Cada uma é chamada uma vez,
            com todos os textos de que o teste precisa.
        method_classifier: classificador que cada método explica. Métodos cujo
            classificador não está em `predictors` ficam de fora.
        top_k: número de palavras apontadas.
        n_draws: número de sorteios da referência.
        base_seed: semente-base dos sorteios.

    Returns:
        Uma linha por notícia e método, com a queda da probabilidade da classe
        prevista ao retirar as palavras apontadas e ao retirar palavras sorteadas.
    """
    targets = [(int(i), str(t)) for i, t in targets]
    tok = top_tokens[top_tokens["rank"] <= int(top_k)]
    pointed: dict[tuple[int, str], list[str]] = {
        (int(i), str(m)): g.sort_values("rank")["token"].astype(str).str.lower().tolist()
        for (i, m), g in tok.groupby(["idx", "method"], sort=False)
    }
    methods = [m for m in dict.fromkeys(top_tokens["method"].astype(str))
               if method_classifier.get(m) in predictors]

    # Plano: os textos que cada classificador precisa ver, sem repetição.
    queue: dict[str, dict[str, int]] = {c: {} for c in predictors}

    def _slot(clf: str, text: str) -> int:
        return queue[clf].setdefault(text, len(queue[clf]))

    plan: list[dict] = []
    for idx, tag in targets:
        text = str(texts[idx])
        vocab = distinct_words(text)
        vocab_set = set(vocab)
        occurrences = pd.Series(text.lower().split(), dtype=object).value_counts().to_dict()
        n_words = len(text.split())
        for method in methods:
            words = pointed.get((idx, method))
            if words is None:
                continue
            clf = method_classifier[method]
            removed = sorted({w for w in words if w in vocab_set})
            random_sets = draw_random_word_sets(
                vocab, len(removed), n_draws, (base_seed, idx, len(removed)))
            occ_random = [sum(occurrences[w] for w in ws) for ws in random_sets]
            plan.append({
                "idx": idx, "tag": tag, "method": method, "classificador": clf,
                "n_palavras": n_words, "n_palavras_diferentes": len(vocab),
                "n_apontadas": len(words), "n_retiradas": len(removed),
                "n_ocorrencias_retiradas": int(sum(occurrences[w] for w in removed)),
                "n_ocorrencias_sorteadas_media": float(np.mean(occ_random)) if occ_random else float("nan"),
                "full": _slot(clf, text),
                "pointed": _slot(clf, remove_words(text, removed)),
                "random": [_slot(clf, remove_words(text, ws)) for ws in random_sets],
            })

    probs: dict[str, np.ndarray] = {}
    for clf, slots in queue.items():
        if slots:
            ordered = sorted(slots, key=slots.get)
            probs[clf] = np.asarray(predictors[clf](ordered), dtype=float)

    rows: list[dict] = []
    for item in plan:
        p = probs[item["classificador"]]
        full = p[item["full"]]
        cls = int(np.argmax(full))
        p_before = float(full[cls])
        after = p[item["pointed"]]
        drop_pointed = p_before - float(after[cls])
        rnd = p[item["random"]] if item["random"] else np.empty((0, len(full)))
        drops_rnd = p_before - rnd[:, cls] if len(rnd) else np.array([])
        drop_rnd_mean = float(drops_rnd.mean()) if len(drops_rnd) else float("nan")
        rows.append({
            "idx": item["idx"], "tag": item["tag"], "method": item["method"],
            "classificador": item["classificador"], "classe_prevista": cls,
            "n_palavras": item["n_palavras"],
            "n_palavras_diferentes": item["n_palavras_diferentes"],
            "poucas_palavras": bool(item["n_palavras_diferentes"] <= int(top_k)),
            "n_apontadas": item["n_apontadas"], "n_retiradas": item["n_retiradas"],
            "n_ocorrencias_retiradas": item["n_ocorrencias_retiradas"],
            "n_ocorrencias_sorteadas_media": item["n_ocorrencias_sorteadas_media"],
            "p_antes": p_before, "p_depois_apontadas": float(after[cls]),
            "queda_apontadas": drop_pointed,
            "classe_muda_apontadas": bool(int(np.argmax(after)) != cls),
            "n_sorteios": int(len(drops_rnd)),
            "queda_sorteadas_media": drop_rnd_mean,
            "queda_sorteadas_dp": float(drops_rnd.std(ddof=1)) if len(drops_rnd) > 1 else float("nan"),
            "fracao_classe_muda_sorteadas": float((rnd.argmax(1) != cls).mean()) if len(rnd) else float("nan"),
            "diferenca": drop_pointed - drop_rnd_mean,
        })
    return pd.DataFrame(rows)


def summarize_deletion(per_example: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    """Resumo por método e por grupo, no recorte principal e com todas as notícias.

    O recorte principal deixa de fora as notícias marcadas em `poucas_palavras`.
    """
    if per_example.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    cuts = ((long_news_label(top_k), per_example[~per_example["poucas_palavras"].astype(bool)]),
            (ALL_NEWS, per_example))
    for cut, df in cuts:
        for method in dict.fromkeys(per_example["method"]):
            dm = df[df["method"] == method]
            groups = [(ALL_GROUPS, dm)] + [(t, dm[dm["tag"] == t]) for t in dict.fromkeys(per_example["tag"])]
            for gname, g in groups:
                if g.empty:
                    continue
                rows.append({
                    "recorte": cut, "method": method,
                    "classificador": g["classificador"].iloc[0], "grupo": gname,
                    "n": int(len(g)),
                    "queda_apontadas_media": float(g["queda_apontadas"].mean()),
                    "queda_sorteadas_media": float(g["queda_sorteadas_media"].mean()),
                    "diferenca_media": float(g["diferenca"].mean()),
                    "diferenca_dp": float(g["diferenca"].std(ddof=1)) if len(g) > 1 else float("nan"),
                    "fracao_classe_muda_apontadas": float(g["classe_muda_apontadas"].astype(bool).mean()),
                    "fracao_classe_muda_sorteadas": float(g["fracao_classe_muda_sorteadas"].mean()),
                    "ocorrencias_retiradas_media": float(g["n_ocorrencias_retiradas"].mean()),
                    "ocorrencias_sorteadas_media": float(g["n_ocorrencias_sorteadas_media"].mean()),
                })
    return pd.DataFrame(rows)


__all__ = [
    "METHOD_CLASSIFIER",
    "ALL_NEWS",
    "ALL_GROUPS",
    "long_news_label",
    "distinct_words",
    "remove_words",
    "draw_random_word_sets",
    "run_deletion_test",
    "summarize_deletion",
]
