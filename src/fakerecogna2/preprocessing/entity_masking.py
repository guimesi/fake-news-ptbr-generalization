"""Mascaramento de entidades nomeadas em lote.

Até ago/2026 o mascaramento de entidades não era efetivado: a função
reutilizava o pipeline spaCy sem NER e era um no-op.
Este módulo aplica o NER do `pt_core_news_sm` em lote (`nlp.pipe`) e
substitui pessoas, organizações e locais por um marcador que sobrevive ao
`preprocess_base` (só letras, mais de duas, fora das stopwords), para que a
substituição seja visível ao classificador em vez de virar remoção.

Separado do mascaramento temporal (`temporal_masking.py`) de propósito,
para medir os dois efeitos isolados.
"""

from __future__ import annotations

from collections import Counter

DEFAULT_LABELS = ("PER", "ORG", "LOC")


def mask_entities_corpus(
    texts: list[str],
    labels: tuple[str, ...] = DEFAULT_LABELS,
    token: str = "entmask",
    nlp=None,
    batch_size: int = 256,
    n_process: int = 1,
    max_chars: int = 5000,
    show_progress: bool = True,
) -> tuple[list[str], dict, list[int]]:
    """Substitui entidades de `labels` por `token` em todos os textos.

    Returns:
        (textos_mascarados, cobertura, n_entidades_por_texto). A cobertura
        traz contagem de documentos afetados, total de substituições e a
        distribuição por tipo de entidade.
    """
    from ..preprocessing.text_cleaning import get_spacy_pt_ner

    nlp = nlp or get_spacy_pt_ner()
    src = [str(t)[:max_chars] for t in texts]
    it = nlp.pipe(src, batch_size=batch_size, n_process=n_process)
    if show_progress:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(src), desc="NER", leave=False)

    masked, counts, by_label = [], [], Counter()
    for text, doc in zip(src, it):
        out, last, n = [], 0, 0
        for ent in doc.ents:
            if ent.label_ in labels:
                out.append(text[last:ent.start_char])
                out.append(f" {token} ")
                last = ent.end_char
                n += 1
                by_label[ent.label_] += 1
        out.append(text[last:])
        masked.append(" ".join("".join(out).split()))
        counts.append(n)

    n_docs = len(src)
    cov = {
        "n_docs": n_docs,
        "docs_com_entidade": int(sum(1 for c in counts if c > 0)),
        "pct_docs_com_entidade": round(100 * sum(1 for c in counts if c > 0) / max(n_docs, 1), 2),
        "entidades_total": int(sum(counts)),
        "entidades_por_doc": round(sum(counts) / max(n_docs, 1), 3),
        **{f"n_{lab}": int(by_label.get(lab, 0)) for lab in labels},
    }
    return masked, cov, counts


__all__ = ["mask_entities_corpus", "DEFAULT_LABELS"]
