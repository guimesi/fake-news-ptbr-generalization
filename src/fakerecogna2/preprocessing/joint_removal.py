"""Retirada conjunta: nomes e pistas temporais mascarados no mesmo texto.

Os experimentos de remoção retiram uma regularidade por vez. Este módulo
compõe duas das transformações já existentes, sem mudar nenhuma delas, para a
condição em que as três regularidades saem juntas (o resumo da classe falsa
vem antes e é feito por quem chama):

1. `entity_masking.mask_entities_corpus`: pessoas, organizações e locais
   trocados pelo marcador de nomes;
2. `temporal_masking.mask_temporal_cues`: datas, anos, horas, meses, dias da
   semana e dêiticos trocados pelo marcador temporal.

A ordem importa: o reconhecimento de nomes roda primeiro, sobre o texto ainda
sem marcadores, porque um marcador no meio da frase muda o que o reconhecedor
vê. Um nome que coincide com uma pista temporal (como "Marco") é trocado pelo
marcador de nomes e deixa de ser alcançado pela busca temporal.
"""

from __future__ import annotations

from typing import Any, Sequence

from .entity_masking import DEFAULT_LABELS, mask_entities_corpus
from .temporal_masking import mask_temporal_cues


def mask_entities_then_dates(
    texts: Sequence[str],
    labels: tuple[str, ...] = DEFAULT_LABELS,
    entity_token: str = "entmask",
    date_token: str = "datamask",
    nlp=None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Mascara os nomes e, no resultado, as pistas temporais.

    Returns:
        Dicionário serializável em JSON com `masked` (textos), `ent_counts` e
        `date_counts` (substituições por texto) e `ent_coverage` (cobertura
        agregada do reconhecimento de nomes).
    """
    ent_masked, coverage, ent_counts = mask_entities_corpus(
        list(texts), labels=tuple(labels), token=entity_token, nlp=nlp, show_progress=show_progress,
    )
    masked, date_counts = [], []
    for t in ent_masked:
        m, n = mask_temporal_cues(t, date_token)
        masked.append(m)
        date_counts.append(int(n))
    return {
        "masked": masked,
        "ent_counts": [int(c) for c in ent_counts],
        "date_counts": date_counts,
        "ent_coverage": coverage,
    }


__all__ = ["mask_entities_then_dates"]
