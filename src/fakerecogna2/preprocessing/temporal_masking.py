"""Mascaramento de pistas temporais no texto.

Fato de construção que condiciona o experimento: `preprocess_base` remove
todo caractere não alfabético, e os três modelos consomem o texto
pré-processado. Anos e datas numéricas, portanto, JÁ NÃO chegam a nenhum
modelo. O que resta como pista temporal explícita são palavras: nomes de
meses, dias da semana e dêiticos ("hoje", "ontem", "amanhã"). Este módulo
mascara tanto as formas numéricas (para o texto bruto ficar auditável)
quanto as textuais (as que efetivamente afetam os modelos).

O marcador padrão `datamask` sobrevive ao `preprocess_base` (só letras,
mais de duas, não é stopword), para que a substituição seja visível ao
classificador em vez de virar simples remoção.
"""

from __future__ import annotations

import re

MONTHS = [
    "janeiro", "fevereiro", "março", "marco", "abril", "maio", "junho", "julho",
    "agosto", "setembro", "outubro", "novembro", "dezembro",
]
MONTH_ABBR = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
WEEKDAYS = [
    "segunda-feira", "terça-feira", "terca-feira", "quarta-feira", "quinta-feira",
    "sexta-feira", "sábado", "sabado", "domingo",
]
DEICTICS = ["hoje", "ontem", "amanhã", "amanha", "anteontem"]

_NUM_DATE = r"\b\d{1,2}[/.\-]\d{1,2}(?:[/.\-]\d{2,4})?\b"
_YEAR = r"\b(?:19|20)\d{2}\b"
_TIME = r"\b\d{1,2}h(?:\d{2})?\b"
_MONTHS = "|".join(MONTHS)
_LONG_DATE = rf"\b\d{{1,2}}\s+de\s+(?:{_MONTHS})(?:\s+de\s+\d{{4}})?\b"
_MONTH_WORD = rf"\b(?:{_MONTHS})\b"
_MONTH_ABBR = r"\b(?:" + "|".join(MONTH_ABBR) + r")\.(?=\s|$)"
_WEEKDAY = r"\b(?:" + "|".join(WEEKDAYS) + r")s?\b"
_DEICTIC = r"\b(?:" + "|".join(DEICTICS) + r")\b"

# Ordem importa: formas compostas antes das partes.
TEMPORAL_RE = re.compile(
    "|".join([_LONG_DATE, _NUM_DATE, _TIME, _YEAR, _MONTH_WORD, _MONTH_ABBR, _WEEKDAY, _DEICTIC]),
    flags=re.IGNORECASE,
)


def mask_temporal_cues(text: str, token: str = "datamask") -> tuple[str, int]:
    """Substitui datas, anos, horas, meses, dias da semana e dêiticos por `token`.

    Returns:
        (texto_mascarado, número_de_substituições)
    """
    out, n = TEMPORAL_RE.subn(f" {token} ", str(text))
    return re.sub(r"\s+", " ", out).strip(), n


def mask_corpus(texts: list[str], token: str = "datamask") -> tuple[list[str], dict]:
    """Aplica `mask_temporal_cues` a uma lista e devolve cobertura agregada."""
    masked, counts = [], []
    for t in texts:
        m, n = mask_temporal_cues(t, token)
        masked.append(m)
        counts.append(n)
    n_docs = len(texts)
    return masked, {
        "n_docs": n_docs,
        "docs_com_substituicao": int(sum(1 for c in counts if c > 0)),
        "pct_docs_com_substituicao": round(100 * sum(1 for c in counts if c > 0) / max(n_docs, 1), 2),
        "substituicoes_total": int(sum(counts)),
        "substituicoes_por_doc": round(sum(counts) / max(n_docs, 1), 3),
    }


__all__ = ["mask_temporal_cues", "mask_corpus", "TEMPORAL_RE", "MONTHS", "WEEKDAYS", "DEICTICS"]
