"""Texto original das notícias, sem o pré-processamento dos classificadores.

Os classificadores do trabalho recebem o texto depois de `preprocess_base`
(minúsculas, sem números, pontuação e *stopwords*). A conferência do texto
original entrega ao BERTimbau o texto como o corpus o traz, com pontuação,
números e *stopwords*. A única retirada é a das marcas do resumidor
automático, como `</s>`, que encerra 53% das notícias verdadeiras da versão
Abstrativa e nenhuma das falsas: deixá-la no texto daria ao classificador uma
pista que não é do texto da notícia.

O FakeRecogna 2.0 vem todo em minúsculas. Um corpus externo com maiúsculas
(Fake.Br Corpus) passa por `lowercase=True`, para o classificador receber no
teste a mesma forma de texto do treinamento.
"""

from __future__ import annotations

import re
from typing import Iterable

SPECIAL_MARKS = ("</s>", "<s>", "<unk>", "<pad>")
_MARKS_RE = re.compile("|".join(re.escape(m) for m in SPECIAL_MARKS))
_SPACES_RE = re.compile(r"\s+")


def clean_original_text(text: str, lowercase: bool = False) -> str:
    """Retira as marcas do resumidor e normaliza os espaços; o resto do texto fica.

    Args:
        text: texto da notícia como está no corpus.
        lowercase: passa o texto para minúsculas (corpus externo com maiúsculas).
    """
    t = _MARKS_RE.sub(" ", str(text))
    t = _SPACES_RE.sub(" ", t).strip()
    return t.lower() if lowercase else t


def count_special_marks(texts: Iterable[str]) -> dict[str, int]:
    """Número de textos que trazem cada marca (para o registro da execução)."""
    texts = [str(t) for t in texts]
    return {m: int(sum(1 for t in texts if m in t)) for m in SPECIAL_MARKS}


def truncation_stats(tokenizer, texts: list[str], max_seq_len: int) -> dict[str, float]:
    """Comprimento em *tokens* do tokenizador e fração de textos cortados em `max_seq_len`.

    Conta os dois *tokens* especiais que o tokenizador acrescenta, como no
    treinamento.
    """
    import numpy as np

    lens = np.array([len(ids) for ids in tokenizer(list(texts), add_special_tokens=True,
                                                    truncation=False)["input_ids"]])
    return {"N": int(len(lens)), "tokens_media": float(lens.mean()),
            "tokens_mediana": float(np.median(lens)),
            "fracao_cortada": float((lens > max_seq_len).mean())}


__all__ = ["SPECIAL_MARKS", "clean_original_text", "count_special_marks", "truncation_stats"]
