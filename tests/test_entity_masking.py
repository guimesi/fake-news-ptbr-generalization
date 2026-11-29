"""Testes do mascaramento de entidades em lote. Pulam se o modelo spaCy não existir."""

from __future__ import annotations

import pytest

from fakerecogna2.preprocessing.entity_masking import mask_entities_corpus
from fakerecogna2.preprocessing.text_cleaning import preprocess_base

spacy = pytest.importorskip("spacy")
try:
    spacy.load("pt_core_news_sm")
except OSError:  # modelo não instalado
    pytest.skip("pt_core_news_sm não instalado", allow_module_level=True)


def test_masks_person_and_place_and_reports_coverage():
    texts = [
        "O presidente Jair Bolsonaro visitou São Paulo na terça-feira.",
        "A vacina foi aprovada pela agência.",
    ]
    masked, cov, counts = mask_entities_corpus(texts, show_progress=False)
    assert "Bolsonaro" not in masked[0] and "entmask" in masked[0]
    assert counts[0] >= 1
    assert cov["n_docs"] == 2 and cov["entidades_total"] == sum(counts)
    # datas NÃO são mascaradas aqui (separação do mascaramento temporal)
    assert "terça-feira" in masked[0]


def test_token_survives_preprocessing():
    masked, _, _ = mask_entities_corpus(["Lula falou em Brasília."], show_progress=False)
    proc = preprocess_base(masked[0])
    assert "entmask" in proc
    assert "lula" not in proc and "brasília" not in proc
