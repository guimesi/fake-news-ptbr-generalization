"""Divisões da validação cruzada: `cv_fold_indices` tem de devolver exatamente
as divisões que `cross_validate_ensemble` usa (Tabela 20)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from fakerecogna2.evaluation import cross_validation as cv


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.zeros(x.shape[0], 2) + self.w


def _data(n=203, seed=3):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    return y, [f"noticia {i}" for i in range(n)], torch.zeros(n, 2, 4)


def test_folds_are_the_ones_used_by_the_ensemble(monkeypatch):
    y, texts, emb = _data()
    seen = []

    def fake_train(model, ld_tr, ld_vl, **kw):
        seen.append((np.asarray(ld_tr.dataset.indices), np.asarray(ld_vl.dataset.indices),
                     kw["seed"]))
        return model, {}

    monkeypatch.setattr(cv, "train_model", fake_train)
    cv.cross_validate_ensemble(emb, y, texts, [(_Tiny, {}, "tiny")], n_splits=5,
                               val_frac=0.10, epochs=1, seed=42, save_as=None)
    folds = cv.cv_fold_indices(y, n_splits=5, val_frac=0.10, seed=42)
    assert len(seen) == len(folds) == 5
    for k, ((tr, vl, te), (s_tr, s_vl, s_seed)) in enumerate(zip(folds, seen)):
        assert np.array_equal(tr, s_tr) and np.array_equal(vl, s_vl)
        assert s_seed == 42 + k
        # treino, validação e teste não se cruzam e cobrem tudo
        assert len(set(tr) | set(vl) | set(te)) == len(tr) + len(vl) + len(te) == len(y)
        assert len(vl) == int((len(tr) + len(vl)) * 0.10)


def test_test_parts_partition_the_corpus_and_are_stratified():
    y, _, _ = _data(n=500)
    folds = cv.cv_fold_indices(y, n_splits=5, seed=42)
    tests = np.concatenate([te for _, _, te in folds])
    assert np.array_equal(np.sort(tests), np.arange(len(y)))
    rates = [y[te].mean() for _, _, te in folds]
    assert max(rates) - min(rates) < 0.02
    # determinístico: mesma semente, mesmas divisões; outra semente, outras
    again = cv.cv_fold_indices(y, n_splits=5, seed=42)
    assert all(np.array_equal(a[2], b[2]) and np.array_equal(a[1], b[1])
               for a, b in zip(folds, again))
    other = cv.cv_fold_indices(y, n_splits=5, seed=7)
    assert not all(np.array_equal(a[2], b[2]) for a, b in zip(folds, other))
