"""Agregação das execuções por semente (`reports/five_runs.py`), com pastas sintéticas."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from fakerecogna2.reports import five_runs as fr
from fakerecogna2.statistics.significance_tests import MCNEMAR_FAMILY
from fakerecogna2.utils.runs import IID_CLASSIFIER_SLUGS

SEEDS = [42, 7, 2024]
N = 400


def _noisy(y, acc, rng):
    return np.where(rng.rand(len(y)) > acc, 1 - y, y)


def _write_seed(root, seed, y, break_labels=False):
    """Grava, para uma semente, as predições da Tabela 10 e de parte da Tabela 3."""
    rng = np.random.RandomState(seed)
    det = np.random.RandomState(0)  # regressão logística: igual em todas as sementes
    pred_dir = root / f"seed_{seed}" / "predictions"
    pred_dir.mkdir(parents=True)
    yy = 1 - y if break_labels else y

    # Tabela 10: três classificadores × três condições, nas mesmas notícias
    tm = pd.DataFrame({"pos_full": np.arange(N) * 3, "y_true": yy})
    for slug, base_rng in (("tfidf_logreg", det), ("ens2", rng), ("bert_ft", rng)):
        for cond, acc in (("original", 0.95), ("sensitivity", 0.90), ("retrain", 0.94)):
            p = _noisy(y, acc, base_rng)
            tm[f"pred_{slug}_{cond}"] = p
            tm[f"prob_fake_{slug}_{cond}"] = np.clip(p * 0.8 + 0.1, 0, 1)
    tm.to_csv(pred_dir / "preds_temporal_masking.csv", index=False)
    rows = [{"modelo": name, "condicao": cond,
             "F1": round(f1_score(yy, tm[f"pred_{slug}_{cond}"], average="macro"), 4)}
            for name, slug, _ in fr.MAIN3 for cond in ("original", "sensitivity", "retrain")]
    pd.DataFrame(rows).to_csv(root / f"seed_{seed}" / "27_temporal_masking.csv", index=False)

    # Tabela 3: as sete redes e ensembles, e os seis classificadores de referência
    base = pd.DataFrame({"test_pos": np.arange(N), "pos_full": np.arange(N) * 3, "y_true": y})
    deep, refs = base.copy(), base.copy()
    for slug in ("cnn", "lstm", "convlstm", "ens2", "ens3", "wens2", "wens3"):
        deep[f"pred_{slug}"] = _noisy(y, 0.95, rng)
        deep[f"prob_fake_{slug}"] = np.clip(deep[f"pred_{slug}"] * 0.8 + 0.1, 0, 1)
    det2 = np.random.RandomState(1)
    for slug in ("tfidf_logreg", "tfidf_svm", "tfidf_mlp", "cls_logreg", "cls_svm", "cls_mlp"):
        r = det2 if slug == "tfidf_logreg" else rng
        refs[f"pred_{slug}"] = _noisy(y, 0.70 if slug == "tfidf_mlp" else 0.92, r)
        refs[f"prob_fake_{slug}"] = np.clip(refs[f"pred_{slug}"] * 0.8 + 0.1, 0, 1)
    deep.to_csv(pred_dir / "preds_iid_deep.csv", index=False)
    refs.to_csv(pred_dir / "preds_iid_baselines.csv", index=False)
    bert = _noisy(y, 0.95, rng)
    pd.DataFrame({"test_pos": np.arange(N), "y_true": y, "y_pred": bert,
                  "p_fake": np.clip(bert * 0.8 + 0.1, 0, 1)}).to_csv(
        pred_dir / "preds_bert_ft_clean_iid.csv", index=False)

    man = {"script": "24_temporal_masking", "estado": "ok", "git_commit": f"commit{seed}",
           "codigo_sha256": "a" * 64,
           "codigo_alterado_sem_commit": [], "argumentos": {"epochs": 15, "bert_epochs": 10},
           "conferencias": {"particao": "identica", "impressoes_digitais": "identicas"},
           "textos_sha256": {"orig_teste": {"n": N, "sha256": "aa"},
                             "mask_teste": {"n": N, "sha256": "bb"}},
           "valores": {"epocas_rodadas": {"ens2_original": {"CNN": 15, "LSTM": 9},
                                          "bert_ft_original": 6}}}
    (root / f"seed_{seed}" / "manifest_24_temporal_masking.json").write_text(
        json.dumps(man), encoding="utf-8")


@pytest.fixture()
def store(tmp_path):
    y = np.random.RandomState(123).randint(0, 2, N)
    root = tmp_path / "runs"
    for s in SEEDS:
        _write_seed(root, s, y)
    freeze = tmp_path / "freeze"
    (freeze / fr.FROZEN_RUN).mkdir(parents=True)
    return fr.RunStore(root, seeds=SEEDS, freeze_dir=freeze)


def test_registry_is_consistent():
    cells, diffs, groups = fr.build_registry()
    keys = [c.key for c in cells]
    assert len(keys) == len(set(keys))
    assert len({d.key for d in diffs}) == len(diffs)
    by_key = set(keys)
    assert all(d.a in by_key and d.b in by_key for d in diffs)
    assert all(k in by_key for g in groups.values() for k in g)
    t3 = [c for c in cells if c.table == "tabela_03"]
    assert len(t3) == 17 == len(IID_CLASSIFIER_SLUGS)
    # a regressão logística é a única marcada como sem sorteio
    assert {c.model for c in cells if c.deterministic} == {"TFIDF+LogReg"}
    # diferenças pareadas por notícia só entre células do mesmo arquivo de teste
    assert sum(d.table == "tabela_04" for d in diffs) == 21
    for tab in ("tabela_09", "tabela_10", "tabela_11"):
        assert sum(c.table == tab for c in cells) == 9
        assert sum(d.table == tab and d.half_point and d.count_changes for d in diffs) == 6


def test_cells_match_manual_computation(store):
    res = fr.aggregate_all(store, n_boot=300, expected_manifests=("24_temporal_masking",))
    cells = res["celulas"].set_index("chave")
    row = cells.loc["t10.sensitivity.ens2"]
    f1s = []
    for s in SEEDS:
        df = pd.read_csv(store.seed_dir(s) / "predictions" / "preds_temporal_masking.csv")
        f1s.append(f1_score(df["y_true"], df["pred_ens2_sensitivity"], average="macro"))
        assert row[f"f1_s{s}"] == pytest.approx(f1s[-1], abs=1e-12)
    assert row["n_execucoes"] == 3 and bool(row["completo"])
    assert row["f1_media"] == pytest.approx(np.mean(f1s))
    assert row["f1_dp"] == pytest.approx(np.std(f1s, ddof=1))
    assert row["ic95_lo"] < row["f1_media"] < row["ic95_hi"]
    assert row["n_noticias"] == N
    # regressão logística: mesmo valor em todas as sementes
    lr = cells.loc["t10.original.tfidf_logreg"]
    assert bool(lr["identico_entre_sementes"]) and lr["f1_dp"] == pytest.approx(0.0, abs=1e-12)
    # células sem arquivo ficam vazias, sem derrubar a agregação
    assert cells.loc["t09.original.ens2", "n_execucoes"] == 0


def test_diffs_holm_and_changes(store):
    res = fr.aggregate_all(store, n_boot=300, expected_manifests=("24_temporal_masking",))
    d = res["diferencas"].set_index("chave")
    row = d.loc["t10.sensitivity-original.ens2"]
    cells = res["celulas"].set_index("chave")
    for s in SEEDS:
        assert row[f"dif_s{s}"] == pytest.approx(
            cells.loc["t10.sensitivity.ens2", f"f1_s{s}"] - cells.loc["t10.original.ens2", f"f1_s{s}"])
    assert row["dif_media"] < -0.005
    assert row["leitura_meio_ponto"].startswith("queda acima de meio ponto")
    assert row["n_negativas"] == 3 and bool(row["mesmo_sinal_em_todas"])
    assert row["ic95_t_lo"] < row["dif_media"] < row["ic95_t_hi"]
    # Holm dentro da tabela: nunca menor que o p bruto
    t10 = res["diferencas"][res["diferencas"]["tabela"] == "tabela_10"].dropna(subset=["p"])
    assert (t10["p_holm"] >= t10["p"] - 1e-12).all()
    # regressão logística: diferença sem variação entre sementes, p indefinido
    lr = d.loc["t10.sensitivity-original.tfidf_logreg"]
    assert lr["dif_dp"] == pytest.approx(0.0, abs=1e-12) and np.isnan(lr["p"])
    # contagem das notícias que mudam
    ch = res["mudancas"]
    one = ch[(ch["classificador"] == "Ens2 (CNN+LSTM)") & (ch["semente"] == 42)
             & (ch["comparacao"] == "sensibilidade − original")].iloc[0]
    df = pd.read_csv(store.seed_dir(42) / "predictions" / "preds_temporal_masking.csv")
    assert one["n_mudam"] == int((df["pred_ens2_sensitivity"] != df["pred_ens2_original"]).sum())
    parts = [c for c in ch.columns if c.startswith(("acerto_", "erro_"))]
    assert one[parts].sum() == one["n_mudam"]


def test_mcnemar_by_run_and_h1(store):
    res = fr.aggregate_all(store, n_boot=200, expected_manifests=("24_temporal_masking",))
    por, resumo, h1 = res["mcnemar_por_execucao"], res["mcnemar_resumo"], res["mcnemar_h1"]
    assert len(por) == 21 * len(SEEDS) and len(resumo) == 21
    assert set(por["A"]) | set(por["B"]) == set(MCNEMAR_FAMILY)
    assert list(h1["pares"]) == [15] * len(SEEDS)
    # o MLP sobre TF-IDF foi gerado com acurácia bem menor: difere de todos, em todas
    mlp = resumo[(resumo["A"] == "TFIDF+MLP") | (resumo["B"] == "TFIDF+MLP")]
    assert (mlp["execucoes_em_que_difere"] == len(SEEDS)).all()


def test_checks_catch_problems(tmp_path):
    y = np.random.RandomState(5).randint(0, 2, N)
    root = tmp_path / "runs"
    _write_seed(root, 42, y)
    _write_seed(root, 7, y, break_labels=True)   # rótulos diferentes na Tabela 10
    # texto de uma condição diferente numa semente
    mp = root / "seed_7" / "manifest_24_temporal_masking.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["textos_sha256"]["mask_teste"]["sha256"] = "zz"
    mp.write_text(json.dumps(man), encoding="utf-8")
    freeze = tmp_path / "freeze"
    (freeze / fr.FROZEN_RUN).mkdir(parents=True)
    store = fr.RunStore(root, seeds=[42, 7, 2024], freeze_dir=freeze)
    res = fr.aggregate_all(store, n_boot=100, expected_manifests=("24_temporal_masking",))
    conf = res["conferencias"]

    def result(name, alvo):
        return conf[(conf["conferencia"] == name) & (conf["alvo"] == alvo)]["resultado"].iloc[0]

    assert result("mesmas_noticias_entre_sementes", "t10.original.ens2") == "FALHOU"
    assert result("cinco_valores", "t03.cnn") == "FALHOU"            # falta a semente 2024
    assert result("textos_iguais_entre_sementes", "24_temporal_masking") == "FALHOU"
    assert result("execucao_concluida", "24_temporal_masking") == "FALHOU"
    assert res["n_falhas"] > 0
    # a célula com rótulos divergentes fica fora das contas
    assert res["celulas"].set_index("chave").loc["t10.original.ens2", "n_execucoes"] == 0


def test_recorded_f1_and_epochs(store):
    res = fr.aggregate_all(store, n_boot=100, expected_manifests=("24_temporal_masking",))
    conf = res["conferencias"]
    rec = conf[(conf["conferencia"] == "f1_gravado_confere") & conf["alvo"].str.startswith("t10.")]
    assert len(rec) == 9 and (rec["resultado"] == "ok").all()
    ep = res["epocas"]
    assert len(ep) == 3 * len(SEEDS)
    cnn = ep[(ep["treinamento"] == "ens2_original") & (ep["parte"] == "CNN")]
    assert cnn["foi_ate_o_limite"].all() and (cnn["limite"] == 15).all()
    bert = ep[ep["parte"] == "BERTimbau"]
    assert not bert["foi_ate_o_limite"].any() and (bert["limite"] == 10).all()
    # um valor gravado errado é apontado
    p = store.seed_dir(42) / "27_temporal_masking.csv"
    df = pd.read_csv(p)
    df.loc[0, "F1"] = 0.5
    df.to_csv(p, index=False)
    store2 = fr.RunStore(store.root, seeds=SEEDS, freeze_dir=store.freeze_dir)
    conf2 = fr.aggregate_all(store2, n_boot=100)["conferencias"]
    bad = conf2[(conf2["conferencia"] == "f1_gravado_confere") & (conf2["resultado"] == "FALHOU")]
    assert list(bad["alvo"]) == ["t10.original.tfidf_logreg"]


def test_compare_with_frozen(store):
    src = store.seed_dir(42) / "predictions" / "preds_temporal_masking.csv"
    frozen = pd.read_csv(src).drop(columns=[c for c in pd.read_csv(src).columns
                                            if c.startswith("prob_fake_tfidf")])
    frozen.loc[:4, "pred_ens2_retrain"] = 1 - frozen.loc[:4, "pred_ens2_retrain"]
    frozen.loc[0, "prob_fake_ens2_original"] += 0.25
    frozen.to_csv(store.freeze_dir / fr.FROZEN_RUN / "preds_temporal_masking.csv", index=False)
    cmp = fr.compare_with_frozen(store, 42).set_index("coluna")
    assert cmp.loc["pred_ens2_retrain", "n_diferentes"] == 5
    assert cmp.loc["prob_fake_ens2_original", "n_diferentes"] == 1
    assert cmp.loc["prob_fake_ens2_original", "maior_diferenca"] == pytest.approx(0.25)
    assert bool(cmp.loc["pred_bert_ft_original", "igual"])
    assert "prob_fake_tfidf_logreg_original" not in cmp.index


def test_freeze_checksums_and_copy(store, tmp_path):
    fz = store.freeze_dir
    (fz / "a.csv").write_text("x\n1\n", encoding="utf-8")
    (fz / fr.FROZEN_RUN / "b.csv").write_text("y\n2\n", encoding="utf-8")
    before = fr.freeze_checksums(fz)
    assert list(before["arquivo"]) == ["a.csv", f"{fr.FROZEN_RUN}/b.csv"]
    assert len(fr.compare_checksums(before, fr.freeze_checksums(fz))) == 0
    (fz / "a.csv").write_text("x\n9\n", encoding="utf-8")
    (fz / "novo.csv").write_text("z\n", encoding="utf-8")
    (fz / fr.FREEZE_DEST).mkdir()
    (fz / fr.FREEZE_DEST / "ignorado.csv").write_text("w\n", encoding="utf-8")
    dif = fr.compare_checksums(before, fr.freeze_checksums(fz)).set_index("arquivo")
    assert dict(dif["estado"]) == {"a.csv": "alterado", "novo.csv": "novo"}
    res = fr.aggregate_all(store, n_boot=50, freeze_baseline=before)
    conf = res["conferencias"]
    assert conf[conf["conferencia"] == "congelados_intactos"]["resultado"].iloc[0] == "FALHOU"

    dest = tmp_path / "copia"
    sums = fr.freeze_runs(store.root, dest, {"sementes": SEEDS})
    assert (dest / "SHA256.csv").exists() and (dest / "manifesto_congelamento.json").exists()
    assert len(sums) == sum(1 for p in store.root.rglob("*") if p.is_file())
    with pytest.raises(FileExistsError):
        fr.freeze_runs(store.root, dest, {})


def test_tables_and_report_are_written(store, tmp_path):
    res = fr.aggregate_all(store, n_boot=200, expected_manifests=("24_temporal_masking",))
    out = tmp_path / "agregado"
    written = {p.name for p in fr.write_tables(res, out)}
    for name in ("tabela_03_valores.csv", "tabela_03_diferencas.csv", "tabela_10_valores.csv",
                 "tabela_10_diferencas.csv", "tabela_04_mcnemar_por_execucao.csv",
                 "tabela_04_mcnemar_resumo.csv", "noticias_que_mudam_de_classificacao.csv",
                 "epocas_rodadas.csv", "conferencias.csv"):
        assert name in written
    text = fr.build_text_report(res, "outputs/metrics/teste")
    assert "## Tabela 10: mascaramento das pistas temporais" in text
    assert "## Tabela 3 (e Tabela 19)" in text
    assert "valor único" in text            # regressão logística sem desvio-padrão
    assert "Previsão confirmada em" in text
    assert "## Tabela 9" in text and "## Tabela 5:" in text   # tabelas ainda sem dados aparecem vazias
    assert " — " not in text


def _conf(res, name, alvo="manifestos"):
    conf = res["conferencias"]
    return conf[(conf["conferencia"] == name) & (conf["alvo"] == alvo)]["resultado"].iloc[0]


def test_same_code_check_ignores_commit_and_catches_code_change(store):
    """Commits diferentes com o mesmo código passam; código diferente falha."""
    kw = dict(n_boot=50, expected_manifests=("24_temporal_masking",))
    res = fr.aggregate_all(store, **kw)
    assert res["manifestos"]["git_commit"].nunique() == len(SEEDS)
    assert _conf(res, "mesmo_codigo_em_todas_as_execucoes") == "ok"

    mp = store.root / "seed_7" / "manifest_24_temporal_masking.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["codigo_sha256"] = "b" * 64
    mp.write_text(json.dumps(man), encoding="utf-8")
    assert _conf(fr.aggregate_all(store, **kw), "mesmo_codigo_em_todas_as_execucoes") == "FALHOU"

    # manifesto sem a impressão do código também falha
    del man["codigo_sha256"]
    mp.write_text(json.dumps(man), encoding="utf-8")
    res = fr.aggregate_all(store, **kw)
    assert _conf(res, "mesmo_codigo_em_todas_as_execucoes") == "FALHOU"
    conf = res["conferencias"]
    det = conf[conf["conferencia"] == "mesmo_codigo_em_todas_as_execucoes"]["detalhe"].iloc[0]
    assert "sem impressão do código" in det


def test_run_log_reads_abort_after_finish_as_done(tmp_path):
    """Manifesto "ok" com código de saída diferente de zero é etapa concluída."""
    assert fr._step_result("falhou", -1073740791, ["ok"]) == fr.STEP_DONE_ABORTED
    assert fr._step_result("ok_aborto_ao_fechar", -1073740791, ["ok", "ok"]) == fr.STEP_DONE_ABORTED
    assert fr._step_result("falhou", -1073740791, ["em_andamento"]) == "falhou"
    assert fr._step_result("ok_aborto_ao_fechar", -5, ["ok", "falhou"]) == "falhou"
    assert fr._step_result("falhou", 1, []) == "falhou"  # etapa sem manifesto (agregação)
    assert fr._step_result("falhou", 0, ["ok"]) == "falhou"
    assert fr._step_result("ok", 0, ["ok"]) == "ok"
    assert fr._step_result("ok", 0, []) == "ok"

    (tmp_path / "seed_42").mkdir()
    for name, estado in (("a", "ok"), ("b", "ok"), ("c", "em_andamento")):
        (tmp_path / "seed_42" / f"manifest_{name}.json").write_text(
            json.dumps({"estado": estado, "git_commit": "abc123",
                        "conferencias": {"particao": "identica"}, "textos_sha256": {}}),
            encoding="utf-8")
    base = {"inicio": "2026-12-14T22:23:35", "etapa": "ENSAIO", "script": "scripts/x.py",
            "semente": 42, "duracao_min": 30.0}
    chain = pd.DataFrame([
        # linha antiga: a cadeia marcava "falhou" só pelo código de saída
        {**base, "codigo_de_saida": -1073740791, "resultado": "falhou",
         "manifestos": "seed_42/manifest_a.json"},
        {**base, "codigo_de_saida": 0, "resultado": "ok", "manifestos": "seed_42/manifest_b.json"},
        {**base, "codigo_de_saida": -1073740791, "resultado": "falhou",
         "manifestos": "seed_42/manifest_c.json"},
        {**base, "codigo_de_saida": 1, "resultado": "falhou", "manifestos": float("nan")},
        {**base, "codigo_de_saida": -1073740791, "resultado": "ok_aborto_ao_fechar",
         "manifestos": "seed_42/manifest_a.json;seed_42/manifest_b.json"},
    ])
    text = fr.build_run_log(chain, tmp_path, "pasta")
    assert "com falha: 2; concluídas com o processo abortado ao fechar: 2" in text
    assert text.count(f"| {fr.STEP_DONE_ABORTED} |") == 2
