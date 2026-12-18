"""Agregação das execuções por semente (plano das cinco execuções, dezembro de 2026).

Entrada: as pastas `outputs/metrics/<raiz>/seed_<S>/`, gravadas pelos scripts
17, 20, 21, 23, 24, 25, 27, 29, 30 e 33 com `--train-seed S`. Cada pasta traz
as predições por notícia (`predictions/`), as tabelas do script e um
manifesto por script.

Saída: para cada tabela do PDF, a média e o desvio-padrão do F1 macro entre as
execuções, o intervalo de confiança por *bootstrap* no conjunto de teste, as
diferenças pareadas por semente (teste t, correção de Holm dentro da tabela,
sinais), o McNemar de cada execução e as conferências da Seção 6.4 do plano.

Tudo é recalculado das predições por notícia; as tabelas que cada script
grava servem só de conferência. `build_registry` diz, para cada célula de cada
tabela, em que arquivo e em que colunas estão as predições.

Sem GPU. As funções recebem um `RunStore` (pasta-raiz e sementes), de modo que
os testes rodam com pastas sintéticas.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, BOOTSTRAP_ITERS, SEED, SEEDS_FIVE
from ..statistics import multirun as mr
from ..statistics.significance_tests import MCNEMAR_FAMILY
from ..utils.runs import IID_CLASSIFIER_SLUGS, sha256_file

FREEZE_DIR: Path = ARTIFACTS_DIR / "freeze"
FROZEN_RUN: str = "banca_2026-09"
FREEZE_DEST: str = "cinco_execucoes_2026-12"
REC_TOL: float = 6e-5  # as tabelas dos scripts arredondam o F1 a quatro casas

# (nome nas tabelas, sufixo das colunas, sem sorteio no treinamento)
MAIN3: tuple[tuple[str, str, bool], ...] = (
    ("TFIDF+LogReg", "tfidf_logreg", True),
    ("Ens2 (CNN+LSTM)", "ens2", False),
    ("BERTimbau FT", "bert_ft", False),
)

TABLE_TITLES: dict[str, str] = {
    "tabela_03": "Tabela 3 (e Tabela 19): desempenho em distribuição no teste principal",
    "tabela_04": "Tabela 4 (e Tabela 21): McNemar com Holm em cada execução",
    "tabela_05": "Tabela 5: F1 macro na avaliação entre corpora",
    "tabela_06": "Tabela 6: revocação e precisão por classe no outro corpus",
    "tabela_07": "Tabela 7: calibração no outro corpus",
    "tabela_08": "Tabela 8: janela temporal e amostra de controle",
    "tabela_09": "Tabela 9: resumo das duas classes",
    "tabela_10": "Tabela 10: mascaramento das pistas temporais",
    "tabela_11": "Tabela 11: mascaramento dos nomes",
    "tabela_15": "Tabela 15: versão Extrativa",
    "tabela_16": "Tabela 16: concordância entre os métodos de explicabilidade nas cinco execuções",
    "tabela_20": "Tabela 20: validação cruzada dos classificadores principais",
}

# Manifestos esperados em cada pasta de semente (um por script ou parte).
EXPECTED_MANIFESTS: tuple[str, ...] = (
    "30_direct_fakebr_ens2_baseline",
    "20_bert_ft_clean_multiseed",
    "17_cross_dataset_inverse",
    "29_entity_masking",
    "25_symmetric_summarization",
    "24_temporal_masking",
    "23_temporal_window",
    "27_extrativa_clean_eval",
    "33_iid_five_runs_baselines",
    "33_iid_five_runs_deep",
    "33_iid_five_runs_plm_bert_large",
    "33_iid_five_runs_plm_xlm_r",
    "33_iid_five_runs_plm_mdeberta",
    "21_xai_triangulation",
)

_BASELINE_SLUGS = ("tfidf_logreg", "tfidf_svm", "tfidf_mlp", "cls_logreg", "cls_svm", "cls_mlp")
_METRICS = (
    "acc", "ece", "brier", "conf", "conf_erros",
    "revocacao_verdadeira", "revocacao_falsa", "precisao_verdadeira", "precisao_falsa",
)


# -- Registro das células -------------------------------------------------------
@dataclass(frozen=True)
class Ref:
    """Valor gravado numa tabela de métricas: arquivo, seletor de linha e coluna.

    No seletor, um valor terminado em `*` casa por prefixo.
    """

    file: str
    where: tuple[tuple[str, str], ...]
    column: str = "F1"


@dataclass(frozen=True)
class Cell:
    """Uma célula de uma tabela do PDF: um classificador numa condição."""

    key: str
    table: str
    group: str
    row: str
    model: str
    file: str                              # em seed_<S>/predictions/
    pred: str
    prob: str | None = None
    y: str = "y_true"
    pos: str | None = None                 # posição da notícia; igual em todas as sementes
    where: tuple[str, str] | None = None   # filtro de linhas (coluna, valor)
    deterministic: bool = False            # sem sorteio: tem de ser idêntica entre sementes
    rec: Ref | None = None                 # valor gravado pelo script, na pasta da semente
    cur: Ref | None = None                 # valor atual, em outputs/freeze/


@dataclass(frozen=True)
class Diff:
    """Diferença A − B entre duas células, pareada por semente."""

    key: str
    table: str
    label: str
    a: str
    b: str
    paired_examples: bool          # A e B nas mesmas notícias, na mesma ordem
    half_point: bool = False       # leitura pela regra de meio ponto
    count_changes: bool = False    # conta as notícias que mudam de classificação


def build_registry() -> tuple[list[Cell], list[Diff], dict[str, list[str]]]:
    """Células, diferenças e grupos de células que têm de coincidir.

    Returns:
        (células, diferenças, grupos). Em cada grupo, as células são a mesma
        condição (texto original, mesma semente) treinada por scripts
        diferentes: as predições têm de ser idênticas.
    """
    cells: list[Cell] = []
    diffs: list[Diff] = []
    fz = FROZEN_RUN

    # Tabela 3: os 17 classificadores no teste principal ------------------------
    for name, slug in IID_CLASSIFIER_SLUGS.items():
        cur_name = "WEns2*" if slug == "wens2" else "WEns3*" if slug == "wens3" else name
        cur = Ref("metrics/13_bootstrap_ci.csv", (("Model", cur_name),))
        if slug == "bert_ft":
            cells.append(Cell(
                key="t03.bert_ft", table="tabela_03", group="", row="teste principal", model=name,
                file="preds_bert_ft_clean_iid.csv", pred="y_pred", prob="p_fake", pos="test_pos",
                rec=Ref("17_cross_dataset_ood_bert_ft.csv",
                        (("model", "BERTimbau FT → Fake.br"),), "iid_f1"),
                cur=cur,
            ))
            continue
        part = slug if slug.startswith("plm_") else "baselines" if slug in _BASELINE_SLUGS else "deep"
        cells.append(Cell(
            key=f"t03.{slug}", table="tabela_03", group="", row="teste principal", model=name,
            file=f"preds_iid_{part}.csv", pred=f"pred_{slug}", prob=f"prob_fake_{slug}",
            pos="pos_full", deterministic=(slug == "tfidf_logreg"),
            rec=Ref(f"33_iid_{part}.csv", (("slug", slug),)), cur=cur,
        ))
    for name, slug in IID_CLASSIFIER_SLUGS.items():
        if slug != "tfidf_logreg":
            diffs.append(Diff(
                key=f"t03.{slug}-tfidf_logreg", table="tabela_03",
                label="classificador − regressão logística",
                a=f"t03.{slug}", b="t03.tfidf_logreg", paired_examples=True,
            ))
    # Tabela 4: comparação das médias dos sete classificadores do McNemar -------
    fam = [f"t03.{IID_CLASSIFIER_SLUGS[n]}" for n in MCNEMAR_FAMILY]
    for a, b in combinations(fam, 2):
        diffs.append(Diff(key=f"t04.{a[4:]}-{b[4:]}", table="tabela_04",
                          label="A − B (médias entre execuções)", a=a, b=b, paired_examples=True))

    # Tabela 5: entre corpora, nos dois sentidos --------------------------------
    direto, inverso = "FakeRecogna 2.0 → Fake.Br", "Fake.Br → FakeRecogna 2.0"
    t5 = "tabela_05"
    f30, f30i = "preds_direct_fakebr_ens2_baseline.csv", "preds_direct_fakebr_ens2_baseline_iid.csv"
    m31 = "31_direct_fakebr_ens2_baseline.csv"
    cells += [
        Cell("t05.direto.iid.tfidf_logreg", t5, direto, "em distribuição", "TFIDF+LogReg", f30i,
             "pred_tfidf_logreg", "prob_fake_tfidf_logreg", pos="pos_full", deterministic=True,
             cur=Ref(f"{fz}/27_temporal_masking.csv",
                     (("modelo", "TFIDF+LogReg"), ("condicao", "original")))),
        Cell("t05.direto.ood.tfidf_logreg", t5, direto, "no outro corpus", "TFIDF+LogReg", f30,
             "pred_tfidf_logreg", "prob_fake_tfidf_logreg", deterministic=True,
             rec=Ref(m31, (("model", "TFIDF+LogReg → Fake.br"),)),
             cur=Ref(f"{fz}/{m31}", (("model", "TFIDF+LogReg → Fake.br"),))),
        Cell("t05.direto.iid.ens2", t5, direto, "em distribuição", "Ens2 (CNN+LSTM)", f30i,
             "pred_ens2", "prob_fake_ens2", pos="pos_full",
             rec=Ref(m31, (("model", "Ens2 (CNN+LSTM) → Fake.br"),), "iid_f1"),
             cur=Ref(f"{fz}/{m31}", (("model", "Ens2 (CNN+LSTM) → Fake.br"),), "iid_f1")),
        Cell("t05.direto.ood.ens2", t5, direto, "no outro corpus", "Ens2 (CNN+LSTM)", f30,
             "pred_ens2", "prob_fake_ens2",
             rec=Ref(m31, (("model", "Ens2 (CNN+LSTM) → Fake.br"),)),
             cur=Ref(f"{fz}/{m31}", (("model", "Ens2 (CNN+LSTM) → Fake.br"),))),
        Cell("t05.direto.iid.bert_ft", t5, direto, "em distribuição", "BERTimbau FT",
             "preds_bert_ft_clean_iid.csv", "y_pred", "p_fake", pos="test_pos",
             rec=Ref("17_cross_dataset_ood_bert_ft.csv",
                     (("model", "BERTimbau FT → Fake.br"),), "iid_f1"),
             cur=Ref(f"{fz}/bertimbau_ft_multiseed.csv", (("seed", "42"),))),
        Cell("t05.direto.ood.bert_ft", t5, direto, "no outro corpus", "BERTimbau FT",
             "preds_bert_ft_clean_ood_fakebr.csv", "y_pred", "p_fake",
             rec=Ref("17_cross_dataset_ood_bert_ft.csv", (("model", "BERTimbau FT → Fake.br"),)),
             cur=Ref(f"{fz}/17_cross_dataset_ood.csv", (("model", "BERTimbau FT → Fake.br"),))),
    ]
    for name, slug, _ in MAIN3[1:]:
        cells += [
            Cell(f"t05.inverso.iid.{slug}", t5, inverso, "em distribuição", name,
                 "preds_inverse_fakebr_indomain.csv", f"pred_{slug}", f"prob_fake_{slug}",
                 rec=Ref("17_fakebr_indomain.csv", (("model", f"{name} [Fake.br in-domain]"),)),
                 cur=Ref(f"{fz}/17_fakebr_indomain.csv",
                         (("model", f"{name} [Fake.br in-domain]"),))),
            Cell(f"t05.inverso.ood.{slug}", t5, inverso, "no outro corpus", name,
                 "preds_inverse_main_test.csv", f"pred_{slug}", f"prob_fake_{slug}", pos="pos_full",
                 rec=Ref("17_cross_dataset_inverse_ood.csv", (("model", f"{name} [Fake.br->Main]"),)),
                 cur=Ref(f"{fz}/17_cross_dataset_inverse_ood.csv",
                         (("model", f"{name} [Fake.br->Main]"),))),
        ]
    for sentido, slugs in (("direto", [m[1] for m in MAIN3]), ("inverso", [m[1] for m in MAIN3[1:]])):
        for slug in slugs:
            diffs.append(Diff(
                key=f"t05.{sentido}.queda.{slug}", table=t5,
                label="queda (em distribuição − no outro corpus)",
                a=f"t05.{sentido}.iid.{slug}", b=f"t05.{sentido}.ood.{slug}", paired_examples=False,
            ))

    # Tabela 8: janela temporal e amostra de controle ---------------------------
    t8 = "tabela_08"
    for suf, bloco in (("unbalanced", "não balanceada"), ("balanced", "balanceada")):
        for kind, row in (("window", "janela"), ("control", "amostra de controle")):
            cond = f"{kind}_{suf}"
            for name, slug, det in MAIN3:
                sel = (("condicao", cond), ("modelo", name))
                cells.append(Cell(
                    f"t08.{cond}.{slug}", t8, bloco, row, name,
                    f"preds_temporal_window_{cond}.csv", f"pred_{slug}", f"prob_fake_{slug}",
                    pos="pos_full", deterministic=det,
                    rec=Ref("26_temporal_window.csv", sel),
                    cur=Ref(f"{fz}/26_temporal_window.csv", sel),
                ))
        for name, slug, _ in MAIN3:
            diffs.append(Diff(
                key=f"t08.{suf}.janela-controle.{slug}", table=t8,
                label="janela − amostra de controle",
                a=f"t08.window_{suf}.{slug}", b=f"t08.control_{suf}.{slug}",
                paired_examples=False, half_point=True,
            ))

    # Tabelas 9, 10 e 11: experimentos que modificam o texto --------------------
    for tab, tag, pfile, mfile in (
        ("tabela_09", "t09", "preds_symmetric_summarization.csv", "28_symmetric_summarization.csv"),
        ("tabela_10", "t10", "preds_temporal_masking.csv", "27_temporal_masking.csv"),
        ("tabela_11", "t11", "preds_entity_masking.csv", "30_entity_masking.csv"),
    ):
        for cond, row in (("original", "original"), ("sensitivity", "sensibilidade"),
                          ("retrain", "retreino")):
            for name, slug, det in MAIN3:
                sel = (("modelo", name), ("condicao", cond))
                cells.append(Cell(
                    f"{tag}.{cond}.{slug}", tab, "", row, name, pfile,
                    f"pred_{slug}_{cond}", f"prob_fake_{slug}_{cond}", pos="pos_full",
                    deterministic=det, rec=Ref(mfile, sel), cur=Ref(f"{fz}/{mfile}", sel),
                ))
        for cond, row in (("sensitivity", "sensibilidade"), ("retrain", "retreino")):
            for name, slug, _ in MAIN3:
                diffs.append(Diff(
                    key=f"{tag}.{cond}-original.{slug}", table=tab, label=f"{row} − original",
                    a=f"{tag}.{cond}.{slug}", b=f"{tag}.original.{slug}",
                    paired_examples=True, half_point=True, count_changes=True,
                ))

    # Tabela 15: versão Extrativa -----------------------------------------------
    t15, m29 = "tabela_15", "29_extrativa_clean_eval.csv"
    for name, slug, det in MAIN3:
        sel = (("modelo", name), ("fatia", "abstrativa_test"))
        cells.append(Cell(
            f"t15.abstrativa_test.{slug}", t15, "", "teste principal, versão Abstrativa", name,
            "preds_extrativa_clean_eval_iid.csv", f"pred_{slug}", f"prob_fake_{slug}",
            pos="pos_full", deterministic=det, rec=Ref(m29, sel), cur=Ref(f"{fz}/{m29}", sel),
        ))
        for fatia, row in (
            ("paired_test", "Extrativa, correspondente no teste principal"),
            ("clean_eval", "Extrativa, correspondente fora do treinamento e da validação"),
        ):
            sel = (("modelo", name), ("fatia", fatia))
            cells.append(Cell(
                f"t15.{fatia}.{slug}", t15, "", row, name, "preds_extrativa_clean_eval.csv",
                f"pred_{slug}", f"prob_fake_{slug}", pos="pos_extr", where=("fatia", fatia),
                deterministic=det, rec=Ref(m29, sel), cur=Ref(f"{fz}/{m29}", sel),
            ))
            diffs.append(Diff(
                key=f"t15.{fatia}-abstrativa_test.{slug}", table=t15,
                label=f"{row} − teste principal",
                a=f"t15.{fatia}.{slug}", b=f"t15.abstrativa_test.{slug}", paired_examples=False,
            ))
    cells.append(Cell(
        "t15.extrativa_inteira.bert_ft", t15, "", "Extrativa inteira", "BERTimbau FT",
        "preds_bert_ft_clean_ood_extrativa.csv", "y_pred", "p_fake",
        rec=Ref("17_cross_dataset_ood_bert_ft.csv", (("model", "BERTimbau FT → Extrativa"),)),
        cur=Ref(f"{fz}/17_cross_dataset_ood.csv", (("model", "BERTimbau FT → Extrativa"),)),
    ))

    originals = ("t09.original", "t10.original", "t11.original", "t15.abstrativa_test")
    groups = {
        "regressão logística, texto original": [
            "t03.tfidf_logreg", "t05.direto.iid.tfidf_logreg",
            *(f"{o}.tfidf_logreg" for o in originals)],
        "ensemble CNN+LSTM, texto original": [
            "t05.direto.iid.ens2", *(f"{o}.ens2" for o in originals)],
        "BERTimbau ajustado, texto original": [
            "t03.bert_ft", *(f"{o}.bert_ft" for o in originals)],
    }
    return cells, diffs, groups


# -- Leitura das pastas ---------------------------------------------------------
def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path, encoding="utf-8-sig") if Path(path).exists() else None


def _lookup(df: pd.DataFrame | None, ref: Ref) -> float | None:
    """Valor único que `ref` aponta em `df` (None se não houver exatamente um)."""
    if df is None or ref.column not in df.columns:
        return None
    mask = np.ones(len(df), dtype=bool)
    for col, val in ref.where:
        if col not in df.columns:
            return None
        s = df[col].astype(str)
        mask &= (s.str.startswith(val[:-1]) if val.endswith("*") else (s == val)).to_numpy()
    hit = df.loc[mask, ref.column]
    if len(hit) != 1 or pd.isna(hit.iloc[0]):
        return None
    return float(hit.iloc[0])


class RunStore:
    """Acesso às pastas das execuções por semente e aos arquivos congelados."""

    def __init__(self, root: Path, seeds: Sequence[int] = SEEDS_FIVE,
                 freeze_dir: Path | None = None):
        self.root = Path(root)
        self.seeds = [int(s) for s in seeds]
        self.freeze_dir = FREEZE_DIR if freeze_dir is None else Path(freeze_dir)
        self._frames: dict[str, pd.DataFrame | None] = {}

    def seed_dir(self, seed: int) -> Path:
        return self.root / f"seed_{int(seed)}"

    def csv(self, path: Path) -> pd.DataFrame | None:
        key = str(path)
        if key not in self._frames:
            self._frames[key] = _read_csv(path)
        return self._frames[key]

    def load(self, seed: int, cell: Cell) -> dict[str, Any] | None:
        """Rótulos, predições, probabilidade da classe falsa e posições de uma célula."""
        df = self.csv(self.seed_dir(seed) / "predictions" / cell.file)
        if df is None:
            return None
        if cell.where is not None:
            col, val = cell.where
            if col not in df.columns:
                return None
            df = df[df[col].astype(str) == val]
        if cell.y not in df.columns or cell.pred not in df.columns or len(df) == 0:
            return None
        if df[cell.pred].isna().any() or df[cell.y].isna().any():
            return None
        prob = None
        if cell.prob is not None and cell.prob in df.columns and df[cell.prob].notna().all():
            prob = df[cell.prob].to_numpy(dtype=float)
        return {
            "y": df[cell.y].to_numpy().astype(int),
            "pred": df[cell.pred].to_numpy().astype(int),
            "prob": prob,
            "pos": df[cell.pos].to_numpy() if cell.pos and cell.pos in df.columns else None,
        }

    def recorded(self, seed: int, ref: Ref) -> float | None:
        return _lookup(self.csv(self.seed_dir(seed) / ref.file), ref)

    def current(self, ref: Ref) -> float | None:
        return _lookup(self.csv(self.freeze_dir / ref.file), ref)

    def manifests(self, seed: int) -> dict[str, dict]:
        out = {}
        for p in sorted(self.seed_dir(seed).glob("manifest_*.json")):
            out[p.stem[len("manifest_"):]] = json.loads(p.read_text(encoding="utf-8"))
        return out


class Checks:
    """Conferências: uma linha por conferência e alvo, com resultado e detalhe."""

    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def add(self, conferencia: str, alvo: str, ok: bool | None, detalhe: str = "") -> None:
        res = "sem_dados" if ok is None else "ok" if ok else "FALHOU"
        self.rows.append({"conferencia": conferencia, "alvo": alvo,
                          "resultado": res, "detalhe": detalhe})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["conferencia", "alvo", "resultado", "detalhe"])

    @property
    def n_failed(self) -> int:
        return sum(r["resultado"] == "FALHOU" for r in self.rows)


# -- Métricas de uma célula numa execução ---------------------------------------
def cell_metrics(d: dict[str, Any]) -> dict[str, float]:
    """F1 macro, acurácia, métricas por classe e calibração de uma execução."""
    y, p = d["y"], d["pred"]
    out = {"f1": mr.f1_macro(y, p), "acc": mr.accuracy(y, p)}
    pc = mr.per_class_metrics(y, p)
    out.update({k: pc[k] for k in ("revocacao_verdadeira", "revocacao_falsa",
                                   "precisao_verdadeira", "precisao_falsa")})
    if d.get("prob") is not None:
        from ..evaluation.calibration import expected_calibration_error

        pf = np.asarray(d["prob"], dtype=float)
        P = np.column_stack([1.0 - pf, pf])
        conf, err = P.max(1), P.argmax(1) != y
        out["ece"] = float(expected_calibration_error(P, y))
        out["brier"] = float(np.mean((pf - y) ** 2))
        out["conf"] = float(conf.mean())
        out["conf_erros"] = float(conf[err].mean()) if err.any() else float("nan")
    return out


def _same(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and bool(np.array_equal(a, b))


# -- Agregação das células ------------------------------------------------------
def aggregate_cells(
    store: RunStore,
    cells: Sequence[Cell],
    checks: Checks,
    n_boot: int = BOOTSTRAP_ITERS,
    boot_seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, dict[int, dict[str, Any]]]]:
    """Uma linha por célula, com os valores por semente e o resumo.

    Returns:
        (tabela, carregadas). `carregadas[chave][semente]` guarda rótulos e
        predições das células válidas, para as diferenças e o McNemar.
    """
    rows, loaded = [], {}
    n_seeds = len(store.seeds)
    for c in cells:
        data = {s: d for s in store.seeds if (d := store.load(s, c)) is not None}
        row: dict[str, Any] = {
            "tabela": c.table, "bloco": c.group, "linha": c.row, "classificador": c.model,
            "chave": c.key, "n_noticias": np.nan, "n_execucoes": len(data),
            "completo": len(data) == n_seeds, "sem_sorteio": c.deterministic,
            "valor_atual": store.current(c.cur) if c.cur else None,
        }
        checks.add("cinco_valores", c.key, len(data) == n_seeds,
                   f"{len(data)} de {n_seeds} execuções")
        if data:
            first = next(iter(data.values()))
            same = all(_same(d["y"], first["y"]) and _same(d["pos"], first["pos"])
                       for d in data.values())
            checks.add("mesmas_noticias_entre_sementes", c.key, same)
            if not same:
                data = {}
                row["n_execucoes"], row["completo"] = 0, False
        loaded[c.key] = data
        if not data:
            rows.append(row)
            continue

        seeds = list(data)
        first = data[seeds[0]]
        per = {s: cell_metrics(d) for s, d in data.items()}
        identical = all(_same(d["pred"], first["pred"]) for d in data.values())
        row["n_noticias"] = int(len(first["y"]))
        row["identico_entre_sementes"] = identical
        if c.deterministic:
            checks.add("valor_unico_sem_sorteio", c.key, identical,
                       "" if identical else "predições diferentes entre sementes")
        for s in store.seeds:
            row[f"f1_s{s}"] = per[s]["f1"] if s in per else np.nan
        summ = mr.summarize_runs([per[s]["f1"] for s in seeds])
        row.update(f1_media=summ["media"], f1_dp=summ["dp"], f1_min=summ["min"], f1_max=summ["max"])
        lo, hi = mr.bootstrap_mean_ci(first["y"], [data[s]["pred"] for s in seeds],
                                      n_boot=n_boot, seed=boot_seed)
        row.update(ic95_lo=lo, ic95_hi=hi)
        for m in _METRICS:
            vals = [per[s][m] for s in seeds if m in per[s] and np.isfinite(per[s][m])]
            sm = mr.summarize_runs(vals)
            row[f"{m}_media"], row[f"{m}_dp"] = sm["media"], sm["dp"]

        if c.rec is not None:
            bad, seen = [], 0
            for s in seeds:
                rec = store.recorded(s, c.rec)
                if rec is None:
                    continue
                seen += 1
                if abs(rec - per[s]["f1"]) > REC_TOL:
                    bad.append(f"semente {s}: gravado {rec:.6f}, recalculado {per[s]['f1']:.6f}")
            checks.add("f1_gravado_confere", c.key, None if seen == 0 else not bad, "; ".join(bad))
        rows.append(row)
    return pd.DataFrame(rows), loaded


# -- Diferenças pareadas por semente --------------------------------------------
def aggregate_diffs(
    store: RunStore,
    diffs: Sequence[Diff],
    cells_by_key: dict[str, Cell],
    loaded: dict[str, dict[int, dict[str, Any]]],
    n_boot: int = BOOTSTRAP_ITERS,
    boot_seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Diferenças A − B por semente, com teste t, Holm por tabela e *bootstrap*.

    Returns:
        (diferenças, mudanças). `mudanças` tem, para as diferenças marcadas com
        `count_changes`, a contagem por semente das notícias cuja
        classificação muda de B para A, por classe e por sentido.
    """
    rows, changes = [], []
    for d in diffs:
        A, B = loaded.get(d.a, {}), loaded.get(d.b, {})
        ca, cb = cells_by_key[d.a], cells_by_key[d.b]
        common = [s for s in store.seeds if s in A and s in B]
        row: dict[str, Any] = {
            "tabela": d.table, "comparacao": d.label, "bloco": ca.group,
            "classificador": ca.model, "classificador_b": cb.model,
            "linha_a": ca.row, "linha_b": cb.row, "chave": d.key,
            "n_execucoes": len(common), "completo": len(common) == len(store.seeds),
            "noticias_pareadas": d.paired_examples,
        }
        if not common:
            rows.append(row)
            continue
        fa = {s: mr.f1_macro(A[s]["y"], A[s]["pred"]) for s in common}
        fb = {s: mr.f1_macro(B[s]["y"], B[s]["pred"]) for s in common}
        for s in store.seeds:
            row[f"dif_s{s}"] = fa[s] - fb[s] if s in fa else np.nan
        t = mr.paired_t([fa[s] - fb[s] for s in common])
        s0 = common[0]
        lo, hi = mr.bootstrap_diff_ci(
            A[s0]["y"], [A[s]["pred"] for s in common],
            B[s0]["y"], [B[s]["pred"] for s in common],
            paired_examples=d.paired_examples, n_boot=n_boot, seed=boot_seed,
        )
        row.update(
            a_media=float(np.mean(list(fa.values()))), b_media=float(np.mean(list(fb.values()))),
            dif_media=t["media"], dif_dp=t["dp"], dif_media_pontos=100.0 * t["media"],
            ic95_t_lo=t["ic_lo"], ic95_t_hi=t["ic_hi"], t=t["t"], p=t["p"], p_holm=np.nan,
            n_negativas=t["n_negativas"], n_positivas=t["n_positivas"], n_zero=t["n_zero"],
            mesmo_sinal_em_todas=bool(max(t["n_negativas"], t["n_positivas"]) == t["n"]),
            ic95_boot_lo=lo, ic95_boot_hi=hi,
        )
        if d.half_point:
            row["leitura_meio_ponto"] = mr.half_point_reading(t["media"], t["ic_lo"], t["ic_hi"])
            row["leitura_meio_ponto_bootstrap"] = mr.half_point_reading(t["media"], lo, hi)
        rows.append(row)

        if d.count_changes and d.paired_examples:
            for s in common:
                y = A[s]["y"]
                ok_a, ok_b = A[s]["pred"] == y, B[s]["pred"] == y
                changes.append({
                    "tabela": d.table, "comparacao": d.label, "classificador": ca.model,
                    "semente": s, "n_noticias": int(len(y)),
                    "n_mudam": int((A[s]["pred"] != B[s]["pred"]).sum()),
                    "acerto_para_erro_verdadeira": int((ok_b & ~ok_a & (y == 0)).sum()),
                    "acerto_para_erro_falsa": int((ok_b & ~ok_a & (y == 1)).sum()),
                    "erro_para_acerto_verdadeira": int((~ok_b & ok_a & (y == 0)).sum()),
                    "erro_para_acerto_falsa": int((~ok_b & ok_a & (y == 1)).sum()),
                })
    df = pd.DataFrame(rows)
    if "p" in df.columns:
        # Diferenças iguais em todas as execuções (classificadores sem sorteio):
        # o teste t não se aplica e a linha fica fora da correção de Holm.
        df["sem_variacao"] = (df["n_execucoes"] > 1) & (df["dif_dp"] == 0)
        df["n_holm"] = 0
        for _, idx in df.groupby("tabela").groups.items():
            pv = df.loc[idx, "p"].to_numpy(dtype=float)
            df.loc[idx, "p_holm"] = mr.holm(pv)
            df.loc[idx, "n_holm"] = int(np.isfinite(pv).sum())
    return df, pd.DataFrame(changes)


# -- McNemar em cada execução ---------------------------------------------------
def mcnemar_tables(
    store: RunStore,
    loaded: dict[str, dict[int, dict[str, Any]]],
    checks: Checks,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """McNemar com Holm nos sete classificadores, em cada execução.

    Returns:
        (por_execucao, resumo, h1). `h1` diz, por semente, quantos dos quinze
        pares entre os seis classificadores da segunda parte de H1 (todos
        menos o MLP sobre TF-IDF) diferem depois da correção de Holm.
    """
    keys = {n: f"t03.{IID_CLASSIFIER_SLUGS[n]}" for n in MCNEMAR_FAMILY}
    by_run: dict[int, dict[str, np.ndarray]] = {}
    y_ref = None
    for s in store.seeds:
        if not all(s in loaded.get(k, {}) for k in keys.values()):
            continue
        ys = [loaded[k][s]["y"] for k in keys.values()]
        if not all(_same(y, ys[0]) for y in ys) or (y_ref is not None and not _same(ys[0], y_ref)):
            checks.add("mcnemar_mesmas_noticias", f"semente {s}", False)
            continue
        y_ref = ys[0]
        by_run[s] = {n: loaded[k][s]["pred"] for n, k in keys.items()}
    checks.add("mcnemar_em_todas_as_execucoes", "tabela_04", len(by_run) == len(store.seeds),
               f"{len(by_run)} de {len(store.seeds)} execuções com os sete classificadores")
    if not by_run:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    por_execucao, resumo = mr.mcnemar_by_run(y_ref, by_run)
    six = por_execucao[(por_execucao["A"] != "TFIDF+MLP") & (por_execucao["B"] != "TFIDF+MLP")]
    h1 = six.groupby("semente", sort=False).agg(
        pares=("difere", "size"), pares_que_diferem=("difere", "sum"),
        menor_p_holm=("p_holm", "min")).reset_index()
    h1["pares_que_diferem"] = h1["pares_que_diferem"].astype(int)
    h1["previsao_confirmada"] = h1["pares_que_diferem"] == 0
    return por_execucao, resumo, h1


# -- Condição original igual em todos os scripts --------------------------------
def check_same_original(
    store: RunStore,
    groups: dict[str, list[str]],
    loaded: dict[str, dict[int, dict[str, Any]]],
    checks: Checks,
) -> pd.DataFrame:
    """Com a mesma semente, a condição original tem de dar as mesmas predições."""
    rows = []
    for gname, keys in groups.items():
        n_cmp, bad = 0, []
        for s in store.seeds:
            present = [(k, loaded[k][s]) for k in keys if s in loaded.get(k, {})]
            if len(present) < 2:
                continue
            ref_k, ref = present[0]
            for k, d in present[1:]:
                n_dif = int((d["pred"] != ref["pred"]).sum()) if len(d["pred"]) == len(ref["pred"]) else -1
                n_cmp += 1
                rows.append({
                    "grupo": gname, "semente": s, "referencia": ref_k, "celula": k,
                    "n_predicoes_diferentes": n_dif,
                    "f1_referencia": mr.f1_macro(ref["y"], ref["pred"]),
                    "f1_celula": mr.f1_macro(d["y"], d["pred"]),
                })
                if n_dif != 0:
                    bad.append(f"semente {s}: {k} difere de {ref_k} em {n_dif} notícias")
        checks.add("condicao_original_igual_entre_scripts", gname,
                   None if n_cmp == 0 else not bad, "; ".join(bad))
    return pd.DataFrame(rows)


# -- Manifestos -----------------------------------------------------------------
def _flatten_epochs(name: str, seed: int, man: dict) -> list[dict[str, Any]]:
    ep = (man.get("valores") or {}).get("epocas_rodadas") or {}
    args = man.get("argumentos") or {}

    def limit(kind: str) -> int | None:
        names = {"rede": ("epochs_deep", "epochs"), "bert": ("epochs_bert", "bert_epochs", "epochs"),
                 "plm": ("plm_epochs",)}[kind]
        return next((int(args[a]) for a in names if args.get(a) is not None), None)

    out = []

    def add(treinamento: str, parte: str, n: Any, lim: int | None) -> None:
        if n is None:
            return
        out.append({"semente": seed, "script": name, "treinamento": treinamento, "parte": parte,
                    "epocas_rodadas": int(n), "limite": lim,
                    "foi_ate_o_limite": (lim is not None and int(n) >= lim)})

    for key, val in ep.items():
        if "_plm_" in name:
            add(str(key), "modelo de linguagem", val, limit("plm"))
        elif isinstance(val, dict):
            for k2, v2 in val.items():
                add(str(key), str(k2), v2, limit("rede"))
        else:
            add(str(key), "BERTimbau", val, limit("bert"))
    return out


def check_manifests(
    store: RunStore,
    checks: Checks,
    expected: Sequence[str] = EXPECTED_MANIFESTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estado, partição, textos e código de cada execução; épocas rodadas.

    Returns:
        (manifestos, épocas): uma linha por script e semente; uma linha por
        treinamento com as épocas rodadas e o limite.
    """
    all_m = {s: store.manifests(s) for s in store.seeds}
    names = list(expected) + sorted({n for m in all_m.values() for n in m} - set(expected))
    rows, epochs, commits, dirty = [], [], set(), []
    code_hashes: dict[str, list[str]] = {}
    no_code_hash: list[str] = []
    for name in names:
        missing, not_ok, part_bad, hashes = [], [], [], {}
        for s in store.seeds:
            man = all_m[s].get(name)
            if man is None:
                missing.append(s)
                continue
            conf = man.get("conferencias") or {}
            rows.append({
                "script": name, "semente": s, "estado": man.get("estado"),
                "inicio": man.get("inicio"), "fim": man.get("fim"),
                "duracao_min": man.get("duracao_min"), "git_commit": man.get("git_commit"),
                "particao": conf.get("particao"),
                "impressoes_digitais": conf.get("impressoes_digitais"),
                "arquivos_de_codigo_alterados": len(man.get("codigo_alterado_sem_commit") or []),
                "codigo_sha256": man.get("codigo_sha256"),
            })
            if man.get("estado") != "ok":
                not_ok.append(s)
            if "particao" in conf and conf.get("particao") != "identica":
                part_bad.append(s)
            commits.add(str(man.get("git_commit")))
            ch = str(man.get("codigo_sha256") or "")
            if len(ch) == 64 and all(c in "0123456789abcdef" for c in ch):
                code_hashes.setdefault(ch, []).append(f"{name} (semente {s})")
            else:
                no_code_hash.append(f"{name} (semente {s})")
            if man.get("codigo_alterado_sem_commit"):
                dirty.append(f"{name} (semente {s})")
            hashes[s] = {k: v.get("sha256") for k, v in (man.get("textos_sha256") or {}).items()}
            epochs.extend(_flatten_epochs(name, s, man))
        det = "; ".join(x for x in (
            f"sem manifesto: {missing}" if missing else "",
            f"estado diferente de ok: {not_ok}" if not_ok else "") if x)
        checks.add("execucao_concluida", name, not missing and not not_ok, det)
        if hashes:
            checks.add("particao_identica_a_congelada", name, not part_bad,
                       f"sementes: {part_bad}" if part_bad else "")
            ref = next(iter(hashes.values()))
            dif = sorted({k for h in hashes.values() for k in set(h) | set(ref)
                          if h.get(k) != ref.get(k)})
            checks.add("textos_iguais_entre_sementes", name, not dif,
                       f"diferem: {dif}" if dif else f"{len(ref)} conjuntos de textos")
    if commits:
        # O commit muda com qualquer registro em docs/; o que tem de ser igual
        # entre as execuções é a impressão do código (utils.runs.code_fingerprint).
        det = [f"{h[:12]}: {len(v)} manifestos" for h, v in sorted(code_hashes.items())]
        if len(code_hashes) > 1:
            minor = min(code_hashes.values(), key=len)
            det.append("em menor número: " + "; ".join(minor[:6]))
        if no_code_hash:
            det.append(f"sem impressão do código: {len(no_code_hash)} ("
                       + "; ".join(no_code_hash[:6]) + ")")
        checks.add("mesmo_codigo_em_todas_as_execucoes", "manifestos",
                   len(code_hashes) == 1 and not no_code_hash, " | ".join(det))
        checks.add("codigo_sem_alteracao_fora_do_commit", "manifestos", not dirty,
                   "; ".join(dirty[:8]))
    return pd.DataFrame(rows), pd.DataFrame(epochs)


# -- Explicabilidade nas cinco execuções ----------------------------------------
def aggregate_xai(store: RunStore, checks: Checks) -> pd.DataFrame:
    """Média e desvio-padrão, entre as execuções, do Jaccard médio de cada par de métodos."""
    name = "24_xai_triangulation"
    frames = {s: f for s in store.seeds
              if (f := store.csv(store.seed_dir(s) / f"{name}_summary.csv")) is not None}
    if not frames:
        return pd.DataFrame()
    cur = store.csv(store.freeze_dir / FROZEN_RUN / f"{name}_summary.csv")
    idx = {s: f["idx"].tolist() for s in frames
           if (f := store.csv(store.seed_dir(s) / f"{name}_per_example.csv")) is not None}
    if idx:
        ref = next(iter(idx.values()))
        checks.add("mesmas_doze_noticias", name, all(v == ref for v in idx.values()),
                   f"{len(ref)} notícias em {len(idx)} execuções")
    checks.add("cinco_valores", name, len(frames) == len(store.seeds),
               f"{len(frames)} de {len(store.seeds)} execuções")
    rows = []
    for par in next(iter(frames.values()))["par"].tolist():
        vals = {}
        for s, f in frames.items():
            hit = f.loc[f["par"] == par, "jaccard_mean"]
            if len(hit) == 1:
                vals[s] = float(hit.iloc[0])
        summ = mr.summarize_runs(list(vals.values()))
        row = {"par": par, "n_execucoes": summ["n"]}
        row.update({f"jaccard_s{s}": vals.get(s, np.nan) for s in store.seeds})
        row.update(media=summ["media"], dp=summ["dp"], min=summ["min"], max=summ["max"])
        if cur is not None:
            hit = cur.loc[cur["par"] == par, "jaccard_mean"]
            row["valor_atual"] = float(hit.iloc[0]) if len(hit) == 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# -- Ensaio de continuidade: semente 42 contra os congelados --------------------
def compare_with_frozen(store: RunStore, seed: int = 42, tol: float = 1e-6) -> pd.DataFrame:
    """Compara, coluna a coluna, as predições de uma semente com as congeladas.

    Só entram os arquivos e as colunas que existem dos dois lados. Colunas de
    predição contam as notícias diferentes; colunas de probabilidade trazem a
    maior diferença absoluta.
    """
    rows = []
    frozen = store.freeze_dir / FROZEN_RUN
    for p in sorted((store.seed_dir(seed) / "predictions").glob("preds_*.csv")):
        fz = frozen / p.name
        if not fz.exists():
            continue
        a, b = _read_csv(p), _read_csv(fz)
        if len(a) != len(b):
            rows.append({"arquivo": p.name, "coluna": "(número de linhas)", "n_linhas": len(a),
                         "n_linhas_congelado": len(b), "n_diferentes": np.nan,
                         "maior_diferenca": np.nan, "igual": False})
            continue
        for col in b.columns:
            if col not in a.columns:
                continue
            va, vb = a[col], b[col]
            both_nan = (va.isna() & vb.isna()).to_numpy()
            is_float = pd.api.types.is_float_dtype(vb) and not np.all(
                np.mod(vb.dropna().to_numpy(dtype=float), 1) == 0)
            if is_float:
                dif = np.abs(pd.to_numeric(va, errors="coerce").to_numpy(dtype=float)
                             - vb.to_numpy(dtype=float))
                dif[both_nan] = 0.0
                n_dif = int(np.sum(~(dif <= tol)))
                mx = float(np.nanmax(dif)) if len(dif) else 0.0
            else:
                n_dif = int(np.sum((va.astype(str).to_numpy() != vb.astype(str).to_numpy())
                                   & ~both_nan))
                if n_dif and pd.api.types.is_numeric_dtype(va) and pd.api.types.is_numeric_dtype(vb):
                    n_dif = int(np.sum((va.to_numpy(dtype=float) != vb.to_numpy(dtype=float))
                                       & ~both_nan))
                mx = np.nan
            rows.append({"arquivo": p.name, "coluna": col, "n_linhas": len(a),
                         "n_linhas_congelado": len(b), "n_diferentes": n_dif,
                         "maior_diferenca": mx, "igual": n_dif == 0})
    return pd.DataFrame(rows)


# -- Arquivos congelados intactos -----------------------------------------------
def freeze_checksums(freeze_dir: Path | None = None,
                     skip: Sequence[str] = (FREEZE_DEST,)) -> pd.DataFrame:
    """SHA-256 de cada arquivo de `outputs/freeze/` (fora as pastas em `skip`)."""
    freeze_dir = FREEZE_DIR if freeze_dir is None else Path(freeze_dir)
    rows = []
    for p in sorted(freeze_dir.rglob("*")):
        rel = p.relative_to(freeze_dir)
        if not p.is_file() or rel.parts[0] in skip:
            continue
        rows.append({"arquivo": rel.as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    return pd.DataFrame(rows, columns=["arquivo", "bytes", "sha256"])


def compare_checksums(before: pd.DataFrame, now: pd.DataFrame) -> pd.DataFrame:
    """Arquivos alterados, removidos ou novos entre duas listas de SHA-256."""
    m = before.merge(now, on="arquivo", how="outer", suffixes=("_antes", "_agora"))
    estado = np.where(m["sha256_antes"].isna(), "novo",
                      np.where(m["sha256_agora"].isna(), "removido",
                               np.where(m["sha256_antes"] != m["sha256_agora"], "alterado", "igual")))
    m["estado"] = estado
    return m[m["estado"] != "igual"][["arquivo", "estado", "sha256_antes", "sha256_agora"]]


def freeze_runs(root: Path, dest: Path, info: dict[str, Any]) -> pd.DataFrame:
    """Copia as pastas das execuções e a agregação para a pasta congelada.

    Recusa se o destino já existir: nada congelado é sobrescrito.
    """
    root, dest = Path(root), Path(dest)
    if dest.exists():
        raise FileExistsError(f"{dest} já existe; a cópia congelada não é sobrescrita")
    shutil.copytree(root, dest)
    rows = [{"arquivo": p.relative_to(dest).as_posix(), "bytes": p.stat().st_size,
             "sha256": sha256_file(p)} for p in sorted(dest.rglob("*")) if p.is_file()]
    sums = pd.DataFrame(rows)
    sums.to_csv(dest / "SHA256.csv", index=False)
    (dest / "manifesto_congelamento.json").write_text(
        json.dumps({**info, "congelado_em": datetime.now().isoformat(timespec="seconds"),
                    "origem": str(root), "n_arquivos": int(len(sums))},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return sums


# -- Execução completa ----------------------------------------------------------
def aggregate_all(
    store: RunStore,
    n_boot: int = BOOTSTRAP_ITERS,
    boot_seed: int = SEED,
    expected_manifests: Sequence[str] = EXPECTED_MANIFESTS,
    freeze_baseline: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Roda toda a agregação. Devolve um dicionário de tabelas e as conferências.

    Args:
        freeze_baseline: SHA-256 dos arquivos congelados gravado antes das
            execuções (`freeze_checksums`). Se dado, confere que nenhum
            arquivo congelado mudou.
    """
    cells, diffs, groups = build_registry()
    by_key = {c.key: c for c in cells}
    checks = Checks()
    cell_tab, loaded = aggregate_cells(store, cells, checks, n_boot, boot_seed)
    diff_tab, changes = aggregate_diffs(store, diffs, by_key, loaded, n_boot, boot_seed)
    mc_run, mc_sum, mc_h1 = mcnemar_tables(store, loaded, checks)
    same = check_same_original(store, groups, loaded, checks)
    manifests, epochs = check_manifests(store, checks, expected_manifests)
    xai = aggregate_xai(store, checks)
    frozen42 = compare_with_frozen(store, 42) if 42 in store.seeds else pd.DataFrame()
    cv = store.csv(store.root / "validacao_cruzada" / "35_cv_main_classifiers.csv")
    cv_man = store.root / "validacao_cruzada" / "manifest_35_cv_main_classifiers.json"
    if cv_man.exists():
        m = json.loads(cv_man.read_text(encoding="utf-8"))
        checks.add("execucao_concluida", "35_cv_main_classifiers", m.get("estado") == "ok",
                   f"estado: {m.get('estado')}")
        ref = set(manifests["codigo_sha256"].dropna()) if "codigo_sha256" in manifests else set()
        if ref:
            checks.add("mesmo_codigo_em_todas_as_execucoes", "35_cv_main_classifiers",
                       len(ref) == 1 and m.get("codigo_sha256") in ref,
                       str(m.get("codigo_sha256"))[:12])
    if cv is not None:
        folds = cv[cv["fold"].astype(str).str.isdigit()]
        for col in ("f1_tfidf_logreg", "f1_bert_ft"):
            n = int(folds[col].notna().sum()) if col in folds.columns else 0
            checks.add("cinco_valores", f"tabela_20.{col}", n == len(folds) and n > 0,
                       f"{n} de {len(folds)} divisões")
    frozen_changes = pd.DataFrame()
    if freeze_baseline is not None:
        frozen_changes = compare_checksums(freeze_baseline, freeze_checksums(store.freeze_dir))
        checks.add("congelados_intactos", "outputs/freeze", len(frozen_changes) == 0,
                   "; ".join(f"{r['arquivo']} ({r['estado']})"
                             for _, r in frozen_changes.head(8).iterrows()))
    return {
        "congelados_alterados": frozen_changes,
        "celulas": cell_tab, "diferencas": diff_tab, "mudancas": changes,
        "mcnemar_por_execucao": mc_run, "mcnemar_resumo": mc_sum, "mcnemar_h1": mc_h1,
        "condicao_original": same, "manifestos": manifests, "epocas": epochs,
        "explicabilidade": xai, "semente42_vs_congelado": frozen42,
        "validacao_cruzada": cv if cv is not None else pd.DataFrame(),
        "conferencias": checks.frame(), "n_falhas": checks.n_failed,
        "sementes": list(store.seeds), "n_boot": int(n_boot),
    }


def write_tables(res: dict[str, Any], out_dir: Path) -> list[Path]:
    """Grava as tabelas agregadas: uma por tabela do PDF, mais as de conferência."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def _save(df: pd.DataFrame, name: str) -> None:
        if df is None or len(df) == 0:
            return
        p = out_dir / f"{name}.csv"
        df.to_csv(p, index=False)
        written.append(p)

    cells, diffs = res["celulas"], res["diferencas"]
    for tab in sorted(set(cells["tabela"])):
        _save(cells[cells["tabela"] == tab].dropna(axis=1, how="all"), f"{tab}_valores")
    if len(diffs):
        for tab in sorted(set(diffs["tabela"])):
            _save(diffs[diffs["tabela"] == tab].dropna(axis=1, how="all"), f"{tab}_diferencas")
    ood = cells[(cells["tabela"] == "tabela_05") & (cells["linha"] == "no outro corpus")]
    base = ["bloco", "classificador", "n_execucoes"]
    _save(ood[[c for c in ood.columns if c in base or c.startswith(("revocacao_", "precisao_"))]],
          "tabela_06_por_classe")
    _save(ood[[c for c in ood.columns if c in base or c.startswith(("ece_", "brier_", "conf_"))]],
          "tabela_07_calibracao")
    _save(res["mudancas"], "noticias_que_mudam_de_classificacao")
    _save(res["mcnemar_por_execucao"], "tabela_04_mcnemar_por_execucao")
    _save(res["mcnemar_resumo"], "tabela_04_mcnemar_resumo")
    _save(res["mcnemar_h1"], "tabela_04_mcnemar_h1_por_execucao")
    _save(res["explicabilidade"], "tabela_16_explicabilidade_cinco_execucoes")
    _save(res["validacao_cruzada"], "tabela_20_validacao_cruzada")
    _save(res["condicao_original"], "conferencia_condicao_original")
    _save(res["manifestos"], "conferencia_manifestos")
    _save(res["epocas"], "epocas_rodadas")
    _save(res["semente42_vs_congelado"], "semente42_vs_congelado")
    _save(res.get("congelados_alterados"), "congelados_alterados")
    _save(res["conferencias"], "conferencias")
    return written


# -- Relatório para a atualização do texto --------------------------------------
def _num(v: Any, nd: int = 4, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
        return ".."
    s = f"{float(v):+.{nd}f}" if signed else f"{float(v):.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def _pval(v: Any) -> str:
    if v is None or pd.isna(v):
        return ".."
    return "< 0,001" if float(v) < 0.001 else f"{float(v):.3f}".replace(".", ",")


def _points(v: Any) -> str:
    """Diferença de F1 em pontos (100 × F1), com sinal e duas casas."""
    return _num(100.0 * float(v) if pd.notna(v) else np.nan, 2, signed=True)


def _md(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _cells_md(df: pd.DataFrame, seeds: Sequence[int], with_cal: bool = False) -> str:
    head = ["Bloco", "Linha", "Classificador", "Atual", "Média", "DP", "IC 95%",
            *[f"s{s}" for s in seeds]]
    if with_cal:
        head += ["ECE", "Brier"]
    rows = []
    for _, r in df.iterrows():
        same = r.get("identico_entre_sementes") is True or r.get("identico_entre_sementes") == 1
        many = (r.get("n_execucoes") or 0) > 1
        if same and r.get("sem_sorteio"):
            dp = "valor único"
        elif same and many:
            dp = "predições iguais"
        else:
            dp = _num(r.get("f1_dp"))
        row = [r["bloco"] or "", r["linha"], r["classificador"], _num(r.get("valor_atual")),
               _num(r.get("f1_media")), dp,
               f"[{_num(r.get('ic95_lo'))}; {_num(r.get('ic95_hi'))}]",
               *[_num(r.get(f"f1_s{s}")) for s in seeds]]
        if with_cal:
            row += [_num(r.get("ece_media"), 3), _num(r.get("brier_media"), 3)]
        rows.append(row)
    return _md(head, rows)


def _diffs_md(df: pd.DataFrame, seeds: Sequence[int]) -> str:
    has_read = "leitura_meio_ponto" in df.columns and df["leitura_meio_ponto"].notna().any()
    head = ["Bloco", "Comparação", "Classificador", "Dif. média (pontos)", "DP (pontos)",
            "IC 95% t (pontos)", "p", "p (Holm)", "Sinais (−/+/0)",
            *[f"s{s}" for s in seeds]]
    if has_read:
        head += ["Leitura (IC t)", "Leitura (IC bootstrap)"]
    rows = []
    for _, r in df.iterrows():
        if not r.get("n_execucoes"):
            rows.append([r["bloco"] or "", r["comparacao"], r["classificador"]] + [".."] * (len(head) - 3))
            continue
        pt = _points
        cls =r["classificador"] if r["classificador"] == r["classificador_b"] else (
            f"{r['classificador']} − {r['classificador_b']}")
        row = [r["bloco"] or "", r["comparacao"], cls, pt(r["dif_media"]),
               _num(100.0 * r["dif_dp"] if pd.notna(r["dif_dp"]) else np.nan, 2),
               f"[{pt(r['ic95_t_lo'])}; {pt(r['ic95_t_hi'])}]",
               "sem variação" if r.get("sem_variacao") is True or r.get("sem_variacao") == 1
               else _pval(r["p"]), _pval(r["p_holm"]),
               f"{int(r['n_negativas'])}/{int(r['n_positivas'])}/{int(r['n_zero'])}",
               *[pt(r.get(f"dif_s{s}")) for s in seeds]]
        if has_read:
            row += [r.get("leitura_meio_ponto") or "", r.get("leitura_meio_ponto_bootstrap") or ""]
        rows.append(row)
    return _md(head, rows)


def build_text_report(res: dict[str, Any], root_label: str, code_info: dict[str, Any] | None = None) -> str:
    """Texto em Markdown com o valor atual e o valor novo de cada tabela do PDF."""
    seeds = res["sementes"]
    cells, diffs, conf = res["celulas"], res["diferencas"], res["conferencias"]
    L: list[str] = [
        "# Resultados das cinco execuções, para a atualização do texto",
        "",
        "Arquivo gerado por `scripts/34_aggregate_five_runs.py`. Não editar à mão: "
        "rodar o script de novo.",
        "",
        f"- Gerado em: {datetime.now().isoformat(timespec='minutes')}",
        f"- Pasta das execuções: `{root_label}`",
        f"- Sementes de treinamento: {', '.join(str(s) for s in seeds)}",
        f"- Reamostragens do *bootstrap*: {res['n_boot']}",
    ]
    for k, v in (code_info or {}).items():
        L.append(f"- {k}: {v}")
    n_ok = int((conf["resultado"] == "ok").sum())
    n_sd = int((conf["resultado"] == "sem_dados").sum())
    L += ["", "## Conferências", "",
          f"{n_ok} conferências passaram, {res['n_falhas']} falharam e {n_sd} ficaram sem dados."]
    failed = conf[conf["resultado"] == "FALHOU"]
    if len(failed):
        L += ["", _md(["Conferência", "Alvo", "Detalhe"],
                      [[r["conferencia"], r["alvo"], r["detalhe"]] for _, r in failed.iterrows()])]
    L += ["",
          "Convenções: F1 macro com quatro casas; diferenças em pontos (100 × F1); DP é o "
          "desvio-padrão amostral entre as execuções; o IC 95% de cada valor vem do *bootstrap* "
          "no conjunto de teste (cada reamostragem tira a média das execuções); o IC 95% de cada "
          "diferença vem da distribuição t sobre as diferenças por semente; p é o do teste t "
          "pareado bilateral, com Holm dentro de cada tabela. Quando as diferenças são iguais em "
          "todas as execuções (classificadores sem sorteio no treinamento), a coluna p traz "
          "\"sem variação\": o teste t não se aplica, a linha fica fora da correção de Holm e "
          "vale o intervalo por *bootstrap* da tabela de diferenças. \"Atual\" é o valor hoje no texto "
          "(arquivos congelados de setembro de 2026)."]

    for tab in sorted(TABLE_TITLES):
        c = cells[cells["tabela"] == tab]
        d = diffs[diffs["tabela"] == tab] if len(diffs) else diffs
        extra: list[str] = []
        if tab == "tabela_04" and len(res["mcnemar_resumo"]):
            ms = res["mcnemar_resumo"]
            extra += ["Pares e número de execuções em que diferem (p de Holm < 0,05):", "",
                      _md(["A", "B", "Execuções", "Em que difere", "p (Holm) mínimo",
                           "p (Holm) máximo", "Só A acerta (média)", "Só B acerta (média)"],
                          [[r["A"], r["B"], int(r["execucoes"]), int(r["execucoes_em_que_difere"]),
                            _pval(r["p_holm_min"]), _pval(r["p_holm_max"]),
                            _num(r["so_A_acerta_media"], 1), _num(r["so_B_acerta_media"], 1)]
                           for _, r in ms.iterrows()]), ""]
            h1 = res["mcnemar_h1"]
            extra += ["Segunda parte de H1 (quinze pares entre as três redes, os dois "
                      "*ensembles* de média simples e o BERTimbau ajustado), por execução:", "",
                      _md(["Semente", "Pares que diferem", "Menor p (Holm)", "Previsão confirmada"],
                          [[int(r["semente"]), int(r["pares_que_diferem"]), _pval(r["menor_p_holm"]),
                            "sim" if r["previsao_confirmada"] else "não"] for _, r in h1.iterrows()]),
                      "", f"Previsão confirmada em {int(h1['previsao_confirmada'].sum())} de "
                      f"{len(h1)} execuções.", ""]
        if tab in ("tabela_06", "tabela_07"):
            ood = cells[(cells["tabela"] == "tabela_05") & (cells["linha"] == "no outro corpus")]
            if tab == "tabela_06":
                cols = [("revocacao_verdadeira", "Revocação da classe verdadeira"),
                        ("revocacao_falsa", "Revocação da classe falsa"),
                        ("precisao_falsa", "Precisão da classe falsa")]
            else:
                cols = [("ece", "ECE"), ("conf", "Confiança média"),
                        ("conf_erros", "Confiança média nas predições incorretas")]
            if ood["n_execucoes"].sum() > 0:
                extra += [_md(["Sentido", "Classificador", *[f"{h} (média ± DP)" for _, h in cols]],
                              [[r["bloco"], r["classificador"],
                                *[f"{_num(r.get(f'{k}_media'), 3)} ± {_num(r.get(f'{k}_dp'), 3)}"
                                  for k, _ in cols]] for _, r in ood.iterrows()]), ""]
        if tab == "tabela_16" and len(res["explicabilidade"]):
            x = res["explicabilidade"]
            extra += [_md(["Par de métodos", "Atual", "Média", "DP", *[f"s{s}" for s in seeds]],
                          [[r["par"], _num(r.get("valor_atual"), 2), _num(r["media"], 2),
                            _num(r["dp"], 2), *[_num(r.get(f"jaccard_s{s}"), 2) for s in seeds]]
                           for _, r in x.iterrows()]), ""]
        if tab == "tabela_20" and len(res["validacao_cruzada"]):
            cv = res["validacao_cruzada"]
            extra += [_md(list(cv.columns),
                          [[_num(v) if isinstance(v, (float, np.floating)) else v for v in r]
                           for r in cv.itertuples(index=False)]), ""]
        if not len(c) and not len(d) and not extra:
            continue
        L += ["", f"## {TABLE_TITLES[tab]}", ""]
        if len(c):
            L += [_cells_md(c, seeds, with_cal=(tab == "tabela_03")), ""]
        if len(d):
            L += [_diffs_md(d, seeds), ""]
        L += extra

    ch = res["mudancas"]
    if len(ch):
        g = ch.groupby(["tabela", "comparacao", "classificador"], sort=False)
        num = [c for c in ch.columns if c.startswith(("n_mudam", "acerto_", "erro_"))]
        m = g[num].mean().reset_index()
        L += ["", "## Notícias que mudam de classificação (média das execuções)", "",
              _md(["Tabela", "Comparação", "Classificador", "Mudam", "Acerto → erro (verdadeiras)",
                   "Acerto → erro (falsas)", "Erro → acerto (verdadeiras)", "Erro → acerto (falsas)"],
                  [[r["tabela"], r["comparacao"], r["classificador"], *[_num(r[c], 1) for c in num]]
                   for _, r in m.iterrows()]),
              "", "Os valores por semente estão em `noticias_que_mudam_de_classificacao.csv`."]

    ep = res["epocas"]
    if len(ep):
        lim = ep[ep["foi_ate_o_limite"]]
        L += ["", "## Treinamentos que foram até o limite de épocas", "",
              f"{len(lim)} de {len(ep)} treinamentos registrados."]
        if len(lim):
            g = lim.groupby(["script", "treinamento", "parte"], sort=False)["semente"].apply(
                lambda s: ", ".join(str(v) for v in s)).reset_index()
            L += ["", _md(["Script", "Treinamento", "Parte", "Sementes"],
                          [list(r) for r in g.itertuples(index=False)])]

    fz = res["semente42_vs_congelado"]
    if len(fz):
        n_eq = int(fz["igual"].sum())
        L += ["", "## Semente 42 contra os arquivos congelados de setembro", "",
              f"{n_eq} de {len(fz)} colunas comparadas são idênticas."]
        dif = fz[~fz["igual"]]
        if len(dif):
            L += ["", _md(["Arquivo", "Coluna", "Linhas", "Diferentes", "Maior diferença"],
                          [[r["arquivo"], r["coluna"], int(r["n_linhas"]),
                            ".." if pd.isna(r["n_diferentes"]) else int(r["n_diferentes"]),
                            _num(r["maior_diferenca"], 6)] for _, r in dif.iterrows()])]
    return "\n".join(L) + "\n"


STEP_DONE_ABORTED = "concluída, processo abortado ao fechar"


def _step_result(resultado, codigo, estados: Sequence[str]) -> str:
    """Resultado de uma etapa da cadeia, lido junto com os manifestos dela.

    O manifesto só passa a "ok" no fim do script, depois de tabelas e predições
    gravadas. Uma etapa com todos os manifestos "ok" e código de saída diferente
    de zero terminou o trabalho e teve o processo abortado no encerramento (caso
    conhecido no Windows com CUDA): não é falha. Vale também para linhas antigas
    de `cadeia.csv`, em que a cadeia ainda marcava essas etapas como "falhou".
    """
    res = "" if pd.isna(resultado) else str(resultado)
    code = pd.to_numeric(codigo, errors="coerce")
    done = bool(estados) and all(e == "ok" for e in estados)
    if done and pd.notna(code) and int(code) != 0:
        return STEP_DONE_ABORTED
    if res == "ok_aborto_ao_fechar":
        return STEP_DONE_ABORTED if done else "falhou"
    return res


def build_run_log(chain: pd.DataFrame, root: Path, root_label: str) -> str:
    """Registro das execuções em Markdown, a partir da cadeia e dos manifestos.

    Args:
        chain: linhas de `cadeia.csv` (uma por etapa rodada pela cadeia).
        root: pasta-raiz das execuções, onde estão os manifestos.
    """
    root = Path(root)
    rows, results = [], []
    for _, r in chain.iterrows():
        estado, particao, textos, commit = [], [], [], []
        rels = str(r.get("manifestos")) if pd.notna(r.get("manifestos")) else ""
        for rel in (x.strip() for x in rels.split(";")):
            if not rel:
                continue
            p = root / rel
            if not p.exists():
                estado.append("sem manifesto")
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            conf = m.get("conferencias") or {}
            estado.append(str(m.get("estado")))
            if "particao" in conf:
                particao.append(str(conf["particao"]))
            textos.append(str(len(m.get("textos_sha256") or {})))
            commit.append(str(m.get("git_commit"))[:10])
        uniq = lambda v: ", ".join(dict.fromkeys(v)) if v else ""  # noqa: E731
        res = _step_result(r.get("resultado", ""), r.get("codigo_de_saida"), estado)
        results.append(res)
        rows.append([
            str(r.get("inicio", "")).replace("T", " "), r.get("etapa", ""),
            Path(str(r.get("script", "")).replace("\\", "/")).name, r.get("semente", ""),
            _num(r.get("duracao_min"), 1), r.get("codigo_de_saida", ""), res,
            uniq(estado), uniq(particao), uniq(textos), uniq(commit),
        ])
    n_fail = sum(1 for x in results if x not in ("ok", STEP_DONE_ABORTED))
    n_abort = sum(1 for x in results if x == STEP_DONE_ABORTED)
    total = float(pd.to_numeric(chain["duracao_min"], errors="coerce").sum()) if len(chain) else 0.0
    L = [
        "# Registro das execuções",
        "",
        "Arquivo gerado por `scripts/34_aggregate_five_runs.py --run-log-only`, a partir de "
        "`cadeia.csv` e dos manifestos de cada execução. Não editar à mão.",
        "",
        f"- Atualizado em: {datetime.now().isoformat(timespec='minutes')}",
        f"- Pasta das execuções: `{root_label}`",
        f"- Etapas rodadas: {len(chain)} (com falha: {n_fail}; concluídas com o processo "
        f"abortado ao fechar: {n_abort}); tempo somado: {_num(total / 60.0, 1)} h",
        "",
        "Cada linha é uma etapa rodada pela cadeia (as etapas puladas por já estarem "
        "concluídas não geram linha). \"Partição\" é a comparação com a partição congelada; "
        "\"Textos\" é o número de conjuntos de textos com SHA-256 no manifesto.",
        "",
        f"O resultado \"{STEP_DONE_ABORTED}\" indica uma etapa cujo manifesto está \"ok\" "
        "(o script gravou tabelas, predições e manifesto e devolveu o código 0) e cujo "
        "processo o Windows encerrou depois disso com código diferente de zero, na "
        "liberação da placa de vídeo. Os arquivos dessas etapas estão completos e elas "
        "não contam como falha.",
        "",
        _md(["Início", "Bloco", "Script", "Semente", "Duração (min)", "Código de saída",
             "Resultado", "Manifesto", "Partição", "Textos", "Commit"], rows),
    ]
    return "\n".join(L) + "\n"


__all__ = [
    "build_run_log",
    "FREEZE_DIR", "FROZEN_RUN", "FREEZE_DEST", "MAIN3", "TABLE_TITLES", "EXPECTED_MANIFESTS",
    "Ref", "Cell", "Diff", "RunStore", "Checks",
    "build_registry", "cell_metrics", "aggregate_cells", "aggregate_diffs", "mcnemar_tables",
    "check_same_original", "check_manifests", "aggregate_xai", "compare_with_frozen",
    "freeze_checksums", "compare_checksums", "freeze_runs",
    "aggregate_all", "write_tables", "build_text_report",
]
