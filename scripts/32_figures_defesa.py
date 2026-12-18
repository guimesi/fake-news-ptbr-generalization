"""Etapa 32 — Figuras da versão de defesa a partir dos CSVs versionados.

Gera, em `outputs/figures/defesa/` (e cópia em `outputs/freeze/banca_2026-09/figuras/`):

  fig_1_1_publicacoes.png      publicações por ano (OpenAlex, título e resumo) [Figura 3.1]
  fig_2_1_representacoes.png   esquema: vetor esparso × matriz contextual do mesmo texto [Figura 2.1]
  fig_4_1_fluxograma.png       lógica do método (pergunta central, corpora, três eixos: faz / mede / responde) [Figura 4.1]
  fig_4_3_configuracoes.png    os três classificadores principais lado a lado (entrada, representação, classificador, saída) [Figura 4.3]
  fig_4_2_classe_ano.png       notícias por ano e classe (Abstrativa) [Figura 4.2]
  fig_5_1_matrizes_ood.png     matrizes de confusão no outro corpus (as seis avaliações da Tabela 5.3, média das
                               cinco execuções) [Figura 5.1]
  fig_5_2_controles.png        diferenças médias de F1 macro nos seis experimentos de remoção, em pontos, com o
                               intervalo de confiança de 95% (Tabelas 5.6 a 5.9, 5.16 e 5.17) [Figura 5.2]
  fig_5_3_xai_celulas.png      concordância entre métodos por célula (Tabela 5.14) [não usada no texto]
  fig_5_4_exemplos_mascara.png duas notícias que mudam de classificação com o mascaramento das pistas temporais [Figura 5.3]

Convenções: paleta categórica em ordem fixa (regressão logística azul, ensemble
laranja, BERTimbau verde-água), um eixo por gráfico, rótulos diretos, marcadores
e tracejados distintos para impressão em tons de cinza, 300 dpi. CPU-only; lê
só arquivos congelados (nenhum dataset, nenhum treinamento). Os textos dentro das
imagens seguem o vocabulário dos capítulos da versão de defesa; palavras
estrangeiras em itálico pela função `it`.

A figura das matrizes de confusão e a das diferenças nos experimentos de remoção
leem as cinco execuções por semente (`outputs/freeze/cinco_execucoes_2026-12/`,
`..._complementos/` e `..._grupo3/`); as demais ainda leem
`outputs/freeze/banca_2026-09/`.

Uso:
    python scripts/32_figures_defesa.py                      # todas as figuras
    python scripts/32_figures_defesa.py --only matrizes_ood  # só uma (nome da função sem "fig_")
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FRZ = ROOT / "outputs" / "freeze" / "banca_2026-09"
FRZ_MET = ROOT / "outputs" / "freeze" / "metrics"
FRZ5 = ROOT / "outputs" / "freeze" / "cinco_execucoes_2026-12"                               # cinco execuções por semente
FRZ5_COMPL = ROOT / "outputs" / "freeze" / "cinco_execucoes_2026-12_complementos" / "complementos"
FRZ5_G3 = ROOT / "outputs" / "freeze" / "cinco_execucoes_2026-12_grupo3" / "agregado"                # remoção conjunta e comprimento igualado
SEMENTES = (42, 7, 2024, 123, 999)
MET = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "figures" / "defesa"
OUT.mkdir(parents=True, exist_ok=True)

C = {"base": "#2a78d6", "ens": "#eb6834", "bert": "#1baf7a", "ink": "#0b0b0b", "ink2": "#52514e",
     "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb", "shade": "#f0efec"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def it(s: str, bold: bool = False) -> str:
    """Palavra estrangeira em itálico dentro de um texto (mathtext, mesma fonte DejaVu Sans)."""
    return (r"$\mathbfit{" if bold else r"$\mathit{") + s.replace(" ", r"\ ") + "}$"


CFG = [("Regressão logística", C["base"], "o", "-"), (it("Ensemble") + " CNN+LSTM", C["ens"], "s", "--"),
       ("BERTimbau ajustado", C["bert"], "^", "-.")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": C["axis"],
                     "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "grid.color": C["grid"], "grid.linewidth": 0.6})


def _path(name: str) -> Path:
    """Arquivo de origem: `outputs/freeze/banca_2026-09`, depois `outputs/freeze/metrics`, depois `outputs/metrics`."""
    for base in (FRZ, FRZ_MET, MET):
        if (base / name).exists():
            return base / name
    raise FileNotFoundError(name)


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(_path(name))


SALVAS: list[str] = []   # figuras geradas nesta execução (só elas vão para a cópia congelada)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    SALVAS.append(name)
    print("figura:", name)


# 1.1 ---------------------------------------------------------------------
def fig_publicacoes():
    df = _read("publicacoes_por_ano.csv")
    df = df[(df["base"] == "openalex") & (df["ano"] >= 2017)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for qname, col, mk, ls, label in (("estrita", C["base"], "o", "-", "consulta estrita (“" + it("fake news") + "” e “" + it("portuguese") + "”)"),
                                     ("ampla", C["ens"], "s", "--", "consulta ampla (+ “" + it("brazil") + "”, “" + it("brazilian") + "”)")):
        g = df[df["consulta"] == qname].sort_values("ano")
        ax.plot(g["ano"], g["n"], color=col, marker=mk, ls=ls, lw=2, ms=6, label=label, clip_on=False)
        ax.annotate(f"{int(g['n'].iloc[-1])}", (g["ano"].iloc[-1], g["n"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=C["ink2"], fontsize=8)
    yr = df["ano"].max()
    ax.axvspan(yr - 0.5, yr + 0.5, color=C["shade"], zorder=0)
    ax.text(yr, ax.get_ylim()[1] * 0.97, "parcial", ha="center", va="top", fontsize=7, color=C["muted"])
    ax.set_xlabel("ano de publicação"); ax.set_ylabel("publicações")
    ax.set_xticks(range(2017, yr + 1)); ax.grid(axis="y"); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig_1_1_publicacoes.png")


# 2.1 ---------------------------------------------------------------------
def fig_representacoes():
    tokens = ["circula", "redes", "sociais", "mensagem", "diz", "lula", "autorizado", "dar", "entrevista", "dia", "sábado"]
    rng = np.random.default_rng(7)
    # Largura próxima da impressa (16 cm, 6,3 pol): as letras saem no PDF quase no tamanho em que são desenhadas.
    # Sem textos que repetem a legenda (as onze dimensões) ou o parágrafo anterior à figura.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.55), gridspec_kw={"width_ratios": [1.1, 1]})
    # esquerda: vetor esparso
    V = 60; vals = np.zeros(V); pos = rng.choice(V, size=len(tokens), replace=False)
    rng_pos = np.random.default_rng(7)
    while np.diff(np.sort(pos)).min() < 4:  # distância mínima entre as barras, para os rótulos não se sobreporem
        pos = rng_pos.choice(V, size=len(tokens), replace=False)
    w = rng.uniform(0.15, 0.9, size=len(tokens)); vals[pos] = w
    ax1.bar(range(V), vals, width=0.85, color=[C["base"] if v > 0 else C["grid"] for v in vals], edgecolor="none")
    for p_, t, ww in zip(pos, tokens, w):
        ax1.text(p_, ww + 0.04, t, rotation=90, ha="center", va="bottom", fontsize=7.6, color=C["ink"])
    ax1.set_ylim(0, 1.55); ax1.set_yticks([]); ax1.set_xticks([0, V - 1])
    ax1.set_xticklabels(["dimensão 1", "… 30.000"], fontsize=7.6)
    ax1.set_title("Representação esparsa (TF-IDF)\num vetor por texto,\ncom um peso por termo", fontsize=8.4, color=C["ink"])
    # direita: matriz contextual
    D = 24; M = rng.normal(0, 1, size=(len(tokens), D))
    M[1, :] = M[1, :] * 0.6 + np.linspace(-1, 1, D)  # "redes" com padrão próprio
    ax2.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ), aspect="auto")
    ax2.set_yticks(range(len(tokens))); ax2.set_yticklabels(tokens, fontsize=7.6)
    ax2.set_xticks([0, D - 1]); ax2.set_xticklabels(["dimensão 1", "… 768"], fontsize=7.6)
    ax2.set_title("Representação contextual (BERTimbau)\num vetor por " + it("token") + ", que depende\ndas demais palavras do texto",
                  fontsize=8.4, color=C["ink"])
    ax2.add_patch(matplotlib.patches.Rectangle((-0.5, 0.5), D, 1, fill=False, ec=C["ink"], lw=1.1))  # linha de "redes"
    ax2.text(D / 2 - 0.5, len(tokens) + 1.6, "linha destacada: “redes” em “redes sociais” recebe\num vetor diferente do que receberia em um\n"
             "texto sobre redes de saúde", ha="center", va="top", fontsize=7.6, color=C["ink2"], linespacing=1.25)
    for ax in (ax1, ax2):
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_2_1_representacoes.png")


# 4.1 ---------------------------------------------------------------------
def fig_fluxograma():
    """Lógica do método: pergunta, corpora e três eixos (o que faz, o que mede, o que responde)."""
    # Largura próxima da impressa (16 cm, 6,3 pol): letras de 7,8 a 8,4 pt no desenho saem com 7,2 a 7,8 pt no PDF.
    # Texto das caixas distribuído em linhas curtas, para caber na largura impressa.
    W, H = 6.85, 9.05
    # eixos ocupando a figura inteira: uma unidade de desenho = uma polegada (com as margens padrão, as caixas saíam
    # cerca de 22% mais estreitas do que o planejado, e o texto passava das bordas)
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    FS = 7.8

    def box(x, y, w, h, text, fc="white", ec=C["axis"], fs=FS, bold=False, color=None, ha="center"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
        tx = x + w / 2 if ha == "center" else x + 0.1
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color or C["ink"],
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=C["ink2"], lw=1.1))

    # pergunta
    box(0.1, 8.05, W - 0.2, 0.9,
        "Pergunta central: quanto do desempenho que classificadores de texto alcançam\nem um corpus de "
        + it("fake news", bold=True) + " em português brasileiro decorre da capacidade de\ndistinguir notícias falsas de "
        "verdadeiras, e quanto decorre de regularidades do\npróprio corpus?", fc="#f4f7fb", ec=C["base"], fs=8.2, bold=True)
    arrow(W / 2, 8.05, W / 2, 7.86)
    # corpora
    cwid = (W - 0.2 - 0.2) / 3
    corpora = ["FakeRecogna 2.0, versão Abstrativa\ncorpus principal: treinamento,\nvalidação e teste",
               "Fake.Br Corpus\ncorpus externo, com partição\nprópria no sentido inverso",
               "FakeRecogna 2.0, versão Extrativa\nmesmas notícias, com outro resumo\nna classe verdadeira (auditoria de\nsobreposição e Apêndice B)"]
    for k, t in enumerate(corpora):
        box(0.1 + k * (cwid + 0.1), 6.78, cwid, 1.05, t, fc="#fff5ef", ec=C["ens"], fs=7.6)
    ax.text(W / 2, 6.48, "deduplicação antes do particionamento · mesmo pré-processamento para todos os classificadores\n"
            "partições estratificadas 70/10/20 com semente fixa · cinco execuções, com sementes de treinamento diferentes",
            ha="center", va="center", fontsize=7.6, color=C["ink2"], linespacing=1.3)
    # colunas
    X = [(0.1, 1.1), (1.3, 2.7), (4.1, 1.35), (5.55, 1.2)]   # borda direita em W - 0,1, como as faixas
    for (x, w), t in zip(X, ("eixo", "o que faz", "o que mede", "o que responde")):
        ax.text(x + w / 2, 6.12, t, ha="center", va="center", fontsize=8.2, color=C["ink2"], fontweight="bold")
    rows = [
        (4.88, 1.08, "#f4f7fb", "Eixo 1\ndesempenho\nem distribuição",
         "treina e testa na Abstrativa, na partição\nprincipal, e compara os classificadores\nentre si",
         "F1 macro, com\ndesvio-padrão e\nintervalos de\nconfiança; teste de\nMcNemar e teste " + it("t") + "\npareado; calibração",
         "o resultado que\nserve de referência\naos outros eixos, e\nse a escolha do\nclassificador\no altera"),
        (3.38, 1.18, "#f4f7fb", "Eixo 2\ngeneralização",
         "treina em um corpus e testa no outro, nos\ndois sentidos (do FakeRecogna 2.0 para o\nFake.Br Corpus e o inverso), e compara com\n"
         "o resultado em distribuição do corpus de\ntreinamento",
         "queda de F1 macro\nem relação ao\nresultado em\ndistribuição;\ncalibração no\noutro corpus",
         "quanto do\nresultado dependia\ndo corpus de\ntreinamento"),
        (0.98, 2.08, "#f4f7fb", "Eixo 3\nmecanismos",
         "experimentos de remoção, que alteram uma\nregularidade por vez (janela temporal,\nresumo das duas classes, mascaramento das\n"
         "pistas temporais e dos nomes), mais a\nremoção conjunta e o comprimento igualado.\nNos experimentos que alteram o texto, as\n"
         "condições de sensibilidade (o classificador\ndepende da regularidade?) e de retreino\n(que resultado alcança sem ela?). Sem\n"
         "alterar o corpus, sondas de atalho,\nauditoria lexical, comparação entre três\nmétodos de explicabilidade, com o teste de\n"
         "retirada das palavras apontadas, e auditoria\nde sobreposição entre versões",
         # "log-odds" em itálico, como no texto; o hífen fica fora do mathtext, onde viraria sinal de menos
         "diferença de F1\nmacro em cada\nexperimento e\ncondição; F1 macro\ndas sondas;\n" + it("log") + "-" + it("odds")
         + "; coeficiente\nde Jaccard entre\nos métodos; queda da\nprobabilidade com a\nretirada das palavras;\n"
         "notícias repetidas\nentre as versões",
         "se os\nclassificadores\ndependem de cada\nregularidade, e que\nresultado alcançam\nquando são\ntreinados sem ela"),
    ]
    for y, h, fc, c0, c1, c2, c3 in rows:
        box(X[0][0], y, X[0][1], h, c0, fc=fc, fs=7.8, bold=True)
        box(X[1][0], y, X[1][1], h, c1, fc="white", ha="left")
        box(X[2][0], y, X[2][1], h, c2, fc="white")
        box(X[3][0], y, X[3][1], h, c3, fc=fc)
    for ytop in (4.88, 3.38):  # do eixo de cima para o de baixo
        arrow(0.65, ytop, 0.65, ytop - 0.30)
        ax.text(0.8, ytop - 0.15, "o que resta em aberto", fontsize=7.6, color=C["ink2"], va="center")
    # faixa dos classificadores
    ax.add_patch(FancyBboxPatch((0.1, 0.12), W - 0.2, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#eef8f3", ec=C["bert"], lw=1))
    ax.text(W / 2, 0.43, "os três classificadores principais, usados nos três eixos\nregressão logística sobre TF-IDF · " + it("ensemble")
            + " CNN+LSTM sobre " + it("embeddings") + " congelados · BERTimbau ajustado",
            ha="center", va="center", fontsize=7.8, color=C["ink"], linespacing=1.25)
    save(fig, "fig_4_1_fluxograma.png")


# 4.2 ---------------------------------------------------------------------
def fig_classe_ano():
    df = _read("25_class_by_year_full.csv")
    df = df[(df["versao"] == "abstrativa") & (df["particao"] == "total")].copy()
    df = df[df["ano"] != "2026"]
    order = [a for a in df["ano"] if a != "sem data"] + ["sem data"]
    df = df.set_index("ano").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); x = np.arange(len(df)); w = 0.4
    ax.bar(x - w / 2, df["N_verdadeira"], w, color=C["base"], label="verdadeira")
    ax.bar(x + w / 2, df["N_fake"], w, color=C["ens"], label="falsa", hatch="///", edgecolor="white", lw=0)
    ax.set_xticks(x); ax.set_xticklabels(["data\nnão lida" if a == "sem data" else a for a in df["ano"]], rotation=0, fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", ".")))
    ax.set_ylabel("notícias"); ax.grid(axis="y"); ax.legend(frameon=False, fontsize=8)
    ax.axvspan(x[order.index("2020")] - 0.5, x[order.index("2021")] + 0.5, color=C["shade"], zorder=0)
    ax.set_ylim(0, 11800)
    ax.text((x[order.index("2020")] + x[order.index("2021")]) / 2, 11500, "as duas classes\ncoexistem em volume", ha="center", va="top", fontsize=7.5, color=C["ink2"])
    save(fig, "fig_4_2_classe_ano.png")


# 5.1 ---------------------------------------------------------------------
def _matriz_media(nome: str) -> np.ndarray:
    """Matriz de confusão média das cinco execuções (linhas: classe real; colunas: classe prevista)."""
    return np.mean([pd.read_csv(FRZ5 / f"seed_{s}" / nome).iloc[:2, :2].to_numpy(dtype=float) for s in SEMENTES], axis=0)


def _matriz_logreg_inverso() -> np.ndarray:
    """Regressão logística treinada no Fake.Br Corpus e testada no teste principal (um valor, sem sorteio)."""
    d = pd.read_csv(FRZ5_COMPL / "36_inverse_logreg.csv")
    r = d[d["N"] == 10471].iloc[0]
    return np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=float)


def fig_matrizes_ood():
    casos = [(_matriz_media("cm_ood_tfidf_logreg_fakebr_cm.csv"), "Regressão\nlogística"),
             (_matriz_media("cm_ood_ens2_fakebr_cm.csv"), it("Ensemble") + "\nCNN+LSTM"),
             (_matriz_media("cm_ood_bertimbau_ft_fakebr_cm.csv"), "BERTimbau\najustado"),
             (_matriz_logreg_inverso(), "Regressão\nlogística"),
             (_matriz_media("cm_ood_inverse_ens2_cm.csv"), it("Ensemble") + "\nCNN+LSTM"),
             (_matriz_media("cm_ood_inverse_bert_ft_cm.csv"), "BERTimbau\najustado")]
    grupos = [("Do FakeRecogna 2.0\npara o Fake.Br Corpus", 0, 2), ("Do Fake.Br Corpus\npara o FakeRecogna 2.0", 3, 5)]
    # Largura próxima da largura impressa (16 cm, 6,3 pol): as letras saem no PDF quase no tamanho em que são desenhadas.
    # Seis painéis em uma linha, com um intervalo entre os dois sentidos; os rótulos da classe real ficam só no primeiro.
    # Cada célula traz o número médio de notícias nas cinco execuções e a porcentagem da linha.
    fig = plt.figure(figsize=(7.0, 2.3))
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.16, 1, 1, 1], wspace=0.13)
    axes = [fig.add_subplot(gs[0, k]) for k in (0, 1, 2, 4, 5, 6)]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    for k, (ax, (cm, title)) in enumerate(zip(axes, casos)):
        rowp = cm / cm.sum(1, keepdims=True)
        ax.imshow(rowp, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                # porcentagem com o arredondamento do formato (meio para o par, NBR 5891): 62,5 e 37,5 dão 62 e 38
                ax.text(j, i, f"{int(round(cm[i, j])):,}\n{100 * rowp[i, j]:.0f}%".replace(",", "."), ha="center", va="center",
                        fontsize=7.5, color="white" if rowp[i, j] > 0.55 else C["ink"], linespacing=1.25)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["verdadeira", "falsa"], fontsize=7)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["verdadeira", "falsa"] if k == 0 else ["", ""], fontsize=7, rotation=90, va="center")
        ax.tick_params(length=0, pad=3)
        ax.set_xlabel("classe prevista", fontsize=7.5); ax.set_title(title, fontsize=8.5, color=C["ink"], linespacing=1.2)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("classe real", fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.21, top=0.66)
    fig.canvas.draw()  # fixa a posição final dos painéis (proporção 1:1) antes de medir
    topo = max(ax.title.get_window_extent().transformed(fig.transFigure.inverted()).y1 for ax in axes)
    for nome, i0, i1 in grupos:  # os dois sentidos, como nas linhas de grupo da Tabela 5.3
        x0, x1 = axes[i0].get_position().x0, axes[i1].get_position().x1
        fig.add_artist(Line2D([x0, x1], [topo + 0.035, topo + 0.035], color=C["axis"], lw=0.8))
        fig.text((x0 + x1) / 2, topo + 0.06, nome, ha="center", va="bottom", fontsize=8.5, color=C["ink"], linespacing=1.2)
    save(fig, "fig_5_1_matrizes_ood.png")


# 5.2 ---------------------------------------------------------------------
_MODELOS_52 = ["TFIDF+LogReg", "Ens2 (CNN+LSTM)", "BERTimbau FT"]
_SLUG_52 = {"TFIDF+LogReg": "tfidf_logreg", "Ens2 (CNN+LSTM)": "ens2", "BERTimbau FT": "bert_ft"}


def _dif_cinco(tabela: str, comparacao: str, bloco: str | None = None) -> dict:
    """Diferença média, em pontos, e intervalo de 95% de uma comparação das cinco execuções (None sem variação)."""
    d = pd.read_csv(FRZ5 / "agregado" / f"{tabela}_diferencas.csv")
    d = d[d["comparacao"] == comparacao]
    if bloco is not None:
        d = d[d["bloco"] == bloco]
    out = {}
    for m in _MODELOS_52:
        r = d[d["classificador"] == m]
        assert len(r) == 1, (tabela, comparacao, bloco, m)
        r = r.iloc[0]
        ic = None if bool(r["sem_variacao"]) else (100 * r["ic95_t_lo"], 100 * r["ic95_t_hi"])
        out[m] = (100 * r["dif_media"], ic)
    return out


def _dif_grupo3(diferenca: str) -> dict:
    """O mesmo para a remoção conjunta e o comprimento igualado, no teste principal."""
    d = pd.read_csv(FRZ5_G3 / "37_differences.csv")
    d = d[(d["avaliacao"] == "teste principal") & (d["medida"] == "F1_macro") & (d["diferenca"] == diferenca)]
    out = {}
    for m in _MODELOS_52:
        r = d[d["classificador"] == _SLUG_52[m]]
        assert len(r) == 1, (diferenca, m)
        r = r.iloc[0]
        ic = None if r["dp"] == 0 else (100 * r["ic_lo"], 100 * r["ic_hi"])
        out[m] = (100 * r["media"], ic)
    return out


def fig_controles():
    """Figura 5.2: diferenças médias das Tabelas 5.6 a 5.9, 5.16 e 5.17, em pontos, com o intervalo de confiança de 95%."""
    sens = [("Resumo das\nduas classes", _dif_cinco("tabela_09", "sensibilidade − original")),
            ("Mascaramento das\npistas temporais", _dif_cinco("tabela_10", "sensibilidade − original")),
            ("Mascaramento\ndos nomes", _dif_cinco("tabela_11", "sensibilidade − original")),
            ("Remoção\nconjunta", _dif_grupo3("sensitivity_joint − original")),
            ("Comprimento\nigualado", _dif_grupo3("sensitivity_length − original"))]
    retr = [("Janela temporal\n(balanceada)", _dif_cinco("tabela_08", "janela − amostra de controle", "balanceada")),
            ("Resumo das\nduas classes", _dif_cinco("tabela_09", "retreino − original")),
            ("Mascaramento das\npistas temporais", _dif_cinco("tabela_10", "retreino − original")),
            ("Mascaramento\ndos nomes", _dif_cinco("tabela_11", "retreino − original")),
            ("Remoção\nconjunta", _dif_grupo3("retrain_joint − original")),
            ("Comprimento\nigualado", _dif_grupo3("retrain_length − original"))]
    # título da linha de painéis, itens, limites do eixo, marcas do eixo e distância entre o rótulo e a barra
    linhas = [("Condição de sensibilidade", sens, (-19.8, 1.6), [-15, -10, -5, 0], 0.45),
              ("Condição de retreino e janela temporal", retr, (-4.35, 0.95), [-3, -2, -1, 0], 0.10)]

    def fmt(v):
        s = f"{v:+.2f}"
        if s in ("+0.00", "-0.00"):
            s = "0.00"
        return s.replace(".", ",").replace("-", "−")

    # Largura próxima da largura impressa (16 cm, 6,3 pol). Uma linha de painéis por condição, cada uma com a sua
    # escala (as diferenças da sensibilidade chegam a 13 pontos e as do retreino ficam abaixo de 3), e uma coluna
    # por classificador. Barra: média das cinco execuções; traço: intervalo de confiança de 95% (a regressão
    # logística dá o mesmo resultado nas cinco execuções e não tem traço); faixa: diferenças de até meio ponto.
    # O valor de cada barra fica à esquerda dela e do traço.
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.0), sharey="row", sharex="row",
                             gridspec_kw={"height_ratios": [5, 6], "hspace": 0.42, "wspace": 0.07})
    h = 0.56
    for i, (_titulo, itens, xlim, ticks, folga) in enumerate(linhas):
        nomes = [n for n, _ in itens]
        for j, (m, (nome, col, _mk, _ls)) in enumerate(zip(_MODELOS_52, CFG)):
            ax = axes[i, j]
            ax.axvspan(-0.5, 0.5, color=C["shade"], lw=0, zorder=0)
            ax.axvline(0, color=C["axis"], lw=0.8, zorder=1)
            linha = []
            for yi, (_n, vals) in enumerate(itens):
                v, ic = vals[m]
                linha.append(fmt(v) + ("" if ic is None else f" [{fmt(ic[0])}; {fmt(ic[1])}]"))
                ax.barh(yi, v, h, color=col, zorder=2)
                esq = min(v, 0.0)
                if ic is not None:
                    ax.plot(ic, [yi, yi], color=C["ink"], lw=0.9, solid_capstyle="butt", zorder=3)
                    for x in ic:
                        ax.plot([x, x], [yi - 0.13, yi + 0.13], color=C["ink"], lw=0.9, zorder=3)
                    esq = min(esq, ic[0])
                ax.text(esq - folga, yi, fmt(v), ha="right", va="center", fontsize=7.5, color=C["ink2"], zorder=4)
            print("  ", _titulo, "|", m, "|", "; ".join(linha))
            ax.set_xlim(*xlim); ax.set_xticks(ticks)
            ax.grid(axis="x"); ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=8); ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace("-", "−")))
            if i == 0:
                ax.set_title(nome, fontsize=9, color=C["ink"], pad=16)
        axes[i, 0].set_yticks(range(len(nomes)))
        axes[i, 0].set_yticklabels(nomes, fontsize=8, color=C["ink"], linespacing=1.2)
        axes[i, 0].set_ylim(len(nomes) - 0.45, -0.55)
        axes[i, 1].set_xlabel("diferença de F1 macro (pontos)", fontsize=8)
    fig.subplots_adjust(left=0.185, right=0.995, top=0.925, bottom=0.135)
    for i, (titulo, *_resto) in enumerate(linhas):  # título de cada linha de painéis, à esquerda, sobre a linha
        pos = axes[i, 0].get_position()
        fig.text(0.008, pos.y1 + 0.012, titulo, ha="left", va="bottom", fontsize=8.5, color=C["ink"], fontweight="bold")
    handles = [Patch(facecolor=C["ink2"], label="média das cinco execuções"),
               Line2D([0], [0], color=C["ink"], lw=0.9, marker="|", markersize=5, markeredgewidth=0.9,
                      label="intervalo de confiança de 95%"),
               Patch(facecolor=C["shade"], label="até meio ponto")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.59, 0.0),
               handlelength=1.6, columnspacing=1.6, numpoints=2)
    save(fig, "fig_5_2_controles.png")


# 5.3 ---------------------------------------------------------------------
def fig_xai_celulas():
    df = _read("24_xai_triangulation_summary.csv")
    pairs = [p for p in df["par"] if "[" not in p]
    cells = ["TP", "TN", "FP", "FN"]
    M = np.array([[df[df["par"] == f"{p} [{c}]"]["jaccard_mean"].item() for c in cells] for p in pairs])
    short = [p.replace("jaccard@20: ", "").replace("Integrated Gradients", "IG").replace("Attention Rollout", "Rollout")
             .replace("LIME (BERT FT)", "LIME (BERT)").replace("LIME (Ens3)", "LIME (ensemble)") for p in pairs]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.55 else C["ink"])
    ax.set_xticks(range(4)); ax.set_xticklabels(["TP\n(verdadeira, acerto)", "TN\n(falsa, acerto)", "FP\n(falsa, erro)", "FN\n(verdadeira, erro)"], fontsize=7.5)
    ax.set_yticks(range(len(short))); ax.set_yticklabels(short, fontsize=8)
    ax.set_title("Jaccard@20 médio entre métodos, por célula da matriz de confusão (3 exemplos por célula)", fontsize=8.5, color=C["ink"])
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    save(fig, "fig_5_3_xai_celulas.png")


# 5.4 ---------------------------------------------------------------------
def fig_exemplos_mascara():
    from fakerecogna2.preprocessing.temporal_masking import TEMPORAL_RE
    df = _read("x12_flips_masking.csv")
    corte = int(df["trecho"].str.len().max())  # o trecho gravado são os primeiros caracteres do texto bruto
    df = df[df["modelo"] == "BERTimbau FT"]
    picks = []
    for key in ("1,1 milhão de", "Robert Ray Redfield"):
        sub = df[df["titulo"].str.contains(key, regex=False) | df["trecho"].str.contains(key, regex=False)]
        if len(sub):
            picks.append(sub.iloc[0])
    # Largura próxima da impressa (16 cm, 6,3 pol); sem a linha interna que repetia a legenda da figura.
    import textwrap
    PH = 1.5  # altura de cada painel, em polegadas
    fig = plt.figure(figsize=(6.6, PH * len(picks)))
    # posição de cada painel fixada antes de distribuir as palavras (as larguras medidas valem para a escala final)
    axes = [fig.add_axes([0.0, 1 - (k + 1) / len(picks), 1.0, 1 / len(picks)]) for k in range(len(picks))]
    rot = {0: "verdadeira", 1: "falsa"}
    lh = lambda pt: pt * 1.55 / 72 / PH  # altura de uma linha, em fração do painel
    for ax, r in zip(axes, picks):
        ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        head = (f"Notícia {rot[int(r['y_true'])]}, classificada como {rot[int(r['pred_original'])]} com o texto original "
                f"e como {rot[int(r['pred_mascarado'])]} com o texto mascarado")
        y = 0.98
        ax.text(0, y, "\n".join(textwrap.wrap(head, 112)), fontsize=7.8, color=C["ink2"], va="top", linespacing=1.3)
        y -= lh(7.8) * (len(textwrap.wrap(head, 112))) + 0.03
        tit = textwrap.wrap(str(r["titulo"]).strip(), 82)
        ax.text(0, y, "\n".join(tit), fontsize=8.2, color=C["ink"], va="top", fontweight="bold", linespacing=1.3)
        y -= lh(8.2) * len(tit) + 0.06
        text = str(r["trecho"]); x, line_h = 0.0, lh(8.6)
        if len(text) >= corte:  # trecho cortado: sai a palavra partida no fim e "[...]" marca que o texto continua
            if not text[-1].isspace():
                text = text[: text.rstrip().rfind(" ") + 1]
            text = text.rstrip() + " [...]"
        renderer = fig.canvas.get_renderer()
        spans = [m.span() for m in TEMPORAL_RE.finditer(text)]  # os mesmos trechos que o mascaramento troca
        fim = 0
        GAP = 0.0085  # espaço entre palavras, em fração da largura
        for tok in re.split(r"(\s+)", text):
            ini, fim = fim, fim + len(tok)
            if not tok.strip():   # o espaço entre palavras é o GAP abaixo, e não um item desenhado
                continue
            masked = any(a < fim and ini < b for a, b in spans)
            t = ax.text(x, y, tok, fontsize=8, va="top", color=C["ink"],
                        bbox=dict(boxstyle="round,pad=0.12", fc="#fde3d7", ec="none") if masked and tok.strip() else None)
            bb = t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
            x = bb.x1 + GAP
            if x > 0.98:
                t.remove(); x = 0.0; y -= line_h
                t = ax.text(x, y, tok, fontsize=8, va="top", color=C["ink"],
                            bbox=dict(boxstyle="round,pad=0.12", fc="#fde3d7", ec="none") if masked and tok.strip() else None)
                bb = t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()); x = bb.x1 + GAP
    save(fig, "fig_5_4_exemplos_mascara.png")


def fig_configuracoes():
    """Figura 4.3: os três classificadores principais lado a lado (entrada, representação, classificador, saída)."""
    # Largura próxima da impressa (16 cm, 6,3 pol). Toda caixa é de um dos dois tipos da legenda: fundo colorido e borda
    # contínua (pesos treinados nesta tarefa) ou fundo branco e borda tracejada (pesos fixos, ou etapa sem pesos),
    # inclusive a entrada comum e a saída.
    W, H = 6.8, 7.15
    # eixos ocupando a figura inteira: uma unidade de desenho = uma polegada (com as margens padrão, as caixas saíam
    # cerca de 22% mais estreitas do que o planejado, e o texto passava das bordas)
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=C["axis"], fs=7.8, bold=False, ls="-", color=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color or C["ink"],
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=C["ink2"], lw=1.0))

    def tint(hexcolor, a=0.16):
        r, g, b = int(hexcolor[1:3], 16), int(hexcolor[3:5], 16), int(hexcolor[5:7], 16)
        return (1 - a * (1 - r / 255), 1 - a * (1 - g / 255), 1 - a * (1 - b / 255))

    # entrada comum (etapa sem pesos: fundo branco e borda tracejada)
    box(0.12, 6.4, W - 0.24, 0.62, "Entrada comum: texto pré-processado (minúsculas, só letras, sem " + it("stopwords")
        + "),\ndividido em até 200 " + it("tokens") + " nos classificadores com o BERTimbau", fc="white", ec=C["ink2"], fs=7.8, ls="--")
    gap = 0.15
    cw = (W - 0.24 - 2 * gap) / 3
    cols = [
        (0.12, C["base"], "Regressão logística\nsobre TF-IDF", "sem codificador",
         [("vetor TF-IDF esparso\n30.000 dimensões\n(unigramas e bigramas)", False),
          ("regressão logística\n(um peso por termo)", True)]),
        (0.12 + cw + gap, C["ens"], it("Ensemble", bold=True) + "\nCNN+LSTM", "codificador congelado",
         [("BERTimbau-base congelado\n(doze camadas,\npesos fixos)", False),
          (it("embeddings") + " por " + it("token") + "\nmatriz 200 × 768", False),
          "PAR",
          ("média das\nprobabilidades\ndas duas redes", False)]),
        (0.12 + 2 * (cw + gap), C["bert"], "BERTimbau\najustado", "codificador ajustado em parte",
         [("BERTimbau-base (doze\ncamadas): dez camadas e\nparte da penúltima\ncongeladas", False),
          ("última camada e maior\nparte da penúltima\najustadas (11,9%\ndos pesos)", True),
          ("vetor [CLS]\n768 dimensões", False),
          ("camada de classificação\n(linear, com " + it("dropout") + "\nde 0,1)", True)]),
    ]
    for x, col, title, regime, steps in cols:
        ax.text(x + cw / 2, 5.98, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=col, linespacing=1.15)
        ax.text(x + cw / 2, 5.58, regime, ha="center", va="center", fontsize=7.6, color=C["ink2"], style="italic")
        arrow(x + cw / 2, 6.4, x + cw / 2, 6.24)
        y = 5.42
        for st in steps:
            if st == "PAR":
                h = 1.0; yb = y - h
                box(x, yb, cw / 2 - 0.04, h, "CNN\nduas camadas,\n64 e 128\nfiltros, " + it("pooling") + "\nmáximo", fc=tint(col), ec=col, fs=7.4)
                box(x + cw / 2 + 0.04, yb, cw / 2 - 0.04, h, "LSTM\nbidirecional,\nduas camadas,\n128 unidades\nem cada direção",
                    fc=tint(col), ec=col, fs=7.4)
                arrow(x + cw / 4, yb, x + cw / 2 - 0.15, yb - 0.17); arrow(x + 3 * cw / 4, yb, x + cw / 2 + 0.15, yb - 0.17)
                y = yb - 0.19; continue
            text, trained = st
            n = text.count("\n") + 1
            h = {1: 0.42, 2: 0.52, 3: 0.68, 4: 0.84}[n]
            yb = y - h
            box(x, yb, cw, h, text, fc=tint(col) if trained else "white", ec=col, fs=7.8, ls="-" if trained else "--")
            if st is not steps[-1]:
                arrow(x + cw / 2, yb, x + cw / 2, yb - 0.17)
            y = yb - 0.19
        arrow(x + cw / 2, y + 0.19, x + cw / 2, 1.18)
        box(x, 0.5, cw, 0.66, "probabilidade da classe\nfalsa (a classe prevista é\na de maior probabilidade)", fc="white", ec=C["ink2"],
            fs=7.6, ls="--")
    # legenda: as amostras usam as cores das caixas
    for k, col in enumerate((C["base"], C["ens"], C["bert"])):
        ax.add_patch(FancyBboxPatch((0.14 + k * 0.22, 0.1), 0.17, 0.2, boxstyle="round,pad=0.01", fc=tint(col), ec=col, lw=0.8))
    ax.text(0.86, 0.2, "fundo colorido: pesos treinados nesta tarefa", fontsize=7.6, va="center", color=C["ink2"])
    ax.add_patch(FancyBboxPatch((3.85, 0.1), 0.3, 0.2, boxstyle="round,pad=0.01", fc="white", ec=C["ink2"], lw=0.8, ls="--"))
    ax.text(4.25, 0.2, "tracejado: pesos fixos, ou etapa sem pesos", fontsize=7.6, va="center", color=C["ink2"])
    save(fig, "fig_4_3_configuracoes.png")


def main() -> int:
    todas = (fig_publicacoes, fig_representacoes, fig_fluxograma, fig_configuracoes, fig_classe_ano, fig_matrizes_ood,
             fig_controles, fig_xai_celulas, fig_exemplos_mascara)
    nomes = [fn.__name__.removeprefix("fig_") for fn in todas]
    ap = argparse.ArgumentParser(description="Figuras da versão de defesa a partir dos arquivos congelados (CPU).")
    ap.add_argument("--only", nargs="+", choices=nomes, metavar="FIGURA",
                    help="gera só as figuras indicadas (" + ", ".join(nomes) + "); sem a opção, gera todas")
    args = ap.parse_args()
    erros = 0
    for fn, nome in zip(todas, nomes):
        if args.only and nome not in args.only:
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            erros += 1
            print(f"ERRO em {fn.__name__}: {e!r}")
    dst = FRZ / "figuras"; dst.mkdir(exist_ok=True)
    for name in SALVAS:   # só o que foi gerado agora; as demais cópias ficam como estão
        shutil.copy2(OUT / name, dst / name)
    print("cópias em", dst, "|", len(SALVAS), "figura(s)")
    return 1 if erros else 0


if __name__ == "__main__":
    sys.exit(main())
