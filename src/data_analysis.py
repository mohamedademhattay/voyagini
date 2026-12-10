"""Analyse exploratoire du dataset (graphiques Matplotlib/Seaborn) — utilisée par le notebook."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config


def eda_figures(full, raw):
    out = config.FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    rep = json.loads((config.REPORTS_DIR / "data_report.json").read_text(encoding="utf-8"))
    a, c = rep["raw_audit"], rep["cleaning"]

    # 1. problèmes détectés dans le CSV brut
    fig, ax = plt.subplots(figsize=(8, 3.6))
    items = {"lignes": a["n_rows"], "textes uniques": a["n_unique_queries"],
             "doublons exacts": a["n_exact_duplicate_rows"], "textes dans >1 split\n(fuite)": a["texts_in_several_splits"],
             "sous-catégories\ncontradictoires": a["texts_with_conflicting_subcategory"],
             "sous-cat. ré-étiquetées": c["subcategory_relabel_changed_rows"]}
    sns.barplot(x=list(items), y=list(items.values()), ax=ax, color="#2a6fdb")
    for i, v in enumerate(items.values()):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_title("Audit du CSV brut"); plt.xticks(fontsize=8); fig.tight_layout()
    fig.savefig(out / "eda_audit.png", dpi=130); plt.close(fig)

    # 2. langue x split après nettoyage
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ct = pd.crosstab(full["language"], full["split"])[["train", "validation", "test"]]
    ct.plot.bar(ax=axes[0], color=["#2a6fdb", "#1b9e77", "#e07b39"], rot=0)
    axes[0].set_title("Requêtes par langue et par split (après nettoyage + enrichissement)")
    src = pd.crosstab(full[full.split == "train"]["category"], full[full.split == "train"]["source_type"])
    src.plot.barh(stacked=True, ax=axes[1], color=["#e07b39", "#7b3fe0", "#2a6fdb"])
    axes[1].set_title("Train : catégories selon l'origine des données"); fig.tight_layout()
    fig.savefig(out / "eda_distribution.png", dpi=130); plt.close(fig)

    # 3. longueur des requêtes
    fig, ax = plt.subplots(figsize=(7, 3.6))
    tmp = full.assign(n_mots=full["query"].str.split().str.len())
    sns.boxplot(data=tmp, x="language", y="n_mots", ax=ax, color="#9ecae1")
    ax.set_title("Longueur des requêtes (nombre de mots)"); fig.tight_layout()
    fig.savefig(out / "eda_length.png", dpi=130); plt.close(fig)

    # 4. sous-catégories
    fig, ax = plt.subplots(figsize=(8, 6))
    full[full.is_travel == 1]["subcategory"].value_counts().sort_values().plot.barh(ax=ax, color="#1b9e77")
    ax.set_title("Sous-catégories (23) — toutes données voyage"); fig.tight_layout()
    fig.savefig(out / "eda_subcategories.png", dpi=130); plt.close(fig)
