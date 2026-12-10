"""Entraîne et évalue tous les modules (1 à 4), sauvegarde les modèles et les résultats.

Usage (depuis la racine du projet) :  python scripts/train_all.py
Sorties : models/*, reports/results.json, reports/figures/*.png
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.confusion_matrix import plot_confusion
from evaluation.metrics import binary_filter_metrics, classification_metrics, entity_metrics
from src import config
from src.classification import HierarchicalLR, MLPFromScratch
from src.language_detection import LanguageDetector
from src.ner import HybridNER, LearnedNER, RuleNER
from src.preprocessing import group_key, load_processed, prepare
from src.travel_filter import IsolationForestFilter, OneClassSVMFilter, TravelFilter

FIG = config.FIGURES_DIR
M = config.MODELS_DIR


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    np.random.seed(config.SEED)
    FIG.mkdir(parents=True, exist_ok=True)
    results = {"note": "Scores réels calculés par ce script. Le jeu 'test' vient du CSV fourni (dédoublonné, "
                       "sans fuite) ; le jeu 'challenge' est écrit à la main, jamais vu à l'entraînement."}

    log("1/5 Préparation des données")
    _, _, report = prepare()
    full, ch = load_processed()
    from src.data_analysis import eda_figures
    from src.preprocessing import load_raw
    eda_figures(full, load_raw())
    tr, va, te = (full[full.split == s] for s in ("train", "validation", "test"))
    sets = {"validation": va, "test": te, "challenge": ch}

    # ------------------------------------------------------------ MODULE 1
    log("2/5 Détection de langue")
    res = {}
    for kind in ("lr", "nb"):
        det = LanguageDetector(kind).fit(tr["query"], tr["language"])
        det.save(M / "language_detector" / f"lang_{kind}.joblib")
        res[det.name] = {}
        for sname, d in sets.items():
            pred = det.predict(d["query"])
            res[det.name][sname] = classification_metrics(d["language"], pred)
            if kind == "lr" and sname in ("test", "challenge"):
                plot_confusion(d["language"], pred, config.LANGUAGES, f"Langue — {det.name} — {sname}",
                               FIG / f"cm_language_{sname}.png")
                if sname == "challenge":
                    res[det.name]["challenge_errors"] = [
                        {"query": q, "gold": g, "pred": p} for q, g, p in zip(d["query"], d["language"], pred) if g != p]
    results["language_detection"] = res

    # ------------------------------------------------------------ MODULE 2
    log("3/5 Filtre voyage / hors voyage")
    # Enrichissement propre au filtre (entraînement uniquement) : requêtes hors voyage variées
    aug = pd.read_csv(config.DATA_RAW / "filter_augmentation.tsv", sep="\t")
    # Anti-fuite : on retire toute phrase d'enrichissement déjà présente (même texte normalisé)
    # dans la validation, le test ou le challenge.
    eval_keys = {group_key(q) for d in (va, te, ch) for q in d["query"]}
    leaked = aug["query"].map(group_key).isin(eval_keys)
    aug = aug[~leaked].reset_index(drop=True)
    X_f = list(tr["query"]) + list(aug["query"])
    y_f = list(tr["is_travel"]) + list(aug["is_travel"])
    # (a) modèle principal : régression logistique binaire
    filt = TravelFilter().fit(X_f, y_f)
    filt.save(M / "travel_filter" / "travel_classifier.joblib")
    # (b) comparaison : Isolation Forest (voyage seul) + seuil choisi sur un jeu de réglage
    iforest = IsolationForestFilter(backend="auto").fit([q for q, t in zip(X_f, y_f) if t == 1])
    tune = pd.concat([va[va.is_travel == 1], tr[tr.is_travel == 0], va[va.is_travel == 0]])
    iforest.choose_threshold(list(tune["query"]) + list(aug[aug.is_travel == 0]["query"]),
                             list(tune["is_travel"]) + [0] * int((aug.is_travel == 0).sum()))
    iforest.save(M / "travel_filter" / "isolation_forest.joblib")
    # (c) comparaison demandée par le cahier des charges : One-Class SVM sur embeddings (voyage seul)
    tune_texts = list(tune["query"]) + list(aug[aug.is_travel == 0]["query"])
    tune_labels = list(tune["is_travel"]) + [0] * int((aug.is_travel == 0).sum())
    ocsvm = OneClassSVMFilter().fit([q for q, t in zip(X_f, y_f) if t == 1], tune_texts, tune_labels)
    ocsvm.save(M / "travel_filter" / "ocsvm.joblib")
    log("   One-Class SVM, réglage retenu :", ocsvm.params_)
    log("   filtre principal :", filt.name, "| IF embeddings :", iforest.embedder.backend)
    res = {"model": filt.name, "threshold": filt.threshold,
           "training": {"rows": len(X_f), "travel": int(sum(y_f)), "non_travel": int(len(y_f) - sum(y_f)),
                        "augmentation_rows": int(len(aug)), "augmentation_rows_removed_leak": int(leaked.sum())},
           "isolation_forest": {"model": iforest.name, "embedding_backend": iforest.embedder.backend,
                                "threshold": iforest.threshold, "threshold_quantile": iforest.quantile_,
                                "threshold_search": iforest.threshold_search_},
           "one_class_svm": {"model": ocsvm.name, "selected": ocsvm.params_, "search": ocsvm.search_}}
    for key, model in (("TravelFilter", filt), ("IsolationForest", iforest), ("OneClassSVM", ocsvm)):
        res[key] = {}
        for sname, d in (("validation", va), ("test", te), ("challenge", ch)):
            pred = model.predict(d["query"])
            res[key][sname] = binary_filter_metrics(list(d["is_travel"]), list(pred))
            if model is filt and sname in ("test", "challenge"):
                plot_confusion(["voyage" if y else "hors voyage" for y in d["is_travel"]],
                               ["voyage" if y else "hors voyage" for y in pred], ["voyage", "hors voyage"],
                               f"Filtre voyage (LogReg) — {sname}", FIG / f"cm_filter_{sname}.png", figsize=(4.5, 3.8))
    errs = ch.assign(score=filt.score(ch["query"]))
    errs = errs[(errs.score >= filt.threshold).astype(int) != errs.is_travel]
    res["TravelFilter"]["challenge_errors"] = [{"query": q, "is_travel": int(t), "score": round(float(s), 3)}
                                               for q, t, s in zip(errs["query"], errs["is_travel"], errs["score"])]
    results["travel_filter"] = res
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (sname, d) in zip(axes, (("test", te), ("challenge", ch))):
        sc, y = filt.score(d["query"]), d.is_travel.values
        known = sc > -1.0
        ax.hist(sc[known & (y == 1)], bins=20, range=(0, 1), alpha=0.7, label="voyage", color="#2a6fdb")
        ax.hist(sc[known & (y == 0)], bins=20, range=(0, 1), alpha=0.7, label="hors voyage", color="#e07b39")
        ax.axvline(filt.threshold, color="k", ls="--", lw=1, label=f"seuil = {filt.threshold}")
        ax.set_title(f"Probabilité « voyage » — {sname}\n({int((~known).sum())} requêtes inconnues rejetées, non tracées)", fontsize=10)
        ax.legend(); ax.set_xlabel("probabilité voyage (régression logistique)")
    fig.tight_layout(); fig.savefig(FIG / "filter_scores.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------ MODULE 3
    log("4/5 Classification hiérarchique")
    ttr, tva = tr[tr.is_travel == 1], va[va.is_travel == 1]
    tte = te[te.is_travel == 1]
    tch = ch[(ch.is_travel == 1) & (ch.category != "")]
    csets = {"validation": tva, "test": tte, "challenge": tch}
    res = {}
    # mask_entities : lieux et dates remplacés par <LOC> / <DATE> avant la vectorisation (voir README)
    mlp = MLPFromScratch(mask_entities=True).fit(ttr["query"], ttr["category"], ttr["subcategory"],
                               tva["query"], list(tva["category"]), list(tva["subcategory"]))
    mlp.save(M / "classifier" / "mlp_numpy.joblib")
    lr = HierarchicalLR(mask_entities=True).fit(ttr["query"], ttr["category"], ttr["subcategory"])
    lr.save(M / "classifier" / "hier_logreg.joblib")
    for model in (mlp, lr):
        res[model.name] = {}
        for sname, d in csets.items():
            pc, ps = model.predict(d["query"])
            res[model.name][sname] = {"category": classification_metrics(d["category"], pc),
                                      "subcategory": classification_metrics(d["subcategory"], ps)}
            if sname == "challenge":
                res[model.name]["challenge_category_accuracy_by_language"] = {
                    lang: round(float(np.mean(np.array(pc)[d.language.values == lang] == d.category.values[d.language.values == lang])), 3)
                    for lang in config.LANGUAGES}
            if model is mlp and sname in ("test", "challenge"):
                plot_confusion(d["category"], pc, config.CATEGORIES, f"Catégorie — MLP NumPy — {sname}",
                               FIG / f"cm_category_mlp_{sname}.png")
                plot_confusion(d["subcategory"], ps, config.SUBCATEGORIES, f"Sous-catégorie — MLP NumPy — {sname}",
                               FIG / f"cm_subcategory_mlp_{sname}.png", figsize=(13, 11))
    res[mlp.name]["training"] = {"epochs_run": len(mlp.history), "best_epoch": mlp.best_epoch,
                                 "train_time_s": round(mlp.train_time_s, 1), "n_parameters": mlp.n_parameters(),
                                 "entity_masking": True, "architecture": f"<LOC>/<DATE> + TF-IDF({mlp.params['W1'].shape[0]}) -> Dense({mlp.hidden}, ReLU) -> Dropout({mlp.dropout}) -> [softmax 10 catégories | softmax 23 sous-catégories]"}
    results["classification"] = res
    h = mlp.history
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], color="#2a6fdb", label="loss train")
    ax1.set_xlabel("époque"); ax1.set_ylabel("loss (entropie croisée, 2 têtes)")
    ax2 = ax1.twinx()
    ax1.plot([r["epoch"] for r in h], [r["val_loss"] for r in h], color="#7b3fe0", ls="--", label="loss validation")
    ax2.plot([r["epoch"] for r in h], [r["val_cat_f1"] for r in h], color="#1b9e77", label="F1 val catégorie")
    ax2.plot([r["epoch"] for r in h], [r["val_sub_f1"] for r in h], color="#e07b39", label="F1 val sous-cat.")
    ax2.axvline(mlp.best_epoch, color="grey", ls=":", lw=1); ax2.set_ylabel("F1 macro validation"); ax2.set_ylim(0, 1.05)
    fig.legend(loc="center right", bbox_to_anchor=(0.88, 0.5)); ax1.set_title("Apprentissage du MLP NumPy")
    fig.tight_layout(); fig.savefig(FIG / "mlp_learning_curve.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------ MODULE 4
    log("5/5 NER")
    ner_tr = tr[tr.is_travel == 1]
    learned = LearnedNER().fit(ner_tr["query"], ner_tr["entities"])
    learned.save(M / "ner" / "ner_token_logreg.joblib")
    rules = RuleNER()
    hybrid = HybridNER(rules, learned)
    nsets = {"test (silver: entités construites par règles)": te[te.is_travel == 1],
             "challenge (gold: annoté à la main)": ch[ch.is_travel == 1]}
    res = {"training": {"tokens": learned.n_tokens_, "misaligned_entities": learned.misaligned_}}
    for ext in (rules, learned, hybrid):
        res[ext.name] = {s: entity_metrics(list(d["entities"]), [ext.predict(q) for q in d["query"]])
                         for s, d in nsets.items()}
    d = ch[ch.is_travel == 1]
    res["challenge_examples_hybrid"] = [{"query": q, "gold": [(e["text"], e["label"]) for e in g],
                                         "pred": [(e["text"], e["label"], e["source"]) for e in hybrid.predict(q)]}
                                        for q, g in zip(d["query"], d["entities"])]
    results["ner"] = res

    results["data"] = report
    with open(config.REPORTS_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    log("Terminé -> reports/results.json")


if __name__ == "__main__":
    main()
