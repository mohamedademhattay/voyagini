"""Benchmark préliminaire : performances + temps d'inférence + mémoire, tableau et graphiques.

Usage : python evaluation/benchmark.py   (après python scripts/train_all.py)
Entrées : reports/results.json (+ reports/results_xlmr_*.json / results_fasttext_*.json s'ils existent)
Sorties : reports/benchmark_table.csv, reports/benchmark_table.md, reports/figures/benchmark_*.png
"""
import gc
import json
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.ner import HybridNER, RuleNER
from src.preprocessing import load_processed

R = config.REPORTS_DIR
NOT_RUN = "non exécuté (lancer le script dédié)"


def measure(load_fn, predict_one, queries, n=150):
    """Taille, pic mémoire Python (tracemalloc) au chargement, latence médiane par requête."""
    gc.collect()
    tracemalloc.start()
    obj = load_fn()
    _, peak_load = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    predict_one(obj, queries[0])  # échauffement
    times = []
    for q in queries[:n]:
        t = time.perf_counter(); predict_one(obj, q); times.append((time.perf_counter() - t) * 1000)
    return {"latence_ms": round(float(np.median(times)), 3), "latence_p95_ms": round(float(np.percentile(times, 95)), 3),
            "memoire_pic_Mo": round(peak_load / 2 ** 20, 1)}


def to_markdown(df):
    cells = df.astype(object).where(df.notna(), "—").astype(str)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.values.tolist()]
    return "\n".join(lines) + "\n"


def size_mb(path):
    return round(Path(path).stat().st_size / 2 ** 20, 2)


def load_external(fname):
    """Résultats d'un script lancé à part (XLM-R, spaCy, fastText), ou None s'il n'a pas été lancé."""
    f = R / fname
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def main():
    res = json.loads((R / "results.json").read_text(encoding="utf-8"))
    full, ch = load_processed()
    queries = list(full[full.split == "test"]["query"])
    M = config.MODELS_DIR
    rows = []

    def add(module, model, status, test, chal, perf, size, metric="F1 macro"):
        rows.append({"Module": module, "Modèle": model, "Statut": status, "Métrique": metric,
                     "Test acc.": test.get("accuracy") if test else None, "Test F1": (test or {}).get("f1_macro"),
                     "Challenge acc.": chal.get("accuracy") if chal else None, "Challenge F1": (chal or {}).get("f1_macro"),
                     "Latence médiane (ms)": perf.get("latence_ms"), "Mémoire pic chargement (Mo)": perf.get("memoire_pic_Mo"),
                     "Taille disque (Mo)": size})

    # ---- Langue
    L = res["language_detection"]
    for kind, name in (("lr", "Char n-grammes + LogReg (type fastText)"), ("nb", "Char n-grammes + Naive Bayes")):
        p = M / "language_detector" / f"lang_{kind}.joblib"
        perf = measure(lambda p=p: joblib.load(p), lambda o, q: o.predict([q]), queries)
        add("1. Langue", name, "exécuté", L[name]["test"], L[name]["challenge"], perf, size_mb(p))
    for fname, label in (("results_xlmr_language.json", "XLM-RoBERTa fine-tuné"),
                         ("results_fasttext_language.json", "fastText officiel")):
        x = load_external(fname)
        if x:
            add("1. Langue", label, "exécuté (script à part)", x["test"], x["challenge"],
                {"latence_ms": x.get("latency_ms_per_query")}, x.get("model_size_mb"))
        elif "XLM" in label:  # fastText est facultatif : pas de ligne s'il n'a pas été lancé
            add("1. Langue", label, NOT_RUN, None, None, {}, None)

    # ---- Filtre
    T = res["travel_filter"]
    names = {"TravelFilter": T["model"], "OneClassSVM": T["one_class_svm"]["model"] + " (comparaison)",
             "IsolationForest": T["isolation_forest"]["model"] + " (comparaison)"}
    for key, fname in (("TravelFilter", "travel_classifier.joblib"), ("OneClassSVM", "ocsvm.joblib"),
                       ("IsolationForest", "isolation_forest.joblib")):
        p = M / "travel_filter" / fname
        perf = measure(lambda p=p: joblib.load(p), lambda o, q: o.predict_one(q), queries)
        name = names[key]
        add("2. Filtre voyage", name, "exécuté", T[key]["test"], T[key]["challenge"], perf, size_mb(p))

    # ---- Classification (catégorie)
    C = res["classification"]
    for fname, name in (("mlp_numpy.joblib", "MLP from scratch (NumPy)"), ("hier_logreg.joblib", "Régression logistique hiérarchique")):
        p = M / "classifier" / fname
        perf = measure(lambda p=p: joblib.load(p), lambda o, q: o.predict_one(q), queries)
        add("3. Catégorie (10)", name, "exécuté", C[name]["test"]["category"], C[name]["challenge"]["category"], perf, size_mb(p))
        add("3. Sous-catégorie (23)", name, "exécuté", C[name]["test"]["subcategory"], C[name]["challenge"]["subcategory"], {}, None)
    x = load_external("results_xlmr_category.json")
    if x:
        add("3. Catégorie (10)", "XLM-RoBERTa fine-tuné", "exécuté (script à part)",
            x["test"], x["challenge"], {"latence_ms": x.get("latency_ms_per_query")}, x.get("model_size_mb"))
    else:
        add("3. Catégorie (10)", "XLM-RoBERTa fine-tuné", NOT_RUN, None, None, {}, None)

    # ---- NER (F1 entité, micro)
    N = res["ner"]
    p = M / "ner" / "ner_token_logreg.joblib"
    tk, ck = [k for k in N[RuleNER.name] if k.startswith("test")][0], [k for k in N[RuleNER.name] if k.startswith("challenge")][0]
    loaders = {RuleNER.name: (lambda: RuleNER(), None),
               "Classifieur de tokens (LogReg BIO)": (lambda: joblib.load(p), size_mb(p)),
               HybridNER.name: (lambda: HybridNER(RuleNER(), joblib.load(p)), size_mb(p))}
    for name, (load, size) in loaders.items():
        perf = measure(load, lambda o, q: o.predict(q), queries)
        conv = lambda d: {"accuracy": None, "f1_macro": d["micro"]["f1"]}
        add("4. NER (LOC+DATE)", name, "exécuté", conv(N[name][tk]), conv(N[name][ck]), perf, size, metric="F1 entité (micro)")
    x = load_external("results_spacy_ner.json")
    conv = lambda d: {"accuracy": None, "f1_macro": d["micro"]["f1"]}
    if x:
        add("4. NER (LOC+DATE)", "spaCy (xx) entraîné", "exécuté (script à part)", conv(x["test"]), conv(x["challenge"]),
            {"latence_ms": x.get("latency_ms_per_query")}, x.get("model_size_mb"), metric="F1 entité (micro)")
    else:
        add("4. NER (LOC+DATE)", "spaCy (xx) entraîné", NOT_RUN, None, None, {}, None, metric="F1 entité (micro)")

    df = pd.DataFrame(rows)
    df.to_csv(R / "benchmark_table.csv", index=False)
    (R / "benchmark_table.md").write_text(to_markdown(df), encoding="utf-8")

    # ---- graphiques
    done = df[df["Test F1"].notna()].copy()
    done["label"] = done["Module"].str.replace(r" \(.*\)", "", regex=True) + " · " + done["Modèle"].str.slice(0, 34)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(done) + 1.5))
    y = np.arange(len(done))
    ax.barh(y - 0.2, done["Test F1"], 0.4, label="Test (CSV fourni)", color="#2a6fdb")
    ax.barh(y + 0.2, done["Challenge F1"], 0.4, label="Challenge (écrit à la main)", color="#e07b39")
    for yy, a, b in zip(y, done["Test F1"], done["Challenge F1"]):
        ax.text(a + 0.005, yy - 0.2, f"{a:.2f}", va="center", fontsize=8)
        ax.text(b + 0.005, yy + 0.2, f"{b:.2f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(done["label"], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1.1)
    ax.set_xlabel("F1 macro (NER : F1 entité micro)"); ax.set_title("Benchmark préliminaire — scores réels mesurés", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "benchmark_f1.png", dpi=130); plt.close(fig)

    lat = df[df["Latence médiane (ms)"].notna()].copy()
    lat["label"] = lat["Module"].str.replace(r" \(.*\)", "", regex=True) + " · " + lat["Modèle"].str.slice(0, 34)
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(lat) + 1.5))
    ax.barh(lat["label"], lat["Latence médiane (ms)"], color="#1b9e77"); ax.invert_yaxis()
    for i, v in enumerate(lat["Latence médiane (ms)"]):
        ax.text(v, i, f" {v:.2f} ms", va="center", fontsize=8)
    ax.set_xlabel("ms par requête (médiane, CPU, 1 requête à la fois)"); ax.set_title("Temps d'inférence")
    plt.yticks(fontsize=8); fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "benchmark_latency.png", dpi=130); plt.close(fig)
    print(df.to_string())


if __name__ == "__main__":
    main()
