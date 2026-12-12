"""Entraînement, réglage et comparaison des modèles NLU v2 (aucune régression logistique).

Données : data/v2/dataset_v2.csv (train / validation / test) + data/v2/challenge_v2.tsv (écrit à la main).
Règle : les hyperparamètres ET le choix du modèle final se font sur la VALIDATION uniquement ;
le test (généré par une autre famille de LLM) et le challenge ne servent qu'à rapporter les scores.

1. Langue    : Naive Bayes sur n-grammes de caractères (grille alpha x n-grammes).
2. Intention : MLP NumPy (TF-IDF), k-NN et MLP sur embeddings gelés (e5-small, MiniLM), e5-small fine-tuné.
3. Entités   : règles v2, e5-small fine-tuné (tokens BIO), hybride.
Sorties : models/v2/ (modèles + selection.json), reports/v2/results.json, reports/v2/benchmark.md, figures.

    python scripts/train_nlu.py [--quick]    # --quick : grilles réduites (vérification du code)
"""
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.eval_v2 import entity_scores, load_challenge  # noqa: E402
from src.config import DATA_V2, INTENT_LIST, MODELS_DIR, REPORTS_DIR, SEED  # noqa: E402
from src.entities import HybridExtractor, RuleExtractor, TransformerNER, span_f1  # noqa: E402
from src.intent_models import (EncoderFeatures, FineTunedEncoder, IntentMLP, KNNIntent,  # noqa: E402
                               TfidfFeatures)
from src.language_detection import LanguageDetector  # noqa: E402

OUT = MODELS_DIR / "v2"
REP = REPORTS_DIR / "v2"
QUICK = "--quick" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None  # language | intent | entities
CANDIDATES = sys.argv[sys.argv.index("--candidates") + 1].split(",") if "--candidates" in sys.argv else None
E5, MINILM = "intfloat/multilingual-e5-small", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def size_mb(path):
    p = Path(path)
    files = [p] if p.is_file() else list(p.rglob("*"))
    return round(sum(f.stat().st_size for f in files if f.is_file()) / 1e6, 2)


def cls_scores(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=sorted(set(y)), average="macro", zero_division=0)
    return {"accuracy": round(accuracy_score(y, p), 4), "precision_macro": round(P, 4),
            "recall_macro": round(R, 4), "f1_macro": round(F, 4)}


def latency_ms(fn, texts, n=200):
    texts = list(texts)[:n]
    fn(texts[0])
    t = []
    for x in texts:
        s = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - s) * 1000)
    return round(float(np.median(t)), 2)


def main():
    df = pd.read_csv(DATA_V2 / "dataset_v2.csv", keep_default_na=False)
    tr, va, te = df[df.split == "train"], df[df.split == "validation"], df[df.split == "test"]
    ch = [r for r in load_challenge()]
    ch_int = [r for r in ch if r["intent"] != "ambiguous"]
    log(f"train {len(tr)} | validation {len(va)} | test {len(te)} | challenge {len(ch)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (REP / "figures").mkdir(parents=True, exist_ok=True)
    res = {"data": {"train": len(tr), "validation": len(va), "test": len(te), "challenge": len(ch)}}
    selection = {}
    if ONLY:  # réentraîner un seul module : on repart des résultats et de la sélection existants
        res = {**json.loads((REP / "results.json").read_text(encoding="utf-8")), "data": res["data"]}
        selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------ 1. langue
    if ONLY in (None, "language"):
        train_language(tr, va, te, ch, res, selection)
    if ONLY in (None, "intent"):
        train_intent(df, tr, va, te, ch, ch_int, res, selection)
    if ONLY in (None, "entities"):
        train_entities(tr, va, te, ch, res, selection)
    (OUT / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=1), encoding="utf-8")
    (REP / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_table(res)
    log("Sélection :", selection)


def train_language(tr, va, te, ch, res, selection):
    log("1/3 Langue")
    best = None
    for alpha in ([0.1] if QUICK else [0.01, 0.05, 0.1, 0.5]):
        for ng in ([(1, 4)] if QUICK else [(1, 3), (1, 4), (1, 5)]):
            m = LanguageDetector(alpha=alpha, ngram_range=ng).fit(tr.text, tr.language)
            f = f1_score(va.language, m.predict(va.text), average="macro")
            if best is None or f > best[0]:
                best = (f, alpha, ng, m)
    f, alpha, ng, lang = best
    lang.save(OUT / "lang_nb.joblib")
    res["language"] = {"model": lang.name, "selected": {"alpha": alpha, "ngram_range": ng}, "val_f1": round(f, 4),
                       "test": cls_scores(te.language, lang.predict(te.text)),
                       "challenge": cls_scores([r["language"] for r in ch], lang.predict([r["text"] for r in ch])),
                       "latency_ms": latency_ms(lang.predict_one, te.text), "size_mb": size_mb(OUT / "lang_nb.joblib")}
    selection["language"] = {"path": "lang_nb.joblib", "name": lang.name}
    log("   ", res["language"])


def train_intent(df, tr, va, te, ch, ch_int, res, selection):
    log("2/3 Intention")
    feats = {"e5": EncoderFeatures(E5), "minilm": EncoderFeatures(MINILM)}
    for name, fe in feats.items():  # embeddings calculés une seule fois (GPU)
        if not CANDIDATES or any(name in c for c in CANDIDATES):
            fe.transform(list(df.text) + [r["text"] for r in ch])
    grids = {
        # lots de 256 : 45 000 entrées TF-IDF -> 11,5 M de poids mis à jour par pas d'Adam (CPU)
        "mlp_tfidf": [dict(hidden=h, dropout=d, batch_size=256, lr=3e-3) for h in ([256] if QUICK else [256, 512])
                      for d in [0.3, 0.5]],
        "knn_e5": [dict(k=k) for k in [5, 10, 20]], "knn_minilm": [dict(k=k) for k in [5, 10, 20]],
        "mlp_e5": [dict(hidden=h, dropout=d, lr=1e-3) for h in [256, 512] for d in [0.2, 0.4]],
        "mlp_minilm": [dict(hidden=h, dropout=d, lr=1e-3) for h in [256, 512] for d in [0.2, 0.4]],
        "ft_e5": [dict(lr=lr) for lr in ([1e-4] if QUICK else [5e-5, 1e-4])],
    }
    if CANDIDATES:
        grids = {k: v for k, v in grids.items() if k in CANDIDATES}

    def build(name, cfg):
        if name == "mlp_tfidf":
            return IntentMLP(TfidfFeatures(), seed=SEED, **cfg)
        if name.startswith("knn"):
            return KNNIntent(feats[name.split("_")[1]], **cfg)
        if name.startswith("mlp"):
            return IntentMLP(feats[name.split("_")[1]], seed=SEED, epochs=200, patience=10, **cfg)
        return FineTunedEncoder(E5, epochs=2 if QUICK else 8, seed=SEED, **cfg)

    res.setdefault("intent", {})
    candidates = {}
    for name, grid in grids.items():
        best = None
        for cfg in grid:
            m = build(name, cfg).fit(list(tr.text), list(tr.intent), val_texts=list(va.text),
                                     val_intents=list(va.intent), verbose=name.startswith(("mlp_tfidf", "ft")))
            f = f1_score(va.intent, m.predict(va.text), average="macro")
            log(f"    {name} {cfg} val F1 {f:.4f}")
            if best is None or f > best[0]:
                best = (f, cfg, m)
        f, cfg, m = best
        path = OUT / (f"intent_{name}" if name.startswith("ft") else f"intent_{name}.joblib")
        m.save(path)
        candidates[name] = m
        res["intent"][name] = {
            "model": m.name, "selected": cfg, "val_f1": round(f, 4),
            "best_epoch": getattr(m, "best_epoch", None), "train_time_s": round(getattr(m, "train_time_s", 0), 1),
            "test": cls_scores(te.intent, m.predict(te.text)),
            "challenge": cls_scores([r["intent"] for r in ch_int], m.predict([r["text"] for r in ch_int])),
            "latency_ms": latency_ms(m.predict_one, te.text), "size_mb": size_mb(path)}
        log("   ", name, res["intent"][name])
    best_name = max(res["intent"], key=lambda k: (res["intent"][k]["val_f1"], -res["intent"][k]["latency_ms"]))
    selection["intent"] = {"kind": "finetuned" if best_name.startswith("ft") else "joblib",
                           "path": f"intent_{best_name}" + ("" if best_name.startswith("ft") else ".joblib"),
                           "name": res["intent"][best_name]["model"], "candidate": best_name}
    res["intent_selected"] = best_name
    best = candidates.get(best_name)
    if best is None:  # candidat entraîné lors d'un passage précédent : rechargé depuis le disque
        best = FineTunedEncoder.load(OUT / f"intent_{best_name}") if best_name.startswith("ft") \
            else joblib.load(OUT / f"intent_{best_name}.joblib")
    plot_confusions(best, te, ch_int)


def train_entities(tr, va, te, ch, res, selection):
    log("3/3 Entités")
    spans = lambda d: [json.loads(x) for x in d.entities]  # noqa: E731
    rules = RuleExtractor()
    if "--reuse" in sys.argv and (OUT / "ner_e5").exists():  # modèle déjà entraîné : on ne refait que la comparaison
        ner = TransformerNER.load(OUT / "ner_e5")
    else:
        ner = TransformerNER(E5, epochs=2 if QUICK else 5, seed=SEED).fit(
            list(tr.text), spans(tr), val_texts=list(va.text)[:1500], val_spans=spans(va)[:1500], verbose=True)
        ner.save(OUT / "ner_e5")
    # Hybride : pour quelles étiquettes les règles passent-elles avant le modèle ? Choix sur la validation.
    gold_va = spans(va)
    model_va, rules_va = [ner.predict(t) for t in va.text], [rules.predict(t) for t in va.text]

    def hybrid_pred(labels):
        out = []
        for r, m in zip(rules_va, model_va):
            o = [e for e in r if e["label"] in labels]
            o += [e for e in m if all(e["end"] <= x["start"] or e["start"] >= x["end"] for x in o)]
            out.append(o)
        return out
    subsets = [set(c) for k in range(1, 5) for c in itertools.combinations(("BUDGET", "TRAVELERS", "DURATION", "DATE"), k)]
    grid = {"+".join(sorted(c)): round(span_f1(gold_va, hybrid_pred(c)), 4) for c in subsets}
    best_labels = max(grid, key=grid.get).split("+")
    log("    hybride, règles prioritaires (F1 validation) :", grid)
    systems = {"rules": rules, "model": ner, "hybrid": HybridExtractor(rules, ner, rule_labels=best_labels)}
    res["entities"] = {}
    for name, sys_ in systems.items():
        val_pred = [sys_.predict(t) for t in va.text]
        res["entities"][name] = {
            "model": getattr(sys_, "name", name) + (f" — règles pour {', '.join(best_labels)}" if name == "hybrid" else ""),
            "val_span_f1": round(span_f1(gold_va, val_pred), 4),
            "test": entity_scores([[{"text": e["text"], "label": e["label"]} for e in s] for s in spans(te)],
                                  [sys_.predict(t) for t in te.text]),
            "challenge": entity_scores([r["entities"] for r in ch], [sys_.predict(r["text"]) for r in ch]),
            "latency_ms": latency_ms(sys_.predict, te.text)}
        log("   ", name, "val", res["entities"][name]["val_span_f1"], "test ALL", res["entities"][name]["test"]["ALL"],
            "challenge ALL", res["entities"][name]["challenge"]["ALL"])
    res["entities_hybrid_grid"] = grid
    best_e = max(res["entities"], key=lambda k: res["entities"][k]["val_span_f1"])
    selection["entities"] = {"kind": best_e, "path": "ner_e5", "name": res["entities"][best_e]["model"],
                             "rule_labels": best_labels}
    res["entities_selected"] = best_e


def plot_confusions(model, te, ch_int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    for name, texts, y in (("test", list(te.text), list(te.intent)),
                           ("challenge", [r["text"] for r in ch_int], [r["intent"] for r in ch_int])):
        labels = [i for i in INTENT_LIST if i in set(y)]
        fig, ax = plt.subplots(figsize=(16, 14))
        ConfusionMatrixDisplay.from_predictions(y, model.predict(texts), labels=labels, ax=ax, xticks_rotation=90,
                                                colorbar=False, include_values=len(labels) < 40)
        ax.set_title(f"Intentions — {model.name} — {name}")
        fig.tight_layout()
        fig.savefig(REP / "figures" / f"cm_intent_{name}.png", dpi=110)
        plt.close(fig)


def write_table(res):
    L = ["| Module | Modèle | Val F1 | Test acc. | Test F1 | Challenge acc. | Challenge F1 | Latence (ms) | Taille (Mo) |",
         "|---|---|---|---|---|---|---|---|---|"]
    r = res["language"]
    L.append(f"| Langue | {r['model']} | {r['val_f1']} | {r['test']['accuracy']} | {r['test']['f1_macro']} | "
             f"{r['challenge']['accuracy']} | {r['challenge']['f1_macro']} | {r['latency_ms']} | {r['size_mb']} |")
    for k, r in res.get("intent", {}).items():
        mark = " **(retenu)**" if k == res["intent_selected"] else ""
        L.append(f"| Intention | {r['model']}{mark} | {r['val_f1']} | {r['test']['accuracy']} | {r['test']['f1_macro']} | "
                 f"{r['challenge']['accuracy']} | {r['challenge']['f1_macro']} | {r['latency_ms']} | {r['size_mb']} |")
    for k, r in res.get("entities", {}).items():
        mark = " **(retenu)**" if k == res["entities_selected"] else ""
        L.append(f"| Entités | {r['model']}{mark} | {r['val_span_f1']} | — | {r['test']['ALL']['f1']} | — | "
                 f"{r['challenge']['ALL']['f1']} | {r['latency_ms']} | — |")
    (REP / "benchmark.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
