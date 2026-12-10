"""Fine-tuning XLM-RoBERTa (testé sur GPU NVIDIA RTX 2050, 4 Go).

Usage (GPU conseillé ; le modèle ~1 Go est téléchargé au 1er lancement) :
    pip install -r requirements.txt
    python scripts/train_all.py                       # prépare les données (obligatoire avant)
    python scripts/train_xlmr.py --task language      # XLM-R fine-tuné pour la langue
    python scripts/train_xlmr.py --task category --epochs 10   # catégorie : 4 époques ne suffisent pas
    python evaluation/benchmark.py                    # le benchmark intègre automatiquement ces résultats

Chaque commande écrit reports/results_xlmr_<task>.json avec de VRAIS scores mesurés.
Note : le filtre Isolation Forest utilise les embeddings XLM-R automatiquement dans
scripts/train_all.py dès que torch + transformers sont installés (pas de commande à part).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from evaluation.metrics import classification_metrics
from src import config
from src.preprocessing import load_processed


def dir_size_mb(path):
    return round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2 ** 20, 1)


def latency_ms(fn, texts, n=50):
    times = []
    for q in list(texts)[:n]:
        t = time.perf_counter(); fn([q]); times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["language", "category"], required=True)
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    from src.transformer_models import XLMRClassifier  # import tardif (torch requis)

    full, ch = load_processed()
    tr, va, te = (full[full.split == s] for s in ("train", "validation", "test"))
    out = {"model": "xlm-roberta-base", "task": args.task}

    col = "language" if args.task == "language" else "category"
    labels = config.LANGUAGES if col == "language" else config.CATEGORIES
    if col == "category":
        tr, va, te = (d[d.is_travel == 1] for d in (tr, va, te))
        ch = ch[(ch.is_travel == 1) & (ch.category != "")]
    t0 = time.time()
    clf = XLMRClassifier(labels).fit(list(tr["query"]), list(tr[col]), list(va["query"]), list(va[col]),
                                     epochs=args.epochs)
    out["train_time_s"] = round(time.time() - t0, 1)
    out["history"] = clf.history
    for name, d in (("validation", va), ("test", te), ("challenge", ch)):
        out[name] = classification_metrics(d[col], clf.predict(d["query"]))
    path = config.MODELS_DIR / ("language_detector" if col == "language" else "classifier") / "xlmr"
    clf.save(path)
    out["model_size_mb"] = dir_size_mb(path)
    out["latency_ms_per_query"] = latency_ms(clf.predict, te["query"])

    path = config.REPORTS_DIR / f"results_xlmr_{args.task}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
