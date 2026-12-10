"""Détection de langue avec la librairie fastText officielle — ⚠️ NON EXÉCUTÉ ici (fasttext absent).

    pip install fasttext-wheel
    python scripts/train_fasttext_lang.py
Écrit reports/results_fasttext_language.json (intégré automatiquement par evaluation/benchmark.py).
"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fasttext
import numpy as np

from evaluation.metrics import classification_metrics
from src import config
from src.preprocessing import load_processed
from src.text_utils import normalize_text


def main():
    full, ch = load_processed()
    tr = full[full.split == "train"]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for q, l in zip(tr["query"], tr["language"]):
            f.write(f"__label__{l} {normalize_text(q)}\n")
    model = fasttext.train_supervised(f.name, epoch=50, lr=0.5, minn=1, maxn=4, wordNgrams=2, dim=50, seed=config.SEED)
    pred = lambda texts: [model.predict(normalize_text(t))[0][0].replace("__label__", "") for t in texts]
    out = {"model": "fastText supervisé (minn=1,maxn=4)"}
    for name in ("validation", "test"):
        d = full[full.split == name]
        out[name] = classification_metrics(d["language"], pred(d["query"]))
    out["challenge"] = classification_metrics(ch["language"], pred(ch["query"]))
    times = []
    for q in full[full.split == "test"]["query"][:200]:
        t = time.perf_counter(); pred([q]); times.append((time.perf_counter() - t) * 1000)
    out["latency_ms_per_query"] = round(float(np.median(times)), 3)
    path = config.MODELS_DIR / "language_detector" / "fasttext_lang.bin"
    model.save_model(str(path))
    out["model_size_mb"] = round(path.stat().st_size / 2 ** 20, 2)
    (config.REPORTS_DIR / "results_fasttext_language.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
