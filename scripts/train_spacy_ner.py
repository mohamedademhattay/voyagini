"""NER spaCy (modèle multilingue vierge 'xx') — comparé au NER hybride dans le benchmark.

Utilise directement les offsets construits par le prétraitement (data/processed/ner_*.jsonl).
    pip install spacy
    python scripts/train_spacy_ner.py
Écrit reports/results_spacy_ner.json.
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import spacy
from spacy.training import Example

from evaluation.metrics import entity_metrics
from src import config
from src.preprocessing import load_processed


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main():
    random.seed(config.SEED)
    spacy.util.fix_random_seed(config.SEED)  # résultats reproductibles
    train = load_jsonl(config.DATA_PROCESSED / "ner_train.jsonl")
    nlp = spacy.blank("xx")
    ner = nlp.add_pipe("ner")
    for lab in ("LOC", "DATE"):
        ner.add_label(lab)
    examples = []
    for r in train:
        doc = nlp.make_doc(r["text"])
        ents = [tuple(e) for e in r["entities"]]
        # alignment_mode="expand" : gère les entités collées à un proclitique (لجربة)
        spans = [doc.char_span(s, e, label=l, alignment_mode="expand") for s, e, l in ents]
        examples.append(Example.from_dict(doc, {"entities": [(s.start_char, s.end_char, s.label_) for s in spans if s]}))
    opt = nlp.initialize(lambda: examples)
    for epoch in range(30):
        random.shuffle(examples)
        losses = {}
        for i in range(0, len(examples), 16):
            nlp.update(examples[i:i + 16], sgd=opt, drop=0.2, losses=losses)
        print(epoch, losses)
    full, ch = load_processed()
    out = {}
    for name, d in (("test", full[(full.split == "test") & (full.is_travel == 1)]), ("challenge", ch[ch.is_travel == 1])):
        preds = [[{"start": e.start_char, "end": e.end_char, "label": e.label_} for e in nlp(q).ents] for q in d["query"]]
        out[name] = entity_metrics(list(d["entities"]), preds)
    times = []
    for q in list(full[full.split == "test"]["query"])[:150]:
        t0 = time.perf_counter()
        nlp(q)
        times.append((time.perf_counter() - t0) * 1000)
    out["latency_ms_per_query"] = round(float(np.median(times)), 3)
    model_dir = config.MODELS_DIR / "ner" / "spacy_xx"
    nlp.to_disk(model_dir)
    out["model_size_mb"] = round(sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / 2 ** 20, 2)
    (config.REPORTS_DIR / "results_spacy_ner.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
