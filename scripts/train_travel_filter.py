"""Modèle binaire du filtre voyage / hors voyage (supervisé, deux classes).

multilingual-e5-small fine-tuné avec une tête à 2 classes (« voyage », « hors_voyage »).
- voyage = toutes les intentions sauf out_of_scope (y compris salutations / conseiller : le chatbot y répond) ;
- hors_voyage = out_of_scope, dont les « faux amis » (style hard_neg : acheter une voiture, logement à l'année...) ;
- classes déséquilibrées (~10 % de hors voyage) : perte pondérée (poids = n / (2 x n_classe)) ;
- réglage (pondération) et seuil de décision choisis sur la VALIDATION uniquement (F1 macro) ;
- test, pièges (test_hardneg, Gemini, jamais vus), challenge et contrôles : rapportés, jamais utilisés pour choisir.

    python scripts/train_travel_filter.py
Sorties : models/v2/travel_binary/ (modèle + config.json du filtre), reports/v2/travel_filter.json et .md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.filter_eval import eval_sets, evaluate_fn  # noqa: E402
from src.config import SEED  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402

OUT = ROOT / "models" / "v2" / "travel_binary"
REP = ROOT / "reports" / "v2"
LABELS = ["hors_voyage", "voyage"]
E5 = "intfloat/multilingual-e5-small"


def to_label(intents):
    return ["hors_voyage" if i == "out_of_scope" else "voyage" for i in intents]


def macro_f1(y_travel, pred_travel):
    from sklearn.metrics import f1_score
    return f1_score(y_travel, pred_travel, average="macro")


def best_threshold(p_oos, y_travel):
    """Seuil sur P(hors_voyage) maximisant le F1 macro de la validation."""
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    scores = [(macro_f1(y_travel, list(p_oos < t)), t) for t in grid]
    f, t = max(scores, key=lambda x: (x[0], -abs(x[1] - 0.5)))
    return float(t), float(f)


def main():
    df = pd.read_csv(ROOT / "data" / "v2" / "dataset_v2.csv", keep_default_na=False)
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    ytr, yva = to_label(tr.intent), to_label(va.intent)
    n = len(ytr)
    weight = {c: n / (2 * ytr.count(c)) for c in LABELS}
    print(f"train {n} (hors voyage {ytr.count('hors_voyage')}) | validation {len(yva)} | poids {weight}", flush=True)
    yva_travel = [y == "voyage" for y in yva]

    # pondération : « équilibrée » (n / 2 n_classe, ~7x pour le hors voyage) ou « racine » (plus douce) ;
    # lr 5e-5 (retenu sur la validation lors des deux premiers entraînements, contre 1e-4)
    weights = {"equilibree": weight, "racine": {c: float(np.sqrt(w)) for c, w in weight.items()}}
    runs = []
    for wname, w in weights.items():
        lr = 5e-5
        m = FineTunedEncoder(E5, epochs=5, lr=lr, seed=SEED, labels=LABELS, class_weight=w)
        m.fit(list(tr.text), ytr, val_texts=list(va.text), val_intents=yva, verbose=True)
        p = m.predict_proba(list(va.text))[:, 0]
        t, f = best_threshold(p, yva_travel)
        print(f"  poids {wname} : meilleure époque {m.best_epoch}, seuil {t}, F1 macro validation {f:.4f}", flush=True)
        runs.append((f, wname, t, m))
    f, wname, t, m = max(runs, key=lambda r: r[0])
    weight = weights[wname]

    OUT.mkdir(parents=True, exist_ok=True)
    m.save(OUT)
    cfg = {"model": f"{E5.split('/')[-1]} fine-tuné (binaire)", "lr": lr, "best_epoch": m.best_epoch,
           "threshold_p_hors_voyage": t, "val_macro_f1": round(f, 4), "class_weight": weight,
           "train_time_s": round(m.train_time_s, 1),
           "weighting": wname,
           "candidates": [{"weighting": r[1], "threshold": r[2], "val_macro_f1": round(r[0], 4)} for r in runs]}
    (OUT / "filter_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    def is_travel(texts):
        return list(m.predict_proba(texts)[:, 0] < t)

    t0 = time.perf_counter()
    for x in eval_sets()["test"].text[:200]:
        is_travel([x])
    latency = (time.perf_counter() - t0) / 200 * 1000
    res = {"config": cfg, "latency_ms": round(latency, 1), "scores": evaluate_fn(is_travel)}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "travel_filter.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
