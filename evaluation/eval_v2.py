"""Évaluation commune « avant / après » sur les jeux v2.

Un système = une fonction predict(text) -> {"intent": str, "entities": [{"text", "label"}]}.
Métriques :
- intention : accuracy, précision / rappel / F1 macro (sur les intentions présentes dans le jeu),
  matrice de confusion ; les lignes "ambiguous" sont exclues de ces scores ;
- entités : précision / rappel / F1 micro, par étiquette, en comparant les couples (étiquette, texte) ;
- latence : médiane et moyenne par requête (ms), une requête à la fois.
"""
import csv
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.config import DATA_V2


def parse_entities(s):
    out = []
    for x in filter(None, (s or "").split("|")):
        lab, txt = x.split(":", 1)
        out.append({"label": lab, "text": txt})
    return out


def load_tsv(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
    for r in rows:
        r["entities"] = parse_entities(r.get("entities", ""))
    return rows


def load_challenge():
    return load_tsv(DATA_V2 / "challenge_v2.tsv")


def _norm(t):
    return " ".join(t.strip(" .,!?؟،").casefold().split())


def entity_scores(gold_rows, pred_rows, labels=("LOC", "DATE", "DURATION", "BUDGET", "TRAVELERS")):
    res = {}
    for lab in list(labels) + ["ALL"]:
        tp = fp = fn = 0
        for g, p in zip(gold_rows, pred_rows):
            gs = [(_norm(e["text"]), e["label"]) for e in g if lab in ("ALL", e["label"])]
            ps = [(_norm(e["text"]), e["label"]) for e in p if lab in ("ALL", e["label"])]
            rest = list(ps)
            for x in gs:
                if x in rest:
                    tp += 1
                    rest.remove(x)
                else:
                    fn += 1
            fp += len(rest)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        res[lab] = {"precision": round(pr, 4), "recall": round(rc, 4),
                    "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0, "support": tp + fn}
    return res


def evaluate(predict, rows, name="", warmup=3):
    for r in rows[:warmup]:
        predict(r["text"])
    preds, lat = [], []
    for r in rows:
        t = time.perf_counter()
        preds.append(predict(r["text"]))
        lat.append((time.perf_counter() - t) * 1000)
    keep = [i for i, r in enumerate(rows) if r["intent"] != "ambiguous"]
    y = [rows[i]["intent"] for i in keep]
    p = [preds[i]["intent"] for i in keep]
    labels = sorted(set(y))
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=labels, average="macro", zero_division=0)
    return {
        "system": name, "n": len(rows), "n_intent": len(keep),
        "intent": {"accuracy": round(accuracy_score(y, p), 4), "precision_macro": round(P, 4),
                   "recall_macro": round(R, 4), "f1_macro": round(F, 4)},
        "entities": entity_scores([r["entities"] for r in rows], [pr["entities"] for pr in preds]),
        "latency_ms": {"median": round(float(np.median(lat)), 2), "mean": round(float(np.mean(lat)), 2)},
        "confusion": {"labels": labels, "matrix": confusion_matrix(y, p, labels=labels).tolist()},
        "errors": [{"text": rows[i]["text"], "gold": rows[i]["intent"], "pred": preds[i]["intent"]}
                   for i in keep if preds[i]["intent"] != rows[i]["intent"]],
    }
