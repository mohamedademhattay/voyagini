"""Rapport d'évaluation humaine (onglet « 📝 Évaluation » -> data/feedback/human_eval.csv).

- Moyenne des notes (1 à 5) par évaluateur, par langue et par type de requête ; cible du cahier des charges ≥ 3,5.
- Accord entre deux évaluateurs ayant noté les mêmes requêtes : accord exact, accord à ±1 point,
  kappa de Cohen pondéré (quadratique) — à interpréter avec prudence sur 30 requêtes.
Les notes viennent uniquement de personnes : ce script ne produit aucune note lui-même.

    python -m evaluation.human_eval_report
"""
import json

import numpy as np
import pandas as pd

from src.config import FEEDBACK_DIR, REPORTS_DIR


def weighted_kappa(a, b, k=5):
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() else float("nan")


def report(df):
    df = df.dropna(subset=["note"]).copy()
    df["note"] = df["note"].astype(int)
    if "evaluator" not in df:
        df["evaluator"] = "inconnu"
    out = {"n_notes": int(len(df)), "mean": round(float(df["note"].mean()), 2),
           "target_met": bool(df["note"].mean() >= 3.5),
           "by_evaluator": df.groupby("evaluator")["note"].agg(["count", "mean"]).round(2).to_dict("index"),
           "by_language": df.groupby("language")["note"].mean().round(2).to_dict(),
           "by_type": df.groupby("type")["note"].mean().round(2).to_dict()}
    last = df.sort_values("timestamp").groupby(["evaluator", "query"]).tail(1)  # dernière note de chacun
    evals = sorted(last["evaluator"].unique())
    if len(evals) >= 2:
        a, b = evals[:2]
        pivot = last.pivot_table(index="query", columns="evaluator", values="note").dropna(subset=[a, b])
        if len(pivot):
            out["agreement"] = {"evaluators": [a, b], "n_common": int(len(pivot)),
                                "exact": round(float((pivot[a] == pivot[b]).mean()), 3),
                                "within_1": round(float(((pivot[a] - pivot[b]).abs() <= 1).mean()), 3),
                                "weighted_kappa": round(weighted_kappa(pivot[a], pivot[b]), 3)}
    return out


def main():
    path = FEEDBACK_DIR / "human_eval.csv"
    if not path.exists():
        print("Aucune évaluation humaine enregistrée : utiliser l'onglet « 📝 Évaluation » de l'interface.")
        return
    out = report(pd.read_csv(path))
    (REPORTS_DIR / "v2").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "v2" / "human_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
