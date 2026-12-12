"""Rigueur statistique de la comparaison avant (v1) / après (v2) sur les intentions.

Pour chaque jeu (challenge écrit à la main, test indépendant Gemini) :
- intervalle de confiance à 95 % (bootstrap, 2 000 tirages) de l'accuracy et du F1 macro, avant et après ;
- bootstrap APPARIÉ de l'écart (mêmes phrases tirées pour les deux systèmes) ;
- test de McNemar exact (binomial) sur les phrases où un seul des deux systèmes se trompe.
Les prédictions sont reconstituées depuis reports/v2/before.json et after.json (liste complète des erreurs :
une phrase absente de la liste a été bien classée).

    python -m evaluation.statistics
Sortie : reports/v2/statistics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.eval_v2 import load_challenge, load_tsv  # noqa: E402
from src.config import DATA_V2  # noqa: E402

B = 2000


def predictions(result, rows):
    wrong = {}
    for e in result["errors"]:
        wrong.setdefault((e["text"], e["gold"]), e["pred"])
    return [wrong.get((r["text"], r["intent"]), r["intent"]) for r in rows]


def ci(values):
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def main():
    before = json.loads((ROOT / "reports" / "v2" / "before.json").read_text(encoding="utf-8"))
    after = json.loads((ROOT / "reports" / "v2" / "after.json").read_text(encoding="utf-8"))
    sets = {"challenge_v2": [r for r in load_challenge() if r["intent"] != "ambiguous"],
            "test_gen": load_tsv(DATA_V2 / "test_gen.tsv")}
    rng = np.random.default_rng(42)
    out = {}
    for name, rows in sets.items():
        y = np.array([r["intent"] for r in rows])
        pb, pa = np.array(predictions(before[name], rows)), np.array(predictions(after[name], rows))
        n = len(y)
        res = {"n": n}
        for label, p in (("avant", pb), ("apres", pa)):
            res[label] = {"accuracy": round(float((p == y).mean()), 4),
                          "f1_macro": round(float(f1_score(y, p, average="macro")), 4)}
        acc_d, f1_d, acc_b, acc_a, f1_b, f1_a = [], [], [], [], [], []
        for _ in range(B):
            i = rng.integers(0, n, n)
            ab, aa = (pb[i] == y[i]).mean(), (pa[i] == y[i]).mean()
            fb, fa = f1_score(y[i], pb[i], average="macro"), f1_score(y[i], pa[i], average="macro")
            acc_b.append(ab); acc_a.append(aa); f1_b.append(fb); f1_a.append(fa)  # noqa: E702
            acc_d.append(aa - ab); f1_d.append(fa - fb)  # noqa: E702
        res["avant"].update(ic95_accuracy=ci(acc_b), ic95_f1_macro=ci(f1_b))
        res["apres"].update(ic95_accuracy=ci(acc_a), ic95_f1_macro=ci(f1_a))
        res["ecart_apres_moins_avant"] = {"accuracy": round(float(np.mean(acc_d)), 4), "ic95_accuracy": ci(acc_d),
                                          "f1_macro": round(float(np.mean(f1_d)), 4), "ic95_f1_macro": ci(f1_d)}
        only_a = int(((pa == y) & (pb != y)).sum())
        only_b = int(((pb == y) & (pa != y)).sum())
        res["mcnemar"] = {"seul_apres_juste": only_a, "seul_avant_juste": only_b,
                          "p_value": float(binomtest(only_b, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0}
        out[name] = res
        print(name, json.dumps(res, ensure_ascii=False))
    (ROOT / "reports" / "v2" / "statistics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
