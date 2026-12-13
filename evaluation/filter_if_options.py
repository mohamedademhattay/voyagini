"""Combinaisons du filtre voyage / hors voyage avec l'Isolation Forest (demande du 13/12).

Isolation Forest = models/v2/novelty_if.joblib (scripts/combine_filter_if.py) : entraîné sur la représentation
du modèle binaire, avec les seuls messages de voyage du train ; a_if = degré d'anomalie dans [0, 1].
Comparés (paramètres déjà fixés sur la VALIDATION, rien n'est réglé ici) :
- filtre actuel : fusion binaire + intentions (50 / 50) + règle derja ;
- binaire OU IF : hors voyage si le binaire le dit OU si l'IF juge le message très atypique ;
- fusion binaire + IF : 0,9 x P_binaire + 0,1 x a_if >= 0,85 ;
- filtre actuel OU IF : le filtre actuel, plus un veto de l'IF.
Jeux : validation, test, pièges du test, challenge, contrôles, test aveugle n° 1 (le n° 2 n'est pas touché).

    python -m evaluation.filter_if_options
Sortie : reports/v2/filter_if_options.json et .md
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.filter_eval import binary, eval_sets  # noqa: E402
from src.config import DATA_V2, INTENT_LIST  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402
from src.travel_filter import buy_sell_rule  # noqa: E402


def main():
    sets = eval_sets()
    blind = pd.read_csv(DATA_V2 / "filter_blind_test.tsv", sep="\t", keep_default_na=False)
    sets["aveugle_1"] = pd.DataFrame({"text": blind.text,
                                      "intent": np.where(blind.label == "voyage", "voyage", "out_of_scope")})
    cfg = json.loads((ROOT / "models" / "v2" / "travel_binary" / "filter_config.json").read_text(encoding="utf-8"))
    mb = FineTunedEncoder.load(ROOT / "models" / "v2" / "travel_binary")
    sel = json.loads((ROOT / "models" / "v2" / "selection.json").read_text(encoding="utf-8"))
    mi = FineTunedEncoder.load(ROOT / "models" / "v2" / sel["intent"]["path"])
    nov = joblib.load(ROOT / "models" / "v2" / "novelty_if.joblib")
    ref, forest, pca = nov["ref_scores"], nov["forest"], nov.get("pca")
    fu, comb = cfg["fusion_intent"], cfg["combination"]
    kb, ki = mb.labels.index("hors_voyage"), INTENT_LIST.index("out_of_scope")

    def a_if(texts):
        X = mb.embed(texts)
        X = pca.transform(X) if pca is not None else X
        return 1.0 - np.searchsorted(ref, forest.score_samples(X), side="left") / len(ref)

    res, L = {}, []
    for name, d in sets.items():
        texts = list(d.text)
        y = np.array([i != "out_of_scope" for i in d.intent])
        pb, pi, A = mb.predict_proba(texts)[:, kb], mi.predict_proba(texts)[:, ki], a_if(texts)
        rule = np.array([buy_sell_rule(t) for t in texts])
        actuel = ((fu["w_binaire"] * pb + (1 - fu["w_binaire"]) * pi) < fu["threshold"]) & ~rule
        options = {
            "filtre actuel (binaire + intentions + règle)": actuel,
            "binaire OU Isolation Forest": (pb < cfg["threshold_p_hors_voyage"]) & (A < comb["binaire_ou_if"]["threshold_a_if"]),
            "fusion binaire + Isolation Forest": (comb["fusion"]["w_binaire"] * pb + (1 - comb["fusion"]["w_binaire"]) * A)
                                                 < comb["fusion"]["threshold"],
            "filtre actuel OU Isolation Forest": actuel & (A < comb["binaire_ou_if"]["threshold_a_if"]),
        }
        res[name] = {}
        for opt, pred in options.items():
            r = binary(list(y), list(pred))
            if len(set(y)) > 1:
                r["f1_macro"] = round(float(f1_score(y, pred, average="macro")), 4)
            res[name][opt] = r
    (ROOT / "reports" / "v2" / "filter_if_options.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                               default=float), encoding="utf-8")
    opts = list(next(iter(res.values())))
    L += ["| Jeu | " + " | ".join(opts) + " |", "|---|" + "---|" * len(opts)]
    for name, r in res.items():
        cells = []
        for o in opts:
            x = r[o]
            v = f"{x['rappel_voyage']:.0%}" if x["rappel_voyage"] is not None else "—"
            h = f"{x['rappel_hors_voyage']:.0%}" if x["rappel_hors_voyage"] is not None else "—"
            cells.append(f"voyage {v} / hors {h}" + (f" · F1 {x['f1_macro']:.3f}" if "f1_macro" in x else ""))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    md = ("Voyages acceptés / hors voyage rejetés (et F1 macro quand les deux classes sont présentes).\n\n"
          + "\n".join(L))
    (ROOT / "reports" / "v2" / "filter_if_options.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
