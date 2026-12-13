"""Combinaisons du filtre voyage / hors voyage avec l'Isolation Forest (demande du 13/12).

Isolation Forest = models/v2/novelty_if.joblib (scripts/combine_filter_if.py) : entraîné sur la représentation
du modèle binaire, avec les seuls messages de voyage du train ; a_if = P(hors voyage) donnée par un calibrateur
isotone appris sur la validation (depuis le 13/12 ; avant : rang parmi les voyages du train, qui saturait).
Comparés (paramètres déjà fixés sur la VALIDATION, rien n'est réglé ici) :
- filtre actuel : fusion binaire + intentions (50 / 50) + règle derja ;
- binaire OU IF : hors voyage si le binaire le dit OU si l'IF juge le message très atypique ;
- fusion binaire + IF : 0,9 x P_binaire + 0,1 x a_if >= 0,85 ;
- filtre actuel OU IF : le filtre actuel, plus un veto de l'IF.
Jeux : validation, test, pièges du test, challenge, contrôles, test aveugle n° 1 (le n° 2 n'est pas touché).

    python -m evaluation.filter_if_options
    python -m evaluation.filter_if_options --aveugle-2 [--ancien dossier]   (mesure UNIQUE du test aveugle n° 2,
        configuration figée avant ; --ancien : classifieur d'intentions du 11/12 pour comparaison)
    python -m evaluation.filter_if_options --aveugle-2 --mesure-2   (2e mesure, après la calibration de l'IF du
        13/12 : le test n'est plus aveugle ; sortie filter_blind2_mesure2.json et .md)
Sortie : reports/v2/filter_if_options.json et .md (ou filter_blind2.json et .md)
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
    blind2 = "--aveugle-2" in sys.argv
    if blind2:
        b = pd.read_csv(DATA_V2 / "filter_blind_test2.tsv", sep="\t", keep_default_na=False)
        sets = {"aveugle_2": pd.DataFrame({"text": b.text, "language": b.language,
                                           "intent": np.where(b.label == "voyage", "voyage", "out_of_scope")})}
        for lang in sorted(set(b.language)):
            k = b.language == lang
            sets[f"aveugle_2 · {lang}"] = sets["aveugle_2"][k.values]
    else:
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
    old = FineTunedEncoder.load(Path(sys.argv[sys.argv.index("--ancien") + 1])) if "--ancien" in sys.argv else None

    def a_if(texts):
        X = mb.embed(texts)
        X = pca.transform(X) if pca is not None else X
        if nov.get("calibrator") is not None:
            return nov["calibrator"].predict(forest.score_samples(X))
        return 1.0 - np.searchsorted(ref, forest.score_samples(X), side="left") / len(ref)

    res, L = {}, []
    for name, d in sets.items():
        texts = list(d.text)
        y = np.array([i != "out_of_scope" for i in d.intent])
        pb, pi, A = mb.predict_proba(texts)[:, kb], mi.predict_proba(texts)[:, ki], a_if(texts)
        rule = np.array([buy_sell_rule(t) for t in texts])
        actuel = ((fu["w_binaire"] * pb + (1 - fu["w_binaire"]) * pi) < fu["threshold"]) & ~rule
        fi = comb["fusion"]
        fusion_if = ((fi["w_binaire"] * pb + (1 - fi["w_binaire"]) * A) < fi["threshold"]) & ~rule
        options = {
            "EN SERVICE : binaire + IF + règle": fusion_if,
            "binaire + intentions + règle": actuel,
            "binaire OU IF + règle": (pb < cfg["threshold_p_hors_voyage"]) & (A < comb["binaire_ou_if"]["threshold_a_if"]) & ~rule,
            "binaire seul": pb < cfg["threshold_p_hors_voyage"],
        }
        if old is not None:
            options["ancien filtre (11/12, intentions seules)"] = np.array(old.predict(texts)) != "out_of_scope"
        res[name] = {}
        for opt, pred in options.items():
            r = binary(list(y), list(pred))
            if len(set(y)) > 1:
                r["f1_macro"] = round(float(f1_score(y, pred, average="macro")), 4)
            res[name][opt] = r
    stem = ("filter_blind2_mesure2" if "--mesure-2" in sys.argv else "filter_blind2") if blind2 else "filter_if_options"
    (ROOT / "reports" / "v2" / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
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
    (ROOT / "reports" / "v2" / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
