"""Mesure UNIQUE du filtre voyage / hors voyage sur le test aveugle (data/v2/filter_blind_test.tsv).

Rien n'est réglé sur ce jeu : les seuils et la fusion viennent de models/v2/travel_binary/filter_config.json,
fixés avant sa création. Comparés : filtre en service (fusion + règle derja), ses composants seuls, et
l'ancien filtre (classifieur d'intentions du 11/12, si son dossier est fourni).

    python -m evaluation.filter_blind_eval [--ancien chemin/vers/intent_ft_e5_du_11_12]   (test aveugle n° 1)
    python -m evaluation.filter_blind_eval --version 2                                   (n° 2, mesure unique)
Sortie : reports/v2/filter_blind_eval.json (n° 1) ou filter_blind_eval2.json (n° 2)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.filter_eval import binary  # noqa: E402
from src.config import DATA_V2, INTENT_LIST  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402
from src.travel_filter import TravelFilter, buy_sell_rule  # noqa: E402


def detail(y, pred, langs):
    out = binary(list(y), list(pred))
    out["par_langue"] = {}
    for lang in sorted(set(langs)):
        k = np.array(langs) == lang
        out["par_langue"][lang] = binary(list(np.array(y)[k]), list(np.array(pred)[k]))
    return out


def main():
    v2 = "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "2"
    df = pd.read_csv(DATA_V2 / ("filter_blind_test2.tsv" if v2 else "filter_blind_test.tsv"), sep="\t",
                     keep_default_na=False)
    texts, langs = list(df.text), list(df.language)
    y = np.array(df.label == "voyage")
    f = TravelFilter()
    cfg = (f.binary(), f.binary_config)[1]
    fu = cfg["fusion_intent"]
    sel = json.loads((ROOT / "models" / "v2" / "selection.json").read_text(encoding="utf-8"))
    mi = FineTunedEncoder.load(ROOT / "models" / "v2" / sel["intent"]["path"])
    k = INTENT_LIST.index("out_of_scope")
    pb = f.p_hors_voyage(texts)
    pi = mi.predict_proba(texts)[:, k]
    rule = np.array([buy_sell_rule(t) for t in texts])
    fused = (fu["w_binaire"] * pb + (1 - fu["w_binaire"]) * pi) < fu["threshold"]
    res = {"n": len(df), "n_voyage": int(y.sum()), "n_hors_voyage": int((~y).sum()),
           "filtres": {
               "en_service (fusion + règle derja)": detail(y, fused & ~rule, langs),
               "fusion seule": detail(y, fused, langs),
               "modele binaire seul": detail(y, pb < cfg["threshold_p_hors_voyage"], langs),
               "classifieur d'intentions seul (12/12)": detail(y, mi.predict(texts) != np.array(["out_of_scope"]), langs)}}
    if "--ancien" in sys.argv:
        old = FineTunedEncoder.load(Path(sys.argv[sys.argv.index("--ancien") + 1]))
        res["filtres"]["ancien filtre (classifieur d'intentions du 11/12)"] = detail(
            y, np.array(old.predict(texts)) != "out_of_scope", langs)
    errs = [{"text": t, "label": "voyage" if a else "hors_voyage", "langue": l}
            for t, a, p, l in zip(texts, y, fused & ~rule, langs) if a != p]
    res["erreurs_filtre_en_service"] = errs
    (ROOT / "reports" / "v2" / ("filter_blind_eval2.json" if v2 else "filter_blind_eval.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                               default=float), encoding="utf-8")
    for name, r in res["filtres"].items():
        print(f"{name:52} acc {r['accuracy']:.3f}  voyage acceptés {r['rappel_voyage']:.3f}  "
              f"hors voyage rejetés {r['rappel_hors_voyage']:.3f}")


if __name__ == "__main__":
    main()
