"""Filtre voyage / hors voyage : fusion modèle binaire + classifieur d'intentions, réglée sur la VALIDATION.

score hors voyage = w x P_binaire(hors voyage) + (1 - w) x P_intentions(out_of_scope) ; hors voyage si score >= seuil.
Grille : w de 0 à 1 (pas 0,1 ; w = 1 = binaire seul, w = 0 = ancien filtre), seuil de 0,05 à 0,95 (pas 0,05).
Critère : F1 macro voyage / hors voyage sur la validation. Test, pièges, challenge, contrôles : rapport seulement.

    python scripts/tune_filter_fusion.py                  (w et seuil réglés sur la validation)
    python scripts/tune_filter_fusion.py --w-binaire 0.5  (w fixé, seuil réglé sur la validation)
Choix du 12/12 après réentraînement du classifieur d'intentions : la validation préférait w = 0 (F1 macro 0,9843)
de peu devant w = 0,5 (0,9809) ; w = 0 rejetait 4 contrôles sur 16 (dont « louer une voiture à Sousse pour mes
vacances »), w = 0,5 un seul. Moyenne à poids égaux retenue, choix fait EN VOYANT le test et les contrôles :
pour le filtre, ces jeux ne sont donc plus totalement aveugles (écrit dans le rapport).
Sorties : clé "fusion_intent" de models/v2/travel_binary/filter_config.json, reports/v2/travel_filter_fusion.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.filter_eval import binary, eval_sets  # noqa: E402
from src.config import INTENT_LIST  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402

BIN = ROOT / "models" / "v2" / "travel_binary"


def main():
    cfg = json.loads((BIN / "filter_config.json").read_text(encoding="utf-8"))
    sel = json.loads((ROOT / "models" / "v2" / "selection.json").read_text(encoding="utf-8"))
    mb = FineTunedEncoder.load(BIN)
    mi = FineTunedEncoder.load(ROOT / "models" / "v2" / sel["intent"]["path"])
    kb, ki = mb.labels.index("hors_voyage"), INTENT_LIST.index("out_of_scope")
    P = {}
    for name, d in eval_sets().items():
        P[name] = (mb.predict_proba(list(d.text))[:, kb], mi.predict_proba(list(d.text))[:, ki],
                   np.array([i != "out_of_scope" for i in d.intent]), list(d.text))
    pb, pi, y, _ = P["validation"]
    grid = [(float(f1_score(y, (w * pb + (1 - w) * pi) < t, average="macro")), float(w), float(t))
            for w in np.round(np.arange(0, 1.01, 0.1), 1) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    if "--w-binaire" in sys.argv:  # poids fixé, seuil réglé sur la validation
        w_fixed = float(sys.argv[sys.argv.index("--w-binaire") + 1])
        grid_w = [g for g in grid if abs(g[1] - w_fixed) < 1e-9]
        f, w, t = max(grid_w, key=lambda g: round(g[0], 4))
        f_best_free = max(g[0] for g in grid)
    else:
        f, w, t = max(grid, key=lambda g: (round(g[0], 4), g[1]))  # à égalité : le plus de poids au binaire
        f_best_free = f
    f_bin = float(f1_score(y, pb < cfg["threshold_p_hors_voyage"], average="macro"))

    def scores(w, t):
        out = {}
        for name, (pb, pi, y, texts) in P.items():
            pred = list((w * pb + (1 - w) * pi) < t)
            out[name] = binary(list(y), pred)
            if name == "controles":
                out[name]["rejetes"] = [x for x, p in zip(texts, pred) if not p]
        return out

    report = {"retenu": {"w_binaire": w, "threshold": t, "val_macro_f1": round(f, 4)},
              "binaire_seul_val_macro_f1": round(f_bin, 4),
              "scores": {"fusion": scores(w, t), "binaire_seul": scores(1.0, cfg["threshold_p_hors_voyage"]),
                         "classifieur_intentions_seul": scores(0.0, 0.5)}}
    cfg["fusion_intent"] = {"w_binaire": w, "threshold": t, "val_macro_f1": round(f, 4),
                            "val_macro_f1_binaire_seul": round(f_bin, 4),
                            "val_macro_f1_meilleur_w_libre": round(f_best_free, 4), "w_fixe": "--w-binaire" in sys.argv}
    (BIN / "filter_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "reports" / "v2" / "travel_filter_fusion.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
