"""Évaluation du filtre voyage / hors voyage (décision = intention out_of_scope du classifieur).

Jeux mesurés :
- validation, test (styles "test" uniquement, comme avant), challenge écrit à la main ;
- test_hardneg : 100 pièges hors voyage générés par Gemini (vocabulaire du voyage + ville, but sans rapport :
  acheter une voiture, louer un logement à l'année, emploi, inscription...) ; jamais vus à l'entraînement ;
- controles : quelques vraies demandes de voyage très proches de ces pièges (louer une voiture pour les
  vacances...), écrites à la main, pour vérifier que le voyage n'est pas rejeté à tort.

    python -m evaluation.filter_eval [dossier_du_modele] [--json sortie.json]
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.eval_v2 import load_challenge  # noqa: E402
from src.config import DATA_V2  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402

CONTROLES = [  # vraies demandes de voyage, proches des pièges (écrites à la main)
    "je veux louer une voiture à Sousse pour mes vacances", "nheb nekri karhba fi sousse lel weekend",
    "I want to rent a car in Djerba for a week", "نحب نكري كرهبة في جربة للعطلة",
    "أريد استئجار سيارة في الحمامات لمدة أسبوع", "nheb n7jez hotel fi sousse 3 lyali",
    "je cherche un hôtel à Sousse pour 3 nuits", "un appartement à louer à Djerba pour une semaine en août",
    "nheb nechri billet tayara l istanbul", "acheter un billet d'avion Tunis Paris",
    "combien coûte une nuit dans un hôtel à Hammamet", "I need an airport taxi in Tunis",
    "Je cherche un hôtel", "c'est combien la nuit ?", "quel temps fait-il à Tunis ?", "une voiture à louer",
]


def binary(y_true_travel, y_pred_travel):
    yt, yp = list(y_true_travel), list(y_pred_travel)
    n = len(yt)
    tp = sum(1 for a, b in zip(yt, yp) if not a and not b)  # positif = hors voyage
    fp = sum(1 for a, b in zip(yt, yp) if a and not b)
    fn = sum(1 for a, b in zip(yt, yp) if not a and b)
    nt, no = sum(yt), n - sum(yt)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": n, "accuracy": round(sum(a == b for a, b in zip(yt, yp)) / n, 4),
            "rappel_voyage": round(sum(1 for a, b in zip(yt, yp) if a and b) / nt, 4) if nt else None,
            "rappel_hors_voyage": round(rec, 4) if no else None,
            "f1_hors_voyage": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}


def eval_sets():
    df = pd.read_csv(DATA_V2 / "dataset_v2.csv", keep_default_na=False)
    ch = [r for r in load_challenge() if r["intent"] != "ambiguous"]
    return {
        "validation": df[df.split == "validation"],
        "test": df[(df.split == "test") & (df["style"] == "test")],
        "test_hardneg": df[(df.split == "test") & (df["style"] == "test_hardneg")],
        "challenge": pd.DataFrame(ch),
        "controles": pd.DataFrame({"text": CONTROLES, "intent": ["voyage"] * len(CONTROLES)}),
    }


def evaluate_fn(is_travel_fn, sets=None):
    """is_travel_fn(liste de textes) -> liste de booléens (True = voyage)."""
    out = {}
    for name, d in (sets or eval_sets()).items():
        pred = list(is_travel_fn(list(d.text)))
        out[name] = binary([i != "out_of_scope" for i in d.intent], pred)
        if name == "controles":
            out[name]["rejetes"] = [t for t, p in zip(d.text, pred) if not p]
    return out


def evaluate(model_dir):
    """Filtre = intention out_of_scope du classifieur d'intentions (dossier fine-tuné)."""
    m = FineTunedEncoder.load(Path(model_dir))
    return evaluate_fn(lambda texts: [p != "out_of_scope" for p in m.predict(texts)])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    res = evaluate(args[0] if args else Path(__file__).resolve().parent.parent / "models" / "v2" / "intent_ft_e5")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                                 encoding="utf-8")
