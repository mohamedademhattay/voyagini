"""Stabilité des résultats : le classifieur d'intentions retenu est réentraîné avec d'autres graines aléatoires.

Même configuration que le modèle retenu (multilingual-e5-small fine-tuné, lr et nombre d'époques de
reports/v2/results.json), mêmes données ; seule la graine change (ordre des lots, initialisation de la tête).
Les modèles ne sont pas gardés (seules les mesures le sont) ; le modèle en service n'est pas modifié.

    python scripts/seed_stability.py [--seeds 1 2 3]
Sortie : reports/v2/seed_stability.json (validation, test, challenge par graine ; moyenne et écart-type)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.eval_v2 import load_challenge, load_tsv  # noqa: E402
from src.config import DATA_V2, SEED  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402

E5 = "intfloat/multilingual-e5-small"
OUT = ROOT / "reports" / "v2" / "seed_stability.json"


def scores(y, p):
    return {"accuracy": round(float(accuracy_score(y, p)), 4), "f1_macro": round(float(f1_score(y, p, average="macro")), 4)}


def main():
    seeds = [int(s) for s in sys.argv[sys.argv.index("--seeds") + 1:]] if "--seeds" in sys.argv else [1, 2, 3]
    res = json.loads((ROOT / "reports" / "v2" / "results.json").read_text(encoding="utf-8"))["intent"]["ft_e5"]
    lr = res["selected"]["lr"]
    df = pd.read_csv(DATA_V2 / "dataset_v2.csv", keep_default_na=False)
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    te = load_tsv(DATA_V2 / "test_gen.tsv")
    ch = [r for r in load_challenge() if r["intent"] != "ambiguous"]
    out = {"config": {"model": E5, "lr": lr, "epochs": 8, "seed_modele_en_service": SEED}, "runs": {}}
    if OUT.exists():  # reprise : les graines déjà mesurées ne sont pas refaites
        out["runs"] = json.loads(OUT.read_text(encoding="utf-8")).get("runs", {})
    for s in [SEED] + seeds:
        if str(s) in out["runs"]:
            continue
        if s == SEED:  # modèle en service (graine 42) : mesuré tel quel, pas réentraîné
            sel = json.loads((ROOT / "models" / "v2" / "selection.json").read_text(encoding="utf-8"))
            m = FineTunedEncoder.load(ROOT / "models" / "v2" / sel["intent"]["path"])
            m.best_epoch = res.get("best_epoch")
        else:
            m = FineTunedEncoder(E5, epochs=8, lr=lr, seed=s)
            m.fit(list(tr.text), list(tr.intent), val_texts=list(va.text), val_intents=list(va.intent))
        out["runs"][str(s)] = {
            "best_epoch": m.best_epoch,
            "validation": scores(list(va.intent), m.predict(list(va.text))),
            "test": scores([r["intent"] for r in te], m.predict([r["text"] for r in te])),
            "challenge": scores([r["intent"] for r in ch], m.predict([r["text"] for r in ch]))}
        print(s, out["runs"][str(s)], flush=True)
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        del m
        import torch
        torch.cuda.empty_cache()
    summary = {}
    for split in ("validation", "test", "challenge"):
        for k in ("accuracy", "f1_macro"):
            v = np.array([r[split][k] for r in out["runs"].values()])
            summary[f"{split}_{k}"] = {"moyenne": round(float(v.mean()), 4), "ecart_type": round(float(v.std(ddof=1)), 4)
                                       if len(v) > 1 else None, "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    out["resume"] = summary
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
