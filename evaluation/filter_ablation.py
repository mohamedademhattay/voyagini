"""Ablation du filtre voyage / hors voyage : ce que chaque ajout a apporté.

A. Données : les versions successives du modèle binaire (gardées pendant le chantier du 12/12, chacune avec son
   seuil choisi sur SA validation) :
   v1 = + pièges hors voyage ; v2 = + voyages contrastés ; v3 = + messages courts (dont arabizi incohérent) ;
   v4 (en service) = v3 sans l'arabizi incohérent.
B. Décision : avec le modèle en service, chaque composant retiré ou ajouté (intentions seules, binaire seul,
   fusion, fusion + règle derja).
Jeux : test (2 048, Gemini), pièges du test (100), challenge (écrit à la main), contrôles (16), test aveugle
(181, créé après tous les réglages). Mesure seulement : rien n'est réglé ici.

    python -m evaluation.filter_ablation v1=chemin v2=chemin v3=chemin
Sortie : reports/v2/filter_ablation.json et .md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.filter_eval import binary, eval_sets  # noqa: E402
from src.config import DATA_V2, INTENT_LIST  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402
from src.travel_filter import buy_sell_rule  # noqa: E402

COLS = [("test_hardneg", "rappel_hors_voyage", "pièges rejetés"), ("test", "rappel_voyage", "test : voyages acceptés"),
        ("test", "rappel_hors_voyage", "test : hors voyage rejetés"), ("challenge", "accuracy", "challenge : exactitude"),
        ("controles", "rappel_voyage", "contrôles acceptés"), ("aveugle", "rappel_voyage", "aveugle : voyages acceptés"),
        ("aveugle", "rappel_hors_voyage", "aveugle : hors voyage rejetés")]


def main():
    sets = {k: v for k, v in eval_sets().items() if k != "validation"}
    blind = pd.read_csv(DATA_V2 / "filter_blind_test.tsv", sep="\t", keep_default_na=False)
    sets["aveugle"] = pd.DataFrame({"text": blind.text, "intent": np.where(blind.label == "voyage", "voyage",
                                                                           "out_of_scope")})
    gold = {n: np.array([i != "out_of_scope" for i in d.intent]) for n, d in sets.items()}
    texts = {n: list(d.text) for n, d in sets.items()}

    def measure(pred):  # pred : dict jeu -> booléens (True = voyage)
        return {n: binary(list(gold[n]), list(pred[n])) for n in sets}

    out = {"donnees": {}, "decision": {}}
    versions = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    versions["v4 (en service)"] = str(ROOT / "models" / "v2" / "travel_binary")
    for name, path in versions.items():
        m = FineTunedEncoder.load(Path(path))
        t = json.loads((Path(path) / "filter_config.json").read_text(encoding="utf-8"))["threshold_p_hors_voyage"]
        k = m.labels.index("hors_voyage")
        P = {n: m.predict_proba(texts[n])[:, k] for n in sets}
        out["donnees"][name] = measure({n: P[n] < t for n in sets})
        print(name, "fait", flush=True)
    # décision, avec le modèle en service
    cfg = json.loads((ROOT / "models" / "v2" / "travel_binary" / "filter_config.json").read_text(encoding="utf-8"))
    fu = cfg["fusion_intent"]
    sel = json.loads((ROOT / "models" / "v2" / "selection.json").read_text(encoding="utf-8"))
    mi = FineTunedEncoder.load(ROOT / "models" / "v2" / sel["intent"]["path"])
    ki = INTENT_LIST.index("out_of_scope")
    PI = {n: mi.predict_proba(texts[n])[:, ki] for n in sets}
    rule = {n: np.array([buy_sell_rule(x) for x in texts[n]]) for n in sets}
    fused = {n: (fu["w_binaire"] * P[n] + (1 - fu["w_binaire"]) * PI[n]) < fu["threshold"] for n in sets}
    out["decision"] = {
        "intentions seules (argmax)": measure({n: np.array(mi.predict(texts[n])) != "out_of_scope" for n in sets}),
        "binaire seul": out["donnees"]["v4 (en service)"],
        "fusion 50/50": measure(fused),
        "fusion 50/50 + règle derja (en service)": measure({n: fused[n] & ~rule[n] for n in sets})}
    (ROOT / "reports" / "v2" / "filter_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1,
                                                                             default=float), encoding="utf-8")
    L = []
    for part, title in (("donnees", "A. Données (modèle binaire seul)"), ("decision", "B. Décision (modèle v4)")):
        L += [f"### {title}", "", "| Variante | " + " | ".join(c[2] for c in COLS) + " |",
              "|---|" + "---|" * len(COLS)]
        for name, r in out[part].items():
            L.append(f"| {name} | " + " | ".join(f"{r[s][k]:.0%}" for s, k, _ in COLS) + " |")
        L.append("")
    (ROOT / "reports" / "v2" / "filter_ablation.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
