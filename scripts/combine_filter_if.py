"""Filtre voyage / hors voyage : combinaison modèle binaire + Isolation Forest, choisie sur la VALIDATION.

1. Isolation Forest réentraîné sur la représentation interne du MODÈLE BINAIRE (models/v2/travel_binary),
   avec les seuls messages de voyage du train (il n'apprend jamais le hors voyage).
   Petite grille : ACP (aucune, 32), max_samples (256, 1024), max_features (0,5, 1,0) ; 300 arbres ;
   critère : AUC voyage / hors voyage sur la validation.
2. Score IF converti en « degré d'anomalie » a_if dans [0, 1] grâce à la fonction de répartition empirique
   des scores des voyages du train (a_if = 0,95 : plus atypique que 95 % d'entre eux).
3. Trois décisions comparées sur la validation (F1 macro voyage / hors voyage) :
   - binaire seul (seuil déjà choisi sur la validation) ;
   - règle OU : hors voyage si binaire OU IF (seuil IF réglé sur la validation) ;
   - fusion : w x P(hors voyage) + (1 - w) x a_if >= seuil (w et seuil réglés sur la validation).
   À égalité, la plus simple (binaire seul) est gardée. Test, pièges, challenge, contrôles : rapport seulement.

    python scripts/combine_filter_if.py
Sorties : models/v2/novelty_if.joblib, combinaison dans models/v2/travel_binary/filter_config.json,
reports/v2/travel_filter_combination.json
"""
import itertools
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.filter_eval import eval_sets, evaluate_fn  # noqa: E402
from src.config import SEED  # noqa: E402
from src.intent_models import FineTunedEncoder  # noqa: E402

BIN = ROOT / "models" / "v2" / "travel_binary"
OUT_IF = ROOT / "models" / "v2" / "novelty_if.joblib"
REP = ROOT / "reports" / "v2" / "travel_filter_combination.json"


def mf1(y, p):
    return float(f1_score(y, p, average="macro"))


def main():
    cfg = json.loads((BIN / "filter_config.json").read_text(encoding="utf-8"))
    m = FineTunedEncoder.load(BIN)
    k_oos = m.labels.index("hors_voyage")
    df = pd.read_csv(ROOT / "data" / "v2" / "dataset_v2.csv", keep_default_na=False)
    tr_travel = df[(df.split == "train") & (df.intent != "out_of_scope")]
    tr_travel = tr_travel[~tr_travel.source.str.startswith("augmentation")]  # pas les variantes à fautes
    va = df[df.split == "validation"]
    yva = (va.intent != "out_of_scope").to_numpy()

    X_tr = m.embed(list(tr_travel.text))
    X_va = m.embed(list(va.text))
    p_va = m.predict_proba(list(va.text))[:, k_oos]
    print(f"IF : {len(X_tr)} messages de voyage du train ; validation {len(yva)}", flush=True)

    # 1. Isolation Forest : grille, critère AUC sur la validation
    best = None
    for pca_dim, ms, mf in itertools.product([None, 32], [256, 1024], [0.5, 1.0]):
        pca = PCA(pca_dim, random_state=SEED).fit(X_tr) if pca_dim else None
        f = lambda X: pca.transform(X) if pca is not None else X  # noqa: E731
        forest = IsolationForest(n_estimators=300, max_samples=ms, max_features=mf, random_state=SEED,
                                 n_jobs=-1).fit(f(X_tr))
        auc = roc_auc_score(yva, forest.score_samples(f(X_va)))
        print(f"  ACP {pca_dim} max_samples {ms} max_features {mf} : AUC validation {auc:.4f}", flush=True)
        if best is None or auc > best[0]:
            best = (auc, pca_dim, ms, mf, pca, forest)
    auc, pca_dim, ms, mf, pca, forest = best
    proj = (lambda X: pca.transform(X)) if pca is not None else (lambda X: X)
    ref = np.sort(forest.score_samples(proj(X_tr)))  # scores des messages de voyage du train

    def a_if(X):  # degré d'anomalie = 1 - part des voyages du train encore plus atypiques que ce message
        return 1.0 - np.searchsorted(ref, forest.score_samples(proj(X)), side="left") / len(ref)

    a_va = a_if(X_va)

    # 2. décisions comparées sur la validation (voyage = True)
    t_bin = cfg["threshold_p_hors_voyage"]
    cands = {"binaire_seul": {"f1": mf1(yva, p_va < t_bin)}}
    grid = np.round(np.arange(0.5, 1.0, 0.01), 2)
    f_or = [(mf1(yva, (p_va < t_bin) & (a_va < t)), float(t)) for t in grid]
    f, t = max(f_or)
    cands["binaire_ou_if"] = {"f1": f, "threshold_a_if": t}
    f_fu = [(mf1(yva, (w * p_va + (1 - w) * a_va) < t), float(w), float(t))
            for w in np.round(np.arange(0.1, 1.0, 0.1), 1) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    f, w, t = max(f_fu)
    cands["fusion"] = {"f1": f, "w_binaire": w, "threshold": t}
    for k, v in cands.items():
        v["f1"] = round(v["f1"], 4)
    chosen = max(cands, key=lambda k: (cands[k]["f1"], k == "binaire_seul"))
    print("Validation :", json.dumps(cands, ensure_ascii=False), "-> retenu :", chosen, flush=True)

    # 3. rapport sur tous les jeux (test, pièges, challenge, contrôles : jamais utilisés pour choisir)
    def decide(kind):
        def fn(texts):
            P = m.predict_proba(texts)[:, k_oos]
            if kind == "binaire_seul":
                return list(P < t_bin)
            A = a_if(m.embed(texts))
            if kind == "binaire_ou_if":
                return list((P < t_bin) & (A < cands[kind]["threshold_a_if"]))
            c = cands[kind]
            return list((c["w_binaire"] * P + (1 - c["w_binaire"]) * A) < c["threshold"])
        return fn

    sets = eval_sets()
    report = {"isolation_forest": {"features": "binary_fine_tune", "pca": pca_dim, "max_samples": ms,
                                   "max_features": mf, "auc_validation": round(float(auc), 4)},
              "validation": cands, "retenu": chosen,
              "scores": {k: evaluate_fn(decide(k), sets) for k in cands}}
    REP.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    joblib.dump({"forest": forest, "pca": pca, "features": "binary_fine_tune", "ref_scores": ref,
                 "threshold": float(np.quantile(ref, 1 - cands["binaire_ou_if"]["threshold_a_if"])),
                 "threshold_a_if": cands["binaire_ou_if"]["threshold_a_if"], "auc_validation": float(auc)}, OUT_IF)
    cfg["combination"] = {"retenu": chosen, **{k: v for k, v in cands.items()}}
    (BIN / "filter_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report["scores"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
