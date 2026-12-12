"""Filtre voyage / hors voyage : Isolation Forest en CHOIX SUPPLÉMENTAIRE (second avis), réglé avec soin.

Apprentissage : uniquement les messages PERTINENTS du train (toutes les intentions sauf out_of_scope) ;
l'Isolation Forest apprend ce qu'est un message normal pour l'agence et note les messages atypiques.

Recherche d'hyperparamètres (32 configurations) :
- représentation : embeddings e5-small GELÉS, ou représentation interne de l'encodeur FINE-TUNÉ ;
- réduction de dimension (ACP) : aucune, 16, 32 ou 64 dimensions ;
- max_samples (256, 1024), max_features (0,5, 1,0) ; 300 arbres.
Jeu de réglage (jamais le test ni le challenge) : validation + 543 messages hors sujet du train (l'Isolation
Forest ne les a jamais vus : il n'apprend que sur les messages pertinents). Critère : AUC de détection, puis
seuil maximisant le F1 macro. La combinaison avec le classifieur est réglée sur la validation seule (le
classifieur a vu les messages hors sujet du train). Test et challenge : rapport uniquement.

    python scripts/train_isolation_forest.py
"""
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.eval_v2 import load_challenge  # noqa: E402
from src.config import DATA_V2, MODELS_DIR, REPORTS_DIR, SEED  # noqa: E402
from src.intent_models import EncoderFeatures, FineTunedEncoder  # noqa: E402

OUT = MODELS_DIR / "v2" / "novelty_if.joblib"


def binary_scores(y_travel, pred_travel):
    y, p = np.asarray(y_travel), np.asarray(pred_travel)
    return {"f1_macro": round(float(f1_score(y, p, average="macro")), 4),
            "accuracy": round(float((y == p).mean()), 4),
            "hors_sujet_acceptes": f"{int(((~y) & p).sum())}/{int((~y).sum())}",
            "voyages_rejetes": f"{int((y & ~p).sum())}/{int(y.sum())}"}


def best_threshold(y, scores, pred_base=None):
    """Seuil maximisant le F1 macro (voyage si score >= seuil, et si pred_base : combiné au classifieur)."""
    grid = np.unique(np.quantile(scores, np.linspace(0, 0.6, 121)))
    f = [f1_score(y, (scores >= t) if pred_base is None else (pred_base & (scores >= t)), average="macro")
         for t in grid]
    i = int(np.argmax(f))
    return float(grid[i]), float(f[i])


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_V2 / "dataset_v2.csv", keep_default_na=False)
    tr, va, te = df[df.split == "train"], df[df.split == "validation"], df[df.split == "test"]
    ch = [r for r in load_challenge() if r["intent"] != "ambiguous"]
    clf = FineTunedEncoder.load(MODELS_DIR / "v2" / "intent_ft_e5")
    frozen = EncoderFeatures("intfloat/multilingual-e5-small")
    embed = {"e5_gele": frozen.encode, "e5_fine_tune": clf.embed}

    fit_texts = [t for t, i in zip(tr.text, tr.intent) if i != "out_of_scope"]
    tune_texts = list(va.text) + [t for t, i in zip(tr.text, tr.intent) if i == "out_of_scope"]
    tune_y = np.array([i != "out_of_scope" for i in va.intent] + [False] * int((tr.intent == "out_of_scope").sum()))
    eval_sets = {"validation": (list(va.text), list(va.intent)), "test": (list(te.text), list(te.intent)),
                 "challenge": ([r["text"] for r in ch], [r["intent"] for r in ch])}
    E = {k: {"fit": f(fit_texts), "tune": f(tune_texts), **{n: f(x) for n, (x, _) in eval_sets.items()}}
         for k, f in embed.items()}
    print(f"embeddings prêts ({time.time() - t0:.0f} s)", flush=True)

    search = []
    for feat, dims, ms, mf in itertools.product(embed, (None, 16, 32, 64), (256, 1024), (0.5, 1.0)):
        pca = PCA(n_components=dims, random_state=SEED).fit(E[feat]["fit"]) if dims else None
        tf = (lambda X, p=pca: p.transform(X)) if pca else (lambda X: X)
        forest = IsolationForest(n_estimators=300, max_samples=ms, max_features=mf, random_state=SEED,
                                 n_jobs=-1).fit(tf(E[feat]["fit"]))
        s = forest.score_samples(tf(E[feat]["tune"]))
        auc = roc_auc_score(tune_y, s)
        thr, f1 = best_threshold(tune_y, s)
        search.append({"features": feat, "pca": dims, "max_samples": ms, "max_features": mf,
                       "auc_reglage": round(float(auc), 4), "f1_reglage": round(f1, 4), "threshold": thr,
                       "_obj": (forest, pca)})
        print(f"  {feat:13s} acp={str(dims):4s} ms={ms:4d} mf={mf} : AUC {auc:.4f} F1 {f1:.4f}", flush=True)

    best = max(search, key=lambda r: (r["auc_reglage"], r["f1_reglage"]))
    forest, pca = best["_obj"]
    tf = (lambda X: pca.transform(X)) if pca else (lambda X: X)
    feat = best["features"]
    scores = {n: forest.score_samples(tf(E[feat][n])) for n in eval_sets}
    truth = {n: np.array([i != "out_of_scope" for i in y]) for n, (_, y) in eval_sets.items()}
    cls = {n: np.array([p != "out_of_scope" for p in clf.predict(x)]) for n, (x, _) in eval_sets.items()}
    t_comb, _ = best_threshold(truth["validation"], scores["validation"], cls["validation"])
    t_alone = best["threshold"]

    res = {"model": f"Isolation Forest 300 arbres, {feat}, ACP {best['pca']}, max_samples {best['max_samples']}, "
                    f"max_features {best['max_features']}",
           "fit_rows": len(fit_texts), "tune_rows": len(tune_texts), "tune_out_of_scope": int((~tune_y).sum()),
           "selected": {k: v for k, v in best.items() if k != "_obj"},
           "search": [{k: v for k, v in r.items() if k != "_obj"} for r in search],
           "threshold_if_only": t_alone, "threshold_combined": t_comb, "results": {}}
    for n in eval_sets:
        res["results"][n] = {
            "auc_isolation_forest": round(float(roc_auc_score(truth[n], scores[n])), 4),
            "A_classifieur_seul": binary_scores(truth[n], cls[n]),
            "B_isolation_forest_seul": binary_scores(truth[n], scores[n] >= t_alone),
            "C_classifieur_et_isolation_forest": binary_scores(truth[n], cls[n] & (scores[n] >= t_comb))}
    v = res["results"]["validation"]
    res["recommended"] = bool(v["C_classifieur_et_isolation_forest"]["f1_macro"] > v["A_classifieur_seul"]["f1_macro"])
    joblib.dump({"forest": forest, "pca": pca, "features": feat, "threshold": t_comb, "threshold_alone": t_alone,
                 "recommended": res["recommended"], "encoder": "intfloat/multilingual-e5-small"}, OUT)
    (REPORTS_DIR / "v2" / "novelty.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("model", "selected", "results", "recommended")}, ensure_ascii=False, indent=1))
    print(f"terminé en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
