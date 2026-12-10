"""Métriques : classification (accuracy, précision, rappel, F1 macro) et NER au niveau entité."""
from collections import Counter

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"n": len(y_true), "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4)}


def binary_filter_metrics(y_true, y_pred):
    """y=1 voyage, y=0 hors voyage. FP = hors voyage accepté ; FN = voyage rejeté."""
    m = classification_metrics(y_true, y_pred)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    m.update({"TP": tp, "TN": tn, "FP_hors_voyage_accepte": fp, "FN_voyage_rejete": fn,
              "taux_FP": round(fp / max(fp + tn, 1), 4), "taux_FN": round(fn / max(fn + tp, 1), 4)})
    return m


def entity_metrics(gold_list, pred_list):
    """Correspondance exacte (start, end, label). Renvoie P/R/F1 globaux et par type."""
    tp, fp, fn = Counter(), Counter(), Counter()
    for gold, pred in zip(gold_list, pred_list):
        g = {(e["start"], e["end"], e["label"]) for e in gold}
        p = {(e["start"], e["end"], e["label"]) for e in pred}
        for e in g & p:
            tp[e[2]] += 1
        for e in p - g:
            fp[e[2]] += 1
        for e in g - p:
            fn[e[2]] += 1

    def prf(t, f_p, f_n):
        P = t / (t + f_p) if t + f_p else 0.0
        R = t / (t + f_n) if t + f_n else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        return {"precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4), "support": t + f_n}

    out = {lab: prf(tp[lab], fp[lab], fn[lab]) for lab in ("LOC", "DATE")}
    out["micro"] = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    return out
