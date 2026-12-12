"""Évaluation du RAG sur data/v2/rag_questions.tsv (questions écrites à la main, 5 langues).

- Pertinence de la recherche (questions qui ont une réponse) : hit@1, hit@3, MRR.
  Un résultat est correct si son titre est le document attendu (et, si précisé, si sa section contient
  le mot attendu, ex. « Turkey » pour la fiche visa).
- Seuil « je ne sais pas » : choisi sur la moitié « tune » (meilleure accuracy réponse / pas de réponse),
  appliqué tel quel à la moitié « test ».
- Base vectorielle : recherche exacte NumPy comparée à FAISS (IndexFlatIP) : même résultat, latence mesurée.

    python -m evaluation.rag_eval
"""
import json
import time

import numpy as np
import pandas as pd

from src.config import DATA_V2, REPORTS_DIR
from src.rag import Retriever, normalize_tunisian


def correct(hit, row):
    return hit["title"] == row.expected_title and (
        not isinstance(row.expected_section, str) or row.expected_section.lower() in hit["section"].lower())


def main():
    q = pd.read_csv(DATA_V2 / "rag_questions.tsv", sep="\t")
    r = Retriever(min_score=0.0)
    r.encoder.query("échauffement")
    rows, lat = [], []
    for row in q.itertuples():
        t = time.perf_counter()
        query = normalize_tunisian(row.question) if row.language == "tn_ar" else row.question  # comme en production
        hits = r.search(query, k=10)
        lat.append((time.perf_counter() - t) * 1000)
        rank = next((i + 1 for i, h in enumerate(hits) if correct(h, row)), None)
        rows.append({"question": row.question, "language": row.language, "split": row.split,
                     "answerable": row.expected_title != "NONE", "top_score": hits[0]["score"], "rank": rank,
                     "top": f"{hits[0]['title']} / {hits[0]['section']}"})
    df = pd.DataFrame(rows)

    def scores(d):
        a = d[d.answerable]
        return {"n": int(len(a)), "hit@1": round(float((a["rank"] == 1).mean()), 3),
                "hit@3": round(float((a["rank"] <= 3).mean()), 3),
                "mrr": round(float(a["rank"].map(lambda x: 1 / x if x == x and x else 0).mean()), 3)}

    tune, test = df[df.split == "tune"], df[df.split == "test"]
    grid = np.round(np.arange(0.75, 0.95, 0.005), 3)
    acc = [((tune.top_score >= s) == tune.answerable).mean() for s in grid]
    best = float(grid[int(np.argmax(acc))])
    res = {"retrieval": {"tune": scores(tune), "test": scores(test), "by_language_all": {
        l: scores(g) for l, g in df.groupby("language")}},
        "threshold": {"selected_on_tune": best, "tune_accuracy": round(float(max(acc)), 3),
                      "test_accuracy": round(float(((test.top_score >= best) == test.answerable).mean()), 3),
                      "test_unanswerable_rejected": f"{int(((test.top_score < best) & ~test.answerable).sum())}"
                                                    f"/{int((~test.answerable).sum())}",
                      "test_answerable_kept": f"{int(((test.top_score >= best) & test.answerable).sum())}"
                                              f"/{int(test.answerable.sum())}"},
        "latency_ms_numpy_search_incl_encoding": round(float(np.median(lat)), 2), "segments": len(r.meta)}

    # NumPy vs FAISS : recherche seule (requêtes déjà encodées)
    Q = np.stack([r.encoder.query(x) for x in q.question])  # recherche seule : la normalisation ne change rien ici
    t = time.perf_counter()
    for _ in range(20):
        top_np = np.argsort(-(Q @ r.X.T), axis=1)[:, :3]
    res["numpy_ms_per_query"] = round((time.perf_counter() - t) * 1000 / (20 * len(Q)), 4)
    try:
        import faiss
        index = faiss.IndexFlatIP(r.X.shape[1])
        index.add(r.X.astype(np.float32))
        t = time.perf_counter()
        for _ in range(20):
            _, top_f = index.search(Q.astype(np.float32), 3)
        res["faiss_ms_per_query"] = round((time.perf_counter() - t) * 1000 / (20 * len(Q)), 4)
        res["faiss_same_top3"] = bool((top_f == top_np).all())
    except ImportError:
        res["faiss_ms_per_query"] = "faiss non installé"
    res["errors"] = df[(df.answerable) & (df["rank"] != 1)][["question", "rank", "top"]].to_dict("records")
    (REPORTS_DIR / "v2").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "v2" / "rag_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                 default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "errors"}, ensure_ascii=False, indent=1))
    for e in res["errors"]:
        print("  erreur :", e)


if __name__ == "__main__":
    main()
