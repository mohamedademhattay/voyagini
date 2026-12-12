"""RAG évalué en conditions réelles : le chemin complet du chatbot, pas seulement la recherche brute.

Pour chaque question de data/v2/rag_questions.tsv : analyse (langue, intention, entités) -> mémoire de dialogue
(destination) -> Voyagini.retrieve (filtre par guide de la destination, documents d'agence d'abord,
normalisation du tunisien). Les API externes sont coupées (aucun réseau) : seul le RAG est mesuré.
- question avec réponse : hit@1 / hit@3 sur les extraits réellement transmis au LLM ;
- question sans réponse dans la base : correct si AUCUN extrait n'est transmis (le bot dit qu'il ne sait pas).

    python -m evaluation.rag_system_eval
"""
import json

import pandas as pd

from evaluation.rag_eval import correct
from src.config import DATA_V2, REPORTS_DIR
from src.integrations.base import BaseConnector, ConnectorResult
from src.pipeline import TravelAgentPipeline
from src.rag import Retriever
from src.responder import Voyagini


def main():
    BaseConnector.call = lambda self, **kw: ConnectorResult("error", self.name, message="hors ligne (évaluation)")
    bot = Voyagini(TravelAgentPipeline.load(), retriever=Retriever())
    q = pd.read_csv(DATA_V2 / "rag_questions.tsv", sep="\t")
    rows = []
    for row in q.itertuples():
        ctx = bot.prepare(row.question)
        hits = ctx.get("hits", [])
        rank = next((i + 1 for i, h in enumerate(hits) if correct(h, row)), None)
        rows.append({"question": row.question, "language": row.language, "split": row.split,
                     "answerable": row.expected_title != "NONE", "intent": ctx.get("intent"),
                     "n_hits": len(hits), "rank": rank,
                     "top": f"{hits[0]['title']} / {hits[0]['section']}" if hits else "(aucun extrait)"})
    df = pd.DataFrame(rows)

    def scores(d):
        a, n = d[d.answerable], d[~d.answerable]
        return {"n_answerable": int(len(a)), "hit@1": round(float((a["rank"] == 1).mean()), 3),
                "hit@3": round(float((a["rank"] <= 3).mean()), 3),
                "unanswerable_rejected": f"{int((n['n_hits'] == 0).sum())}/{len(n)}"}
    res = {"all": scores(df), "test": scores(df[df.split == "test"]), "tune": scores(df[df.split == "tune"]),
           "by_language": {l: scores(g) for l, g in df.groupby("language")},
           "errors": df[(df.answerable & (df["rank"] != 1)) | (~df.answerable & (df.n_hits > 0))][
               ["question", "intent", "rank", "top"]].to_dict("records")}
    (REPORTS_DIR / "v2" / "rag_system_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                        default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "errors"}, ensure_ascii=False, indent=1))
    for e in res["errors"]:
        print("  erreur :", e)


if __name__ == "__main__":
    main()
