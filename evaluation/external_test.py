"""Test externe : jeu écrit par une AUTRE personne que l'auteur du projet (mesure vraiment indépendante).

1. Copier data/v2/external_test_TEMPLATE.tsv en data/v2/external_test.tsv.
2. Faire écrire les phrases par quelqu'un qui n'a pas vu les données d'entraînement, en suivant
   docs/GUIDE_ANNOTATION.md (intention parmi les 35, entités « ETIQUETTE:texte » séparées par « | »).
3. Lancer :  python -m evaluation.external_test   ->  reports/v2/external_test.json
"""
import json
import sys

from evaluation.eval_v2 import evaluate, load_tsv
from src.config import DATA_V2, INTENT_LIST, REPORTS_DIR
from src.pipeline import TravelAgentPipeline


def main():
    path = DATA_V2 / "external_test.tsv"
    if not path.exists():
        sys.exit("Fichier absent : copier data/v2/external_test_TEMPLATE.tsv en data/v2/external_test.tsv et le remplir.")
    rows = load_tsv(path)
    unknown = sorted({r["intent"] for r in rows} - set(INTENT_LIST) - {"ambiguous"})
    if unknown:
        sys.exit(f"Intentions inconnues : {unknown} (voir docs/GUIDE_ANNOTATION.md)")
    pipe = TravelAgentPipeline.load()

    def predict(text):
        a = pipe.analyze(text)
        return {"intent": a["intent"]["intent"], "entities": a["entities"]}

    res = evaluate(predict, rows, "v2 — test externe")
    (REPORTS_DIR / "v2" / "external_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n", "intent", "latency_ms")}, ensure_ascii=False, indent=1))
    print("entités :", res["entities"]["ALL"])


if __name__ == "__main__":
    main()
