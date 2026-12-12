"""Tableau comparatif AVANT / APRÈS, sur les mêmes jeux d'évaluation.

- AVANT : système v1 du commit 009c222 (filtre LogReg + MLP hiérarchique + NER hybride LogReg), mesuré
  sur une copie propre de ce commit (git worktree) avant la suppression du v1 ; résultats figés dans
  reports/v2/before.json. Ses sorties sont converties vers la taxonomie v2 (hors voyage -> out_of_scope,
  sous-catégorie -> intention) : les intentions nouvelles lui sont impossibles, c'est la limite mesurée.
- APRÈS : pipeline v2 (src/pipeline.py, modèles retenus dans models/v2/selection.json).
Jeux : challenge_v2 (écrit à la main), test_gen (généré par Gemini, famille absente du train),
test_v1 (test du CSV fourni, 153 lignes, intentions seulement).

    python -m evaluation.compare_before_after
"""
import json

import pandas as pd

from evaluation.eval_v2 import evaluate, load_challenge, load_tsv
from src.config import DATA_PROCESSED, DATA_V2, LEGACY_SUB_TO_INTENT, REPORTS_DIR
from src.pipeline import TravelAgentPipeline

LEGACY_INTENTS = {"flight_search", "flight_price", "ground_transport", "airport_transfer", "hotel_search",
                  "hotel_price", "hotel_amenities", "weather_current", "weather_forecast", "currency_conversion",
                  "exchange_rate", "tourist_activities", "museum_attraction", "destination_recommendation",
                  "destination_info", "visa_requirements", "travel_documents", "restaurant_search", "local_food",
                  "car_rental_search", "car_rental_price", "itinerary", "trip_budget", "out_of_scope"}


def test_v1_rows():
    old = pd.read_csv(DATA_PROCESSED / "dataset_clean.csv")
    old = old[old.split == "test"]
    return [{"text": r.query, "intent": "out_of_scope" if r.is_travel == 0
             else LEGACY_SUB_TO_INTENT.get(r.subcategory, r.subcategory), "entities": []} for r in old.itertuples()]


def legacy_subset_accuracy(result, rows):
    """Accuracy restreinte aux intentions que le v1 pouvait prédire (comparaison la plus favorable au v1)."""
    keep = [r for r in rows if r["intent"] in LEGACY_INTENTS]
    wrong = {(e["text"], e["gold"]) for e in result["errors"]}
    return round(1 - sum((r["text"], r["intent"]) in wrong for r in keep) / len(keep), 4), len(keep)


def main():
    before = json.loads((REPORTS_DIR / "v2" / "before.json").read_text(encoding="utf-8"))
    pipe = TravelAgentPipeline.load()

    def predict(text):
        a = pipe.analyze(text)
        return {"intent": a["intent"]["intent"], "entities": a["entities"]}

    sets = {"challenge_v2": load_challenge(), "test_gen": load_tsv(DATA_V2 / "test_gen.tsv"), "test_v1": test_v1_rows()}
    after = {"system": "v2 : " + ", ".join(f"{k} = {v['name']}" for k, v in pipe.selection.items())}
    for name, rows in sets.items():
        after[name] = evaluate(predict, rows, "v2")
        for side in (before, after):
            if name in side:
                side[name]["legacy_subset_accuracy"] = legacy_subset_accuracy(side[name], rows)
    (REPORTS_DIR / "v2" / "after.json").write_text(json.dumps(after, ensure_ascii=False, indent=1), encoding="utf-8")

    data = json.loads((REPORTS_DIR / "v2" / "data_report.json").read_text(encoding="utf-8"))
    v1 = json.loads((REPORTS_DIR / "v1" / "data_report.json").read_text(encoding="utf-8")) \
        if (REPORTS_DIR / "v1" / "data_report.json").exists() else {}
    rag = json.loads((REPORTS_DIR / "v2" / "rag_eval.json").read_text(encoding="utf-8")) \
        if (REPORTS_DIR / "v2" / "rag_eval.json").exists() else {}

    L = ["| Critère | Jeu d'évaluation | Avant (v1, commit 009c222) | Après (v2) |", "|---|---|---|---|"]
    for name, label in (("challenge_v2", "challenge v2 (180 phrases écrites à la main)"),
                        ("test_gen", f"test indépendant ({after['test_gen']['n']} phrases, Gemini)"),
                        ("test_v1", "ancien test du CSV fourni (153)")):
        b, a = before.get(name), after[name]
        for key, crit in (("accuracy", "Accuracy (intention)"), ("precision_macro", "Precision macro (intention)"),
                          ("recall_macro", "Recall macro (intention)"), ("f1_macro", "F1 macro (intention)")):
            L.append(f"| {crit} | {label} | {b['intent'][key] if b else 'non mesuré'} | {a['intent'][key]} |")
        L.append(f"| Accuracy sur les seules intentions connues du v1 | {label} | "
                 f"{b['legacy_subset_accuracy'][0] if b else '—'} | {a['legacy_subset_accuracy'][0]} |")
        if name != "test_v1":
            L.append(f"| F1 entités (toutes étiquettes) | {label} | {b['entities']['ALL']['f1'] if b else '—'} | "
                     f"{a['entities']['ALL']['f1']} |")
        L.append(f"| Temps d'analyse médian par message (ms) | {label} | {b['latency_ms']['median'] if b else '—'} | "
                 f"{a['latency_ms']['median']} |")
    raw, fin = v1.get("raw_audit", {}), v1.get("final_distribution", {}).get("split", {})
    L.append(f"| Taille du dataset | — | {raw.get('n_rows')} lignes fournies, {raw.get('n_unique_queries')} textes "
             f"uniques ; {sum(fin.values())} après enrichissement (train {fin.get('train')}) | "
             f"{data['final_rows']} (train {data['by_split']['train']}, "
             f"validation {data['by_split']['validation']}, test {data['by_split']['test']}) |")
    L.append("| Intentions couvertes | — | 23 sous-catégories + filtre voyage | 35 intentions (hors sujet inclus) |")
    L.append("| Entités | — | LOC, DATE | LOC, DATE, DURATION, BUDGET, TRAVELERS |")
    if rag:
        L.append(f"| RAG : hit@3 (questions écrites à la main, moitié test) | — | pas de RAG | "
                 f"{rag['retrieval']['test']['hit@3']} |")
    L.append("| Modèles à régression logistique | — | 4 | 0 |")
    md = "\n".join(L) + "\n"
    (REPORTS_DIR / "v2" / "comparison_before_after.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
