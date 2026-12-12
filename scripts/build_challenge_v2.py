"""Jeu « challenge v2 » : écrit à la main, JAMAIS utilisé à l'entraînement ni vu par les LLM générateurs.

1. Les 94 requêtes du challenge v1 (data/raw/challenge_set.tsv), relabellisées dans la taxonomie v2 :
   - « Book me a room... », « Je dois réserver une chambre... » : hotel_search -> hotel_booking ;
   - « أريد حجز تذكرة طيران... » : flight_search -> flight_booking ;
   - durées (« trois jours », « a week »...) : DATE -> DURATION ; montants : BUDGET ;
   - « Je veux aller à Djerba en décembre » (3 langues) : intention trop vague -> "ambiguous"
     (exclue des scores d'intention, gardée pour le NER et la demande de précision).
2. Requêtes nouvelles (data/v2/challenge_manual.tsv), écrites à la main pour les nouvelles intentions
   (salutations, réservation, annulation, circuits...) et les nouvelles entités (budget, voyageurs).

Sortie : data/v2/challenge_v2.tsv (text, language, intent, entities « LABEL:texte|... », source)
"""
import collections
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTENT_FIX = {3: "hotel_booking", 22: "hotel_booking", 39: "flight_booking", 13: "ambiguous", 69: "ambiguous",
              88: "ambiguous", 32: "hotel_search"}
DURATIONS = {"deux nuits", "trois jours", "a week", "4-day", "أسبوع", "jem3a", "3 iyem"}
MONEY = {6: "50 dollars", 25: "100 pounds"}


def main():
    rows = list(csv.DictReader(open(ROOT / "data/raw/challenge_set.tsv", encoding="utf-8"), delimiter="\t"))
    out = []
    for k, r in enumerate(rows, 1):
        sub = r["subcategory"]
        intent = INTENT_FIX.get(k, "out_of_scope" if sub == "general_non_travel"
                                else {"train_bus": "ground_transport"}.get(sub, sub))
        ents = [f"LOC:{x}" for x in (r["locations"] or "").split("|") if x]
        ents += [f"{'DURATION' if x in DURATIONS else 'DATE'}:{x}" for x in (r["dates"] or "").split("|") if x]
        if k in MONEY:
            ents.append("BUDGET:" + MONEY[k])
        out.append([r["query"], r["language"], intent, "|".join(ents), "challenge_v1_relabel"])
    manual = list(csv.reader(open(ROOT / "data/v2/challenge_manual.tsv", encoding="utf-8"), delimiter="\t"))
    for p in manual[1:]:
        out.append([p[0], p[1], p[2], p[3] if len(p) > 3 else "", "challenge_v2_manual"])

    bad = [(t, x) for t, _, _, e, _ in out for x in filter(None, e.split("|")) if x.split(":", 1)[1] not in t]
    if bad:
        sys.exit(f"Entités absentes du texte : {bad}")
    with open(ROOT / "data/v2/challenge_v2.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["text", "language", "intent", "entities", "source"])
        w.writerows(out)
    print(len(out), "requêtes ;", collections.Counter(o[2] for o in out).most_common())


if __name__ == "__main__":
    main()
