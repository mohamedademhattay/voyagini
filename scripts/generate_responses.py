"""Réponses de référence (colonne `response` du dataset v2) : une par intention et par langue.

Construites à partir des GABARITS RÉELS du chatbot (src/responder.py, src/dialogue.py) : salutation,
remerciement, refus hors sujet, transfert à un conseiller, mention « pas de prix en temps réel » et
question sur la première information manquante. Elles sont donc cohérentes avec le comportement du bot
et ne contiennent aucun prix, horaire ou disponibilité inventés.
(Une première version rédigée par un LLM a été abandonnée : quota gratuit épuisé après 1 intention sur 35,
et une réponse générée parlait de « trouver le meilleur tarif », ce que le bot ne peut pas promettre.)

    python scripts/generate_responses.py      ->  data/v2/responses.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_V2, INTENT_TO_CAT, LANGUAGES  # noqa: E402
from src.dialogue import QUESTIONS, REQUIRED  # noqa: E402
from src.responder import NO_PRICE_INTENTS, TEXTS, category_name  # noqa: E402

def response(intent, lang):
    t = lambda k: TEXTS[k].get(lang) or TEXTS[k]["fr"]  # noqa: E731
    if intent in ("greeting", "thanks_goodbye"):
        return t(intent)[0]
    if intent == "out_of_scope":
        return t("decline")
    if intent == "human_agent":
        return t("handoff")
    parts = [t("understood").format(cat=category_name(INTENT_TO_CAT[intent], lang), slots="")]
    if intent in NO_PRICE_INTENTS:
        parts.append(t("no_price"))
    if REQUIRED.get(intent):
        parts.append(QUESTIONS[REQUIRED[intent][0]][lang][0])
    return " ".join(parts).replace("**", "")


def main():
    out = {i: {l: response(i, l) for l in LANGUAGES} for i in INTENT_TO_CAT}
    (DATA_V2 / "responses.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out), "intentions x", len(LANGUAGES), "langues")
    print(json.dumps(out["package_tour"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
