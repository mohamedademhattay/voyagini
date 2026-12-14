"""Génération de données synthétiques par LLM (étape 1 du dataset v2).

Pour chaque (intention, langue, style), le LLM écrit N messages de clients avec leurs entités.
Chaque réponse brute est gardée dans data/v2/llm_raw/ (un fichier par appel) :
- relancer le script reprend là où il s'est arrêté (les appels déjà faits ne sont pas refaits) ;
- la provenance de chaque exemple (fournisseur, modèle, style, date) est conservée.

Séparation train / test dès la génération :
- les styles "casual", "detailed", "indirect" alimentent train + validation ;
- le style "test" est généré par un AUTRE fournisseur (Gemini) avec une consigne différente,
  pour que le test ne partage ni les appels ni le style d'écriture du train.

    python scripts/generate_llm_data.py --provider groq --styles casual detailed indirect
    python scripts/generate_llm_data.py --provider gemini --styles test
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_V2, INTENT_TO_CAT, INTENTS  # noqa: E402
from src.llm import LLMClient, LLMError, load_env  # noqa: E402

RAW_DIR = DATA_V2 / "llm_raw"

LANG_SPEC = {
    "fr": "français",
    "en": "anglais",
    "ar": "arabe standard moderne (fusha), en caractères arabes",
    "tn_ar": "dialecte tunisien (derja) écrit en caractères arabes, ex. « نحب نمشي لجربة » , « قداش » , « باش »",
    "tn_lat": "dialecte tunisien écrit en lettres latines (arabizi) avec les chiffres 3, 7, 9, 5, "
              "ex. « nheb nemchi l Djerba », « b9adech », « 3andkom »",
}
STYLES = {
    "casual": "messages courts et familiers, comme tapés sur un téléphone : parfois sans ponctuation, "
              "sans accents, avec 1 ou 2 fautes de frappe dans environ un tiers des messages",
    "detailed": "messages complets et polis, souvent avec plusieurs détails : destination, dates, durée, "
                "budget (montant + devise), nombre de voyageurs (adultes, enfants)",
    "indirect": "formulations indirectes ou implicites, questions où l'intention n'est pas dite avec les mots "
                "habituels, contexte personnel (« on part en famille... », « mon vol est demain et... »)",
    "contrast": "messages volontairement PROCHES des intentions voisines citées plus haut (mêmes mots, même sujet), "
                "mais qui relèvent sans ambiguïté de l'intention demandée : l'indice décisif doit être présent "
                "(ex. « réserver / confirmer » pour une réservation, « combien » pour un prix, « annuler » pour une "
                "annulation, « parler à quelqu'un » pour un conseiller, plusieurs étapes guidées pour un circuit)",
    "hard_neg": "messages qui RESSEMBLENT à une demande de voyage (mêmes mots : voiture, hôtel, billet, aéroport, "
                "louer, réserver, acheter, une ville précise) mais dont le but n'a rien à voir avec un voyage ; "
                "messages courts et familiers mélangés à quelques messages plus longs",
    "hard_pos": "vraies demandes de VOYAGE qui emploient des mots qu'on trouve aussi hors voyage : acheter (un billet, "
                "un séjour, une excursion), louer (une voiture pour les vacances, un appartement ou une maison pour "
                "quelques nuits), voiture, maison, appartement, hôtel, souk, travail (voyage d'affaires) ; le but "
                "touristique ou de déplacement doit être clair (vacances, week-end, nuits, séjour, visite, aller à...)",
    "short": "messages TRÈS COURTS (2 à 6 mots), vagues, comme un premier message tapé vite : « je cherche un hôtel », "
             "« une voiture à louer », « c'est combien la nuit ? », « quel temps fait-il ? » ; souvent sans lieu ni date",
    "motive_pos": "vraies demandes de VOYAGE dont le motif n'est PAS le tourisme : voyage d'affaires, réunion, entretien "
                  "d'embauche dans une autre ville, stage ou études ailleurs, rendez-vous médical ou opération dans une "
                  "autre ville, démarche administrative, visite à la famille, mariage ; le motif est dit dans le message "
                  "(« pour le boulot », « pour mon stage », « pour voir ma mère à l'hôpital ») ; longueurs variées",
    "job_neg": "messages SANS AUCUN déplacement ni hébergement temporaire, sur le travail, les études ou la vie locale, "
               "avec des mots qui font penser au voyage (agence, réserver, billet, hôtel, aéroport, une ville)",
    "everyday_neg": "messages de la VIE QUOTIDIENNE sans aucun déplacement, souvent avec une ville ou un lieu cité : "
                    "recettes et cuisine (couscous, brik, ojja...), courses et achats (fruits, dattes, légumes, "
                    "vêtements, téléphone) au souk, au marché, au supermarché ou dans la boutique d'un hôtel, "
                    "prix d'un produit, restaurant ou café de son quartier, réparations à la maison ; courts et longs",
    "test_hardneg": "mélange réaliste de pièges : messages qui empruntent le vocabulaire du voyage et citent une ville, "
                    "mais dont le but est sans rapport avec un voyage ; courts et longs, quelques fautes",
    "test": "mélange réaliste : messages courts et longs, quelques fautes, vocabulaire varié ; "
            "évite les tournures les plus banales",
}
DESTINATIONS = [
    "Djerba", "Tozeur", "Tabarka", "Hammamet", "Sousse", "Tunis", "Kairouan", "Douz", "Mahdia", "Monastir",
    "Sidi Bou Saïd", "Bizerte", "Kélibia", "Tataouine", "Paris", "Istanbul", "Rome", "Barcelone", "Dubaï",
    "Le Caire", "Marrakech", "Londres", "Lisbonne", "Prague", "Antalya", "Cappadoce", "Bali", "Tokyo",
    "New York", "Montréal", "Genève", "Amsterdam", "Athènes", "Santorin", "Malte", "Alger", "Oran",
    "Charm el-Cheikh", "Zanzibar", "Bangkok", "Kuala Lumpur", "Médine", "La Mecque", "Doha", "Vienne",
    "Budapest", "Naples", "Séville", "Marseille", "Nice", "Lyon", "Berlin", "Munich", "Bruxelles",
    "Turquie", "Italie", "Espagne", "Égypte", "Maroc", "Grèce", "Thaïlande", "Japon", "Canada", "Malaisie",
]
ENTITY_SPEC = ("LOC (ville, pays, région, aéroport), DATE (date, mois, saison, jour), DURATION (durée : « 5 jours », "
               "« une semaine »), BUDGET (montant d'argent avec ou sans devise : « 1500 € », « 800 dinars »), "
               "TRAVELERS (nombre de personnes : « 2 adultes », « en famille de 4 », « seul »)")

PROMPT = """Tu crées un jeu de données pour entraîner le classifieur d'intentions du chatbot d'une agence de voyage tunisienne.

Intention à illustrer : « {intent} » (catégorie {cat}) — {desc}.
Pour bien délimiter l'intention, voici les intentions voisines qu'il ne faut PAS produire : {neighbours}.

Écris {n} messages DIFFÉRENTS qu'un client enverrait, en {lang}.
Style : {style}.
Varie les longueurs, les tournures, le vocabulaire et le début des phrases. Ne numérote pas.
{dest_hint}
Pour chaque message, liste les entités présentes, en recopiant EXACTEMENT le texte tel qu'il apparaît dans le message.
Étiquettes possibles : {entity_spec}. Liste vide s'il n'y en a pas.

Réponds UNIQUEMENT avec ce JSON :
{{"items": [{{"text": "...", "entities": [{{"text": "...", "label": "LOC"}}]}}]}}"""

OOS_HINT = ("Sujets variés hors voyage : cuisine à la maison, devoirs, programmation, santé, sport, banque, politique, "
            "musique, relations, bricolage... Inclure quelques pièges qui empruntent des mots du voyage dans un autre "
            "sens (« réserver une table de ping-pong au club », « le vol de mon vélo », « l'hôtel de ville de ma commune »).")


OOS_HARD_HINT = ("Pièges hors voyage, chacun avec une ville (Sousse, Sfax, Tunis, Djerba, Hammamet, Paris...) : "
                 "acheter ou vendre une voiture (souk, concessionnaire, occasion), acheter / louer un logement pour y "
                 "habiter (à l'année, appartement, terrain), acheter un produit (dans un hôtel, un magasin, au souk), "
                 "fournitures ou meubles pour son propre hôtel / restaurant, chercher un emploi (y compris à l'hôtel ou à "
                 "l'aéroport), inscription à l'université ou à une école, démarches administratives locales (carte "
                 "d'identité, permis de conduire, mairie), réparer sa voiture, médecin ou hôpital, livraison de colis, "
                 "billet de match ou de concert près de chez soi. JAMAIS de location de vacances, d'hôtel pour y dormir, "
                 "de location de voiture pour un séjour ni de visite touristique : ce serait du voyage.")


OOS_JOB_HINT = ("Pièges hors voyage SANS déplacement : postuler ou chercher un emploi (y compris dans une agence, un "
                "hôtel, un aéroport), stage ou études dans sa propre ville, inscription, salle de réunion ou de mariage "
                "à réserver sur place, rendez-vous local (médecin, banque, administration), logement à l'année, achat "
                "ou vente. JAMAIS de billet de transport vers une autre ville ni d'hôtel pour y dormir : ce serait un voyage.")


OOS_EVERYDAY_HINT = ("Pièges hors voyage de la vie courante (ajout du 14/12, erreurs « recette de couscous » et "
                     "« acheter des dattes / de la marchandise à l'hôtel ») : cuisine, courses, achats de produits, prix "
                     "d'un article, restaurant du quartier, maison. JAMAIS de nuit d'hôtel, de billet, de location de "
                     "vacances ni de visite touristique : ce serait du voyage.")


def neighbours(intent):
    cat = INTENT_TO_CAT[intent]
    same = [i for i in INTENTS[cat] if i != intent]
    near = {"flight_search": ["flight_booking", "flight_price"], "flight_booking": ["flight_search", "availability"],
            "hotel_search": ["hotel_booking", "hotel_price"], "hotel_booking": ["hotel_search", "availability"],
            "package_tour": ["guided_circuit", "destination_recommendation"],
            "guided_circuit": ["package_tour", "tourist_activities", "itinerary"],
            "greeting": ["thanks_goodbye"], "human_agent": ["cancellation_modification"],
            "trip_budget": ["destination_recommendation"], "ground_transport": ["airport_transfer", "flight_search"]}
    return ", ".join(dict.fromkeys(same + near.get(intent, []))) or "aucune"


def call_key(provider, intent, lang, style, rep):
    return f"{provider}__{intent}__{lang}__{style}__{rep}"


def generate_one(client, intent, lang, style, rep, n, max_tokens=6000):
    rng = random.Random(hashlib.md5(f"{intent}{lang}{style}{rep}".encode()).hexdigest())
    if intent == "out_of_scope":
        hint = OOS_EVERYDAY_HINT if style == "everyday_neg" else OOS_JOB_HINT if style == "job_neg" else (
            OOS_HARD_HINT if style in ("hard_neg", "test_hardneg") else OOS_HINT)
    elif INTENT_TO_CAT[intent] in ("conversation", "currency"):
        hint = "Les lieux ne sont pas nécessaires."
    else:
        hint = "Quand un lieu est utile, choisis parmi : " + ", ".join(rng.sample(DESTINATIONS, 10)) + \
               " (en les écrivant dans la langue et l'alphabet du message)."
    prompt = PROMPT.format(intent=intent, cat=INTENT_TO_CAT[intent],
                           desc=INTENTS[INTENT_TO_CAT[intent]][intent], neighbours=neighbours(intent),
                           n=n, lang=LANG_SPEC[lang], style=STYLES[style], dest_hint=hint, entity_spec=ENTITY_SPEC)
    extra = {"response_format": {"type": "json_object"}}
    if client.provider == "groq":  # raisonnement minimal : plus rapide, moins de jetons consommés
        extra["reasoning_effort"] = "low" if "gpt-oss" in client.model else "none"
    text = client.chat([{"role": "user", "content": prompt}], temperature=1.0, max_tokens=max_tokens, extra=extra)
    items = json.loads(text[text.find("{"):text.rfind("}") + 1])["items"]
    return prompt, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--styles", nargs="+", default=["casual", "detailed", "indirect"])
    ap.add_argument("--langs", nargs="+", default=list(LANG_SPEC))
    ap.add_argument("--lang-first", default=None, help="langue à générer en premier (ex. tn_lat, sous-représentée)")
    ap.add_argument("--intents", nargs="+", default=list(INTENT_TO_CAT))
    ap.add_argument("--n", type=int, default=25, help="messages par appel")
    ap.add_argument("--reps", type=int, default=1, help="appels par (intention, langue, style)")
    ap.add_argument("--sleep", type=float, default=2.0, help="pause entre appels (quotas gratuits)")
    ap.add_argument("--max-calls", type=int, default=10_000)
    ap.add_argument("--max-tokens", type=int, default=6000)
    args = ap.parse_args()

    load_env()
    client = LLMClient(args.provider, model=args.model, timeout=120)
    if not client.is_configured:
        sys.exit(f"Fournisseur {args.provider} non configuré (clé absente dans .env).")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    langs = sorted(args.langs, key=lambda l: l != args.lang_first)
    jobs = [(i, l, s, r) for s in args.styles for r in range(args.reps) for l in langs for i in args.intents]
    done = calls = 0
    for intent, lang, style, rep in jobs:
        path = RAW_DIR / (call_key(args.provider, intent, lang, style, rep) + ".json")
        if path.exists():
            done += 1
            continue
        if calls >= args.max_calls:
            break
        for attempt in range(12):
            try:
                t0 = time.time()
                prompt, items = generate_one(client, intent, lang, style, rep, args.n, args.max_tokens)
                path.write_text(json.dumps({
                    "provider": args.provider, "model": client.model, "intent": intent, "language": lang,
                    "style": style, "rep": rep, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "prompt": prompt, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
                calls += 1
                print(f"[{done + calls}/{len(jobs)}] {path.stem}: {len(items)} messages ({time.time() - t0:.1f}s)",
                      flush=True)
                break
            except (LLMError, ValueError, KeyError, json.JSONDecodeError) as e:
                # quota : Groq indique le délai (« Please try again in 7.5s ») ; on attend ce délai
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(e))
                wait = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 1) if m else 5 * (attempt + 1)
                if "per day" in str(e) or "(TPD)" in str(e):
                    wait = min(max(wait, 60), 3600)  # quota journalier (fenêtre glissante) : on attend sans quitter
                print(f"  ! {path.stem} essai {attempt + 1} : {str(e)[:700]} -> pause {wait:.0f}s", flush=True)
                time.sleep(wait)
        time.sleep(args.sleep)
    print(f"Terminé : {calls} nouveaux appels, {done} déjà présents.")


if __name__ == "__main__":
    main()
