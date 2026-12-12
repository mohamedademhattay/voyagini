"""Assistant IA de la carte des hôtels : une question en langage naturel -> filtres de la carte + recommandations.

Exemples : « un 4 étoiles à Djerba avec un site web », « les hôtels les plus proches du centre de Sousse »,
« نحب أوتيل في الحمامات », « hotels in Tozeur ».

1. Règles (sans réseau) : villes connues (toutes graphies, src/destinations.py) et nombre d'étoiles minimum.
2. LLM (si configuré) : reçoit la question et les hôtels candidats RÉELS (OpenStreetMap : nom, étoiles, ville,
   adresse, site, téléphone, distance au centre calculée) ; renvoie en JSON une réponse, des filtres et des
   hôtels recommandés. Tout est validé : villes inconnues, étoiles hors 0-5 et noms d'hôtels absents de la
   liste sont rejetés (un hôtel inventé ne peut pas s'afficher).
3. Sans LLM, ou s'il échoue : réponse construite par règles (meilleurs hôtels du filtre).
Les données OSM ne contiennent ni prix, ni disponibilités, ni avis, ni distance à la plage : l'assistant le dit.
"""
import json
import re

import pandas as pd

from .destinations import CITY_COORDS, city_from_text
from .hotels import haversine_km
from .llm import LLMError

MAX_CANDIDATES = 60
STARS_RE = re.compile(r"([1-5])\s*(?:★|\*|étoiles?|etoiles?|stars?|نجوم|نجمات|etwal|njoum)", re.IGNORECASE)
STARS_WORDS = {"cinq étoiles": 5, "five star": 5, "quatre étoiles": 4, "four star": 4, "trois étoiles": 3,
               "three star": 3, "luxe": 5, "luxury": 5, "فاخر": 5}
WEBSITE_RE = re.compile(r"site|web|internet|موقع", re.IGNORECASE)
SEA_RE = re.compile(r"plage|mer\b|bord de mer|beach|sea|seaside|بحر|البحر|شاطئ|شط|b7ar|bhar|plaj", re.IGNORECASE)
SEA_MAX_KM = 1.0

PROMPT = """Tu es Voyagini, l'assistant d'une agence de voyage. L'utilisateur explore une carte d'hôtels réels
(données OpenStreetMap). Réponds {lang}.

Question : « {question} »

Hôtels candidats (seules données disponibles ; distance = distance au centre de la ville, calculée) :
{table}

Règles :
- Recommande au plus 5 hôtels, UNIQUEMENT parmi les candidats, en recopiant leur nom exactement.
- N'invente rien : ces données n'ont ni prix, ni disponibilités, ni avis, ni équipements.
  La « distance de la mer » est calculée depuis le trait de côte : tu peux dire « à 0,3 km de la mer », mais pas
  qu'il a une plage privée ou aménagée. N'affirme JAMAIS qu'un hôtel est « familial », « calme » ou « luxueux »
  au-delà de ses étoiles : ce n'est pas dans les données.
  Si la question porte sur ces points, dis clairement que tu n'as pas l'information et propose un conseiller.
- Tu peux t'appuyer sur : étoiles, ville, distance au centre et distance de la mer (calculées), adresse, site web,
  téléphone.
- Beaucoup d'hôtels n'ont pas d'étoiles renseignées : « non classé » ne veut pas dire mauvais.
- Réponse courte (80 mots maximum), naturelle, sans tableau.
- Filtres de carte à appliquer : villes parmi {cities} ; min_stars entre 0 et 5 (0 = aucun filtre).

Réponds UNIQUEMENT avec ce JSON :
{{"answer": "...", "recommended": ["nom exact", ...], "filters": {{"cities": ["..."], "min_stars": 0}}}}"""

LANG_INSTRUCTION = {"fr": "en français", "en": "in English", "ar": "باللغة العربية الفصحى",
                    "tn_ar": "بالدارجة التونسية بالحروف العربية", "tn_lat": "en tunisien écrit en lettres latines (arabizi)"}
OFFLINE = {
    "fr": ("Voici {n} hôtel(s) correspondant(s) sur la carte{where}. Les mieux classés : {top}. "
           "Les données OpenStreetMap n'indiquent ni prix ni disponibilités : un conseiller peut vous faire un devis."),
    "en": ("{n} matching hotel(s) on the map{where}. Top rated: {top}. OpenStreetMap data has no prices or "
           "availability: an advisor can send you a quote."),
    "ar": "يوجد {n} فندقا مطابقا على الخريطة{where}. الأعلى تصنيفا: {top}. لا تتضمن بيانات OpenStreetMap الأسعار أو التوفر.",
    "tn_ar": "فما {n} أوتيل على الخريطة{where}. الأحسن: {top}. ما فماش أسوام ولا بلايص فارغة في الداتا هاذي.",
    "tn_lat": "Fama {n} hotel 3al carte{where}. El a7sen: {top}. El donnees OSM ma fihomch les prix wala disponibilité.",
}
WHERE = {"fr": " à {c}", "en": " in {c}", "ar": " في {c}", "tn_ar": " في {c}", "tn_lat": " fi {c}"}


# ---------------------------------------------------------------- règles
def rule_filters(question):
    """Villes et étoiles minimales trouvées dans la question (sans réseau)."""
    words = re.findall(r"[\w'-]+", question)
    cities = []
    for n in (3, 2, 1):  # « Sidi Bou Said », « El Jem » avant les mots seuls
        for i in range(len(words) - n + 1):
            c = city_from_text(" ".join(words[i:i + n]))
            if c is None and n == 1 and len(words[i]) > 3 and words[i][0] in "لبو":
                c = city_from_text(words[i][1:])  # proclitique arabe : « لجربة », « بسوسة »
            if c and c not in cities:
                cities.append(c)
    m = STARS_RE.search(question)
    stars = int(m.group(1)) if m else next((v for k, v in STARS_WORDS.items() if k in question.casefold()), 0)
    return {"cities": cities, "min_stars": stars, "website": bool(WEBSITE_RE.search(question)),
            "near_sea": bool(SEA_RE.search(question))}


def apply_filters(df, cities=(), min_stars=0, website=False, near_sea=False):
    view = df
    if near_sea and "coast_km" in view:
        view = view[view["coast_km"] <= SEA_MAX_KM]
    if cities:
        view = view[view["city"].isin(cities)]
    if min_stars:
        view = view[pd.to_numeric(view["stars"], errors="coerce").fillna(0) >= min_stars]
    if website:
        view = view[view["website"].fillna("").astype(str).str.len() > 0]
    return view


def candidates(view, limit=MAX_CANDIDATES):
    """Hôtels envoyés au LLM : les mieux étoilés d'abord, avec la distance au centre de leur ville."""
    d = view.copy()
    d["stars_n"] = pd.to_numeric(d["stars"], errors="coerce")
    d["dist_km"] = [round(haversine_km(r.lat, r.lon, *CITY_COORDS[r.city]), 1) if r.city in CITY_COORDS else None
                    for r in d.itertuples()]
    if "coast_km" not in d:
        d["coast_km"] = float("nan")
    return d.sort_values(["stars_n", "dist_km"], ascending=[False, True], na_position="last").head(limit)


def table(cands):
    rows = []
    for r in cands.itertuples():
        stars = f"{int(r.stars_n)}★" if r.stars_n == r.stars_n else "non classé"
        dist = f", {r.dist_km} km du centre" if r.dist_km is not None else ""
        if r.coast_km == r.coast_km:
            dist += f", {r.coast_km:.1f} km de la mer"
        extra = "".join([", site web" if r.website else "", ", téléphone" if r.phone else "",
                         f", {r.address}" if r.address else ""])
        rows.append(f"- {r.name} | {stars} | {r.city}{dist}{extra}")
    return "\n".join(rows) or "(aucun hôtel)"


# ---------------------------------------------------------------- validation de la réponse du LLM
def parse_llm(text, cands, known_cities):
    d = json.loads(text[text.find("{"):text.rfind("}") + 1])
    names = {n.casefold().strip(): n for n in cands["name"]}
    rec = [names[n.casefold().strip()] for n in d.get("recommended", []) if isinstance(n, str)
           and n.casefold().strip() in names][:5]
    f = d.get("filters") or {}
    cities = [c for c in (f.get("cities") or []) if c in known_cities]
    try:
        stars = min(5, max(0, int(f.get("min_stars") or 0)))
    except (TypeError, ValueError):
        stars = 0
    return {"answer": str(d.get("answer", "")).strip(), "recommended": rec,
            "rejected": [n for n in d.get("recommended", []) if isinstance(n, str) and n.casefold().strip() not in names],
            "llm_filters": {"cities": cities, "min_stars": stars}}


# ---------------------------------------------------------------- point d'entrée
FOLLOW_UP = re.compile(r"^\s*(?:et|and|w|و|wa|ou|or|plutôt|plutot|sinon|aussi|also)\b", re.IGNORECASE)


def ask(question, hotels, view=None, lang="fr", llm=None, fallbacks=(), previous=None):
    """question : texte de l'utilisateur ; hotels : tous les hôtels ; view : sélection actuelle de la carte ;
    previous : réponse précédente de l'assistant (mémoire : « et à 5 étoiles ? » garde la ville précédente).
    Renvoie {answer, filters, recommended (osm_id), mode, error}."""
    rules = rule_filters(question)
    follow_up = bool(previous) and bool(FOLLOW_UP.match(question) or len(question.split()) <= 6)
    if follow_up:  # question de suite : ce qui n'est pas redit est repris de la question précédente
        prev = previous.get("filters", {})
        rules["cities"] = rules["cities"] or list(prev.get("cities", []))
        rules["min_stars"] = rules["min_stars"] or prev.get("min_stars", 0)
        rules["website"] = rules["website"] or prev.get("website", False)
        rules["near_sea"] = rules["near_sea"] or prev.get("near_sea", False)
        question_for_llm = f"{question} (suite de la question précédente : « {previous.get('question', '')} »)"
    else:
        question_for_llm = question
    base = hotels if rules["cities"] or view is None else view
    sub = apply_filters(base, rules["cities"], rules["min_stars"], rules["website"], rules["near_sea"])
    if sub.empty and rules["min_stars"]:  # trop strict : on garde la ville, on assouplit les étoiles
        sub = apply_filters(base, rules["cities"], 0, rules["website"], rules["near_sea"])
    cands = candidates(sub)
    out = {"filters": {"cities": rules["cities"], "min_stars": rules["min_stars"], "website": rules["website"],
                       "near_sea": rules["near_sea"]},
           "recommended": [], "mode": "règles (hors-ligne)", "error": None, "n_candidates": int(len(cands)),
           "follow_up": follow_up}
    known = sorted(set(hotels["city"]))
    clients = [c for c in [llm, *fallbacks] if c is not None and c.is_configured]
    errors = []
    for i, client in enumerate(clients):
        try:
            text = client.chat([{"role": "user", "content": PROMPT.format(
                lang=LANG_INSTRUCTION.get(lang, "dans la langue de la question"), question=question_for_llm,
                table=table(cands), cities=", ".join(known))}], temperature=0.2, max_tokens=1200,
                extra={"response_format": {"type": "json_object"}} if client.kind == "openai" else None)
            p = parse_llm(text, cands, known)
            if not p["answer"]:
                raise ValueError("réponse vide")
            # les filtres du LLM complètent ceux des règles (jamais l'inverse : une ville citée reste filtrée)
            out["filters"]["cities"] = rules["cities"] or p["llm_filters"]["cities"]
            out["filters"]["min_stars"] = rules["min_stars"] or p["llm_filters"]["min_stars"]
            out["answer"], out["rejected"] = p["answer"], p["rejected"]
            out["recommended"] = list(cands.set_index("name").loc[p["recommended"], "osm_id"]) if p["recommended"] else []
            out["mode"] = client.label + (" (secours)" if i else "")
            break
        except (LLMError, ValueError, KeyError, json.JSONDecodeError) as e:
            errors.append(f"{client.label} : {str(e)[:160]}")
    if "answer" not in out:
        top = cands.head(3)
        names = ", ".join(f"{r.name}" + (f" ({int(r.stars_n)}★)" if r.stars_n == r.stars_n else "")
                          for r in top.itertuples()) or "—"
        T = OFFLINE.get(lang, OFFLINE["fr"])
        where = WHERE.get(lang, WHERE["fr"]).format(c=", ".join(rules["cities"])) if rules["cities"] else ""
        out["answer"] = T.format(n=len(sub), where=where, top=names)
        out["recommended"] = list(top["osm_id"])
    out["error"] = " | ".join(errors) or None
    return out
