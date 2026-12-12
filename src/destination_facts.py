"""Recommandation de destinations selon le mois et le budget, à partir de faits mesurés (pas de prix inventés).

Données : data/processed/destination_facts.json (scripts/build_destination_facts.py) — climat moyen par mois
(Open-Meteo, 2021-2025) et niveau de prix national rapporté à la Tunisie (Banque mondiale).
Score transparent : confort thermique (idéal 27 °C), pluie, et niveau de prix (pèse davantage si le client
a donné un budget). Les chiffres envoyés au LLM viennent tous de ces données : la vérification des chiffres
(src/responder.py) les accepte.
"""
import json
import re

from .config import DATA_PROCESSED
from .text_utils import normalize_token

FACTS_FILE = DATA_PROCESSED / "destination_facts.json"
MONTH_NAMES = {
    1: "janvier january jan janfi جانفي يناير كانون", 2: "février fevrier february fivri فيفري فبراير شباط",
    3: "mars march مارس آذار", 4: "avril april avril أفريل ابريل أبريل نيسان", 5: "mai may ماي مايو أيار",
    6: "juin june jwan جوان يونيو حزيران", 7: "juillet july jwilia جويلية يوليو تموز",
    8: "août aout august out أوت اوت أغسطس آب", 9: "septembre september septamber سبتمبر أيلول",
    10: "octobre october أكتوبر اكتوبر تشرين", 11: "novembre november نوفمبر", 12: "décembre decembre december ديسمبر",
}
SEASONS = {7: "été ete summer الصيف صيف sif sayf", 1: "hiver winter الشتاء شتاء chta", 4: "printemps spring الربيع rbi3",
           10: "automne autumn fall الخريف"}
MONTH_FR = ["", "janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
            "novembre", "décembre"]
WORD_TO_MONTH = {normalize_token(w): m for table in (MONTH_NAMES, SEASONS) for m, ws in table.items() for w in ws.split()}
COUNTRIES = {
    "TUN": "tunisie tunisia تونس tounes", "TUR": "turquie turkey turkia تركيا", "FRA": "france فرنسا fransa",
    "ITA": "italie italy إيطاليا ايطاليا italia", "ESP": "espagne spain إسبانيا اسبانيا espania",
    "GRC": "grèce grece greece اليونان", "EGY": "égypte egypte egypt مصر masr", "MAR": "maroc morocco المغرب",
    "PRT": "portugal البرتغال", "THA": "thaïlande thailande thailand تايلاند", "MYS": "malaisie malaysia ماليزيا",
    "IDN": "indonésie indonesie indonesia إندونيسيا", "GBR": "angleterre royaume-uni uk england بريطانيا",
    "ARE": "émirats emirats uae الإمارات", "CZE": "tchéquie czechia", "HUN": "hongrie hungary",
    "NLD": "pays-bas hollande netherlands هولندا", "DEU": "allemagne germany ألمانيا",
}
WORD_TO_COUNTRY = {normalize_token(w): c for c, ws in COUNTRIES.items() for w in ws.split()}


def load():
    return json.loads(FACTS_FILE.read_text(encoding="utf-8")) if FACTS_FILE.exists() else None


def month_from_text(text):
    """« en août », « fi jwilia », « الصيف » -> numéro du mois (ou None)."""
    for w in re.findall(r"[\w'-]+", text or ""):
        n = normalize_token(w)
        for cand in (n, n[1:] if len(n) > 3 and n[0] in "لبوف" else n, n[2:] if n.startswith("ال") else n):
            if cand in WORD_TO_MONTH:
                return WORD_TO_MONTH[cand]
    return None


def country_from_text(text):
    for w in re.findall(r"[\w'-]+", text or ""):
        n = normalize_token(w)
        if n in WORD_TO_COUNTRY:
            return WORD_TO_COUNTRY[n]
    return None


def score(c, price, with_budget):
    comfort = -abs(c["tmax"] - 27) / 5 - (max(0, c["tmax"] - 35) / 2)
    return comfort - c["rain_mm"] / 60 - (price - 1) * (1.0 if with_budget else 0.3)


def recommend(month, country=None, with_budget=False, top=5, facts=None):
    """Destinations classées pour un mois (et un pays si donné). Renvoie [(nom, données)]."""
    facts = facts or load()
    if not facts or not month:
        return []
    rows = []
    for name, d in facts["destinations"].items():
        if country and d["country"] != country:
            continue
        c, price = d["climate"][str(month)], d["price_vs_tunisia"] or 1.0
        rows.append((score(c, price, with_budget), name, {"tmax": c["tmax"], "rain_mm": c["rain_mm"], "price": price}))
    return [(n, d) for _, n, d in sorted(rows, key=lambda r: -r[0])[:top]]


def facts_text(month, country=None, with_budget=False, facts=None):
    """Phrase factuelle pour le LLM (vide si pas de données)."""
    facts = facts or load()
    recs = recommend(month, country, with_budget, facts=facts)
    if not recs:
        return ""
    items = "; ".join(f"{n} : {d['tmax']:.0f} °C en moyenne, {d['rain_mm']} mm de pluie, niveau de prix "
                      f"×{d['price']:.1f} par rapport à la Tunisie" for n, d in recs)
    return (f"Comparatif pour {MONTH_FR[month]} (climat moyen : {facts['sources']['climat']} ; niveau de prix : "
            f"{facts['sources']['prix']} ; ce n'est PAS un prix de voyage) : {items}")
