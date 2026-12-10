"""Routage : (catégorie, sous-catégorie, entités) -> quel connecteur appeler, avec quels paramètres.

plan()    : décrit l'appel prévu, SANS appeler l'API (utilisé par l'interface à 50 %).
execute() : appelle réellement le connecteur (nécessite clés API + réseau ; non testé ici).
"""
import re

from ..text_utils import normalize_token
from .currency import ExchangeRateConnector
from .travel_offers import FlightSearchConnector, HotelSearchConnector
from .weather import OpenWeatherMapConnector

CITY_LATIN = {normalize_token(k): v for k, v in {
    "تونس": "Tunis", "Tounes": "Tunis", "جربة": "Djerba", "Jerba": "Djerba", "سوسة": "Sousse", "الحمامات": "Hammamet",
    "توزر": "Tozeur", "المنستير": "Monastir", "صفاقس": "Sfax", "نابل": "Nabeul", "بنزرت": "Bizerte",
    "القيروان": "Kairouan", "المهدية": "Mahdia", "باريس": "Paris", "روما": "Rome", "Roma": "Rome",
    "إسطنبول": "Istanbul", "اسطنبول": "Istanbul", "مرسيليا": "Marseille", "مدريد": "Madrid", "لندن": "London",
    "Londres": "London", "مراكش": "Marrakech", "الدار البيضاء": "Casablanca"}.items()}
CURRENCY_WORDS = {"EUR": r"euro|يورو|أورو|اورو", "USD": r"dollar|دولار", "GBP": r"pound|livre|جنيه",
                  "TND": r"dinar|دينار"}


def canonical_city(name):
    return CITY_LATIN.get(normalize_token(name), name)


def detect_currencies(text):
    found = [code for code, pat in CURRENCY_WORDS.items() if re.search(pat, text, re.IGNORECASE)]
    base = next((c for c in found if c != "TND"), "EUR")
    amount = re.search(r"\d+(?:[.,]\d+)?", text)
    return base, "TND", (float(amount.group().replace(",", ".")) if amount else None)


class ResponseRouter:
    def __init__(self):
        self.weather, self.currency = OpenWeatherMapConnector(), ExchangeRateConnector()
        self.flights, self.hotels = FlightSearchConnector(), HotelSearchConnector()

    def plan(self, category, subcategory, entities, text=""):
        locs = [canonical_city(e["text"]) for e in entities if e["label"] == "LOC"]
        dates = [e["text"] for e in entities if e["label"] == "DATE"]
        if category == "weather":
            c, params = self.weather, {"city": locs[-1] if locs else None,
                                       "mode": "current" if subcategory == "weather_current" else "forecast"}
        elif category == "currency":
            base, target, amount = detect_currencies(text)
            c, params = self.currency, {"base": base, "target": target, "amount": amount}
        elif category == "transport" and subcategory in ("flight_search", "flight_price"):
            c, params = self.flights, {"origin": locs[0] if len(locs) > 1 else None,
                                       "destination": locs[-1] if locs else None, "date": dates[0] if dates else None}
        elif category == "accommodation":
            c, params = self.hotels, {"city": locs[-1] if locs else None, "date": dates[0] if dates else None}
        else:
            return {"connector": None, "params": {"locations": locs, "dates": dates},
                    "status": "génération de réponse (LLM) prévue en 2e partie"}
        missing = [k for k, v in params.items() if v is None and k in ("city", "destination")]
        if missing:
            status = "paramètre manquant : " + ", ".join(missing)
        elif not c.is_configured():
            status = f"non configuré ({c.env_key} absente)"
        else:
            status = "prêt (clé API configurée)" if c.api_key else "prêt (accès libre, sans clé)"
        if isinstance(c, (FlightSearchConnector, HotelSearchConnector)):
            status = "interface prête, fournisseur non implémenté"
        return {"connector": c.name, "params": params, "status": status}

    def execute(self, plan):
        conn = {c.name: c for c in (self.weather, self.currency, self.flights, self.hotels)}.get(plan.get("connector"))
        return conn.call(**plan["params"]) if conn else None
