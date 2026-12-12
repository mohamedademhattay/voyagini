"""Routage : (intention, entités) -> quel connecteur appeler, avec quels paramètres.

plan()     : décrit l'appel prévu, SANS appeler l'API (affiché dans le mode « Analyser »).
Connecteurs : météo, change, géographie, Wikipedia, statut de vol ; les prix de vols et d'hôtels n'ont
pas de fournisseur accessible (voir travel_offers.py).
"""
from ..text_utils import normalize_token
from .currency import ExchangeRateConnector
from .places import GeoConnector, WikiConnector
from .travel_offers import FlightSearchConnector, FlightStatusConnector, HotelSearchConnector, find_flight_number
from .weather import OpenWeatherMapConnector

CITY_LATIN = {normalize_token(k): v for k, v in {
    "تونس": "Tunis", "Tounes": "Tunis", "جربة": "Djerba", "Jerba": "Djerba", "سوسة": "Sousse", "الحمامات": "Hammamet",
    "توزر": "Tozeur", "المنستير": "Monastir", "صفاقس": "Sfax", "نابل": "Nabeul", "بنزرت": "Bizerte",
    "القيروان": "Kairouan", "المهدية": "Mahdia", "قابس": "Gabès", "دوز": "Douz", "طبرقة": "Tabarka", "قرطاج": "Carthage",
    "باريس": "Paris", "روما": "Rome", "Roma": "Rome", "إسطنبول": "Istanbul", "اسطنبول": "Istanbul",
    "مرسيليا": "Marseille", "مدريد": "Madrid", "لندن": "London", "Londres": "London", "مراكش": "Marrakech",
    "الدار البيضاء": "Casablanca", "القاهرة": "Le Caire", "دبي": "Dubaï", "تركيا": "Turquie", "Turkia": "Turquie",
    "فرنسا": "France", "إيطاليا": "Italie", "مصر": "Égypte", "المغرب": "Maroc", "إسبانيا": "Espagne",
    "كندا": "Canada"}.items()}


class ResponseRouter:
    def __init__(self):
        self.weather, self.currency = OpenWeatherMapConnector(), ExchangeRateConnector()
        self.geo, self.wiki = GeoConnector(), WikiConnector()
        self.flight_status, self.flights, self.hotels = FlightStatusConnector(), FlightSearchConnector(), \
            HotelSearchConnector()

    @staticmethod
    def canonical(name):
        return CITY_LATIN.get(normalize_token(name), name)

    def plan(self, intent, entities, text=""):
        locs = [self.canonical(e["text"]) for e in entities if e["label"] == "LOC"]
        if intent.startswith("weather"):
            c, params = self.weather, {"city": locs[-1] if locs else None}
        elif intent in ("currency_conversion", "exchange_rate"):
            c, params = self.currency, {}
        elif intent == "flight_status":
            c, params = self.flight_status, {"flight": find_flight_number(text)}
        elif intent in ("destination_info", "destination_recommendation"):
            c, params = self.wiki, {"title": locs[-1] if locs else None}
        elif intent in ("flight_search", "flight_price", "flight_booking"):
            c, params = self.flights, {"destination": locs[-1] if locs else None}
        elif intent in ("hotel_price", "hotel_booking", "availability"):
            c, params = self.hotels, {"city": locs[-1] if locs else None}
        else:
            return {"connector": None, "params": {"locations": locs}, "status": "pas d'API : documents (RAG) et LLM"}
        if isinstance(c, (FlightSearchConnector, HotelSearchConnector)):
            status = "aucun fournisseur de prix accessible : conseiller"
        elif not c.is_configured():
            status = f"non configuré ({c.env_key} absente)"
        elif any(v is None for v in params.values()):
            status = "paramètre manquant : " + ", ".join(k for k, v in params.items() if v is None)
        else:
            status = "prêt"
        return {"connector": c.name, "params": params, "status": status}
