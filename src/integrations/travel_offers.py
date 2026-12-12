"""Vols et hôtels : seulement des données réellement fournies par un fournisseur, jamais simulées.

État des fournisseurs (vérifié en décembre 2026) :
- Amadeus Self-Service (recherche de vols et d'hôtels avec prix) : portail FERMÉ le 17 juillet 2026,
  clés désactivées ; l'accès passe désormais par un contrat « Enterprise ». Pas de connecteur : il ne
  pourrait pas fonctionner.
- Aviationstack : statut et horaires d'un vol (pas de prix). Gratuit jusqu'à 100 requêtes par mois,
  clé AVIATIONSTACK_API_KEY obligatoire (https://aviationstack.com). Implémenté ci-dessous.
- Prix et disponibilités des vols et des hôtels : aucun fournisseur gratuit accessible ; le chatbot le
  dit et propose de transmettre la demande à un conseiller. Les hôtels affichés viennent d'OpenStreetMap
  (src/hotels.py), sans prix ni disponibilités.
"""
import re

from .base import BaseConnector, ConnectorResult

# code IATA de compagnie (2 caractères, en MAJUSCULES dans le message) + numéro : « TU712 », « AF 1185 »
FLIGHT_NO = re.compile(r"\b([A-Z]{2}|[A-Z]\d|\d[A-Z])\s?(\d{2,4})\b")


def find_flight_number(text):
    """« Mon vol TU712 a du retard ? » -> ("TU", "712"), ou None."""
    m = FLIGHT_NO.search(text)
    return (m.group(1), m.group(2)) if m else None


class FlightStatusConnector(BaseConnector):
    name = "Statut des vols (Aviationstack)"
    env_key = "AVIATIONSTACK_API_KEY"
    cache_ttl_s = 300
    URL = "https://api.aviationstack.com/v1/flights"

    def fetch(self, flight=None, **_):
        if not flight:
            return ConnectorResult("error", self.name, message="numéro de vol manquant (ex. TU712)")
        airline, number = flight
        raw = self._get_json(self.URL, {"access_key": self.api_key, "airline_iata": airline, "flight_number": number,
                                        "limit": 1})
        if "error" in raw:
            raise ValueError(raw["error"].get("code", "erreur Aviationstack"))
        if not raw.get("data"):
            return ConnectorResult("error", self.name, message=f"vol {airline}{number} introuvable aujourd'hui")
        f = raw["data"][0]
        dep, arr = f.get("departure", {}), f.get("arrival", {})
        return ConnectorResult("ok", self.name, {
            "flight": f.get("flight", {}).get("iata", f"{airline}{number}"), "status": f.get("flight_status"),
            "airline": f.get("airline", {}).get("name"),
            "departure": {k: dep.get(k) for k in ("airport", "iata", "scheduled", "estimated", "actual", "delay")},
            "arrival": {k: arr.get(k) for k in ("airport", "iata", "scheduled", "estimated", "actual", "delay")},
            "source": "Aviationstack"})


class FlightSearchConnector(BaseConnector):
    name = "Recherche de vols et de prix"
    env_key = None

    def fetch(self, origin=None, destination=None, date=None, **_):
        return ConnectorResult("not_implemented", self.name, {"origin": origin, "destination": destination,
                                                              "date": date},
                               "Aucun fournisseur de prix de vols accessible (Amadeus Self-Service fermé en "
                               "juillet 2026) : prix et disponibilités à demander à un conseiller.")


class HotelSearchConnector(BaseConnector):
    name = "Prix et disponibilités des hôtels"
    env_key = None

    def fetch(self, city=None, date=None, **_):
        return ConnectorResult("not_implemented", self.name, {"city": city, "date": date},
                               "Aucun fournisseur de prix d'hôtels accessible : liste d'hôtels OpenStreetMap "
                               "sans prix ; prix et disponibilités à demander à un conseiller.")
