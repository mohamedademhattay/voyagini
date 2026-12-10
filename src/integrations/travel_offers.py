"""Connecteurs vols / hôtels : interface extensible (fournisseur à choisir en 2e partie :
Amadeus, Skyscanner, Booking...). Pour l'instant : NON implémentés, ils le disent clairement."""
from .base import BaseConnector, ConnectorResult


class FlightSearchConnector(BaseConnector):
    name = "Vols (fournisseur à définir)"
    env_key = "FLIGHTS_API_KEY"

    def fetch(self, origin=None, destination=None, date=None):
        return ConnectorResult("not_implemented", self.name,
                               {"origin": origin, "destination": destination, "date": date},
                               "Connecteur vols prévu pour la 2e moitié du projet.")


class HotelSearchConnector(BaseConnector):
    name = "Hôtels (fournisseur à définir)"
    env_key = "HOTELS_API_KEY"

    def fetch(self, city=None, date=None):
        return ConnectorResult("not_implemented", self.name, {"city": city, "date": date},
                               "Connecteur hôtels prévu pour la 2e moitié du projet.")
