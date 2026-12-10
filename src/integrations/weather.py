"""Connecteur météo : météo actuelle et prévisions.

Deux sources, choisies automatiquement :
- avec la clé OPENWEATHER_API_KEY : OpenWeatherMap (prévisions 5 jours, pas de 3 h) ;
- sans clé : Open-Meteo (https://open-meteo.com), gratuit et sans clé (prévisions 5 jours, par jour).
  La ville est trouvée dans les coordonnées du projet (src/destinations.py) ou, sinon, par le
  géocodage gratuit d'Open-Meteo. Données Open-Meteo sous licence CC BY 4.0 : on cite la source.
"""
from ..destinations import CITY_COORDS, city_from_text
from .base import BaseConnector, ConnectorResult

# Codes météo WMO utilisés par Open-Meteo -> description en français
WMO_FR = {0: "ciel dégagé", 1: "plutôt dégagé", 2: "partiellement nuageux", 3: "couvert",
          45: "brouillard", 48: "brouillard givrant", 51: "bruine légère", 53: "bruine", 55: "bruine forte",
          56: "bruine verglaçante", 57: "bruine verglaçante forte", 61: "pluie faible", 63: "pluie",
          65: "forte pluie", 66: "pluie verglaçante", 67: "forte pluie verglaçante", 71: "neige faible",
          73: "neige", 75: "forte neige", 77: "grains de neige", 80: "averses faibles", 81: "averses",
          82: "violentes averses", 85: "averses de neige", 86: "fortes averses de neige", 95: "orage",
          96: "orage avec grêle", 99: "orage avec forte grêle"}


class OpenWeatherMapConnector(BaseConnector):
    name = "Météo (OpenWeatherMap / Open-Meteo)"
    env_key = "OPENWEATHER_API_KEY"
    CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
    FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
    OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
    GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

    def is_configured(self) -> bool:
        return True  # la clé est facultative : sans elle, on utilise Open-Meteo

    def fetch(self, city, mode="current", lang="fr"):
        if self.api_key:
            url = self.CURRENT_URL if mode == "current" else self.FORECAST_URL
            raw = self._get_json(url, {"q": city, "appid": self.api_key, "units": "metric", "lang": lang})
            data = self.parse(raw, mode)
            data["source"] = "OpenWeatherMap"
        else:
            name, lat, lon = self.locate(city)
            raw = self._get_json(self.OPEN_METEO_URL, {
                "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 5,
                "current": "temperature_2m,relative_humidity_2m,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min"})
            data = self.parse_open_meteo(raw, name, mode)
            data["source"] = "Open-Meteo (open-meteo.com, sans clé)"
        return ConnectorResult("ok", self.name, data)

    def locate(self, city):
        """« Sousse,TN » ou « Paris » -> (nom, latitude, longitude)."""
        name, _, country = city.partition(",")
        known = city_from_text(name)
        if known in CITY_COORDS:
            return (known, *CITY_COORDS[known])
        params = {"name": name.strip(), "count": 1, "language": "fr"}
        if country.strip():
            params["countryCode"] = country.strip().upper()
        res = self._get_json(self.GEOCODING_URL, params).get("results") or []
        if not res:
            raise ValueError(f"ville introuvable : {name.strip()}")
        return res[0]["name"], res[0]["latitude"], res[0]["longitude"]

    @staticmethod
    def parse(raw, mode="current"):
        """Réponse OpenWeatherMap."""
        if mode == "current":
            return {"city": raw.get("name"), "temperature_c": raw["main"]["temp"],
                    "description": raw["weather"][0]["description"], "humidity": raw["main"]["humidity"]}
        return {"city": raw["city"]["name"],
                "forecast": [{"datetime": it["dt_txt"], "temperature_c": it["main"]["temp"],
                              "description": it["weather"][0]["description"]} for it in raw["list"]]}

    @staticmethod
    def parse_open_meteo(raw, city, mode="current"):
        """Réponse Open-Meteo, mise au même format que celle d'OpenWeatherMap."""
        if mode == "current":
            cur = raw["current"]
            return {"city": city, "temperature_c": cur["temperature_2m"],
                    "description": WMO_FR.get(cur["weather_code"], "conditions inconnues"),
                    "humidity": cur["relative_humidity_2m"]}
        d = raw["daily"]
        return {"city": city,
                "forecast": [{"datetime": day, "temperature_c": tmax, "temperature_min_c": tmin,
                              "description": WMO_FR.get(code, "conditions inconnues")}
                             for day, tmax, tmin, code in zip(d["time"], d["temperature_2m_max"],
                                                              d["temperature_2m_min"], d["weather_code"])]}
