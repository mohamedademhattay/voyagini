"""Connecteur de change : taux du jour et conversion.

- sans clé (par défaut) : Frankfurter v2 (https://frankfurter.dev), gratuit, sans clé ; taux de référence
  publiés par les banques centrales (BCE, Banque centrale de Tunisie...), y compris le dinar tunisien (TND) ;
- avec la clé EXCHANGERATE_API_KEY : ExchangeRate-API v6 « pair ».
Les taux sont des taux moyens de référence, pas les taux appliqués par une banque ou un bureau de change :
la réponse le précise toujours, avec la date et la source.
"""
from .base import BaseConnector, ConnectorResult


class ExchangeRateConnector(BaseConnector):
    name = "Change (Frankfurter / ExchangeRate-API)"
    env_key = "EXCHANGERATE_API_KEY"
    cache_ttl_s = 3600
    URL = "https://v6.exchangerate-api.com/v6/{key}/pair/{base}/{target}"
    FRANKFURTER_URL = "https://api.frankfurter.dev/v2/rate/{base}/{target}"

    def is_configured(self) -> bool:
        return True  # la clé est facultative : sans elle, on utilise Frankfurter

    @property
    def mode(self):
        return "clé API" if self.api_key else "accès libre, sans clé"

    def fetch(self, base="EUR", target="TND", amount=None):
        base, target = base.upper(), target.upper()
        if base == target:
            raise ValueError("devises identiques")
        if self.api_key:
            url = self.URL.format(key=self.api_key, base=base, target=target)
            if amount is not None:
                url += f"/{float(amount)}"
            data = self.parse(self._get_json(url, None))
            data["source"] = "ExchangeRate-API (exchangerate-api.com), clé API"
        else:
            data = self.parse_frankfurter(
                self._get_json(self.FRANKFURTER_URL.format(base=base.lower(), target=target.lower()), None), amount)
            data["source"] = "Frankfurter (frankfurter.dev), taux de référence des banques centrales"
        return ConnectorResult("ok", self.name, data)

    @staticmethod
    def parse(raw):
        if raw.get("result") != "success":
            raise ValueError(raw.get("error-type", "réponse invalide"))
        out = {"base": raw["base_code"], "target": raw["target_code"], "rate": raw["conversion_rate"],
               "updated": raw.get("time_last_update_utc", "")}
        if "conversion_result" in raw:
            out["converted"] = raw["conversion_result"]
        return out

    @staticmethod
    def parse_frankfurter(raw, amount=None):
        if "rate" not in raw:
            raise ValueError(raw.get("message", "réponse invalide"))
        out = {"base": raw["base"], "target": raw["quote"], "rate": raw["rate"], "updated": raw.get("date", "")}
        if amount is not None:
            out["converted"] = round(float(amount) * raw["rate"], 2)
        return out
