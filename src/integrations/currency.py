"""Connecteur ExchangeRate-API (taux de change et conversion).

Deux modes, choisis automatiquement :
- avec la clé EXCHANGERATE_API_KEY : API v6 « pair » (taux mis à jour plus souvent) ;
- sans clé : accès libre https://open.er-api.com (même fournisseur, taux mis à jour une fois par jour).
  Ses conditions d'utilisation demandent de citer la source : « Rates By Exchange Rate API ».
"""
from .base import BaseConnector, ConnectorResult

ATTRIBUTION = "Rates By Exchange Rate API (exchangerate-api.com)"


class ExchangeRateConnector(BaseConnector):
    name = "ExchangeRate-API"
    env_key = "EXCHANGERATE_API_KEY"
    URL = "https://v6.exchangerate-api.com/v6/{key}/pair/{base}/{target}"
    OPEN_URL = "https://open.er-api.com/v6/latest/{base}"

    def is_configured(self) -> bool:
        return True  # la clé est facultative : sans elle, on utilise l'accès libre

    @property
    def mode(self):
        return "clé API" if self.api_key else "accès libre, sans clé"

    def fetch(self, base="EUR", target="TND", amount=None):
        base, target = base.upper(), target.upper()
        if self.api_key:
            url = self.URL.format(key=self.api_key, base=base, target=target)
            if amount is not None:
                url += f"/{float(amount)}"
            data = self.parse(self._get_json(url, None))
        else:
            data = self.parse_open(self._get_json(self.OPEN_URL.format(base=base), None), target, amount)
        data["source"] = f"{ATTRIBUTION} — {self.mode}"
        return ConnectorResult("ok", self.name, data)

    @staticmethod
    def parse(raw):
        if raw.get("result") != "success":
            raise ValueError(raw.get("error-type", "réponse invalide"))
        out = {"base": raw["base_code"], "target": raw["target_code"], "rate": raw["conversion_rate"]}
        if "conversion_result" in raw:
            out["converted"] = raw["conversion_result"]
        return out

    @staticmethod
    def parse_open(raw, target, amount=None):
        """Réponse de l'accès libre : tous les taux depuis la devise de base."""
        if raw.get("result") != "success":
            raise ValueError(raw.get("error-type", "réponse invalide"))
        if target not in raw.get("rates", {}):
            raise ValueError(f"devise inconnue : {target}")
        rate = raw["rates"][target]
        out = {"base": raw["base_code"], "target": target, "rate": rate,
               "updated": raw.get("time_last_update_utc", "")}
        if amount is not None:
            out["converted"] = round(float(amount) * rate, 4)
        return out
