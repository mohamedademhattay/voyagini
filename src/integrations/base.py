"""Interface commune à tous les connecteurs d'API.

État actuel (50 %) : les connecteurs savent construire la requête HTTP et analyser la réponse,
mais AUCUN n'a été testé contre la vraie API (pas de clé, pas de réseau dans l'environnement
de développement). Ils renvoient un statut explicite au lieu de faire semblant.
"""
import json
import os
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..config import USER_AGENT


@dataclass
class ConnectorResult:
    status: str                    # "ok" | "not_configured" | "error" | "not_implemented"
    connector: str
    data: dict = field(default_factory=dict)
    message: str = ""


class BaseConnector(ABC):
    name = "base"
    env_key = None                 # nom de la variable d'environnement contenant la clé API
    timeout_s = 8

    @property
    def api_key(self):
        return os.environ.get(self.env_key) if self.env_key else None

    def is_configured(self) -> bool:
        return self.env_key is None or bool(self.api_key)

    def _get_json(self, url, params):
        full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
        req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 (URL fixe https)
            return json.loads(r.read().decode("utf-8"))

    def call(self, **kwargs) -> ConnectorResult:
        if not self.is_configured():
            return ConnectorResult("not_configured", self.name,
                                   message=f"Clé API absente : définir la variable d'environnement {self.env_key}.")
        try:
            return self.fetch(**kwargs)
        except Exception as e:  # réseau, quota, JSON invalide...
            return ConnectorResult("error", self.name, message=f"{type(e).__name__}: {e}")

    @abstractmethod
    def fetch(self, **kwargs) -> ConnectorResult: ...
