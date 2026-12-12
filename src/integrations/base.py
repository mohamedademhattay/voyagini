"""Interface commune à tous les connecteurs d'API.

- statut explicite (ok, not_configured, error, not_implemented) au lieu de faire semblant ;
- cache disque des réponses (data/cache/, durée de vie `cache_ttl_s` propre à chaque connecteur) :
  moins d'appels, respect des quotas gratuits et des règles d'usage (Nominatim, Wikimedia) ;
- journalisation de chaque appel (durée, statut, cache) dans logs/voyagini.log, SANS la clé API.
"""
import hashlib
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..config import CACHE_DIR, USER_AGENT

log = logging.getLogger("voyagini.api")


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
    cache_ttl_s = 0                # 0 = pas de cache

    @property
    def api_key(self):
        return os.environ.get(self.env_key) if self.env_key else None

    def is_configured(self) -> bool:
        return self.env_key is None or bool(self.api_key)

    def _get_json(self, url, params, headers=None):
        full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
        path = None
        if self.cache_ttl_s:
            path = CACHE_DIR / (hashlib.sha256(full.encode()).hexdigest()[:32] + ".json")
            if path.exists() and time.time() - path.stat().st_mtime < self.cache_ttl_s:
                log.info("%s cache %s", self.name, url.replace(self.api_key, "***") if self.api_key else url)
                return json.loads(path.read_text(encoding="utf-8"))
        req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT, **(headers or {})})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 (URL fixe https)
            data = json.loads(r.read().decode("utf-8"))
        shown = url.replace(self.api_key, "***") if self.api_key else url  # jamais la clé dans les logs
        log.info("%s GET %s %.0f ms", self.name, shown, (time.perf_counter() - t0) * 1000)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    def call(self, **kwargs) -> ConnectorResult:
        if not self.is_configured():
            return ConnectorResult("not_configured", self.name,
                                   message=f"Clé API absente : définir la variable d'environnement {self.env_key}.")
        try:
            return self.fetch(**kwargs)
        except Exception as e:  # réseau, quota, JSON invalide...
            msg = f"{type(e).__name__}: {e}"
            if self.api_key:
                msg = msg.replace(self.api_key, "***")  # jamais la clé dans les messages ni les logs
            log.warning("%s erreur : %s", self.name, msg)
            return ConnectorResult("error", self.name, message=msg)

    @abstractmethod
    def fetch(self, **kwargs) -> ConnectorResult: ...
