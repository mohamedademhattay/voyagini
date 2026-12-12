"""Géographie et informations touristiques, sans clé.

- GeoConnector  : Nominatim (OpenStreetMap) — pays, région, coordonnées d'un lieu.
                  Règles d'usage respectées : User-Agent explicite, 1 requête par seconde au plus,
                  résultats mis en cache 30 jours. Données © contributeurs OpenStreetMap, licence ODbL.
- WikiConnector : Wikipedia (API REST « page/summary ») dans la langue de l'utilisateur (fr, en, ar),
                  résumé d'une destination ou d'un monument, mis en cache 7 jours. Licence CC BY-SA.
"""
import threading
import time
import urllib.parse

from .base import BaseConnector, ConnectorResult


class GeoConnector(BaseConnector):
    name = "Géographie (Nominatim / OpenStreetMap)"
    cache_ttl_s = 30 * 24 * 3600
    URL = "https://nominatim.openstreetmap.org/search"
    _lock, _last = threading.Lock(), 0.0

    def fetch(self, query, lang="fr"):
        with GeoConnector._lock:  # 1 requête par seconde au plus (politique d'usage de Nominatim)
            wait = 1.0 - (time.time() - GeoConnector._last)
            if wait > 0:
                time.sleep(wait)
            GeoConnector._last = time.time()
            raw = self._get_json(self.URL, {"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 1,
                                            "accept-language": lang})
        # seulement des lieux géographiques (ville, région, pays, île...), pas un restaurant homonyme
        raw = [r for r in raw if r.get("category", r.get("class")) in ("place", "boundary", "natural")]
        if not raw:
            return ConnectorResult("error", self.name, message=f"lieu introuvable : {query}")
        r = raw[0]
        addr = r.get("address", {})
        return ConnectorResult("ok", self.name, {
            "name": r.get("name") or query, "display_name": r.get("display_name", ""),
            "country": addr.get("country", ""), "region": addr.get("state", "") or addr.get("region", ""),
            "lat": float(r["lat"]), "lon": float(r["lon"]), "type": r.get("addresstype") or r.get("type", ""),
            "source": "OpenStreetMap / Nominatim (ODbL)"})


class WikiConnector(BaseConnector):
    name = "Wikipedia"
    cache_ttl_s = 7 * 24 * 3600
    SUMMARY = "https://{lang}.wikipedia.org/api/rest_v1/page/summary/{title}"
    SEARCH = "https://{lang}.wikipedia.org/w/api.php"

    def fetch(self, title, lang="fr"):
        lang = lang if lang in ("fr", "en", "ar") else "fr"
        found = self._get_json(self.SEARCH.format(lang=lang), {"action": "opensearch", "search": title, "limit": 1,
                                                                "namespace": 0, "format": "json"})
        page = found[1][0] if len(found) > 1 and found[1] else title
        raw = self._get_json(self.SUMMARY.format(lang=lang, title=urllib.parse.quote(page.replace(" ", "_"))), None)
        if raw.get("type") == "disambiguation" or not raw.get("extract"):
            return ConnectorResult("error", self.name, message=f"pas de résumé pour : {title}")
        return ConnectorResult("ok", self.name, {
            "title": raw.get("title", page), "extract": raw["extract"], "description": raw.get("description", ""),
            "url": raw.get("content_urls", {}).get("desktop", {}).get("page", ""),
            "source": f"Wikipedia ({lang}), CC BY-SA"})
