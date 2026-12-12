"""Hôtels de Tunisie depuis OpenStreetMap (API Overpass), avec cache local.

- Aucune donnée inventée : les hôtels viennent d'OpenStreetMap (© contributeurs OpenStreetMap, licence ODbL).
- Premier lancement : téléchargement (quelques secondes, Internet requis), puis cache dans
  data/processed/hotels_tunisie_osm.json. Le bouton « Mettre à jour » de l'onglet Carte relance le téléchargement.
- Chaque hôtel est rattaché à la destination connue la plus proche (src/destinations.py) si elle est à moins de 30 km.
"""
import json
import math
import time
import urllib.parse
import urllib.request

import pandas as pd

from .config import DATA_PROCESSED, USER_AGENT
from .destinations import CITY_COORDS

HOTELS_CACHE = DATA_PROCESSED / "hotels_tunisie_osm.json"
COAST_FILE = DATA_PROCESSED / "hotels_coast.json"  # distance à la mer (scripts/compute_coast.py)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
QUERY = """[out:json][timeout:90];
area["ISO3166-1"="TN"][admin_level=2]->.tn;
(node["tourism"="hotel"](area.tn); way["tourism"="hotel"](area.tn););
out center tags;"""
MAX_KM = 30
COLUMNS = ["name", "lat", "lon", "stars", "city", "address", "website", "phone", "osm_id"]


def haversine_km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def nearest_city(lat, lon):
    city, d = min(((c, haversine_km(lat, lon, *xy)) for c, xy in CITY_COORDS.items()), key=lambda t: t[1])
    return city if d <= MAX_KM else "Autre"


def _stars(v):
    try:
        return int(float(str(v).replace(",", ".").split()[0][:3]))
    except (ValueError, IndexError):
        return None


def parse_overpass(data):
    """JSON Overpass -> DataFrame propre (un hôtel nommé par ligne)."""
    rows = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        name = tags.get("name") or tags.get("name:fr") or tags.get("name:en") or tags.get("name:ar")
        if lat is None or lon is None or not name:
            continue
        addr = " ".join(filter(None, [tags.get("addr:street"), tags.get("addr:city")]))
        rows.append({"name": name, "lat": float(lat), "lon": float(lon), "stars": _stars(tags.get("stars")),
                     "city": nearest_city(float(lat), float(lon)), "address": addr,
                     "website": tags.get("website") or tags.get("contact:website") or "",
                     "phone": tags.get("phone") or tags.get("contact:phone") or "",
                     "osm_id": f"{el.get('type')}/{el.get('id')}"})
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.drop_duplicates(["name", "city"]).reset_index(drop=True)


def download(url=OVERPASS_URL, timeout=120):
    req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": QUERY}).encode(),
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (URL fixe)
        return json.loads(r.read().decode("utf-8"))


def refresh(url=OVERPASS_URL, path=None):
    """Télécharge depuis OpenStreetMap et met à jour le cache. Renvoie le DataFrame."""
    path = path or HOTELS_CACHE
    df = parse_overpass(download(url))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched_at": time.strftime("%Y-%m-%d %H:%M"), "source": "OpenStreetMap (ODbL)",
                                "hotels": df.to_dict(orient="records")}, ensure_ascii=False), encoding="utf-8")
    return df


def load(path=None):
    """Lit le cache. Renvoie (DataFrame, date) ; DataFrame vide si aucun cache."""
    path = path or HOTELS_CACHE
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS), None
    d = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(d["hotels"], columns=COLUMNS)
    df["stars"] = pd.to_numeric(df["stars"], errors="coerce")
    for c in ("address", "website", "phone"):
        df[c] = df[c].fillna("")
    coast = json.loads(COAST_FILE.read_text(encoding="utf-8")) if COAST_FILE.exists() else {}
    df["coast_km"] = pd.to_numeric(df["osm_id"].map(coast), errors="coerce")  # NaN si non calculée
    return df, d.get("fetched_at")


def in_city(df, city, limit=None):
    """Hôtels d'une destination, les mieux étoilés d'abord."""
    sub = df[df["city"] == city].sort_values("stars", ascending=False, na_position="last")
    return sub.head(limit) if limit else sub
