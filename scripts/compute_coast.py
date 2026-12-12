"""Distance de chaque hôtel au trait de côte (données OpenStreetMap, une seule requête Overpass).

Sortie : data/processed/hotels_coast.json  {osm_id: distance en km}, utilisé par src/hotels.py (colonne coast_km).
Attention : c'est la distance à la MER (trait de côte « natural=coastline »), pas à une plage aménagée ;
l'interface et l'assistant l'appellent « distance à la mer ».

    python scripts/compute_coast.py
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import hotels as H  # noqa: E402
from src.config import DATA_PROCESSED, USER_AGENT  # noqa: E402

COAST_CACHE = DATA_PROCESSED / "tunisia_coastline.json"
OUT = DATA_PROCESSED / "hotels_coast.json"
QUERY = '[out:json][timeout:180];way["natural"="coastline"](30.2,7.4,37.6,11.8);out geom;'


MIRRORS = [H.OVERPASS_URL, "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.private.coffee/api/interpreter"]


def fetch_overpass():
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    errors = []
    for attempt in range(2):
        for url in MIRRORS:  # serveurs publics souvent chargés : on essaie les miroirs, avec une pause
            try:
                req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=240) as r:  # noqa: S310 (URL fixe)
                    return json.loads(r.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:  # ValueError : page HTML d.erreur
                errors.append(f"{url} : {e}")
                time.sleep(10)
    sys.exit("Overpass indisponible : " + " | ".join(errors))


def coastline_points():
    if not COAST_CACHE.exists():
        raw = fetch_overpass()
        pts = [(g["lat"], g["lon"]) for el in raw.get("elements", []) for g in el.get("geometry", [])]
        COAST_CACHE.write_text(json.dumps(pts), encoding="utf-8")
    return np.array(json.loads(COAST_CACHE.read_text(encoding="utf-8")))


def distances_km(hotels, coast):
    """Distance (km) de chaque hôtel au point de côte le plus proche (haversine, par blocs)."""
    lat = np.radians(coast[:, 0])[None, :]
    lon = np.radians(coast[:, 1])[None, :]
    out = []
    for i in range(0, len(hotels), 64):
        h = hotels.iloc[i:i + 64]
        hl, ho = np.radians(h["lat"].values)[:, None], np.radians(h["lon"].values)[:, None]
        a = np.sin((lat - hl) / 2) ** 2 + np.cos(hl) * np.cos(lat) * np.sin((lon - ho) / 2) ** 2
        out += list(12742 * np.arcsin(np.sqrt(a.min(axis=1))))
    return out


def main():
    hotels, _ = H.load()
    if hotels.empty:
        sys.exit("Aucun hôtel : télécharger d'abord les hôtels (onglet Carte de l'interface).")
    coast = coastline_points()
    print(f"{len(coast)} points de côte")
    d = distances_km(hotels, coast)
    OUT.write_text(json.dumps({oid: round(float(x), 2) for oid, x in zip(hotels["osm_id"], d)}), encoding="utf-8")
    s = np.array(d)
    print(f"{len(s)} hôtels : médiane {np.median(s):.2f} km ; à moins de 500 m : {(s < 0.5).sum()} ; "
          f"à plus de 10 km : {(s > 10).sum()}")


if __name__ == "__main__":
    main()
