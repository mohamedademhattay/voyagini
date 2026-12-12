"""Faits par destination pour recommander selon le mois et le budget (sans inventer de prix).

- Climat : moyennes mensuelles 2021-2025 (température maximale moyenne, pluie totale moyenne par mois)
  calculées à partir des archives quotidiennes d'Open-Meteo (archive-api.open-meteo.com, CC BY 4.0).
- Niveau de prix : indicateurs de la Banque mondiale, facteur de conversion PPA (PA.NUS.PPP) divisé par le taux
  de change officiel (PA.NUS.FCRF) = niveau des prix du pays ; exprimé par rapport à la Tunisie.
  C'est un indice comparatif national (pas un prix de voyage).
Sortie : data/processed/destination_facts.json

    python scripts/build_destination_facts.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED, USER_AGENT  # noqa: E402

OUT = DATA_PROCESSED / "destination_facts.json"
YEARS = ("2021-01-01", "2025-12-31")
DESTINATIONS = {  # nom : (latitude, longitude, pays ISO3)
    "Tunis": (36.81, 10.18, "TUN"), "Djerba": (33.87, 10.86, "TUN"), "Sousse": (35.83, 10.64, "TUN"),
    "Hammamet": (36.40, 10.62, "TUN"), "Monastir": (35.76, 10.81, "TUN"), "Mahdia": (35.50, 11.06, "TUN"),
    "Tabarka": (36.95, 8.76, "TUN"), "Tozeur": (33.92, 8.13, "TUN"), "Douz": (33.45, 9.02, "TUN"),
    "Kairouan": (35.68, 10.10, "TUN"),
    "Paris": (48.86, 2.35, "FRA"), "Marseille": (43.30, 5.37, "FRA"), "Rome": (41.90, 12.50, "ITA"),
    "Naples": (40.85, 14.27, "ITA"), "Barcelone": (41.39, 2.17, "ESP"), "Madrid": (40.42, -3.70, "ESP"),
    "Lisbonne": (38.72, -9.14, "PRT"), "Athènes": (37.98, 23.73, "GRC"), "Santorin": (36.39, 25.46, "GRC"),
    "Malte": (35.90, 14.51, "MLT"), "Istanbul": (41.01, 28.98, "TUR"), "Antalya": (36.90, 30.71, "TUR"),
    "Cappadoce": (38.64, 34.83, "TUR"), "Prague": (50.08, 14.44, "CZE"), "Budapest": (47.50, 19.04, "HUN"),
    "Londres": (51.51, -0.13, "GBR"), "Amsterdam": (52.37, 4.90, "NLD"), "Berlin": (52.52, 13.40, "DEU"),
    "Marrakech": (31.63, -7.99, "MAR"), "Le Caire": (30.04, 31.24, "EGY"), "Charm el-Cheikh": (27.92, 34.33, "EGY"),
    "Dubaï": (25.20, 55.27, "ARE"), "Bangkok": (13.76, 100.50, "THA"), "Kuala Lumpur": (3.14, 101.69, "MYS"),
    "Bali": (-8.65, 115.22, "IDN"),
}


def get_json(url, params):
    req = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (URL fixe)
                return json.loads(r.read().decode("utf-8"))
        except OSError:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"échec : {url}")


def climate(lat, lon):
    d = get_json("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon, "start_date": YEARS[0], "end_date": YEARS[1],
        "daily": "temperature_2m_max,precipitation_sum", "timezone": "auto"})["daily"]
    tmax, rain, years = defaultdict(list), defaultdict(float), defaultdict(set)
    for day, t, p in zip(d["time"], d["temperature_2m_max"], d["precipitation_sum"]):
        m = int(day[5:7])
        if t is not None:
            tmax[m].append(t)
        rain[m] += p or 0.0
        years[m].add(day[:4])
    return {m: {"tmax": round(sum(tmax[m]) / len(tmax[m]), 1), "rain_mm": round(rain[m] / len(years[m]))}
            for m in range(1, 13)}


def price_levels(countries):
    out = {}
    for ind in ("PA.NUS.PPP", "PA.NUS.FCRF"):
        d = get_json(f"https://api.worldbank.org/v2/country/{';'.join(countries)}/indicator/{ind}",
                     {"format": "json", "mrnev": 1, "per_page": 100})
        for x in d[1]:
            out.setdefault(x["countryiso3code"], {})[ind] = (x["value"], x["date"])
    levels = {c: v["PA.NUS.PPP"][0] / v["PA.NUS.FCRF"][0] for c, v in out.items()
              if "PA.NUS.PPP" in v and "PA.NUS.FCRF" in v and v["PA.NUS.PPP"][0] and v["PA.NUS.FCRF"][0]}
    years = {c: f"{v['PA.NUS.PPP'][1]}/{v['PA.NUS.FCRF'][1]}" for c, v in out.items()}
    return levels, years


def main():
    countries = sorted({c for *_, c in DESTINATIONS.values()})
    levels, years = price_levels(countries)
    tn = levels["TUN"]
    facts = {"sources": {"climat": f"Open-Meteo, archives {YEARS[0][:4]}-{YEARS[1][:4]} (moyennes mensuelles)",
                         "prix": "Banque mondiale : PA.NUS.PPP / PA.NUS.FCRF, rapporté à la Tunisie"},
             "destinations": {}}
    for name, (lat, lon, c) in DESTINATIONS.items():
        facts["destinations"][name] = {"country": c, "climate": climate(lat, lon),
                                       "price_vs_tunisia": round(levels[c] / tn, 2) if c in levels else None,
                                       "price_year": years.get(c)}
        print(name, "ok", facts["destinations"][name]["price_vs_tunisia"], flush=True)
        time.sleep(1)
    OUT.write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(facts["destinations"]), "destinations ->", OUT)


if __name__ == "__main__":
    main()
