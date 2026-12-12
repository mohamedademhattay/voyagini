"""Assistant de la carte des hôtels : règles, validation des réponses du LLM, repli hors-ligne. Sans réseau."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hotel_assistant import apply_filters, ask, candidates, parse_llm, rule_filters  # noqa: E402
from src.llm import LLMError  # noqa: E402

HOTELS = pd.DataFrame([
    {"name": "Djerba Palace", "lat": 33.87, "lon": 10.86, "stars": 4, "city": "Djerba", "address": "Houmt Souk",
     "website": "https://x.tn", "phone": "", "osm_id": "node/1"},
    {"name": "Djerba Mini", "lat": 33.80, "lon": 10.99, "stars": None, "city": "Djerba", "address": "",
     "website": "", "phone": "", "osm_id": "node/2"},
    {"name": "Sousse Plaza", "lat": 35.83, "lon": 10.64, "stars": 5, "city": "Sousse", "address": "",
     "website": "", "phone": "+216", "osm_id": "node/3"},
])


class FakeLLM:
    is_configured, kind, label = True, "openai", "faux LLM"

    def __init__(self, reply):
        self.reply, self.prompt = reply, None

    def chat(self, messages, **kw):
        self.prompt = messages[0]["content"]
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_rule_filters_multilingual():
    assert rule_filters("un 4 étoiles à Djerba avec un site web") == {"cities": ["Djerba"], "min_stars": 4,
                                                                       "website": True, "near_sea": False}
    assert rule_filters("un hôtel près de la plage à Sousse")["near_sea"]
    assert rule_filters("أوتيل قريب من البحر")["near_sea"]
    assert rule_filters("نحب أوتيل في الحمامات")["cities"] == ["Hammamet"]
    assert rule_filters("hotel fi Sidi Bou Said")["cities"] == ["Sidi Bou Said"]
    assert rule_filters("luxury hotel")["min_stars"] == 5


def test_filters_and_candidates_distance():
    v = apply_filters(HOTELS, ["Djerba"], 4, True)
    assert list(v["name"]) == ["Djerba Palace"]
    c = candidates(apply_filters(HOTELS, ["Djerba"]))
    assert c.iloc[0]["name"] == "Djerba Palace" and c.iloc[0]["dist_km"] < 5  # étoilés d'abord, distance calculée


def test_llm_invented_hotels_and_cities_are_rejected():
    c = candidates(HOTELS)
    p = parse_llm(json.dumps({"answer": "ok", "recommended": ["Djerba Palace", "Hôtel Imaginaire"],
                              "filters": {"cities": ["Djerba", "Atlantis"], "min_stars": 9}}), c, ["Djerba", "Sousse"])
    assert p["recommended"] == ["Djerba Palace"] and p["rejected"] == ["Hôtel Imaginaire"]
    assert p["llm_filters"] == {"cities": ["Djerba"], "min_stars": 5}


def test_ask_with_llm_and_prompt_rules():
    llm = FakeLLM(json.dumps({"answer": "Je vous conseille Djerba Palace.", "recommended": ["Djerba Palace"],
                              "filters": {"cities": [], "min_stars": 0}}))
    r = ask("un hôtel à Djerba", HOTELS, llm=llm)
    assert r["recommended"] == ["node/1"] and r["filters"]["cities"] == ["Djerba"] and r["mode"] == "faux LLM"
    assert "Sousse Plaza" not in llm.prompt  # seuls les candidats de la ville demandée sont envoyés
    assert "N'affirme JAMAIS" in llm.prompt and "prix" in llm.prompt


def test_ask_falls_back_without_llm_or_on_error():
    r = ask("hotel fi Sousse", HOTELS, lang="tn_lat", llm=FakeLLM(LLMError("HTTP 429")))
    assert r["mode"] == "règles (hors-ligne)" and "429" in r["error"]
    assert r["recommended"] == ["node/3"] and "Sousse Plaza" in r["answer"] and "prix" in r["answer"]


def test_near_sea_filter_uses_computed_distance():
    df = HOTELS.assign(coast_km=[0.2, 5.0, 0.4])
    v = apply_filters(df, near_sea=True)
    assert set(v["name"]) == {"Djerba Palace", "Sousse Plaza"}
    r = ask("un hôtel près de la mer à Djerba", df)
    assert r["filters"]["near_sea"] and r["recommended"] == ["node/1"]
    assert "0.2 km de la mer" in candidates(df).pipe(lambda c: __import__("src.hotel_assistant", fromlist=["x"]).table(c))
