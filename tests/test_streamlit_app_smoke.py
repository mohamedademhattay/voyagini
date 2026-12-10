"""Exécute app/streamlit_app.py avec un faux module streamlit (et un faux pydeck), sans navigateur.
Vérifie la logique : barre de chat (modes Analyser / Voyagini répond), suggestions, destinations,
carte, feedback.
Le rendu visuel réel doit être vérifié avec  streamlit run app/streamlit_app.py ."""
import csv
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.config import MODELS_DIR

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
pytestmark = pytest.mark.skipif(not (MODELS_DIR / "classifier" / "mlp_numpy.joblib").exists(),
                                reason="modèles non entraînés")


class SessionState(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def make_fake_st(query="", clicked=(), session=None):
    st = MagicMock(name="st")
    st.session_state = session if session is not None else SessionState()
    st.cache_resource = lambda f: f
    st.selectbox.side_effect = lambda label, options, index=0, **k: list(options)[index]
    st.radio.side_effect = lambda label, options, **k: list(options)[0]
    st.text_input.side_effect = lambda label, value="", **k: value
    # barre de chat épinglée en bas + choix du mode (✨ réponse IA par défaut, 🔎 analyse si "cliqué")
    st.chat_input.side_effect = lambda *a, **k: query or None
    st.segmented_control.side_effect = lambda *a, **k: "analyse" if "🔎 Analyser" in clicked else "ia"
    st.multiselect.side_effect = lambda *a, **k: []
    st.slider.side_effect = lambda label, lo, hi, value, **k: value
    st.number_input.side_effect = lambda label, value=0.0, **k: value
    st.checkbox.return_value = False
    st.button.side_effect = lambda label, **k: label in clicked
    st.form_submit_button.side_effect = lambda label, **k: label in clicked
    st.columns.side_effect = lambda spec, **k: [st] * (spec if isinstance(spec, int) else len(spec))
    st.tabs.side_effect = lambda names: [MagicMock() for _ in names]
    st.sidebar = st
    return st


def run_app(monkeypatch, st):
    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setitem(sys.modules, "pydeck", MagicMock(name="pydeck"))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    import src.llm
    monkeypatch.setattr(src.llm, "load_env", lambda *a, **k: None)  # ignorer le vrai .env (clés personnelles)
    runpy.run_path(str(APP), run_name="__main__")
    st.error.assert_not_called()


@pytest.fixture()
def fake_hotels(monkeypatch, tmp_path):
    from src import hotels as H
    path = tmp_path / "hotels.json"
    path.write_text(json.dumps({"fetched_at": "2026-12-08 22:00", "source": "test", "hotels": [
        {"name": "Hôtel Test Djerba", "lat": 33.87, "lon": 10.86, "stars": 4, "city": "Djerba",
         "address": "", "website": "", "phone": "", "osm_id": "node/1"},
        {"name": "Hôtel Test Sousse", "lat": 35.83, "lon": 10.64, "stars": None, "city": "Sousse",
         "address": "", "website": "", "phone": "", "osm_id": "node/2"}]}), encoding="utf-8")
    monkeypatch.setattr(H, "HOTELS_CACHE", path)


def test_first_screen_without_hotels(monkeypatch, tmp_path):
    from src import hotels as H
    monkeypatch.setattr(H, "HOTELS_CACHE", tmp_path / "absent.json")
    run_app(monkeypatch, make_fake_st())


def test_button_analyse(monkeypatch, fake_hotels):
    st = make_fake_st("Nheb nemchi l Djerba fi décembre.", clicked={"🔎 Analyser"})
    run_app(monkeypatch, st)
    msgs = st.session_state["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["analysis"]["status"] == "voyage"


@pytest.mark.parametrize("query,expected,mode", [
    ("Je cherche un hôtel à Djerba en juillet.", "Hôtel Test Djerba", "hors-ligne"),
    ("Explique-moi la photosynthèse.", "Voyagini, spécialisé", "filtre : hors voyage")])
def test_button_voyagini_offline(monkeypatch, fake_hotels, query, expected, mode):
    st = make_fake_st(query, clicked={"✨ Voyagini répond"})
    run_app(monkeypatch, st)
    ai = st.session_state["messages"][-1]
    assert ai["type"] == "ai" and ai["mode"] == mode and expected in ai["content"]
    run_app(monkeypatch, make_fake_st(session=st.session_state))  # 2e passage : affichage de l'historique


def test_suggestion_and_destination_buttons(monkeypatch, fake_hotels):
    st = make_fake_st(clicked={"🏨 Je cherche un hôtel à Djerba en juillet."})
    run_app(monkeypatch, st)
    assert st.session_state["messages"][0]["content"] == "Je cherche un hôtel à Djerba en juillet."
    st2 = make_fake_st(clicked={"✨ Demander à Voyagini"}, session=SessionState())
    run_app(monkeypatch, st2)
    assert st2.session_state["messages"][0]["content"].startswith("Que faire à ")


def test_tools_without_api_keys(monkeypatch, fake_hotels):
    """Sans clé : change par l'accès libre ExchangeRate-API, météo par Open-Meteo (réponses simulées, pas de réseau)."""
    from src.integrations.base import BaseConnector
    monkeypatch.delenv("EXCHANGERATE_API_KEY", raising=False)
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    calls = []

    def fake_get_json(self, url, params):
        calls.append(url)
        if "er-api" in url:
            return {"result": "success", "base_code": "EUR", "rates": {"TND": 3.35},
                    "time_last_update_utc": "Tue, 08 Dec 2026 00:02:31 +0000"}
        return {"current": {"temperature_2m": 21.4, "relative_humidity_2m": 60, "weather_code": 2}}

    monkeypatch.setattr(BaseConnector, "_get_json", fake_get_json)
    st = make_fake_st(clicked={"Convertir", "Voir la météo"})
    run_app(monkeypatch, st)
    assert calls == ["https://open.er-api.com/v6/latest/EUR", "https://api.open-meteo.com/v1/forecast"]
    successes = " ".join(str(c.args[0]) for c in st.success.call_args_list)
    assert "335.00 TND" in successes and "Exchange Rate API" in successes
    assert st.metric.call_args.args[1:] == ("21 °C", "partiellement nuageux")
    st.warning.assert_not_called()


def test_feedback_button_writes_csv(monkeypatch, fake_hotels, tmp_path):
    import src.config
    monkeypatch.setattr(src.config, "FEEDBACK_DIR", tmp_path)
    st = make_fake_st("Find me a hotel in Paris next week.", clicked={"✨ Voyagini répond"})
    run_app(monkeypatch, st)
    run_app(monkeypatch, make_fake_st(clicked={"👍"}, session=st.session_state))
    with open(tmp_path / "feedback.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["feedback"] == "like" and rows[0]["category"] == "accommodation"


def test_human_evaluation_tab(monkeypatch, fake_hotels):
    """Onglet Évaluation : génère les 30 réponses (API simulées, pas de réseau) puis les affiche avec la grille 1–5."""
    from src.integrations.base import BaseConnector
    monkeypatch.setattr(BaseConnector, "_get_json", lambda self, url, params: (
        {"result": "success", "base_code": "EUR", "rates": {"TND": 3.35}} if "er-api" in url
        else {"current": {"temperature_2m": 20.0, "relative_humidity_2m": 50, "weather_code": 0}}))
    st = make_fake_st(clicked={"▶️ Générer les 30 réponses de Voyagini"})
    run_app(monkeypatch, st)
    runs = st.session_state["eval_runs"]
    assert len(runs) == 30 and all(r["response"] for r in runs)
    assert {r["type"] for r in runs} == {"voyage", "hors voyage", "ambiguë"}
    run_app(monkeypatch, make_fake_st(session=st.session_state))  # 2e passage : affichage + grille de notes
