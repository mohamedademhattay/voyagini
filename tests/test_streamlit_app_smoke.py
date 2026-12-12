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
pytestmark = pytest.mark.skipif(not (MODELS_DIR / "v2" / "selection.json").exists(),
                                reason="modèles v2 non entraînés")


class SessionState(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def make_fake_st(query="", clicked=(), session=None, typed=None):
    typed = typed or {}
    st = MagicMock(name="st")
    st.session_state = session if session is not None else SessionState()
    st.cache_resource = lambda f: f
    st.selectbox.side_effect = lambda label, options, index=0, **k: list(options)[index]
    st.radio.side_effect = lambda label, options, **k: list(options)[0]
    st.text_input.side_effect = lambda label, value="", **k: typed.get(label, value)
    # barre de chat épinglée en bas + choix du mode (✨ réponse IA par défaut, 🔎 analyse si "cliqué")
    st.chat_input.side_effect = lambda *a, **k: query or None
    st.segmented_control.side_effect = lambda *a, **k: "analyse" if "🔎 Analyser" in clicked else "ia"
    st.multiselect.side_effect = lambda *a, **k: []
    st.slider.side_effect = lambda label, lo, hi, value=0, **k: st.session_state.get(k.get("key"), value)
    st.number_input.side_effect = lambda label, value=0.0, **k: value
    st.checkbox.return_value = False
    st.button.side_effect = lambda label, **k: label in clicked
    st.form_submit_button.side_effect = lambda label, **k: label in clicked
    st.columns.side_effect = lambda spec, **k: [st] * (spec if isinstance(spec, int) else len(spec))
    st.tabs.side_effect = lambda names: [MagicMock() for _ in names]
    st.write_stream.side_effect = lambda gen: "".join(gen)
    # interrupteurs et imports : valeurs neutres (sinon le test déplacerait les vrais documents de la base)
    st.toggle.side_effect = lambda label, value=False, **k: value
    st.file_uploader.return_value = None
    st.audio_input.return_value = None
    st.sidebar = st
    return st


def no_network(self, url, params, headers=None):
    raise OSError("pas de réseau pendant les tests")


def run_app(monkeypatch, st, get_json=no_network):
    from src.integrations.base import BaseConnector
    monkeypatch.setattr(BaseConnector, "_get_json", get_json)
    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setitem(sys.modules, "pydeck", MagicMock(name="pydeck"))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    import src.llm
    import src.logging_setup
    monkeypatch.setattr(src.llm, "load_env", lambda *a, **k: None)  # ignorer le vrai .env (clés personnelles)
    monkeypatch.setattr(src.logging_setup, "setup_logging", lambda: None)  # ne pas écrire dans le vrai journal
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
    ("Explique-moi la photosynthèse.", "Voyagini, spécialisé", "hors sujet : réponse générique")])
def test_button_voyagini_offline(monkeypatch, fake_hotels, query, expected, mode):
    st = make_fake_st(query, clicked={"✨ Voyagini répond"})
    run_app(monkeypatch, st)
    ai = st.session_state["messages"][-1]
    assert ai["type"] == "ai" and ai["mode"] == mode and expected in ai["content"]
    run_app(monkeypatch, make_fake_st(session=st.session_state))  # 2e passage : affichage de l'historique


def test_suggestion_and_destination_buttons(monkeypatch, fake_hotels):
    q = "Je veux voyager en Turquie en août avec un budget de 1 500 €."
    st = make_fake_st(clicked={"🇹🇷 " + q})
    run_app(monkeypatch, st)
    assert st.session_state["messages"][0]["content"] == q
    assert st.session_state["dialogue"].slots["budget"] == "1 500 €"
    st2 = make_fake_st(clicked={"✨ Demander à Voyagini"}, session=SessionState())
    run_app(monkeypatch, st2)
    assert st2.session_state["messages"][0]["content"].startswith("Que faire à ")


def test_tools_without_api_keys(monkeypatch, fake_hotels):
    """Sans clé : change par Frankfurter, météo par Open-Meteo (réponses simulées, pas de réseau)."""
    monkeypatch.delenv("EXCHANGERATE_API_KEY", raising=False)
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    calls = []

    def fake_get_json(self, url, params, headers=None):
        calls.append(url)
        if "frankfurter" in url:
            return {"date": "2026-12-10", "base": "EUR", "quote": "TND", "rate": 3.35}
        return {"current": {"temperature_2m": 21.4, "relative_humidity_2m": 60, "weather_code": 2}}

    st = make_fake_st(clicked={"Convertir", "Voir la météo"})
    run_app(monkeypatch, st, fake_get_json)
    assert calls == ["https://api.frankfurter.dev/v2/rate/eur/tnd", "https://api.open-meteo.com/v1/forecast"]
    successes = " ".join(str(c.args[0]) for c in st.success.call_args_list)
    assert "335.00 TND" in successes and "Frankfurter" in successes
    assert ("21 °C", "partiellement nuageux") in [c.args[1:] for c in st.metric.call_args_list]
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
    def fake_get_json(self, url, params, headers=None):
        if "frankfurter" in url:
            return {"date": "2026-12-10", "base": "EUR", "quote": "TND", "rate": 3.35}
        if "open-meteo" in url:
            return {"current": {"temperature_2m": 20.0, "relative_humidity_2m": 50, "weather_code": 0},
                    "daily": {"time": [], "temperature_2m_max": [], "temperature_2m_min": [], "weather_code": []}}
        raise OSError("pas de réseau pendant les tests")
    st = make_fake_st(clicked={"▶️ Générer les 30 réponses de Voyagini"})
    run_app(monkeypatch, st, fake_get_json)
    runs = st.session_state["eval_runs"]
    assert len(runs) == 30 and all(r["response"] for r in runs)
    assert {r["type"] for r in runs} == {"voyage", "hors voyage", "ambiguë"}
    run_app(monkeypatch, make_fake_st(session=st.session_state))  # 2e passage : affichage + grille de notes


def test_hotel_map_assistant_offline(monkeypatch, fake_hotels):
    """Onglet carte : une question -> filtres appliqués + hôtel recommandé (sans LLM : réponse par règles)."""
    st = make_fake_st(clicked={"✨ Demander"}, typed={"Votre question sur les hôtels": "un 4 étoiles à Djerba"})
    st.rerun.side_effect = lambda: None
    run_app(monkeypatch, st)
    ai = st.session_state["hotel_ai"]
    assert ai["filters"]["cities"] == ["Djerba"] and ai["filters"]["min_stars"] == 4
    assert st.session_state["map_cities"] == ["Djerba"] and st.session_state["map_stars"] == 4
    assert ai["recommended"] == ["node/1"] and "Hôtel Test Djerba" in ai["answer"]
    run_app(monkeypatch, make_fake_st(session=st.session_state))  # 2e passage : carte filtrée + hôtel entouré
