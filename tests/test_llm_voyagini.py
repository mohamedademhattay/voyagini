"""Tests du client LLM et de Voyagini avec un FAUX serveur HTTP local
(imite les API compatibles OpenAI — Groq, Gemini, OpenAI, Ollama — et l'API Anthropic).
Ces tests vérifient le vrai code réseau et le contenu du prompt, mais PAS la qualité d'un vrai LLM."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.config import MODELS_DIR
from src.llm import LLMClient, LLMError


class FakeLLM(BaseHTTPRequestHandler):
    last_request = {}
    fail = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLLM.last_request = {"path": self.path, "body": body, "headers": dict(self.headers)}
        if FakeLLM.fail:
            self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"invalid key"}'); return
        if self.path.endswith("/messages"):
            out = {"content": [{"type": "text", "text": "Réponse Claude simulée"}]}
        else:
            out = {"choices": [{"message": {"role": "assistant", "content": "Réponse simulée : Djerba est belle en décembre."}}]}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_call(server):
    FakeLLM.fail = False
    c = LLMClient("groq", api_key="test-key", base_url=server)
    assert c.chat([{"role": "user", "content": "salut"}]).startswith("Réponse simulée")
    req = FakeLLM.last_request
    assert req["path"] == "/v1/chat/completions" and req["headers"]["Authorization"] == "Bearer test-key"
    assert req["body"]["model"] == "openai/gpt-oss-120b"


def test_anthropic_call(server):
    FakeLLM.fail = False
    c = LLMClient("anthropic", api_key="k", base_url=server)
    assert c.chat([{"role": "system", "content": "S"}, {"role": "user", "content": "u"}]) == "Réponse Claude simulée"
    req = FakeLLM.last_request
    assert req["path"] == "/v1/messages" and req["body"]["system"] == "S" and req["headers"]["X-Api-Key"] == "k"


def test_http_error_raises(server):
    FakeLLM.fail = True
    with pytest.raises(LLMError, match="HTTP 401"):
        LLMClient("openai", api_key="bad", base_url=server).chat([{"role": "user", "content": "x"}])
    FakeLLM.fail = False


def test_not_configured():
    assert not LLMClient("none").is_configured
    assert LLMClient("ollama").is_configured  # local : pas de clé


@pytest.fixture(scope="module")
def pipe():
    if not (MODELS_DIR / "classifier" / "mlp_numpy.joblib").exists():
        pytest.skip("modèles non entraînés")
    from src.pipeline import TravelAgentPipeline
    return TravelAgentPipeline.load()


def test_voyagini_uses_llm_with_nlp_context(server, pipe):
    from src.responder import Voyagini
    FakeLLM.fail = False
    bot = Voyagini(pipe, LLMClient("groq", api_key="k", base_url=server))
    hist = [{"role": "user", "content": "3aslema"}, {"role": "assistant", "content": "Ahla bik!"}]
    r = bot.respond("Nheb nemchi l Djerba fi décembre.", hist)
    assert r["text"].startswith("Réponse simulée") and r["error"] is None
    msgs = FakeLLM.last_request["body"]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    system = msgs[0]["content"]
    assert "arabizi" in system and "Djerba (LOC)" in system and "décembre (DATE)" in system
    assert "N'invente JAMAIS" in system


def test_voyagini_falls_back_when_llm_fails(server, pipe):
    from src.responder import Voyagini
    FakeLLM.fail = True
    r = Voyagini(pipe, LLMClient("groq", api_key="bad", base_url=server)).respond("Find me a hotel in Paris next week.")
    FakeLLM.fail = False
    assert r["mode"] == "hors-ligne (erreur LLM)" and "HTTP 401" in r["error"] and "Paris" in r["text"]


def test_voyagini_offline_languages(pipe):
    from src.responder import Voyagini
    bot = Voyagini(pipe)
    assert "Fhemt talbek" in bot.respond("Nheb nemchi l Djerba fi décembre.")["text"]
    assert "فهمت طلبك" in bot.respond("نحب نمشي لجربة في ديسمبر.")["text"]
    assert "Voyagini, spécialisé" in bot.respond("Explique-moi la photosynthèse.")["text"]


def test_live_weather_data_injected(monkeypatch, pipe):
    """Avec une clé météo, la réponse API (simulée ici) est injectée dans la réponse."""
    from src.integrations.base import ConnectorResult
    from src.responder import Voyagini
    fake = ConnectorResult("ok", "OpenWeatherMap", {"city": "Sousse", "temperature_c": 21.4,
                                                    "description": "ciel dégagé", "humidity": 60})
    monkeypatch.setattr(pipe.router, "execute", lambda plan: fake)
    r = Voyagini(pipe).respond("Kifech el meteo taw fi Sousse?")
    assert "21 °C" in r["text"] and "Sousse" in r["live"]


def test_list_models_filters_non_chat_models(monkeypatch):
    """La liste des modèles vient de l'API (GET /models) : on garde seulement les modèles de chat."""
    client = LLMClient("groq", api_key="cle-de-test")
    seen = {}

    def fake_post(url, payload, headers):
        seen.update(url=url, payload=payload, headers=headers)
        return {"data": [{"id": "llama-3.1-8b-instant"}, {"id": "whisper-large-v3"},
                         {"id": "meta-llama/llama-guard-4-12b"}, {"id": "openai/gpt-oss-120b"}]}

    monkeypatch.setattr(client, "_post", fake_post)
    assert client.list_models() == ["llama-3.1-8b-instant", "openai/gpt-oss-120b"]
    assert seen["url"].endswith("/models") and seen["payload"] is None  # GET, pas POST
    assert seen["headers"]["Authorization"] == "Bearer cle-de-test"


def test_load_env_strips_inline_comments(monkeypatch, tmp_path):
    """« CLE=valeur   # note » : le commentaire ne doit pas faire partie de la valeur."""
    from src.llm import load_env
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=gsk_abc   # gratuit : https://console.groq.com/keys\n"
                   "GEMINI_API_KEY=            # vide\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    load_env(env)
    import os
    assert os.environ["GROQ_API_KEY"] == "gsk_abc"
    assert "GEMINI_API_KEY" not in os.environ


def test_conversation_memory_reuses_previous_city(pipe):
    """« Et un hôtel là-bas ? » : le lieu cité dans un message précédent est repris (sans LLM, sans réseau)."""
    import pandas as pd
    from src.responder import Voyagini
    hotels = pd.DataFrame([{"name": "Hôtel Test Djerba", "lat": 33.87, "lon": 10.86, "stars": 4, "city": "Djerba",
                            "address": "", "website": "", "phone": "", "osm_id": "node/1"}])
    history = [{"role": "user", "content": "Nheb nemchi l Djerba fi décembre."},
               {"role": "assistant", "content": "D'accord !"}]
    r = Voyagini(pipe, hotels=hotels).respond("Et quel hôtel tu me conseilles là-bas ?", history)
    assert r["analysis"]["context_entities"][0]["text"] == "Djerba"
    assert r["analysis"]["routing"]["params"]["city"] == "Djerba"
    assert "Hôtel Test Djerba" in r["text"]
    # sans historique : aucun lieu inventé
    r = Voyagini(pipe, hotels=hotels).respond("Et quel hôtel tu me conseilles là-bas ?")
    assert r["analysis"]["context_entities"] == []


def test_off_topic_never_reaches_the_llm(server, pipe):
    """Hors voyage : refus prédéfini dans la langue de l'utilisateur, le LLM n'est jamais appelé."""
    from src.responder import Voyagini
    bot = Voyagini(pipe, LLMClient("groq", api_key="cle-de-test", base_url=server))
    FakeLLM.last_request = {}
    r = bot.respond("Explique-moi la photosynthèse.")
    assert FakeLLM.last_request == {}                      # aucun appel au (faux) serveur LLM
    assert r["mode"] == "filtre : hors voyage" and "Voyagini, spécialisé" in r["text"]
    r = bot.respond("Write me a poem about love.")
    assert FakeLLM.last_request == {} and "travel assistant" in r["text"]
    bot.respond("Find me a hotel in Paris next week.")     # une vraie demande de voyage, elle, va au LLM
    assert FakeLLM.last_request["path"].endswith("/chat/completions")


def test_conversation_memory_ignored_for_currency(monkeypatch, pipe):
    """Un taux de change ne dépend pas d'une ville : la mémoire ne reprend pas le lieu précédent."""
    from src.integrations.base import ConnectorResult
    from src.responder import Voyagini
    monkeypatch.setattr(pipe.router, "execute", lambda plan: ConnectorResult(
        "ok", "ExchangeRate-API", {"base": "EUR", "target": "TND", "rate": 3.35}))
    history = [{"role": "user", "content": "Kifech el meteo taw fi Sousse?"}, {"role": "assistant", "content": "…"}]
    r = Voyagini(pipe).respond("Convertis 100 euros en dinars tunisiens.", history)
    assert r["analysis"]["context_entities"] == [] and "Sousse" not in r["text"]


def test_backup_llm_used_when_primary_fails(server, pipe):
    """Groq + Gemini : si le principal échoue (ici une adresse injoignable), le secours répond."""
    from src.responder import Voyagini
    primary = LLMClient("gemini", api_key="k", base_url="http://127.0.0.1:9/v1", timeout=2)
    backup = LLMClient("groq", api_key="k", base_url=server)
    r = Voyagini(pipe, primary, fallbacks=[backup]).respond("Find me a hotel in Paris next week.")
    assert r["mode"].endswith("(secours)") and "Groq" in r["mode"]
    assert r["text"].startswith("Réponse simulée") and "Gemini" in r["error"]


def test_model_for_each_provider(monkeypatch):
    """Chaque fournisseur garde son modèle : GEMINI_MODEL / GROQ_MODEL, LLM_MODEL seulement pour LLM_PROVIDER."""
    from src.llm import PRESETS, backup_providers, model_for
    for k in ("GROQ_MODEL", "GEMINI_MODEL", "LLM_MODEL", "LLM_PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-x")
    monkeypatch.setenv("GROQ_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    assert model_for("gemini") == "gemini-x"
    assert model_for("groq") == PRESETS["groq"]["model"]          # LLM_MODEL ne s'applique pas à Groq
    monkeypatch.setenv("GROQ_MODEL", "groq-y")
    assert model_for("groq") == "groq-y"
    assert backup_providers("gemini") == ["groq"] and backup_providers("groq") == ["gemini"]
