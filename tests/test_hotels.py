"""Hôtels OpenStreetMap : analyse d'une réponse Overpass (faux serveur local), cache, rattachement aux villes."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src import hotels as H
from src.destinations import city_from_text

FAKE_OVERPASS = {"elements": [
    {"type": "node", "id": 1, "lat": 33.87, "lon": 10.86, "tags": {"tourism": "hotel", "name": "Hôtel Test Djerba", "stars": "4"}},
    {"type": "way", "id": 2, "center": {"lat": 35.83, "lon": 10.64}, "tags": {"tourism": "hotel", "name:fr": "Hôtel Test Sousse",
                                                                             "website": "https://example.org"}},
    {"type": "node", "id": 3, "lat": 31.0, "lon": 9.5, "tags": {"tourism": "hotel", "name": "Hôtel du désert"}},
    {"type": "node", "id": 4, "lat": 36.8, "lon": 10.18, "tags": {"tourism": "hotel"}},  # sans nom -> ignoré
]}


class FakeOverpass(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps(FAKE_OVERPASS).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def overpass():
    srv = HTTPServer(("127.0.0.1", 0), FakeOverpass)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/api/interpreter"
    srv.shutdown()


def test_parse_and_nearest_city():
    df = H.parse_overpass(FAKE_OVERPASS)
    assert list(df["name"]) == ["Hôtel Test Djerba", "Hôtel Test Sousse", "Hôtel du désert"]
    assert list(df["city"]) == ["Djerba", "Sousse", "Autre"]
    assert df.loc[0, "stars"] == 4 and df.loc[1, "website"] == "https://example.org"


def test_refresh_writes_cache_and_load(overpass, tmp_path):
    path = tmp_path / "hotels.json"
    H.refresh(url=overpass, path=path)
    df, date = H.load(path)
    assert len(df) == 3 and date and "OpenStreetMap" in path.read_text(encoding="utf-8")
    assert list(H.in_city(df, "Djerba")["name"]) == ["Hôtel Test Djerba"]


def test_load_without_cache(tmp_path):
    df, date = H.load(tmp_path / "absent.json")
    assert df.empty and date is None


def test_city_aliases():
    assert city_from_text("جربة") == city_from_text("Jerba") == city_from_text("DJERBA") == "Djerba"
    assert city_from_text("Atlantis") is None


def test_voyagini_injects_real_hotels(tmp_path, monkeypatch):
    from src.config import MODELS_DIR
    if not (MODELS_DIR / "v2" / "selection.json").exists():
        pytest.skip("modèles v2 non entraînés")
    from src.integrations.base import BaseConnector, ConnectorResult
    from src.pipeline import TravelAgentPipeline
    from src.responder import Voyagini
    monkeypatch.setattr(BaseConnector, "call", lambda self, **kw: ConnectorResult("error", self.name))  # pas de réseau
    r = Voyagini(TravelAgentPipeline.load(), hotels=H.parse_overpass(FAKE_OVERPASS)).respond(
        "Je cherche un hôtel à Djerba en juillet.")
    assert r["analysis"]["intent"]["category"] == "accommodation"
    assert "Hôtel Test Djerba (4★)" in r["live"] and "Hôtel Test Djerba" in r["text"]
