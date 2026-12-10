import numpy as np
import pytest
import scipy.sparse as sp

from src.classification import MASK, MLPFromScratch, softmax
from src.config import CATEGORIES, HIERARCHY, MODELS_DIR
from src.integrations.router import ResponseRouter
from src.pipeline import TravelAgentPipeline


def test_mlp_gradient_matches_numerical():
    m = MLPFromScratch(hidden=6, dropout=0.0, seed=0)
    m._init(10)
    for k in m.params:
        m.params[k] = m.params[k].astype(np.float64)
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.random((4, 10))); yc = rng.integers(0, 10, 4); ys = rng.integers(0, 23, 4)

    def loss():
        _, _, _, lc, ls = m._forward(X)
        return -np.log(softmax(lc)[np.arange(4), yc]).mean() - np.log(softmax(ls)[np.arange(4), ys]).mean()

    p = m.params
    z1, h, _, lc, ls = m._forward(X)
    dlc = softmax(lc); dlc[np.arange(4), yc] -= 1; dlc /= 4
    dls = softmax(ls); dls[np.arange(4), ys] -= 1; dls /= 4
    dz1 = (dlc @ p["Wc"].T + dls @ p["Ws"].T) * (z1 > 0)
    gW1 = np.asarray(X.T @ dz1)
    i, j = 3, 2
    old = p["W1"][i, j]; e = 1e-6
    p["W1"][i, j] = old + e; l1 = loss(); p["W1"][i, j] = old - e; l2 = loss(); p["W1"][i, j] = old
    assert abs((l1 - l2) / (2 * e) - gW1[i, j]) < 1e-6


def test_hierarchy_mask():
    for c, subs in HIERARCHY.items():
        assert MASK[CATEGORIES.index(c)].sum() == len(subs)


@pytest.fixture(scope="module")
def pipe():
    if not (MODELS_DIR / "classifier" / "mlp_numpy.joblib").exists():
        pytest.skip("modèles non entraînés")
    return TravelAgentPipeline.load()


def test_pipeline_brief_examples(pipe):
    expected_lang = {"Je veux aller à Djerba en décembre.": "fr", "Find me a hotel in Paris next week.": "en",
                     "نحب نمشي لجربة في ديسمبر.": "tn_ar", "Nheb nemchi l Djerba fi décembre.": "tn_lat"}
    for q, lang in expected_lang.items():
        r = pipe.analyze(q)
        assert r["language"]["label"] == lang
        assert r["status"] == "voyage"
        assert {e["label"] for e in r["entities"]} == {"LOC", "DATE"}
        assert r["classification"]["subcategory"] in HIERARCHY[r["classification"]["category"]]


def test_unknown_query_rejected(pipe):
    r = pipe.analyze("شكون ربح الماتش البارح؟")          # hors sujet : rejeté par le modèle
    assert r["status"] == "hors_voyage" and r["travel"]["score"] < 0.5
    r = pipe.analyze("xyzzy qwerty")                      # aucun mot connu : rejet « requête inconnue »
    assert r["status"] == "hors_voyage" and r["travel"]["unknown"]


def test_router_without_api_key(monkeypatch):
    """Sans clé, la météo passe par Open-Meteo (gratuit, sans clé) : le plan est prêt."""
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    router = ResponseRouter()
    plan = router.plan("weather", "weather_current", [{"text": "سوسة", "label": "LOC", "start": 0, "end": 4}])
    assert plan["params"]["city"] == "Sousse" and "sans clé" in plan["status"]


def test_open_meteo_parser_and_known_city(monkeypatch):
    """Open-Meteo : réponse simulée (pas de réseau), ville connue sans géocodage, codes WMO en français."""
    from src.integrations.weather import OpenWeatherMapConnector
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    urls = []

    def fake_get_json(self, url, params):
        urls.append(url)
        return {"current": {"temperature_2m": 21.4, "relative_humidity_2m": 60, "weather_code": 0},
                "daily": {"time": ["2026-12-09"], "weather_code": [61],
                          "temperature_2m_max": [18.0], "temperature_2m_min": [9.0]}}

    monkeypatch.setattr(OpenWeatherMapConnector, "_get_json", fake_get_json)
    r = OpenWeatherMapConnector().call(city="Sousse,TN", mode="current")
    assert r.status == "ok" and r.data["city"] == "Sousse" and r.data["description"] == "ciel dégagé"
    assert urls == [OpenWeatherMapConnector.OPEN_METEO_URL]          # Sousse est connue : pas de géocodage
    f = OpenWeatherMapConnector().call(city="Sousse", mode="forecast").data["forecast"][0]
    assert f == {"datetime": "2026-12-09", "temperature_c": 18.0, "temperature_min_c": 9.0, "description": "pluie faible"}


def test_weather_parser_on_sample_payload():
    from src.integrations.weather import OpenWeatherMapConnector
    sample = {"name": "Sousse", "main": {"temp": 21.5, "humidity": 60}, "weather": [{"description": "ciel dégagé"}]}
    assert OpenWeatherMapConnector.parse(sample)["temperature_c"] == 21.5


def test_filter_is_logreg_with_threshold(pipe):
    from sklearn.linear_model import LogisticRegression
    f = pipe.filter
    assert isinstance(f.clf, LogisticRegression) and f.threshold == 0.5
    r = f.predict_one("Find me a hotel in Paris next week.")
    assert r["is_travel"] == (r["score"] >= r["threshold"])


@pytest.mark.parametrize("query,expected", [
    ("nheb nemchi l hotel f soussa le 19 decembre", "voyage"),   # requête réelle rejetée par l'ancien filtre
    ("hotel pas cher a hammamet", "voyage"),
    ("Qui est le président de la France ?", "hors_voyage"),
    ("Explique-moi la photosynthèse.", "hors_voyage"),
])
def test_filter_decisions(pipe, query, expected):
    assert pipe.analyze(query)["status"] == expected
