"""Tests v2 : entités, dialogue, API (réponses simulées), RAG, MLP, répondeur. Aucun appel à Internet."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import dialogue as D  # noqa: E402
from src.entities import RuleExtractor  # noqa: E402
from src.integrations.base import BaseConnector, ConnectorResult  # noqa: E402
from src.integrations.currency import ExchangeRateConnector  # noqa: E402
from src.integrations.places import GeoConnector  # noqa: E402
from src.integrations.travel_offers import find_flight_number  # noqa: E402
from src.responder import Voyagini, detect_currencies  # noqa: E402

RULES = RuleExtractor()


def ents(text):
    return {(e["label"], e["text"]) for e in RULES.predict(text)}


# ---------------------------------------------------------------- entités
@pytest.mark.parametrize("text,expected", [
    ("Je veux voyager en Turquie en août avec un budget de 1 500 €",
     {("LOC", "Turquie"), ("DATE", "août"), ("BUDGET", "1 500 €")}),
    ("Réservez pour 2 adultes et 1 enfant, 7 nuits à Djerba",
     {("TRAVELERS", "2 adultes et 1 enfant"), ("DURATION", "7 nuits"), ("LOC", "Djerba")}),
    ("I have 2000 dollars for 10 days", {("BUDGET", "2000 dollars"), ("DURATION", "10 days")}),
    ("احجز لي تذكرة إلى القاهرة يوم الجمعة", {("LOC", "القاهرة"), ("DATE", "يوم الجمعة")}),
    ("3000 dt yekfiw l Turkia?", {("BUDGET", "3000 dt"), ("LOC", "Turkia")}),
])
def test_rule_entities(text, expected):
    assert expected <= ents(text)


def test_entity_offsets_are_exact():
    t = "Un séjour pour 4 personnes à Rome, budget 900 euros"
    for e in RULES.predict(t):
        assert t[e["start"]:e["end"]] == e["text"]


# ---------------------------------------------------------------- dialogue
def test_slots_origin_destination_and_memory():
    s = D.DialogueState()
    t = "Un vol de Tunis à Paris le 3 mars"
    D.update_slots(s, t, RULES.predict(t), "flight_search")
    assert s.slots["origin"] == "Tunis" and s.slots["destination"] == "Paris" and s.slots["date"] == "3 mars"
    t2 = "pour 2 adultes"
    D.update_slots(s, t2, RULES.predict(t2), "flight_booking")
    assert s.slots["destination"] == "Paris" and s.slots["travelers"] == "2 adultes"  # mémoire conservée
    assert D.missing_slot(s, "flight_booking") is None


def test_one_question_and_no_repeat():
    s = D.DialogueState()
    assert D.missing_slot(s, "package_tour") == "destination"
    s.asked.add("destination")
    assert D.missing_slot(s, "package_tour") == "date"
    q = D.question("budget", "tn_lat", s)
    assert q in D.QUESTIONS["budget"]["tn_lat"]


# ---------------------------------------------------------------- API (réponses simulées)
def test_currency_detection():
    assert detect_currencies("Convertis 250 euros en dinars") == ("EUR", "TND", 250.0)
    assert detect_currencies("How many dinars for 1 200 dollars?")[:2] == ("USD", "TND")
    assert detect_currencies("taux du dollar en livres")[:2] == ("USD", "GBP")


def test_frankfurter_parse():
    d = ExchangeRateConnector.parse_frankfurter({"date": "2026-12-10", "base": "EUR", "quote": "TND", "rate": 3.34},
                                                amount=100)
    assert d == {"base": "EUR", "target": "TND", "rate": 3.34, "updated": "2026-12-10", "converted": 334.0}


def test_flight_number():
    assert find_flight_number("Mon vol TU712 a du retard ?") == ("TU", "712")
    assert find_flight_number("je pars le 12 juillet") is None


def test_geo_ignores_non_places(monkeypatch):
    payload = [{"category": "amenity", "name": "Cappadoce (restaurant)", "lat": "48.9", "lon": "2.3"},
               {"category": "boundary", "name": "Cappadoce", "lat": "38.6", "lon": "34.8", "addresstype": "region",
                "display_name": "Cappadoce, Turquie", "address": {"country": "Turquie"}}]
    monkeypatch.setattr(GeoConnector, "_get_json", lambda self, url, params, headers=None: payload)
    r = GeoConnector().call(query="Cappadoce")
    assert r.status == "ok" and r.data["country"] == "Turquie"


def test_api_key_never_in_error_message(monkeypatch):
    class Fake(BaseConnector):
        name, env_key = "fake", "FAKE_KEY"

        def fetch(self, **kw):
            raise ValueError("https://x/v6/SECRET123/pair failed")
    monkeypatch.setenv("FAKE_KEY", "SECRET123")
    r = Fake().call()
    assert r.status == "error" and "SECRET123" not in r.message


# ---------------------------------------------------------------- RAG
def test_chunking_keeps_sections():
    from src.rag import chunk
    text = "# Titre\n\n## Voir\n\n" + "mot " * 130 + "\n\npara2\n\n## Manger\n\nCouscous."
    parts = chunk(text)
    assert {p[0] for p in parts} >= {"Voir", "Manger"}


# ---------------------------------------------------------------- MLP from scratch : gradient vérifié
def test_intent_mlp_gradient_matches_numerical():
    from src.intent_models import CAT_IDX, INT_IDX, IntentMLP
    m = IntentMLP(features=None, hidden=8, dropout=0.0, seed=0)
    m._init(5)
    X = np.random.default_rng(0).normal(size=(4, 5)).astype(np.float64)
    m.params = {k: v.astype(np.float64) for k, v in m.params.items()}
    yi = np.array([INT_IDX["greeting"], INT_IDX["flight_search"], INT_IDX["out_of_scope"], INT_IDX["visa_requirements"]])
    yc = np.array([CAT_IDX[c] for c in ("conversation", "transport", "out_of_scope", "documents")])
    _, g = m._grads(X, yc, yi)
    for k in ("W1", "Wi", "bc"):
        idx = tuple(0 for _ in m.params[k].shape)
        old = m.params[k][idx]
        m.params[k][idx] = old + 1e-5
        lp, _ = m._grads(X, yc, yi)
        m.params[k][idx] = old - 1e-5
        lm, _ = m._grads(X, yc, yi)
        m.params[k][idx] = old
        assert abs((lp - lm) / 2e-5 - g[k][idx]) < 1e-4


# ---------------------------------------------------------------- répondeur (pipeline et LLM simulés)
class FakePipe:
    """Pipeline minimal : intention fixée par un dictionnaire, vraies règles d'entités."""
    def __init__(self, intents):
        from src.integrations.router import ResponseRouter
        self.intents, self.router, self.ner = intents, ResponseRouter(), RULES

    def analyze(self, text):
        intent, conf, *top = self.intents.get(text, ("out_of_scope", 0.9))
        from src.config import INTENT_TO_CAT
        top3 = top[0] if top else [(intent, conf)]
        return {"query": text, "language": {"label": "fr", "confidence": 1.0, "name": "Français"},
                "intent": {"intent": intent, "category": INTENT_TO_CAT[intent], "confidence": conf, "top3": top3},
                "entities": RULES.predict(text), "status": "voyage", "timings_ms": {}}


@pytest.fixture
def no_network(monkeypatch, tmp_path):
    monkeypatch.setattr(BaseConnector, "call", lambda self, **kw: ConnectorResult("error", self.name, message="hors ligne"))
    monkeypatch.setattr(D, "FEEDBACK_DIR", tmp_path)
    return tmp_path


def test_greeting_and_out_of_scope_without_llm(no_network):
    bot = Voyagini(FakePipe({"Bonjour": ("greeting", 0.99)}))
    assert "Voyagini" in bot.respond("Bonjour")["text"] or "Bonjour" in bot.respond("Bonjour")["text"]
    assert "voyage" in bot.respond("Comment faire une tarte ?")["text"]


def test_missing_slot_question_and_memory(no_network):
    bot = Voyagini(FakePipe({"Je veux un voyage organisé en Turquie": ("package_tour", 0.9),
                             "et en septembre ?": ("weather_forecast", 0.3)}))
    s = D.DialogueState()
    r = bot.respond("Je veux un voyage organisé en Turquie", state=s)
    assert r["question"] in D.QUESTIONS["date"]["fr"]  # destination connue : on demande la date
    assert "prix" in r["text"]  # jamais de prix inventé : on le dit
    r2 = bot.respond("et en septembre ?", state=s)
    assert r2["analysis"]["resolved_intent"] == "package_tour"  # message court et peu sûr : intention reprise
    assert s.slots["destination"] == "Turquie" and s.slots["date"] == "septembre"


def test_human_handoff_is_saved(no_network):
    bot = Voyagini(FakePipe({"Je veux parler à un conseiller": ("human_agent", 0.95)}))
    r = bot.respond("Je veux parler à un conseiller")
    assert r["handoff"] and (no_network / "handoff.jsonl").exists()


def test_llm_prompt_contains_rules_and_sources(no_network):
    class FakeLLM:
        is_configured, label = True, "fake"

        def __init__(self):
            self.messages = None

        def chat(self, messages):
            self.messages = messages
            return "ok"

    class FakeRetriever:
        meta = []

        def titles(self):
            return {"Tozeur"}

        def search(self, q, k=3, types=None, title=None):
            return [{"title": "Tozeur", "section": "Voir", "text": "La palmeraie.", "type": "wikivoyage",
                     "source": "Wikivoyage (fr)", "url": "https://fr.wikivoyage.org/wiki/Tozeur", "score": 0.9}]
    llm = FakeLLM()
    bot = Voyagini(FakePipe({"Que voir à Tozeur ?": ("tourist_activities", 0.9)}), llm=llm, retriever=FakeRetriever())
    r = bot.respond("Que voir à Tozeur ?")
    system = llm.messages[0]["content"]
    assert "N'invente JAMAIS" in system and "[1] Tozeur / Voir" in system
    assert "Sources : [1] Tozeur" in r["text"]


def test_destination_without_guide_gives_no_document(no_network):
    class EmptyRetriever:
        def titles(self):
            return {"Tozeur"}

        def search(self, *a, **k):
            raise AssertionError("ne doit pas chercher une autre ville")
    bot = Voyagini(FakePipe({"Que voir à Oslo ?": ("tourist_activities", 0.9)}), retriever=EmptyRetriever())
    s = D.DialogueState()
    s.slots["destination"] = "Oslo"
    assert bot.retrieve("tourist_activities", {"query": "Que voir à Oslo ?"}, s) == []


# ---------------------------------------------------------------- dataset
def test_dataset_helpers():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import random
    from build_dataset import add_typos, locate, script_ok
    t = "Je cherche un hôtel à Djerba pour 3 nuits"
    e = locate(t, [{"text": "Djerba", "label": "LOC"}, {"text": "absent", "label": "LOC"}])
    assert e == [{"text": "Djerba", "label": "LOC", "start": 22, "end": 28}]
    noisy = add_typos(t, e, random.Random(1))
    assert noisy and "Djerba" in noisy
    assert script_ok("نحب نمشي لجربة", "tn_ar") and not script_ok("nheb nemchi", "tn_ar")


def test_dataset_has_no_test_leak():
    import pandas as pd
    from src.config import DATA_V2
    path = DATA_V2 / "dataset_v2.csv"
    if not path.exists():
        pytest.skip("dataset non construit")
    df = pd.read_csv(path, keep_default_na=False)
    tr = set(df[df.split.isin(["train", "validation"])].text.str.casefold())
    assert not tr & set(df[df.split == "test"].text.str.casefold())
    for row in df.head(300).itertuples():
        for e in json.loads(row.entities):
            assert row.text[e["start"]:e["end"]] == e["text"]


def test_answer_to_question_continues_the_request(no_network):
    """« nous sommes 2 adultes » répond à la question du bot : la demande en cours continue."""
    bot = Voyagini(FakePipe({"Un voyage organisé en Turquie en août": ("package_tour", 0.9),
                             "nous sommes 2 adultes": ("greeting", 0.5)}))
    s = D.DialogueState()
    bot.respond("Un voyage organisé en Turquie en août", state=s)
    r = bot.respond("nous sommes 2 adultes", state=s)
    assert r["analysis"]["resolved_intent"] == "package_tour" and s.slots["travelers"] == "2 adultes"
    assert r["question"] in D.QUESTIONS["budget"]["fr"]  # prochaine information manquante



def test_low_confidence_asks_to_choose_then_uses_choice(no_network):
    """Modèle peu sûr (< 0,4) : 2 options proposées ; « 2 » choisit la 2e et la demande continue."""
    q = "je veux un truc pour Rome"
    bot = Voyagini(FakePipe({q: ("cancellation_modification", 0.3,
                                 [("cancellation_modification", 0.3), ("flight_booking", 0.25), ("visa_requirements", 0.1)])}))
    s = D.DialogueState()
    r = bot.respond(q, state=s)
    assert r["mode"].startswith("demande de précision") and "annuler ou modifier" in r["text"]
    assert "réserver un vol" in r["text"] and s.pending_choice == ["cancellation_modification", "flight_booking"]
    r2 = bot.respond("2", state=s)
    assert r2["analysis"]["resolved_intent"] == "flight_booking" and s.slots["destination"] == "Rome"
    assert s.pending_choice == []


def test_same_family_hesitation_does_not_ask():
    assert not D.needs_choice([("car_rental_search", 0.3), ("car_rental_price", 0.28)])
    assert not D.needs_choice([("flight_search", 0.3), ("flight_booking", 0.28)])  # même service : pas de question
    assert D.needs_choice([("flight_search", 0.3), ("visa_requirements", 0.28)])


def test_tunisian_query_normalized_for_search():
    from src.rag import normalize_tunisian
    assert normalize_tunisian("شنوة نزور في الحمامات؟") == "ماذا أزور في الحمامات؟"
    assert normalize_tunisian("نحب نبطل الحجز") == "أريد ألغي الحجز"


def test_time_word_removed_from_location():
    from src.pipeline import clean_locations
    t = "شنوة الطقس في جربة توا؟"
    i = t.find("جربة")
    assert clean_locations(t, [{"text": "جربة توا", "label": "LOC", "start": i, "end": i + 8}])[0]["text"] == "جربة"


class ScriptedLLM:
    """Faux LLM qui renvoie une suite de réponses et garde les messages reçus."""
    is_configured, label = True, "faux LLM"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_invented_price_is_rewritten(no_network):
    llm = ScriptedLLM(["Un vol pour Rome coûte environ 350 €.", "Je n'ai pas les prix ; un conseiller peut vous aider."])
    r = Voyagini(FakePipe({"Un vol pour Rome ?": ("flight_price", 0.9)}), llm=llm).respond("Un vol pour Rome ?")
    assert len(llm.calls) == 2 and "350 €" in llm.calls[1][-1]["content"]  # réécriture demandée
    assert "350" not in r["text"] and r.get("numbers_rewritten")


def test_persistent_invented_number_falls_back_offline(no_network):
    llm = ScriptedLLM(["Il fait 31 °C à Rome.", "Toujours 31 °C à Rome."])
    r = Voyagini(FakePipe({"Météo à Rome ?": ("weather_current", 0.9)}), llm=llm).respond("Météo à Rome ?")
    assert r["mode"] == "hors-ligne (chiffres non sourcés)" and "31" not in r["text"]


def test_sourced_numbers_are_accepted(no_network):
    llm = ScriptedLLM(["Avec 1 500 € pour Rome, voici mes conseils."])
    r = Voyagini(FakePipe({"Rome avec 1 500 €": ("trip_budget", 0.9)}), llm=llm).respond("Rome avec 1 500 €")
    assert len(llm.calls) == 1 and "1 500 €" in r["text"]


# ---------------------------------------------------------------- mémoire durable, devis
def test_profile_roundtrip_and_summary(tmp_path):
    from src import profiles as P
    prof = P.load("Amira ", base=tmp_path)
    s = D.DialogueState(slots={"destination": "Djerba", "budget": "800 dinars", "travelers": "2 adultes"})
    s.asked.add("date")
    msgs = [{"role": "user", "content": "un hôtel à Djerba", "mode": "ia"},
            {"role": "assistant", "type": "ai", "content": "Voici…", "mode": "x", "analysis": {}}]
    P.save(P.record(prof, {"resolved_intent": "hotel_search"}, s, msgs), base=tmp_path)
    again = P.load("amira", base=tmp_path)  # même pseudo, casse et espaces ignorés
    assert again["messages"][1]["content"] == "Voici…" and "analysis" not in again["messages"][1]
    assert P.state_from_dict(again["state"]).asked == {"date"}
    note = P.summary(again)
    assert "Djerba" in note and "800 dinars" in note and "2 adultes" in note
    P.delete("amira", base=tmp_path)
    assert P.load("amira", base=tmp_path)["requests"] == []


def test_profile_note_reaches_llm(no_network):
    llm = ScriptedLLM(["Voici des idées."])
    s = D.DialogueState(profile_note="destinations déjà demandées : Djerba")
    Voyagini(FakePipe({"une idée de voyage ?": ("destination_recommendation", 0.9)}), llm=llm).respond(
        "une idée de voyage ?", state=s)
    assert "destinations déjà demandées : Djerba" in llm.calls[0][0]["content"]


def test_quote_validation_and_save(no_network):
    bad = D.validate_quote({"name": "A", "contact": "pas un contact", "destination": ""})
    assert bad == ["nom", "e-mail ou téléphone valide", "destination"]
    form = {"name": "Amira", "contact": "amira@example.com", "destination": "Djerba"}
    assert D.validate_quote(form) == [] and D.validate_quote({**form, "contact": "+216 22 333 444"}) == []
    D.save_quote(form, D.DialogueState(slots={"destination": "Djerba"}))
    assert "Amira" in (no_network / "devis.jsonl").read_text(encoding="utf-8")


def test_hotel_assistant_follow_up_keeps_city():
    import pandas as pd
    from src.hotel_assistant import ask
    df = pd.DataFrame([{"name": "A", "lat": 33.87, "lon": 10.86, "stars": 5, "city": "Djerba", "address": "",
                        "website": "", "phone": "", "osm_id": "n/1"},
                       {"name": "B", "lat": 35.83, "lon": 10.64, "stars": 5, "city": "Sousse", "address": "",
                        "website": "", "phone": "", "osm_id": "n/2"}])
    first = {**ask("un hôtel à Djerba", df), "question": "un hôtel à Djerba"}
    nxt = ask("et à 5 étoiles ?", df, previous=first)
    assert nxt["follow_up"] and nxt["filters"]["cities"] == ["Djerba"] and nxt["recommended"] == ["n/1"]
    new = ask("Je cherche maintenant un hôtel 5 étoiles à Sousse pour juillet", df, previous=first)
    assert not new["follow_up"] and new["filters"]["cities"] == ["Sousse"]


def test_number_check_handles_narrow_spaces():
    from src.responder import unsupported_numbers
    assert unsupported_numbers("Avec 1\u202f500\u202f€ et 1\u00a0500 €.", ["budget : 1 500 €"]) == []


def test_destination_facts_recommendation():
    from src.destination_facts import country_from_text, facts_text, month_from_text, recommend
    facts = {"sources": {"climat": "Open-Meteo", "prix": "Banque mondiale"}, "destinations": {
        "Chaud": {"country": "TUR", "climate": {str(m): {"tmax": 41.0, "rain_mm": 0} for m in range(1, 13)},
                  "price_vs_tunisia": 1.3},
        "Doux": {"country": "TUR", "climate": {str(m): {"tmax": 27.0, "rain_mm": 5} for m in range(1, 13)},
                 "price_vs_tunisia": 1.3},
        "Cher": {"country": "FRA", "climate": {str(m): {"tmax": 27.0, "rain_mm": 5} for m in range(1, 13)},
                 "price_vs_tunisia": 2.5}}}
    assert month_from_text("fi jwilia") == 7 and month_from_text("الصيف") == 7 and country_from_text("Turkia") == "TUR"
    assert [n for n, _ in recommend(8, facts=facts, with_budget=True)] == ["Doux", "Cher", "Chaud"]
    assert [n for n, _ in recommend(8, "TUR", facts=facts)] == ["Doux", "Chaud"]
    assert "ce n'est PAS un prix" in facts_text(8, "TUR", facts=facts)


def test_two_merged_cities_are_split():
    from src.pipeline import clean_locations
    t = "Réservez-moi un vol Tunis Istanbul le 5 août"
    out = clean_locations(t, [{"text": "Tunis Istanbul", "label": "LOC", "start": 20, "end": 34}])
    assert [(e["text"], t[e["start"]:e["end"]]) for e in out] == [("Tunis", "Tunis"), ("Istanbul", "Istanbul")]


def test_travel_filter_module(monkeypatch, tmp_path):
    """Module de filtrage : décision du classifieur ; Isolation Forest en second avis (désaccord = atypique)."""
    import numpy as np
    from src import travel_filter as TF

    class FakeForest:
        def score_samples(self, X):
            return np.array([-0.9])  # très atypique

    class FakeIntentModel:
        def embed(self, texts):
            return np.zeros((len(texts), 4), dtype=np.float32)
    path = tmp_path / "novelty.joblib"
    path.write_bytes(b"x")  # le module vérifie seulement que le fichier existe ; le contenu est injecté ci-dessous
    monkeypatch.setattr(TF, "NOVELTY_FILE", path)
    f = TF.TravelFilter(intent_model=FakeIntentModel(), use_binary=False)
    r = f.predict_one("un hôtel à Djerba", {"intent": "hotel_search", "p_out_of_scope": 0.01})
    assert r["is_travel"] and r["score"] == 0.99 and not r["atypical"] and "isolation_forest" not in r
    f.use_isolation_forest = True
    f._encoder = object()  # non utilisé : représentation de l'encodeur fine-tuné
    f._novelty = {"forest": FakeForest(), "pca": None, "features": "e5_fine_tune", "threshold": -0.5}
    r = f.predict_one("xyz", {"intent": "hotel_search", "p_out_of_scope": 0.01})
    assert r["isolation_forest"]["atypical"] and r["atypical"]
    r = f.predict_one("recette", {"intent": "out_of_scope", "p_out_of_scope": 0.97})
    assert not r["is_travel"] and not r["atypical"]  # déjà hors voyage : pas de désaccord


def test_binary_travel_filter_decides_and_aligns_intent(tmp_path):
    """Modèle binaire : il décide voyage / hors voyage, l'intention est alignée sur sa décision."""
    import numpy as np
    from src import travel_filter as TF
    from src.pipeline import align_intent
    (tmp_path / "filter_config.json").write_text('{"threshold_p_hors_voyage": 0.5}', encoding="utf-8")

    class FakeBinary:
        labels = ["hors_voyage", "voyage"]

        def predict_proba(self, texts):
            return np.array([[0.9, 0.1] if "acheter" in t else [0.2, 0.8] for t in texts])
    f = TF.TravelFilter(binary_dir=tmp_path)
    assert f.use_binary
    f._binary, f.binary_config = FakeBinary(), {"threshold_p_hors_voyage": 0.5}
    it = {"intent": "car_rental_search", "category": "transport", "confidence": 0.95,
          "top3": [("car_rental_search", 0.95), ("car_rental_price", 0.03), ("out_of_scope", 0.01)]}
    tv = f.predict_one("acheter une voiture à Sousse", it)
    assert not tv["is_travel"] and tv["score"] == 0.1 and tv["decision"] == f.binary_name
    align_intent(it, tv)
    assert it["intent"] == "out_of_scope" and it["confidence"] == 0.9 and it["intent_model_raw"] == "car_rental_search"
    it = {"intent": "out_of_scope", "category": "out_of_scope", "confidence": 0.5,
          "top3": [("out_of_scope", 0.5), ("hotel_search", 0.3), ("hotel_price", 0.1)]}
    tv = f.predict_one("un hôtel à Sousse", it)
    assert tv["is_travel"]
    align_intent(it, tv)
    assert it["intent"] == "hotel_search" and it["confidence"] == 0.3 and it["top3"][-1][0] == "out_of_scope"
    assert not TF.TravelFilter(binary_dir=tmp_path / "absent").use_binary  # repli : classifieur d'intentions


def test_invented_phone_number_is_flagged():
    from src.responder import unsupported_numbers
    assert unsupported_numbers("Appelez le +216 71 xxx xxx.", ["aucune donnée"]) == ["+216 71 xxx xxx"]
    assert unsupported_numbers("Appelez le +216 71 733 433.", ["téléphone +216 71 733 433"]) == []


def test_llm_errors_are_shown_briefly_and_groq_falls_back_to_its_small_model(monkeypatch):
    """Quota Groq atteint : phrase courte (sans JSON ni identifiant de compte) ; secours gpt-oss-20b d'abord."""
    from src.llm import fallback_clients, friendly_error
    raw = ('HTTP 429 : {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization '
           '`org_abc` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198969, Requested 1279. '
           'Please try again in 1m47.136s."}}')
    msg = friendly_error(raw)
    assert msg == "quota gratuit du jour atteint, à nouveau disponible dans 2 min" and "org_" not in msg
    assert friendly_error("HTTP 503 : model overloaded").startswith("service surchargé")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    chain = fallback_clients("groq", "openai/gpt-oss-120b")
    assert [(c.provider, c.model) for c in chain][:1] == [("groq", "openai/gpt-oss-20b")]
    assert chain[1].provider == "gemini"
    assert all(c.provider != "groq" for c in fallback_clients("groq", "openai/gpt-oss-20b"))


def test_entities_cut_inside_a_word_are_dropped_but_arabic_prefixes_are_kept():
    from src.pipeline import drop_partial_words
    t = "Do Tunisians need a visa?"
    assert drop_partial_words(t, [{"text": "Tunis", "label": "LOC", "start": 3, "end": 8}]) == []
    t = "Nheb nemchi fi décembre m3a marti"
    assert drop_partial_words(t, [{"text": "3a marti", "label": "DATE", "start": 25, "end": 33}]) == []
    t = "on part avec ma femme"
    assert drop_partial_words(t, [{"text": "ma", "label": "TRAVELERS", "start": 13, "end": 15}]) == []
    t = "رحلة لبرلين لشخصين"  # « à Berlin », « pour deux personnes » : préfixe ل collé, entités justes
    ents = [{"text": "برلين", "label": "LOC", "start": 6, "end": 11},
            {"text": "شخصين", "label": "TRAVELERS", "start": 13, "end": 18}]
    assert drop_partial_words(t, ents) == ents
    t = "سفرة بسبعة أيام"  # fragment coupé au milieu de « بسبعة » : retiré
    assert drop_partial_words(t, [{"text": "بعة أيام", "label": "DURATION", "start": 7, "end": 15}]) == []


def test_filter_modes_with_isolation_forest(tmp_path, monkeypatch):
    """Trois décisions : fusion binaire + IF (défaut), fusion binaire + intentions, binaire OU IF."""
    import numpy as np
    from src import travel_filter as TF

    class FakeBinary:
        labels = ["hors_voyage", "voyage"]

        def predict_proba(self, texts):
            return np.array([[0.80, 0.20]] * len(texts))  # binaire : plutôt hors voyage

        def embed(self, texts):
            return np.zeros((len(texts), 4), dtype=np.float32)

    class FakeForest:
        def score_samples(self, X):
            return np.array([0.0])  # très normal -> a_if = 0
    nov = tmp_path / "nov.joblib"
    nov.write_bytes(b"x")
    monkeypatch.setattr(TF, "NOVELTY_FILE", nov)
    (tmp_path / "filter_config.json").write_text("{}", encoding="utf-8")  # contenu injecté ci-dessous
    f = TF.TravelFilter(binary_dir=tmp_path)
    f._binary = FakeBinary()
    f.binary_config = {"threshold_p_hors_voyage": 0.9, "decision": "fusion_if",
                       "fusion_intent": {"w_binaire": 0.5, "threshold": 0.5},
                       "combination": {"fusion": {"w_binaire": 0.9, "threshold": 0.85},
                                       "binaire_ou_if": {"threshold_a_if": 0.99}}}
    f._novelty = {"forest": FakeForest(), "pca": None, "ref_scores": np.array([-1.0, -0.5]), "features": "binary_fine_tune"}
    it = {"intent": "hotel_search", "p_out_of_scope": 0.1}
    r = f.predict_one("un hôtel", it)  # 0,9 x 0,8 + 0,1 x 0 = 0,72 < 0,85 -> voyage
    assert r["mode"] == "fusion_if" and r["is_travel"] and r["a_if"] == 0.0 and "Isolation Forest" in r["decision"]
    f.mode = "fusion_intent"  # 0,5 x 0,8 + 0,5 x 0,1 = 0,45 < 0,5 -> voyage
    assert f.predict_one("un hôtel", it)["mode"] == "fusion_intent"
    f.mode = "binaire_ou_if"  # binaire 0,8 < 0,9 et IF normal -> voyage
    assert f.predict_one("un hôtel", it)["is_travel"]
    f.mode = "inconnu"  # valeur invalide : retour au choix de la configuration
    assert f.mode == "fusion_if"
