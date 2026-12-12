"""Pipeline v2 : langue -> intention (35, hors sujet inclus) -> entités -> routage API.

Les modèles utilisés sont ceux retenus par scripts/train_nlu.py (choix sur la validation), décrits dans
models/v2/selection.json. Aucune régression logistique.

    from src.pipeline import TravelAgentPipeline
    p = TravelAgentPipeline.load()
    p.analyze("Nheb nemchi l Djerba fi décembre.")
"""
import json
import re
import time

import joblib

from .config import CATEGORY_NAMES_FR_V2, INTENT_TO_CAT, LANGUAGE_NAMES, MODELS_DIR
from .entities import HybridExtractor, RuleExtractor, TransformerNER
from .integrations.router import ResponseRouter
from .travel_filter import TravelFilter

V2 = MODELS_DIR / "v2"
# Mots de temps qui collent parfois à la fin d'un lieu (« جربة توا » = « Djerba maintenant ») : retirés du lieu
TRAILING_TIME = re.compile(r"\s+(?:توا|توّا|تو|الآن|الان|اليوم|غدوة|غدا|taw|tawa|now|today|ghodwa|demain|"
                           r"aujourd'hui|maintenant)$", re.IGNORECASE)


_RULES = None


ARABIC_PROCLITIC = re.compile(r"^(?:[وف]?[بلك]?(?:ال)?|لل)$")


def drop_partial_words(text, entities):
    """Le modèle (sous-mots SentencePiece) coupe parfois à l'intérieur d'un mot : « Tunis » dans « Tunisians »,
    « 3a marti » dans « m3a marti ». Une entité qui commence ou finit au milieu d'un mot est retirée, ainsi qu'une
    entité TRAVELERS de moins de 3 caractères sans chiffre (« ma » dans « avec ma femme »)."""
    out = []
    for e in entities:
        s, t = e["start"], e["end"]
        ws = s
        while ws > 0 and text[ws - 1].isalnum():
            ws -= 1
        # en arabe, les prépositions et conjonctions se collent au mot (« لبرلين » = à Berlin) : pas une coupure
        start_inside = ws < s and text[s].isalnum() and not ARABIC_PROCLITIC.match(text[ws:s])
        end_inside = t < len(text) and text[t].isalnum() and text[t - 1].isalnum()
        inside = start_inside or end_inside
        tiny = e["label"] == "TRAVELERS" and len(e["text"].strip()) < 3 and not any(c.isdigit() for c in e["text"])
        if not inside and not tiny:
            out.append(e)
    return out


def clean_locations(text, entities):
    """Nettoyage des lieux : mots de temps collés retirés ; deux villes collées (« Tunis Istanbul »,
    fusionnées par le modèle) découpées grâce au dictionnaire de lieux."""
    global _RULES
    if _RULES is None:
        from .ner import RuleNER
        _RULES = RuleNER()
    out = []
    for e in entities:
        if e["label"] == "LOC":
            m = TRAILING_TIME.search(e["text"])
            if m:
                e = dict(e, end=e["start"] + m.start(), text=e["text"][:m.start()])
            inner = [x for x in _RULES.predict(e["text"]) if x["label"] == "LOC"]
            if len(inner) >= 2:
                out += [dict(e, text=x["text"], start=e["start"] + x["start"], end=e["start"] + x["end"])
                        for x in inner]
                continue
        if e["end"] > e["start"]:
            out.append(e)
    return out


def load_intent_model(sel):
    if sel["kind"] == "finetuned":
        from .intent_models import FineTunedEncoder
        return FineTunedEncoder.load(V2 / sel["path"])
    return joblib.load(V2 / sel["path"])


def load_entity_model(sel):
    rules = RuleExtractor()
    if sel["kind"] == "rules":
        return rules
    model = TransformerNER.load(V2 / sel["path"])
    if sel["kind"] == "model":
        return model
    return HybridExtractor(rules, model, rule_labels=sel.get("rule_labels", ("BUDGET", "TRAVELERS", "DURATION", "DATE")))


def align_intent(it, tv):
    """Le filtre décide voyage / hors voyage ; l'intention est alignée sur sa décision.
    - hors voyage : intention out_of_scope, confiance = probabilité hors voyage du filtre ;
    - voyage alors que le classifieur disait out_of_scope : meilleure intention de voyage, avec sa propre
      probabilité (souvent faible -> le chatbot demande une précision au lieu de deviner)."""
    if not tv["is_travel"] and it["intent"] != "out_of_scope":
        it["intent_model_raw"] = it["intent"]
        it.update(intent="out_of_scope", category="out_of_scope", confidence=round(1.0 - tv["score"], 4))
        it["top3"] = [("out_of_scope", it["confidence"])] + [x for x in it["top3"] if x[0] != "out_of_scope"][:2]
    elif tv["is_travel"] and it["intent"] == "out_of_scope":
        travel = [x for x in it["top3"] if x[0] != "out_of_scope"]
        if travel:
            it["intent_model_raw"] = "out_of_scope"
            it.update(intent=travel[0][0], category=INTENT_TO_CAT[travel[0][0]], confidence=travel[0][1])
            it["top3"] = travel + [x for x in it["top3"] if x[0] == "out_of_scope"]
    it["category_name"] = CATEGORY_NAMES_FR_V2.get(it["category"], it["category"])


class TravelAgentPipeline:
    def __init__(self, lang, intent_model, entities, router=None, selection=None, travel_filter=None):
        self.lang, self.intent_model, self.ner = lang, intent_model, entities
        self.filter = travel_filter or TravelFilter(intent_model=intent_model)
        self.router = router or ResponseRouter()
        self.selection = selection or {}

    @classmethod
    def load(cls, models_dir=V2):
        sel = json.loads((models_dir / "selection.json").read_text(encoding="utf-8"))
        return cls(lang=joblib.load(models_dir / sel["language"]["path"]),
                   intent_model=load_intent_model(sel["intent"]), entities=load_entity_model(sel["entities"]),
                   selection=sel)

    def analyze(self, text: str) -> dict:
        text = (text or "").strip()
        out = {"query": text, "timings_ms": {}}
        if not text:
            out["error"] = "requête vide"
            return out
        t = time.perf_counter()
        lang = self.lang.predict_one(text)
        lang["name"] = LANGUAGE_NAMES.get(lang["label"], lang["label"])
        out["language"] = lang
        out["timings_ms"]["langue"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        it = self.intent_model.predict_one(text)
        it["category_name"] = CATEGORY_NAMES_FR_V2.get(it["category"], it["category"])
        it["model"] = self.selection.get("intent", {}).get("name", "")
        out["intent"] = it
        out["timings_ms"]["intention"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()  # module de filtrage voyage / hors voyage (+ Isolation Forest si activé)
        out["travel"] = tv = self.filter.predict_one(text, it)
        out["timings_ms"]["filtre"] = (time.perf_counter() - t) * 1000
        align_intent(it, tv)

        t = time.perf_counter()
        out["entities"] = clean_locations(text, drop_partial_words(text, self.ner.predict(text)))
        out["timings_ms"]["entités"] = (time.perf_counter() - t) * 1000

        out["routing"] = self.router.plan(it["intent"], out["entities"], text)
        out["status"] = "hors_voyage" if not out["travel"]["is_travel"] else (
            "conversation" if it["category"] == "conversation" else "voyage")
        out["timings_ms"]["total"] = sum(out["timings_ms"].values())
        return out
