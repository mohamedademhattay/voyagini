"""Pipeline complet : langue -> filtre voyage -> catégorie/sous-catégorie -> entités -> routage API.

    from src.pipeline import TravelAgentPipeline
    p = TravelAgentPipeline.load()
    p.analyze("Nheb nemchi l Djerba fi décembre.")
"""
import time

from .classification import HierarchicalLR, MLPFromScratch
from .config import CATEGORY_NAMES_FR, LANGUAGE_NAMES, MODELS_DIR
from .integrations.router import ResponseRouter
from .language_detection import LanguageDetector
from .ner import HybridNER, LearnedNER, RuleNER
from .travel_filter import TravelFilter


class TravelAgentPipeline:
    def __init__(self, lang, travel_filter, classifier, ner, classifier_alt=None, router=None):
        self.lang, self.filter, self.classifier, self.ner = lang, travel_filter, classifier, ner
        self.classifier_alt = classifier_alt
        self.router = router or ResponseRouter()

    @classmethod
    def load(cls, models_dir=MODELS_DIR, classifier="mlp"):
        mlp = MLPFromScratch.load(models_dir / "classifier" / "mlp_numpy.joblib")
        lr = HierarchicalLR.load(models_dir / "classifier" / "hier_logreg.joblib")
        main, alt = (mlp, lr) if classifier == "mlp" else (lr, mlp)
        return cls(
            lang=LanguageDetector.load(models_dir / "language_detector" / "lang_lr.joblib"),
            travel_filter=TravelFilter.load(models_dir / "travel_filter" / "travel_classifier.joblib"),
            classifier=main, classifier_alt=alt,
            ner=HybridNER(RuleNER(), LearnedNER.load(models_dir / "ner" / "ner_token_logreg.joblib")),
        )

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
        out["travel"] = self.filter.predict_one(text)
        out["timings_ms"]["filtre"] = (time.perf_counter() - t) * 1000

        if not out["travel"]["is_travel"]:
            out["status"] = "hors_voyage"
            out["message"] = ("Requête inconnue : aucun vocabulaire de voyage reconnu." if out["travel"].get("unknown")
                              else "Cette demande ne semble pas liée au voyage.")
            out["timings_ms"]["total"] = sum(out["timings_ms"].values())
            return out

        t = time.perf_counter()
        cls = self.classifier.predict_one(text)
        cls["category_name"] = CATEGORY_NAMES_FR.get(cls["category"], cls["category"])
        cls["model"] = self.classifier.name
        out["classification"] = cls
        if self.classifier_alt is not None:
            alt = self.classifier_alt.predict_one(text)
            out["classification_alt"] = {"model": self.classifier_alt.name, "category": alt["category"],
                                         "category_confidence": alt["category_confidence"],
                                         "subcategory": alt["subcategory"]}
        out["timings_ms"]["classification"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        out["entities"] = self.ner.predict(text)
        out["timings_ms"]["ner"] = (time.perf_counter() - t) * 1000

        out["routing"] = self.router.plan(cls["category"], cls["subcategory"], out["entities"], text)
        out["status"] = "voyage"
        out["timings_ms"]["total"] = sum(out["timings_ms"].values())
        return out
