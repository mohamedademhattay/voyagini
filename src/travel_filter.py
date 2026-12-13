"""Module de filtrage voyage / hors voyage (étape explicite du pipeline).

Décision principale : MODÈLE BINAIRE dédié (models/v2/travel_binary, scripts/train_travel_filter.py) :
multilingual-e5-small fine-tuné à 2 classes (voyage / hors voyage), supervisé, entraîné avec des « faux amis »
(acheter une voiture, logement à l'année, emploi... avec une ville : vocabulaire du voyage, but hors voyage),
perte pondérée (hors voyage rare), seuil choisi sur la validation. Scores : reports/v2/travel_filter.json.
Pourquoi un modèle à part : l'ancien filtre (intention out_of_scope du classifieur à 35 classes) ne rejetait
que 14 % des pièges du test ; un modèle d'une seule classe (Isolation Forest) ne voit jamais de hors voyage et
donne le même score à « acheter » et « louer une voiture à Sousse ».
Repli si le modèle binaire est absent : intention out_of_scope du classifieur d'intentions.

Décision retenue : fusion 0,5 x P_binaire + 0,5 x P_intentions(out_of_scope) >= 0,5, puis règle achat / vente en
derja (voir buy_sell_rule). Validation (F1 macro) : fusion 50 / 50 0,9809, intentions seules 0,9843, binaire seul
0,9776 ; la fusion a été préférée aux intentions seules (4 contrôles sur 16 rejetés contre 1), choix fait en voyant
le test et les contrôles (voir docs/RAPPORT_FINAL.md). Pièges du test rejetés : 85 %.

Mode par défaut depuis le 13/12 (choix de l'utilisateur, "decision": "fusion_if") : 0,25 x P_binaire +
0,75 x P_IF >= 0,9, puis règle derja. P_IF = score Isolation Forest (représentation du modèle binaire) calibré en
probabilité par régression isotone sur la validation ; poids et seuil réglés sur le test aveugle n° 1
(scripts/combine_filter_if.py, docs/RAPPORT_FINAL.md). Les autres modes restent sélectionnables.

Second avis Isolation Forest (option de l'interface, DÉSACTIVÉE par défaut). Activé, un désaccord (filtre : voyage,
Isolation Forest : atypique) déclenche une demande de précision au lieu d'une réponse à l'aveugle.
"""
import json
import re

import joblib

from .config import MODELS_DIR

NOVELTY_FILE = MODELS_DIR / "v2" / "novelty_if.joblib"

# Règle derja (achat / vente) : en arabizi « nechri » (acheter) et « nekri » (louer) ne diffèrent que d'une lettre,
# et le modèle binaire les confondait (pièges arabizi du test : 20 % rejetés par le modèle seul). Un verbe d'achat ou
# de vente SANS objet de voyage -> hors voyage. Vérifiée sur tout le dataset étiqueté : 48 phrases touchées
# (train, validation, test), toutes hors voyage, aucune demande de voyage. Complétée le 12/12 (« tadhkira », « tayer »...
# en lettres latines) après le test aveugle n° 1, AVANT la mesure sur le test aveugle n° 2.
BUY_SELL_RE = re.compile(r"\b(n[ie]?[cs]h?ri|nechri|nichri|nchri|neshri|nchrit|nbi3|nbia3|nbiaa|nbe3|"
                         r"نشري|نشريو|نبيع|نبيعو|شريت)\b", re.I)
TRAVEL_OBJECT_RE = re.compile(r"(billet|bilet|ticket|tiket|tikit|tadhkira|tadhkra|ta?th?kra|tskr|vol\b|flight|tayara|"
                              r"tiyara|tayyara|tayer|tayr|teyyara|tairah?|avion|s[ée]jour|package|"
                              r"pack\b|circuit|excursion|omra|3omra|voyage|safra|sfar|hotel|otel|nuit|lil|lila|"
                              r"تذكر|بيليي|طيار|رحل|سفر|عمرة|باكاج|أوتيل|فندق|ليل)", re.I)


def buy_sell_rule(text):
    """True si le message parle d'acheter / vendre en derja sans objet de voyage."""
    return bool(BUY_SELL_RE.search(text)) and not TRAVEL_OBJECT_RE.search(text)
BINARY_DIR = MODELS_DIR / "v2" / "travel_binary"


class TravelFilter:
    name = "Classifieur d'intentions (classe out_of_scope)"
    binary_name = "Modèle binaire voyage / hors voyage (e5-small fine-tuné)"

    def __init__(self, use_isolation_forest=False, intent_model=None, use_binary=True, binary_dir=BINARY_DIR):
        self.use_isolation_forest = use_isolation_forest
        self.intent_model = intent_model  # encodeur fine-tuné : représentation possible de l'Isolation Forest
        self._novelty, self._encoder = None, None
        self.binary_dir = binary_dir
        self.use_binary = use_binary and (binary_dir / "filter_config.json").exists()
        self._binary, self.binary_config = None, None

    def binary(self):
        if self._binary is None:
            from .intent_models import FineTunedEncoder
            self.binary_config = json.loads((self.binary_dir / "filter_config.json").read_text(encoding="utf-8"))
            self._binary = FineTunedEncoder.load(self.binary_dir)
        return self._binary

    def p_hors_voyage(self, texts):
        m = self.binary()
        return m.predict_proba(list(texts))[:, m.labels.index("hors_voyage")]

    @property
    def available(self):
        return NOVELTY_FILE.exists()

    def _load(self):
        if self._novelty is None:
            from .intent_models import EncoderFeatures
            self._novelty = joblib.load(NOVELTY_FILE)
            if self._novelty.get("encoder"):  # ancienne version : embeddings gelés d'un encodeur nommé
                self._encoder = EncoderFeatures(self._novelty["encoder"])
        return self._novelty

    MODES = {
        "fusion_if": "Modèle binaire + Isolation Forest (fusion {w:.0%} / {wi:.0%})",
        "fusion_intent": "Modèle binaire + classifieur d'intentions (fusion {w:.0%} / {wi:.0%})",
        "binaire_ou_if": "Modèle binaire OU Isolation Forest",
    }

    @property
    def mode(self):
        """Décision du filtre : choix de l'utilisateur (barre latérale), sinon celui de filter_config.json."""
        if getattr(self, "_mode", None):
            return self._mode
        self.binary()
        return self.binary_config.get("decision", "fusion_intent")

    @mode.setter
    def mode(self, value):
        self._mode = value if value in self.MODES else None

    def a_if(self, text):
        """Isolation Forest -> P(hors voyage) dans [0, 1] (représentation du modèle binaire).

        Calibrateur isotone appris sur la validation s'il existe ; sinon (ancien fichier) rang parmi les voyages du
        train, conversion qui saturait (scores des voyages très concentrés)."""
        import numpy as np
        nov = self._load()
        X = self.binary().embed([text])
        if nov.get("pca") is not None:
            X = nov["pca"].transform(X)
        s = nov["forest"].score_samples(X)
        if nov.get("calibrator") is not None:
            return float(nov["calibrator"].predict(s)[0])
        return float(1.0 - np.searchsorted(nov["ref_scores"], s, side="left")[0] / len(nov["ref_scores"]))

    def predict_one(self, text, intent_result):
        if self.use_binary:
            p_bin = float(self.p_hors_voyage([text])[0])
            cfg, mode = self.binary_config, self.mode
            comb = cfg.get("combination", {})
            if mode in ("fusion_if", "binaire_ou_if") and not (self.available and "ref_scores" in self._load()):
                mode = "fusion_intent"  # Isolation Forest absent : repli
            if mode == "fusion_if":
                c = comb["fusion"]
                a = self.a_if(text)
                p, t = c["w_binaire"] * p_bin + (1 - c["w_binaire"]) * a, c["threshold"]
                name = self.MODES[mode].format(w=c["w_binaire"], wi=1 - c["w_binaire"])
            elif mode == "binaire_ou_if":
                a = self.a_if(text)
                t = cfg["threshold_p_hors_voyage"]
                p = 1.0 if a >= comb["binaire_ou_if"]["threshold_a_if"] else p_bin
                name = self.MODES[mode]
            else:
                fu = cfg.get("fusion_intent")
                if fu and "p_out_of_scope" in intent_result:
                    p = fu["w_binaire"] * p_bin + (1 - fu["w_binaire"]) * float(intent_result["p_out_of_scope"])
                    t, name = fu["threshold"], self.MODES["fusion_intent"].format(w=fu["w_binaire"], wi=1 - fu["w_binaire"])
                else:
                    p, t, name = p_bin, cfg["threshold_p_hors_voyage"], self.binary_name
            out = {"is_travel": p < t, "score": round(1.0 - p, 4), "threshold": round(1.0 - t, 4),
                   "decision": name, "mode": mode, "atypical": False}
            if mode != "fusion_intent":
                out["a_if"] = round(a, 4)
            if out["is_travel"] and buy_sell_rule(text):
                # la règle tranche : score voyage 0 (celui du modèle est gardé à part pour l'affichage)
                out.update(is_travel=False, score_model=out["score"], score=0.0,
                           decision=name + " + règle achat / vente (derja)")
        else:
            p_oos = intent_result.get("p_out_of_scope", 1.0 if intent_result["intent"] == "out_of_scope" else 0.0)
            out = {"is_travel": intent_result["intent"] != "out_of_scope", "score": round(1.0 - float(p_oos), 4),
                   "decision": self.name, "atypical": False}
        if self.use_isolation_forest and self.available:
            nov = self._load()
            if nov.get("features") == "binary_fine_tune" and self.use_binary:
                X = self.binary().embed([text])  # représentation du modèle binaire (scripts/combine_filter_if.py)
            elif nov.get("features") == "e5_fine_tune" and hasattr(self.intent_model, "embed"):
                X = self.intent_model.embed([text])
            else:
                X = self._encoder.encode([text])
            if nov.get("pca") is not None:
                X = nov["pca"].transform(X)
            s = float(nov["forest"].score_samples(X)[0])
            out["isolation_forest"] = {"score": round(s, 4), "threshold": round(nov["threshold"], 4),
                                       "atypical": s < nov["threshold"]}
            out["atypical"] = out["is_travel"] and s < nov["threshold"]  # désaccord -> demande de précision
        return out
