"""Règles de base pour les entités LOC (lieux) et DATE (dates / périodes), multilingues.

RuleNER : dictionnaire de lieux (gazetteer) + règles de dates (FR, EN, AR, tunisien).
Utilisé par src/entities.py (RuleExtractor v2, qui ajoute DURATION, BUDGET, TRAVELERS) et par
src/preprocessing.py (offsets des entités du dataset fourni).
Une entité = dict(text, label, start, end) avec text == phrase[start:end].
"""
import re

from .resources import (LOC_VOCAB, MONTH_SET, NUMBER_SET, PHRASE_SET, RANGE_SET, SINGLE_DATE_SET,
                        UNIT_SET, WEEKDAY_SET, tok)
from .text_utils import normalize_token

DAYNUM_RE = re.compile(r"^\d{1,2}(er|st|nd|rd|th)?$", re.IGNORECASE)
DUR_TOKEN_RE = re.compile(r"^(\d+|one|two|three|four|five|six|seven|ten)-(day|night|week)s?$", re.IGNORECASE)
NUMDATE_RE = re.compile(r"^\d{1,2}/\d{1,2}(/\d{2,4})?$")
DATE_PREFIX_WORDS = {"nhar", "نهار", "يوم"}


# ---------------------------------------------------------------- utilitaires
def find_gold_spans(text, surfaces, label):
    """Construit les offsets exacts d'une annotation "surface" (ex: 'Tunis|Paris')."""
    spans, missing, pos = [], [], 0
    for surf in [s for s in str(surfaces).split("|") if s and s != "nan"]:
        i = text.find(surf, pos)
        if i < 0:
            i = text.find(surf)
        if i < 0:
            missing.append(surf)
            continue
        spans.append({"text": surf, "label": label, "start": i, "end": i + len(surf)})
        pos = i + len(surf)
    return spans, missing


# ---------------------------------------------------------------- 1. règles
class RuleNER:
    name = "Règles + gazetteer"

    def _date_match(self, norms, raw, i):
        """Renvoie la longueur (en tokens) de l'expression de date qui commence en i, ou 0."""
        n = len(norms)
        for L in (3, 2):  # expressions multi-mots
            if i + L <= n and tuple(norms[i:i + L]) in PHRASE_SET:
                return L
        w = norms[i]
        # "10 au 15 juillet"
        if DAYNUM_RE.match(w) and i + 3 < n and norms[i + 1] in RANGE_SET and DAYNUM_RE.match(norms[i + 2]) and norms[i + 3] in MONTH_SET:
            return 4
        if DAYNUM_RE.match(w) and i + 1 < n and norms[i + 1] in MONTH_SET:
            return 2  # "12 juillet"
        if (w in MONTH_SET or raw[i] == "May") and i + 1 < n and DAYNUM_RE.match(norms[i + 1]):
            return 2  # "July 12"
        if (w in NUMBER_SET or w.isdigit()) and i + 1 < n and norms[i + 1] in UNIT_SET:
            return 2  # "5 jours", "a week", "خمسة أيام"
        if w in DATE_PREFIX_WORDS and i + 1 < n and norms[i + 1] in WEEKDAY_SET:
            return 2  # "nhar sebt", "نهار السبت"
        if w in SINGLE_DATE_SET or raw[i] == "May" or DUR_TOKEN_RE.match(w) or NUMDATE_RE.match(w):
            return 1
        return 0

    def predict(self, text):
        tokens = tok(text)
        norms = [normalize_token(t) for t, _, _ in tokens]
        raw = [t for t, _, _ in tokens]
        spans, i = [], 0
        while i < len(tokens):
            matched = False
            for L in (3, 2, 1):  # lieux : plus long d'abord ("Le Caire", "الدار البيضاء")
                key = tuple(norms[i:i + L])
                if L == 1 and i > 0 and raw[i - 1] == "ل" and tokens[i - 1][2] == tokens[i][1] and norms[i].startswith("ل"):
                    key = ("ا" + norms[i],)  # للحمامات = ل + (ا)لحمامات
                if i + L <= len(tokens) and key in LOC_VOCAB:
                    spans.append(self._span(text, tokens, i, i + L, "LOC"))
                    i += L
                    matched = True
                    break
            if matched:
                continue
            L = self._date_match(norms, raw, i)
            if L:
                spans.append(self._span(text, tokens, i, i + L, "DATE"))
                i += L
                continue
            i += 1
        return spans

    @staticmethod
    def _span(text, tokens, i, j, label):
        s, e = tokens[i][1], tokens[j - 1][2]
        return {"text": text[s:e], "label": label, "start": s, "end": e, "source": "rules"}
