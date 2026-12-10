"""MODULE 4 — Extraction d'entités LOC (lieux) et DATE (dates / périodes).

Trois extracteurs :
1. RuleNER     : dictionnaire de lieux + règles de dates (précis mais limité au dictionnaire).
2. LearnedNER  : classifieur de tokens (régression logistique, étiquettes BIO) entraîné sur
                 les offsets construits à partir des données. Il apprend le contexte
                 ("à X", "in X", "في X", "fi X") et peut reconnaître des lieux hors dictionnaire.
3. HybridNER   : union des deux (règles prioritaires en cas de chevauchement).

Une entité = dict(text, label, start, end) avec text == phrase[start:end].
Le format (start, end, label) est directement compatible spaCy (voir scripts/train_spacy_ner.py).
"""
import random
import re

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .resources import (LOC_VOCAB, MONTH_SET, NUMBER_SET, PHRASE_SET, RANGE_SET, SINGLE_DATE_SET,
                        UNIT_SET, WEEKDAY_SET, tok)
from .text_utils import ARABIC_CHARS, normalize_token

DAYNUM_RE = re.compile(r"^\d{1,2}(er|st|nd|rd|th)?$", re.IGNORECASE)
DUR_TOKEN_RE = re.compile(r"^(\d+|one|two|three|four|five|six|seven|ten)-(day|night|week)s?$", re.IGNORECASE)
NUMDATE_RE = re.compile(r"^\d{1,2}/\d{1,2}(/\d{2,4})?$")
DATE_PREFIX_WORDS = {"nhar", "نهار", "يوم"}


# ---------------------------------------------------------------- utilitaires
def spans_to_bio(tokens, spans):
    """Convertit des entités (offsets caractères) en étiquettes BIO alignées sur les tokens."""
    labels = ["O"] * len(tokens)
    misaligned = 0
    for ent in spans:
        idx = [i for i, (_, s, e) in enumerate(tokens) if s >= ent["start"] and e <= ent["end"]]
        if not idx or tokens[idx[0]][1] != ent["start"] or tokens[idx[-1]][2] != ent["end"]:
            misaligned += 1
            continue
        labels[idx[0]] = "B-" + ent["label"]
        for i in idx[1:]:
            labels[i] = "I-" + ent["label"]
    return labels, misaligned


def bio_to_spans(text, tokens, labels, source="model"):
    spans, cur = [], None
    for (t, s, e), lab in zip(tokens, labels):
        if lab.startswith("B-") or (lab.startswith("I-") and (cur is None or cur["label"] != lab[2:])):
            if cur:
                spans.append(cur)
            cur = {"label": lab[2:], "start": s, "end": e}
        elif lab.startswith("I-") and cur:
            cur["end"] = e
        else:
            if cur:
                spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    for sp in spans:
        sp["text"] = text[sp["start"]:sp["end"]]
        sp["source"] = source
    return spans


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


# ---------------------------------------------------------------- 2. modèle appris
def _shape(t):
    if ARABIC_CHARS.search(t):
        return "ARABIC"
    s = re.sub(r"[A-ZÀ-Ý]", "X", t)
    s = re.sub(r"[a-zà-ÿ]", "x", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def token_features(tokens, i, use_gazetteer=True):
    t = tokens[i][0]
    w = normalize_token(t)
    f = {
        "bias": 1.0, "w=" + w: 1.0, "pre3=" + w[:3]: 1.0, "suf3=" + w[-3:]: 1.0,
        "shape=" + _shape(t): 1.0, "title": float(t[:1].isupper()), "digit": float(any(c.isdigit() for c in t)),
        "arabic": float(bool(ARABIC_CHARS.search(t))), "len>3": float(len(t) > 3),
    }
    if i == 0:
        f["BOS"] = 1.0
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(tokens):
            f[f"w[{off}]=" + normalize_token(tokens[j][0])] = 1.0
        else:
            f[f"w[{off}]=<pad>"] = 1.0
    if i > 0:
        f["title&prev=" + normalize_token(tokens[i - 1][0])] = float(t[:1].isupper())
    if use_gazetteer:
        if (w,) in LOC_VOCAB:
            f["gaz_loc"] = 1.0
        if w in SINGLE_DATE_SET or w in WEEKDAY_SET or w in UNIT_SET:
            f["gaz_date"] = 1.0
    return f


class LearnedNER:
    """Classifieur de tokens BIO (régression logistique sur traits lexicaux + contexte).

    gaz_dropout : pendant l'entraînement on masque aléatoirement le trait "dans le dictionnaire"
    pour forcer le modèle à aussi apprendre le contexte -> meilleure généralisation.
    """
    name = "Classifieur de tokens (LogReg BIO)"

    def __init__(self, C=3.0, gaz_dropout=0.5, seed=42):
        self.C, self.gaz_dropout, self.seed = C, gaz_dropout, seed
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=3000)

    def fit(self, texts, spans_list):
        rng = random.Random(self.seed)
        X, y, misaligned = [], [], 0
        for text, spans in zip(texts, spans_list):
            tokens = tok(text)
            labels, bad = spans_to_bio(tokens, spans)
            misaligned += bad
            for i in range(len(tokens)):
                X.append(token_features(tokens, i, use_gazetteer=rng.random() > self.gaz_dropout))
                y.append(labels[i])
        self.clf.fit(self.vec.fit_transform(X), y)
        self.n_tokens_, self.misaligned_ = len(y), misaligned
        return self

    def predict(self, text):
        tokens = tok(text)
        if not tokens:
            return []
        X = self.vec.transform([token_features(tokens, i) for i in range(len(tokens))])
        return bio_to_spans(text, tokens, list(self.clf.predict(X)), source="model")

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# ---------------------------------------------------------------- 3. hybride
class HybridNER:
    name = "Hybride (règles ∪ modèle)"

    def __init__(self, rules, model):
        self.rules, self.model = rules, model

    def predict(self, text):
        out = list(self.rules.predict(text))
        for sp in self.model.predict(text):
            if all(sp["end"] <= o["start"] or sp["start"] >= o["end"] for o in out):
                out.append(sp)
        return sorted(out, key=lambda s: s["start"])


# ---------------------------------------------------------------- 4. masquage des entités (pour la classification)
_MASK_NER = RuleNER()


def mask_entities(text):
    """Remplace les lieux et les dates trouvés par les règles par des balises :
    « Je veux aller à Djerba en décembre » -> « Je veux aller à <LOC> en <DATE> ».
    Le classifieur apprend alors la structure de la phrase plutôt que les noms de villes
    (préparation demandée par le cahier des charges)."""
    out, last = [], 0
    for e in _MASK_NER.predict(text):
        out += [text[last:e["start"]], f"<{e['label']}>"]
        last = e["end"]
    return "".join(out) + text[last:]
