"""MODULE 1 — Détection de la langue : fr, en, ar, tn_ar (tunisien arabe), tn_lat (tunisien latin).

Modèles exécutés ici :
- CharNgramLR : n-grammes de caractères 1-4 + régression logistique.
  C'est le même principe que fastText (sacs de n-grammes + classifieur linéaire) ;
  la librairie fastText n'étant pas installable dans l'environnement, il est implémenté avec scikit-learn.
- CharNgramNB : n-grammes de caractères + Naive Bayes multinomial (baseline classique en langid).

Modèles préparés mais NON exécutés ici (dépendances absentes) :
- XLM-RoBERTa fine-tuné : scripts/train_xlmr.py --task language
- fastText officiel      : scripts/train_fasttext_lang.py
"""
import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .text_utils import normalize_text


def _norm_keep_case(t):
    # pour la langue on garde l'information arabe/latin mais on normalise les variantes
    return normalize_text(t)


class LanguageDetector:
    def __init__(self, kind="lr", C=10.0):
        self.kind = kind
        if kind == "lr":
            self.name = "Char n-grammes + LogReg (type fastText)"
            vec = TfidfVectorizer(preprocessor=_norm_keep_case, analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)
            clf = LogisticRegression(C=C, max_iter=5000)
        elif kind == "nb":
            self.name = "Char n-grammes + Naive Bayes"
            vec = CountVectorizer(preprocessor=_norm_keep_case, analyzer="char_wb", ngram_range=(1, 4))
            clf = MultinomialNB(alpha=0.1)
        else:
            raise ValueError(kind)
        self.model = Pipeline([("vec", vec), ("clf", clf)])

    def fit(self, texts, labels):
        self.model.fit(list(texts), list(labels))
        return self

    def predict(self, texts):
        return self.model.predict(list(texts))

    def predict_one(self, text):
        proba = self.model.predict_proba([text])[0]
        classes = self.model.classes_
        i = int(np.argmax(proba))
        return {"label": classes[i], "confidence": float(proba[i]),
                "scores": {c: float(p) for c, p in zip(classes, proba)}}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
