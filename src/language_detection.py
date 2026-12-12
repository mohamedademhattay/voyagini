"""Détection de la langue : fr, en, ar, tn_ar (tunisien en graphie arabe), tn_lat (tunisien en graphie latine).

Modèle : n-grammes de caractères (1 à 4, dans les mots) + Naive Bayes multinomial.
Les n-grammes de caractères repèrent ce qui distingue le tunisien latin (« 9 », « 7 », « 3 », « ech »)
du français et de l'anglais, et le dialecte tunisien de l'arabe standard (« باش », « نحب », « برشا »).
Pourquoi Naive Bayes : sur le challenge v1, il faisait mieux (F1 1,000) que la régression logistique
(0,989) et que XLM-RoBERTa fine-tuné (0,956), pour un modèle de moins d'un Mo. La régression
logistique a été retirée du projet.
"""
import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .text_utils import normalize_text


class LanguageDetector:
    name = "Char n-grammes + Naive Bayes"

    def __init__(self, alpha=0.1, ngram_range=(1, 4)):
        self.alpha, self.ngram_range = alpha, ngram_range
        self.model = Pipeline([
            ("vec", CountVectorizer(preprocessor=normalize_text, analyzer="char_wb", ngram_range=ngram_range)),
            ("clf", MultinomialNB(alpha=alpha))])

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
