"""MODULE 2 — Filtre voyage / hors voyage.

Modèle principal : TravelFilter = régression logistique binaire sur TF-IDF (n-grammes de caractères + mots).
  - Entraîné sur des exemples des DEUX classes : requêtes voyage + requêtes hors voyage
    (train du CSV + data/raw/filter_augmentation.tsv, uniquement en entraînement).
  - score = probabilité que la requête concerne le voyage ; décision : score >= 0,5 -> voyage.
  - Requête inconnue (aucun mot du vocabulaire appris) -> rejet explicite.
  Pourquoi ce choix : avec ces données, Isolation Forest (non supervisé) acceptait ~73 % des requêtes
  hors sujet, car celles-ci ressemblent aux requêtes voyage dans l'espace TF-IDF. Un modèle qui voit
  des exemples hors voyage apprend directement la frontière entre les deux (voir README, section 6).

Modèles de comparaison (détection de nouveauté, entraînés sur le voyage seul) :
  - OneClassSVMFilter : One-Class SVM sur embeddings (demandé par le cahier des charges) ;
  - IsolationForestFilter : Isolation Forest.
"""
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import OneClassSVM

from .embeddings import SentenceEmbedder
from .features import char_word_tfidf

UNKNOWN_SCORE = -1.0


class TravelFilter:
    name = "Régression logistique (TF-IDF caractères + mots)"

    def __init__(self, C=10.0, threshold=0.5):
        self.C, self.threshold = C, threshold

    def fit(self, texts, labels):
        self.vec = char_word_tfidf()
        X = self.vec.fit_transform(list(texts))
        self.clf = LogisticRegression(C=self.C, max_iter=5000, class_weight="balanced").fit(X, list(labels))
        return self

    def known_terms(self, texts):
        """Nombre de mots de la requête connus du vocabulaire appris (0 = requête inconnue)."""
        return self.vec.transformer_list[1][1].transform(list(texts)).getnnz(axis=1)

    def score(self, texts):
        texts = list(texts)
        p = self.clf.predict_proba(self.vec.transform(texts))[:, list(self.clf.classes_).index(1)]
        return np.where(self.known_terms(texts) == 0, UNKNOWN_SCORE, p)

    def predict(self, texts):
        """1 = voyage, 0 = hors voyage"""
        return (self.score(texts) >= self.threshold).astype(int)

    def predict_one(self, text):
        s = float(self.score([text])[0])
        return {"is_travel": s >= self.threshold, "score": s, "threshold": self.threshold,
                "unknown": bool(self.known_terms([text])[0] == 0)}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


class OneClassSVMFilter:
    """Comparaison demandée par le cahier des charges : One-Class SVM sur embeddings.

    - Embeddings : TF-IDF mots -> SVD -> L2 (src/embeddings.py, backend "lsa"). Les embeddings
      XLM-RoBERTa bruts (moyenne des tokens) donnaient un F1 bien plus faible lors des essais.
    - Entraîné UNIQUEMENT sur des requêtes voyage (détection de nouveauté) : il trace une frontière
      autour d'elles. score = decision_function ; score >= 0 -> voyage, score < 0 -> hors voyage.
    - nu (part de requêtes voyage laissées hors de la frontière), gamma (largeur du noyau RBF) et la
      dimension SVD sont choisis sur le jeu de réglage (validation + hors voyage du train), jamais
      sur le test ni le challenge. Les requêtes hors voyage ne servent qu'à ce choix.
    """
    NUS, GAMMAS, DIMS = (0.02, 0.05, 0.1, 0.2), ("scale", 0.5, 1.0, 2.0), (20, 50)
    name = "One-Class SVM (TF-IDF → SVD)"
    threshold = 0.0

    def _fit_one(self, travel_texts, nu, gamma, dim):
        embedder = SentenceEmbedder("lsa", lsa_dim=dim).fit(travel_texts)
        svm = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma).fit(embedder.transform(travel_texts))
        return embedder, svm

    def fit(self, travel_texts, tune_texts, tune_labels):
        travel_texts, tune_texts = list(travel_texts), list(tune_texts)
        self.search_ = []
        best = None
        for dim in self.DIMS:
            for nu in self.NUS:
                for gamma in self.GAMMAS:
                    embedder, svm = self._fit_one(travel_texts, nu, gamma, dim)
                    self.embedder, self.svm = embedder, svm
                    f1 = f1_score(tune_labels, self.predict(tune_texts), average="macro")
                    self.search_.append({"dim": dim, "nu": nu, "gamma": gamma, "f1_macro": round(f1, 4)})
                    if best is None or f1 > best[0]:
                        best = (f1, embedder, svm, {"dim": dim, "nu": nu, "gamma": gamma})
        _, self.embedder, self.svm, self.params_ = best
        return self

    def score(self, texts):
        texts = list(texts)
        s = self.svm.decision_function(self.embedder.transform(texts))
        # requête sans aucun mot connu -> vecteur nul, qui tomberait DANS la frontière : rejet explicite
        return np.where(self.embedder.known_terms(texts) == 0, UNKNOWN_SCORE, s)

    def predict(self, texts):
        return (self.score(texts) >= self.threshold).astype(int)

    def predict_one(self, text):
        s = float(self.score([text])[0])
        return {"is_travel": s >= self.threshold, "score": s, "threshold": self.threshold,
                "unknown": bool(self.embedder.known_terms([text])[0] == 0)}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


class IsolationForestFilter:
    """Comparaison : détection d'anomalies entraînée sur les requêtes voyage uniquement.
    score = score_samples (haut = proche du voyage) ; seuil = quantile des scores voyage du train,
    choisi pour maximiser le F1 macro sur un jeu de réglage (jamais test ni challenge)."""
    QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)

    def __init__(self, backend="auto", n_estimators=300, seed=42):
        self.embedder = SentenceEmbedder(backend)
        self.forest = IsolationForest(n_estimators=n_estimators, random_state=seed)
        self.threshold = None

    @property
    def name(self):
        return f"Isolation Forest ({self.embedder.label})"

    def fit(self, travel_texts):
        travel_texts = list(travel_texts)
        X = self.embedder.fit(travel_texts).transform(travel_texts)
        self.forest.fit(X)
        self.train_scores_ = self.forest.score_samples(X)
        return self

    def score(self, texts):
        texts = list(texts)
        s = self.forest.score_samples(self.embedder.transform(texts))
        return np.where(self.embedder.known_terms(texts) == 0, UNKNOWN_SCORE, s)

    def choose_threshold(self, texts, labels):
        s, labels = self.score(texts), np.asarray(labels)
        self.threshold_search_ = []
        for q in self.QUANTILES:
            thr = float(np.quantile(self.train_scores_, q))
            f1 = f1_score(labels, (s >= thr).astype(int), average="macro")
            self.threshold_search_.append({"quantile": q, "threshold": round(thr, 4), "f1_macro": round(f1, 4)})
        best = max(self.threshold_search_, key=lambda r: r["f1_macro"])
        self.threshold, self.quantile_ = best["threshold"], best["quantile"]
        return self

    def predict(self, texts):
        return (self.score(texts) >= self.threshold).astype(int)

    def predict_one(self, text):
        s = float(self.score([text])[0])
        return {"is_travel": s >= self.threshold, "score": s, "threshold": self.threshold,
                "unknown": bool(self.embedder.known_terms([text])[0] == 0)}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
