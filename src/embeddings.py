"""Embeddings de phrases pour le filtre voyage / hors voyage.

- backend "xlmr" : embeddings XLM-RoBERTa (moyenne des tokens, normalisés L2), mis en cache dans
  data/processed/embeddings_xlmr.npz pour ne les calculer qu'une fois. Nécessite torch + transformers.
- backend "lsa"  : repli quand torch/transformers sont absents : TF-IDF mots -> SVD -> L2.
  Ce n'est pas un modèle de plus : c'est la même représentation que celle déjà utilisée par le projet.
- backend "auto" : xlmr si disponible, sinon lsa (le backend réellement utilisé est enregistré
  dans le modèle et dans reports/results.json).
"""
import numpy as np

from .config import DATA_PROCESSED

XLMR_CACHE = DATA_PROCESSED / "embeddings_xlmr.npz"


def xlmr_available():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


class SentenceEmbedder:
    def __init__(self, backend="auto", lsa_dim=50):
        if backend == "auto":
            backend = "xlmr" if xlmr_available() else "lsa"
        self.backend, self.lsa_dim = backend, lsa_dim
        self._xlmr = None
        self._cache = {}

    @property
    def label(self):
        return "XLM-RoBERTa (moyenne des tokens)" if self.backend == "xlmr" else "TF-IDF → SVD (repli, XLM-R indisponible)"

    # ---------------------------------------------------------------- LSA
    def fit(self, texts):
        if self.backend == "lsa":
            from .features import dense_embedder
            self.lsa = dense_embedder(n_components=self.lsa_dim).fit(list(texts))
        return self

    def known_terms(self, texts):
        """LSA seulement : nombre de mots connus du vocabulaire voyage (0 = requête inconnue)."""
        if self.backend != "lsa":
            return np.ones(len(list(texts)), dtype=int)
        return self.lsa.named_steps["tfidf"].transform(list(texts)).getnnz(axis=1)

    # ---------------------------------------------------------------- XLM-R
    def _load_xlmr_cache(self):
        if not self._cache and XLMR_CACHE.exists():
            d = np.load(XLMR_CACHE, allow_pickle=True)
            self._cache = dict(zip(d["texts"].tolist(), d["vectors"]))

    def _save_xlmr_cache(self):
        XLMR_CACHE.parent.mkdir(parents=True, exist_ok=True)
        texts = list(self._cache)
        np.savez_compressed(XLMR_CACHE, texts=np.array(texts, dtype=object),
                            vectors=np.stack([self._cache[t] for t in texts]))

    def transform(self, texts):
        texts = list(texts)
        if self.backend == "lsa":
            return self.lsa.transform(texts)
        self._load_xlmr_cache()
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if self._xlmr is None:
                from .transformer_models import XLMREmbedder
                self._xlmr = XLMREmbedder()
            self._cache.update(zip(missing, self._xlmr.encode(missing)))
            if len(missing) > 1:  # lot (entraînement / évaluation) -> on met à jour le cache disque
                self._save_xlmr_cache()
        return np.stack([self._cache[t] for t in texts])

    def __getstate__(self):  # on ne sauvegarde pas le réseau XLM-R dans le .joblib
        state = self.__dict__.copy()
        state["_xlmr"], state["_cache"] = None, {}
        return state
