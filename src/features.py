"""Représentations textuelles partagées (TF-IDF n-grammes de caractères + mots).

Les n-grammes de caractères sont adaptés au multilingue et à l'arabizi ("b9addech", "7awel") :
ils capturent des morceaux de mots sans dictionnaire, comme le fait fastText.
"""
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

from .text_utils import normalize_text


def char_word_tfidf(char_range=(2, 5), word_range=(1, 2), min_df=1):
    return FeatureUnion([
        ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb",
                                 ngram_range=char_range, sublinear_tf=True, min_df=min_df)),
        ("word", TfidfVectorizer(preprocessor=normalize_text, analyzer="word",
                                 token_pattern=r"(?u)\b\w+\b", ngram_range=word_range,
                                 sublinear_tf=True, min_df=min_df)),
    ])


def dense_embedder(n_components=50, max_df=1.0, normalize=True, seed=42):
    """Embedding dense = TF-IDF mots -> SVD (analyse sémantique latente, LSA) -> normalisation L2.

    Utilisé uniquement comme repli pour le filtre Isolation Forest quand XLM-R est indisponible.
    """
    tfidf = TfidfVectorizer(preprocessor=normalize_text, analyzer="word", token_pattern=r"(?u)\b\w+\b",
                            sublinear_tf=True, min_df=2, max_df=max_df)
    steps = [("tfidf", tfidf), ("svd", TruncatedSVD(n_components=n_components, random_state=seed))]
    if normalize:
        steps.append(("l2", Normalizer()))
    return Pipeline(steps)
