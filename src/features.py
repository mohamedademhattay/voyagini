"""Représentations textuelles partagées (TF-IDF n-grammes de caractères + mots).

Les n-grammes de caractères sont adaptés au multilingue et à l'arabizi ("b9addech", "7awel") :
ils capturent des morceaux de mots sans dictionnaire, comme le fait fastText.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from .text_utils import normalize_text


def char_word_tfidf(char_range=(2, 5), word_range=(1, 2), min_df=1, max_char=None, max_word=None):
    return FeatureUnion([
        ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb",
                                 ngram_range=char_range, sublinear_tf=True, min_df=min_df, max_features=max_char)),
        ("word", TfidfVectorizer(preprocessor=normalize_text, analyzer="word",
                                 token_pattern=r"(?u)\b\w+\b", ngram_range=word_range,
                                 sublinear_tf=True, min_df=min_df, max_features=max_word)),
    ])
