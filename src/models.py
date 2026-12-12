"""Les deux approches comparées.

A — TF-IDF (mots 1-2 grammes + n-grammes de caractères) + régression logistique.
B — Embeddings multilingues (sentence-transformers, gelés) + régression logistique.
Les deux sont entraînés uniquement sur l'anglais (UCI).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from .preprocess import normalize_many, normalize_many_nocue

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def build_tfidf_model(use_placeholders: bool = True) -> Pipeline:
    """use_placeholders=False : ablation sans les jetons <url>/<money>/<phone>."""
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                                 token_pattern=r"<\w+>|\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([
        ("norm", FunctionTransformer(normalize_many if use_placeholders else normalize_many_nocue)),
        ("feats", feats),
        ("clf", LogisticRegression(class_weight="balanced", C=10, max_iter=3000)),
    ])


_ENCODERS: dict = {}


def get_encoder(name: str = EMBED_MODEL_NAME):
    """Charge (une seule fois) l'encodeur sentence-transformers."""
    if name not in _ENCODERS:
        from sentence_transformers import SentenceTransformer
        _ENCODERS[name] = SentenceTransformer(name, device="cpu")
    return _ENCODERS[name]


class EmbeddingModel(BaseEstimator, ClassifierMixin):
    """Embeddings multilingues gelés + régression logistique (interface scikit-learn)."""

    def __init__(self, encoder_name: str = EMBED_MODEL_NAME, C: float = 1.0):
        self.encoder_name = encoder_name
        self.C = C

    def _encode(self, texts) -> np.ndarray:
        texts = normalize_many(texts)
        return get_encoder(self.encoder_name).encode(
            list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )

    def fit(self, texts, y):
        self.clf_ = LogisticRegression(class_weight="balanced", C=self.C, max_iter=3000)
        self.clf_.fit(self._encode(texts), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf_.predict_proba(self._encode(texts))

    def predict(self, texts) -> np.ndarray:
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


def spam_proba(model, texts) -> np.ndarray:
    """Probabilité de la classe 'spam' pour une liste de textes."""
    proba = model.predict_proba(list(texts))
    idx = list(model.classes_).index("spam")
    return proba[:, idx]


def top_words(tfidf_model: Pipeline, k: int = 20) -> dict:
    """Mots (partie 'word' du TF-IDF) aux coefficients les plus forts vers spam et vers ham."""
    word_vec = tfidf_model.named_steps["feats"].transformer_list[0][1]
    vocab = word_vec.get_feature_names_out()
    clf = tfidf_model.named_steps["clf"]
    coefs = clf.coef_[0][: len(vocab)]
    sign = 1 if list(clf.classes_).index("spam") == 1 else -1
    coefs = coefs * sign
    order = np.argsort(coefs)
    return {
        "spam": [(vocab[i], float(coefs[i])) for i in order[::-1][:k]],
        "ham": [(vocab[i], float(coefs[i])) for i in order[:k]],
    }
