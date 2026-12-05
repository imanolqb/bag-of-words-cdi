"""Representaciones de texto para la aproximación clásica (scikit-learn)."""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import SnowballStemmer
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfVectorizer)

TOKEN_RE = re.compile(r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
_stemmer = SnowballStemmer("english")


@lru_cache(maxsize=200_000)
def _stem(tok: str) -> str:
    return _stemmer.stem(tok)


def stem_analyzer(text: str) -> list[str]:
    toks = [t for t in TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]
    toks = [_stem(t) for t in toks]
    return toks + [a + " " + b for a, b in zip(toks, toks[1:])]


def concept_analyzer(text: str) -> list[str]:
    """Cada concepto (p. ej. 'Pattern recognition (psychology)') es un único término."""
    return [k.strip().lower() for k in text.split(";") if k.strip()]


def text_vectorizer(kind: str = "tfidf", ngram=(1, 2), min_df: int = 2,
                    stop_words="english", stem: bool = False, sublinear: bool = True,
                    max_df: float = 0.95):
    if kind == "bow":
        return CountVectorizer(lowercase=True, stop_words=stop_words, ngram_range=ngram,
                               min_df=min_df, max_df=max_df, token_pattern=TOKEN_RE.pattern)
    if kind == "char":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_df=max_df,
                               sublinear_tf=sublinear, lowercase=True, max_features=300_000)
    if stem:
        return TfidfVectorizer(analyzer=stem_analyzer, min_df=min_df, max_df=max_df,
                               sublinear_tf=sublinear)
    return TfidfVectorizer(lowercase=True, stop_words=stop_words, ngram_range=ngram,
                           min_df=min_df, max_df=max_df, sublinear_tf=sublinear,
                           token_pattern=TOKEN_RE.pattern)


def build_features(fields: str, kind: str = "tfidf", concepts_as_tokens: bool = False,
                   **kw):
    """Devuelve un transformador que recibe un DataFrame con title/abstract/keywords.

    fields: combinación de T (título), A (resumen) y K (conceptos/palabras clave).
    Si concepts_as_tokens=True, K se vectoriza aparte con un término por concepto.
    """
    text_cols = [c for f, c in (("T", "title"), ("A", "abstract"), ("K", "keywords"))
                 if f in fields and not (f == "K" and concepts_as_tokens)]
    transformers = []
    if text_cols:
        transformers.append(("text", text_vectorizer(kind, **kw), "text_" + "".join(c[0] for c in text_cols)))
    if "K" in fields and concepts_as_tokens:
        vec = (CountVectorizer if kind == "bow" else TfidfVectorizer)(
            analyzer=concept_analyzer, min_df=2, **({} if kind == "bow" else {"sublinear_tf": True}))
        transformers.append(("concepts", vec, "keywords"))
    return ColumnTransformer(transformers), text_cols


def add_text_columns(df, text_cols):
    df = df.copy()
    name = "text_" + "".join(c[0] for c in text_cols)
    if text_cols and name not in df:
        df[name] = df[text_cols].astype(str).agg(" . ".join, axis=1)
    return df
