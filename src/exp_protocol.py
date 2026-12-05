"""Efecto del protocolo de evaluación sobre la misma configuración del trabajo original.

Uso:  python src/exp_protocol.py

Configuración fija: TF-IDF 1-2g (stopwords inglés, min_df=2, max_df=0.95) + LinearSVC C=1,
es decir, el mejor modelo del script original. Se evalúa en:
  A) partición aleatoria 80/20 estratificada (seed 42) sobre las carpetas tal como se
     entregaron (protocolo original; debe reproducir F1 macro 0.7671 salvo por la limpieza)
  B) la misma partición aleatoria sobre el corpus estricto
  C) partición temporal (train 2020-2023, test 2024) sobre el corpus estricto
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import PROCESSED_DIR, RESULTS_DIR, evaluate, load_corpus, make_text, temporal_split


def legacy_pipe():
    return Pipeline([("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                                               min_df=2, max_df=0.95)), ("clf", LinearSVC())])


def random_split(df):
    X, y = np.array(make_text(df, "TAK")), df["journal_id"].values
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def main():
    rows = []
    # A0: dataset.csv original del repositorio (sin la limpieza nueva)
    legacy = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    X, y = legacy["text"].fillna("").values, legacy["journal_id"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = evaluate(yte, legacy_pipe().fit(Xtr, ytr).predict(Xte))
    rows.append(dict(protocol="A0 original: dataset.csv del repo, aleatoria 80/20", n_train=len(ytr),
                     n_test=len(yte), macro_f1=m["macro_f1"], accuracy=m["accuracy"]))
    for name, variant in [("A carpetas tal cual (limpias), aleatoria 80/20", "as_supplied"),
                          ("B corpus estricto, aleatoria 80/20", "strict")]:
        Xtr, Xte, ytr, yte = random_split(load_corpus(variant))
        m = evaluate(yte, legacy_pipe().fit(Xtr, ytr).predict(Xte))
        rows.append(dict(protocol=name, n_train=len(ytr), n_test=len(yte), macro_f1=m["macro_f1"],
                         accuracy=m["accuracy"]))
    tr, te = temporal_split(load_corpus("strict"), final=True)
    m = evaluate(te["journal_id"], legacy_pipe().fit(make_text(tr), tr["journal_id"]).predict(make_text(te)))
    rows.append(dict(protocol="C corpus estricto, temporal (2020-2023 -> 2024)", n_train=len(tr),
                     n_test=len(te), macro_f1=m["macro_f1"], accuracy=m["accuracy"]))
    out = pd.DataFrame(rows)
    (RESULTS_DIR / "protocol").mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_DIR / "protocol" / "protocol_comparison.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
