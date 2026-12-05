"""Ajuste de umbrales por clase para maximizar el F1 macro.

Un clasificador lineal elige argmax(score_c). Con desbalance, las clases
minoritarias quedan infra-predichas. Este envoltorio suma un desplazamiento b_c a
cada puntuación, elegido por ascenso coordenado para maximizar el F1 macro de
predicciones obtenidas con validación cruzada *dentro del conjunto de
entrenamiento* (no se usa el conjunto de validación ni el de prueba).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def _scores(est, X):
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    return est.predict_log_proba(X)


def tune_offsets(S, y, classes, grid=np.linspace(-1, 1, 41), rounds=3):
    b = np.zeros(S.shape[1])
    best = f1_score(y, classes[np.argmax(S + b, 1)], average="macro")
    for _ in range(rounds):
        for c in range(1, S.shape[1]):  # la clase 0 queda como referencia
            for v in grid:
                bb = b.copy(); bb[c] = v
                f = f1_score(y, classes[np.argmax(S + bb, 1)], average="macro")
                if f > best + 1e-9:
                    best, b = f, bb
    return b, best


class OffsetTunedClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base, cv: int = 5, random_state: int = 42):
        self.base, self.cv, self.random_state = base, cv, random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        method = "decision_function" if hasattr(self.base, "decision_function") else "predict_log_proba"
        S = cross_val_predict(clone(self.base), X, y, cv=skf, method=method)
        self.offsets_, self.cv_macro_f1_ = tune_offsets(S, y, self.classes_)
        self.est_ = clone(self.base).fit(X, y)
        return self

    def decision_function(self, X):
        return _scores(self.est_, X) + self.offsets_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), 1)]
