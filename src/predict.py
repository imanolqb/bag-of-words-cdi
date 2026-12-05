"""Recomienda una revista para un artículo nuevo con el modelo clásico final.

Uso:
  python src/predict.py --title "..." --abstract "..." --keywords "kw1; kw2"

Muestra la revista recomendada y la puntuación de cada revista (ordenadas).
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from common import JOURNAL_NAMES, ROOT
from exp_classical import FINAL_CLASSICAL
from features import add_text_columns


def recommend(title: str, abstract: str, keywords: str = ""):
    model = joblib.load(ROOT / "models" / f"classical_{FINAL_CLASSICAL}.joblib")
    df = add_text_columns(pd.DataFrame([{"title": title, "abstract": abstract, "keywords": keywords}]),
                          ["title", "abstract", "keywords"])
    scores = model.decision_function(df)[0]
    order = np.argsort(scores)[::-1]
    return [(int(model.classes_[i]), JOURNAL_NAMES[int(model.classes_[i])], float(scores[i])) for i in order]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--abstract", required=True)
    ap.add_argument("--keywords", default="")
    a = ap.parse_args()
    ranking = recommend(a.title, a.abstract, a.keywords)
    print(f"Revista recomendada: {ranking[0][0]} {ranking[0][1]}")
    for jid, name, s in ranking:
        print(f"  {jid} {name:<35} puntuación {s:+.3f}")
