"""Utilidades compartidas: rutas, carga del corpus, particiones y métricas.

Todas las rutas se resuelven respecto a la raíz del repositorio, de modo que los
scripts funcionan con independencia del directorio desde el que se lancen.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs" / "report" / "figures"
TABLES_DIR = ROOT / "docs" / "report" / "tables"

LABELS = [1, 2, 3, 5]
JOURNAL_NAMES = {
    1: "Applied Ergonomics",
    2: "Neural Networks",
    3: "Expert Systems with Applications",
    5: "Pattern Recognition",
}
SHORT_NAMES = {1: "AE", 2: "NN", 3: "ESWA", 5: "PR"}

# Partición temporal: se entrena con 2020-2022, se valida con 2023 y 2024 se
# reserva como prueba final (simula la llegada de artículos nuevos).
TRAIN_YEARS = (2020, 2021, 2022)
VAL_YEARS = (2023,)
TEST_YEARS = (2024,)

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_corpus(variant: str = "strict") -> pd.DataFrame:
    """Carga el corpus limpio.

    variant="strict": solo artículos cuyo DOI pertenece a la revista asignada.
    variant="as_supplied": todo lo que hay en cada carpeta (incluye Pattern
    Recognition Letters, capítulos de libro y ESWA: X), sin duplicados.
    """
    df = pd.read_csv(PROCESSED_DIR / "corpus.csv.gz", keep_default_na=False)
    df = df[df["excluded_reason"].isin(["", "other_venue"])] if variant == "as_supplied" \
        else df[df["excluded_reason"] == ""]
    df = df.copy()
    df["journal_id"] = df["journal_id"].astype(int)
    df["year"] = df["year"].astype(int)
    return df.reset_index(drop=True)


def temporal_split(df: pd.DataFrame, final: bool = False):
    """Devuelve (train, eval).

    final=False -> train 2020-2022, eval 2023 (selección de modelos).
    final=True  -> train 2020-2023, eval 2024 (prueba final, una sola vez).
    Se eliminan de eval los artículos cuyo título o resumen normalizado aparece
    en train (posibles reediciones o duplicados con distinto DOI).
    """
    if final:
        tr = df[df.year.isin(TRAIN_YEARS + VAL_YEARS)]
        ev = df[df.year.isin(TEST_YEARS)]
    else:
        tr = df[df.year.isin(TRAIN_YEARS)]
        ev = df[df.year.isin(VAL_YEARS)]
    seen = set(tr["title_norm"]) | set(tr["abstract_norm"])
    leak = ev["title_norm"].isin(seen) | ev["abstract_norm"].isin(seen)
    return tr.reset_index(drop=True), ev[~leak].reset_index(drop=True)


FIELDS = {
    "T": ["title"],
    "A": ["abstract"],
    "K": ["keywords"],
    "TA": ["title", "abstract"],
    "TAK": ["title", "abstract", "keywords"],
}


def make_text(df: pd.DataFrame, fields: str = "TAK") -> list[str]:
    cols = FIELDS[fields]
    return df[cols].astype(str).agg(" . ".join, axis=1).tolist()


def evaluate(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True,
                                zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted"),
        "per_class": {str(c): {k: rep[str(c)][k] for k in ("precision", "recall", "f1-score", "support")}
                      for c in LABELS},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def bootstrap_macro_f1(y_true, pred_a, pred_b=None, n: int = 2000, seed: int = SEED):
    """IC 95 % por bootstrap del F1 macro (o de la diferencia A-B, pareada)."""
    rng = np.random.default_rng(seed)
    y_true, pred_a = np.asarray(y_true), np.asarray(pred_a)
    pred_b = None if pred_b is None else np.asarray(pred_b)
    m = len(y_true)
    vals = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        fa = f1_score(y_true[idx], pred_a[idx], labels=LABELS, average="macro")
        if pred_b is not None:
            fa -= f1_score(y_true[idx], pred_b[idx], labels=LABELS, average="macro")
        vals[i] = fa
    lo, hi = np.percentile(vals, [2.5, 97.5])
    out = {"low": float(lo), "high": float(hi)}
    if pred_b is not None:
        out["p_le_0"] = float((vals <= 0).mean())
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)
