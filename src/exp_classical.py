"""Experimentos de la aproximación clásica (scikit-learn).

Uso:
  python src/exp_classical.py --stage val    # selección: train 2020-2022, valida 2023
  python src/exp_classical.py --stage test   # final: train 2020-2023, prueba 2024

En la fase val se evalúan todas las configuraciones y se ajusta C en 2023.
En la fase test se reentrenan, con el C elegido en validación, las
configuraciones listadas en TEST_CONFIGS y se evalúan una única vez en 2024.
Resultados en results/classical/.
"""
from __future__ import annotations

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from offsets import OffsetTunedClassifier
from common import RESULTS_DIR, ROOT, evaluate, load_corpus, save_json, temporal_split
from features import add_text_columns, build_features

OUT = RESULTS_DIR / "classical"


def clf_factory(name: str, C: float, balanced: bool, offsets: bool = False):
    if offsets:
        return OffsetTunedClassifier(clf_factory(name, C, balanced))
    cw = "balanced" if balanced else None
    if name == "mnb":
        return MultinomialNB(alpha=C)
    if name == "cnb":
        return ComplementNB(alpha=C)
    if name == "logreg":
        return LogisticRegression(C=C, max_iter=3000, class_weight=cw)
    if name == "linsvm":
        return LinearSVC(C=C, class_weight=cw)
    raise ValueError(name)


# Rejilla de C (o alpha para NB) explorada en validación.
GRID = {"mnb": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "cnb": [0.1, 0.3, 1.0],
        "logreg": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300], "linsvm": [0.03, 0.1, 0.3, 1.0, 3.0]}

# Cada configuración: id, descripción, features, clasificador, balanceo.
CONFIGS = [
    # --- Bloque 1: punto de partida Bag of Words (conteos) ---
    dict(id="bow_mnb", desc="BoW (conteos, unigramas) + MultinomialNB", fields="TAK",
         feat=dict(kind="bow", ngram=(1, 1)), clf="mnb", balanced=False),
    dict(id="bow_logreg", desc="BoW (conteos, unigramas) + Regresión logística", fields="TAK",
         feat=dict(kind="bow", ngram=(1, 1)), clf="logreg", balanced=True),
    # --- Configuración del trabajo original, con el nuevo protocolo ---
    dict(id="legacy_tfidf_linsvm", desc="Original: TF-IDF 1-2g (sin sublinear) + LinearSVC C=1",
         fields="TAK", feat=dict(kind="tfidf", ngram=(1, 2), sublinear=False), clf="linsvm",
         balanced=False, fixed_C=1.0),
    # --- Bloque 2: TF-IDF + clasificadores lineales ---
    dict(id="tfidf_cnb", desc="TF-IDF 1-2g + ComplementNB", fields="TAK",
         feat=dict(kind="tfidf"), clf="cnb", balanced=False),
    dict(id="tfidf_logreg", desc="TF-IDF 1-2g + Regresión logística (balanced)", fields="TAK",
         feat=dict(kind="tfidf"), clf="logreg", balanced=True),
    dict(id="tfidf_linsvm", desc="TF-IDF 1-2g + LinearSVC", fields="TAK",
         feat=dict(kind="tfidf"), clf="linsvm", balanced=False),
    dict(id="tfidf_linsvm_bal", desc="TF-IDF 1-2g + LinearSVC (balanced)", fields="TAK",
         feat=dict(kind="tfidf"), clf="linsvm", balanced=True),
    # --- Bloque 3: preprocesado ---
    dict(id="tfidf_linsvm_bal_uni", desc="TF-IDF unigramas + LinearSVC (balanced)", fields="TAK",
         feat=dict(kind="tfidf", ngram=(1, 1)), clf="linsvm", balanced=True),
    dict(id="tfidf_linsvm_bal_stem", desc="TF-IDF 1-2g con stemming Snowball + LinearSVC (balanced)",
         fields="TAK", feat=dict(kind="tfidf", stem=True), clf="linsvm", balanced=True),
    dict(id="tfidf_linsvm_bal_nostop", desc="TF-IDF 1-2g sin eliminar stopwords + LinearSVC (balanced)",
         fields="TAK", feat=dict(kind="tfidf", stop_words=None), clf="linsvm", balanced=True),
    dict(id="tfidf_linsvm_bal_concepts", desc="TF-IDF 1-2g (T+A) + conceptos como términos + LinearSVC (balanced)",
         fields="TAK", feat=dict(kind="tfidf"), concepts_as_tokens=True, clf="linsvm", balanced=True),
    dict(id="tfidf_linsvm_bal_nostop_offsets",
         desc="TF-IDF 1-2g sin stopwords + LinearSVC (balanced) + umbrales por clase ajustados por VC interna",
         fields="TAK", feat=dict(kind="tfidf", stop_words=None), clf="linsvm", balanced=True, offsets=True),
    dict(id="tfidf_char_linsvm_bal", desc="TF-IDF n-gramas de caracteres (3-5) + LinearSVC (balanced)",
         fields="TAK", feat=dict(kind="char"), clf="linsvm", balanced=True),
    # --- Bloque 4: aportación de cada campo ---
    *[dict(id=f"fields_{f}", desc=f"Campos {f}: TF-IDF 1-2g + LinearSVC (balanced)", fields=f,
           feat=dict(kind="tfidf"), clf="linsvm", balanced=True) for f in ["T", "A", "K", "TA"]],
    *[dict(id=f"fields_{f}_logreg", desc=f"Campos {f}: TF-IDF 1-2g + Regresión logística (balanced)",
           fields=f, feat=dict(kind="tfidf"), clf="logreg", balanced=True) for f in ["TA"]],
]
CONFIG_BY_ID = {c["id"]: c for c in CONFIGS}


def make_pipeline(cfg: dict, C: float):
    feats, text_cols = build_features(cfg["fields"], concepts_as_tokens=cfg.get("concepts_as_tokens", False),
                                      **cfg["feat"])
    return Pipeline([("features", feats), ("clf", clf_factory(cfg["clf"], C, cfg["balanced"], cfg.get("offsets", False)))]), text_cols


def fit_predict(cfg, C, tr, ev):
    pipe, text_cols = make_pipeline(cfg, C)
    tr, ev = add_text_columns(tr, text_cols), add_text_columns(ev, text_cols)
    t0 = time.time()
    pipe.fit(tr, tr["journal_id"].values)
    fit_s = time.time() - t0
    return pipe, pipe.predict(ev), fit_s


def stage_val(variant: str):
    df = load_corpus(variant)
    tr, ev = temporal_split(df, final=False)
    print(f"[val] corpus={variant} train={len(tr)} val={len(ev)}")
    rows, preds = [], {"doi": ev["doi"], "y_true": ev["journal_id"]}
    for cfg in CONFIGS:
        grid = [cfg["fixed_C"]] if "fixed_C" in cfg else GRID[cfg["clf"]]
        best = None
        for C in grid:
            _, yp, fit_s = fit_predict(cfg, C, tr, ev)
            m = evaluate(ev["journal_id"], yp)
            rows.append(dict(config=cfg["id"], desc=cfg["desc"], fields=cfg["fields"], C=C,
                             macro_f1=m["macro_f1"], accuracy=m["accuracy"], fit_seconds=fit_s,
                             **{f"f1_{k}": v["f1-score"] for k, v in m["per_class"].items()}))
            if best is None or m["macro_f1"] > best[0]:
                best = (m["macro_f1"], C, yp)
        preds[cfg["id"]] = best[2]
        print(f"  {cfg['id']:<28} best C={best[1]:<6} macroF1={best[0]:.4f}")
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"val_grid_{variant}.csv", index=False)
    best_rows = res.loc[res.groupby("config")["macro_f1"].idxmax()].set_index("config").loc[[c["id"] for c in CONFIGS]]
    best_rows.to_csv(OUT / f"val_best_{variant}.csv")
    pd.DataFrame(preds).to_csv(OUT / f"val_predictions_{variant}.csv", index=False)


# Configuraciones que pasan a la prueba final (decididas tras la validación).
# Modelo clásico final: tfidf_linsvm_bal_nostop (el de mayor F1 macro en
# validación salvo la variante con umbrales, cuya ganancia +0.0015 no es
# significativa; se prefiere la más simple).
FINAL_CLASSICAL = "tfidf_linsvm_bal_nostop"
TEST_CONFIGS = ["bow_mnb", "bow_logreg", "legacy_tfidf_linsvm", "tfidf_cnb", "tfidf_logreg",
                "tfidf_linsvm", "tfidf_linsvm_bal", "tfidf_linsvm_bal_nostop",
                "tfidf_linsvm_bal_nostop_offsets", "tfidf_linsvm_bal_stem", "tfidf_char_linsvm_bal",
                "tfidf_linsvm_bal_concepts",
                "fields_T", "fields_A", "fields_K", "fields_TA", "fields_TA_logreg"]


def stage_test(variant: str, save_model: str | None):
    best = pd.read_csv(OUT / f"val_best_{variant}.csv", index_col=0)
    df = load_corpus(variant)
    tr, ev = temporal_split(df, final=True)
    print(f"[test] corpus={variant} train={len(tr)} test={len(ev)}")
    preds = {"doi": ev["doi"], "y_true": ev["journal_id"]}
    rows, metrics = [], {}
    for cid in TEST_CONFIGS:
        cfg, C = CONFIG_BY_ID[cid], float(best.loc[cid, "C"])
        pipe, yp, fit_s = fit_predict(cfg, C, tr, ev)
        m = evaluate(ev["journal_id"], yp)
        metrics[cid] = dict(C=C, **m)
        preds[cid] = yp
        rows.append(dict(config=cid, desc=cfg["desc"], C=C, macro_f1=m["macro_f1"],
                         accuracy=m["accuracy"], weighted_f1=m["weighted_f1"], fit_seconds=fit_s,
                         **{f"f1_{k}": v["f1-score"] for k, v in m["per_class"].items()}))
        print(f"  {cid:<28} C={C:<6} macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f}")
        if cid == save_model:
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump(pipe, ROOT / "models" / f"classical_{cid}.joblib")
    pd.DataFrame(rows).to_csv(OUT / f"test_results_{variant}.csv", index=False)
    pd.DataFrame(preds).to_csv(OUT / f"test_predictions_{variant}.csv", index=False)
    save_json(metrics, OUT / f"test_metrics_{variant}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--corpus", choices=["strict", "as_supplied"], default="strict")
    ap.add_argument("--save-model", default=None, help="id de configuración a guardar en models/")
    a = ap.parse_args()
    np.random.seed(42)
    stage_val(a.corpus) if a.stage == "val" else stage_test(a.corpus, a.save_model)
