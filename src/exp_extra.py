"""Experimentos adicionales tras la primera versión (diciembre 2026).

Uso:  python src/exp_extra.py

  1. Ponderación temporal: cada artículo de entrenamiento pesa decay^(año_max - año),
     para dar más importancia a los años recientes (ataca la deriva temporal).
  2. Ensamble: media ponderada de las puntuaciones estandarizadas de la SVM final y
     del MLP sobre TF-IDF (PyTorch).
  3. Acierto top-2: fracción de artículos cuya revista real está entre las dos
     primeras recomendadas.

Como siempre, decay y el peso del ensamble se eligen en validación (train 2020-2022,
val 2023) y después se evalúa una sola vez en 2024 (train 2020-2023).
Resultados en results/extra/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import exp_neural as en
from common import LABELS, RESULTS_DIR, bootstrap_macro_f1, evaluate, load_corpus, make_text, save_json, temporal_split
from exp_classical import CONFIG_BY_ID, FINAL_CLASSICAL, make_pipeline
from features import add_text_columns

OUT = RESULTS_DIR / "extra"
DECAYS = [1.0, 0.85, 0.7, 0.5, 0.3]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]  # peso de la SVM en el ensamble (1 = solo SVM)
LAB = np.array(LABELS)


def svm_scores(tr, ev, decay=1.0):
    pipe, cols = make_pipeline(CONFIG_BY_ID[FINAL_CLASSICAL], 1.0)
    w = decay ** (tr["year"].max() - tr["year"].values)
    pipe.fit(add_text_columns(tr, cols), tr["journal_id"].values, clf__sample_weight=w)
    return pipe.decision_function(add_text_columns(ev, cols))


def mlp_logits(tr, ev, epochs, seed=0):
    Xtr, Xev, D = en.prepare("tfidf_mlp", make_text(tr), make_text(ev))
    model, _, _ = en.train("tfidf_mlp", Xtr, tr["journal_id"].values, D, seed, epochs)
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in en.batches(Xev, None, 256, False, None):
            out.append(torch.log_softmax(model(xb), 1).numpy())
    return np.concatenate(out)


def zs(S):
    return (S - S.mean()) / S.std()


def topk(y, S, k=2):
    top = LAB[np.argsort(S, 1)[:, ::-1][:, :k]]
    hit = (top == np.asarray(y)[:, None]).any(1)
    per = {str(c): float(hit[np.asarray(y) == c].mean()) for c in LABELS}
    return float(hit.mean()), per


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_corpus("strict")
    epochs = int(pd.read_csv(RESULTS_DIR / "neural" / "val_summary.csv", index_col=0).loc["tfidf_mlp", "epochs_selected"])
    log = {}

    # ---------------- validación
    tr, ev = temporal_split(df, final=False)
    y = ev["journal_id"].values
    rows = []
    S_by_decay = {}
    for d in DECAYS:
        S = svm_scores(tr, ev, d)
        S_by_decay[d] = S
        rows.append(dict(experiment="decay", value=d, macro_f1=evaluate(y, LAB[S.argmax(1)])["macro_f1"]))
        print(f"[val] decay={d}: {rows[-1]['macro_f1']:.4f}", flush=True)
    best_decay = max((r for r in rows if r["experiment"] == "decay"), key=lambda r: r["macro_f1"])["value"]
    M = mlp_logits(tr, ev, epochs)
    for a in ALPHAS:
        S = a * zs(S_by_decay[best_decay]) + (1 - a) * zs(M)
        rows.append(dict(experiment="ensemble_alpha", value=a, macro_f1=evaluate(y, LAB[S.argmax(1)])["macro_f1"]))
        print(f"[val] alpha={a}: {rows[-1]['macro_f1']:.4f}", flush=True)
    val = pd.DataFrame(rows)
    val.to_csv(OUT / "val_results.csv", index=False)
    ens = val[val.experiment == "ensemble_alpha"]
    best_alpha = float(ens.loc[ens.macro_f1.idxmax(), "value"])
    log.update(best_decay=best_decay, best_alpha=best_alpha, mlp_epochs=epochs)

    # ---------------- prueba final (una vez)
    tr, ev = temporal_split(df, final=True)
    y = ev["journal_id"].values
    S0 = svm_scores(tr, ev, 1.0)            # modelo final actual
    Sd = svm_scores(tr, ev, best_decay)     # con ponderación temporal
    M = mlp_logits(tr, ev, epochs)
    Se = best_alpha * zs(Sd) + (1 - best_alpha) * zs(M)
    preds = {"doi": ev["doi"].values, "y_true": y, "svm_final": LAB[S0.argmax(1)],
             "svm_decay": LAB[Sd.argmax(1)], "ensemble": LAB[Se.argmax(1)]}
    pd.DataFrame(preds).to_csv(OUT / "test_predictions.csv", index=False)
    res = {}
    for name, S in [("svm_final", S0), ("svm_decay", Sd), ("ensemble", Se), ("mlp_seed0", M)]:
        m = evaluate(y, LAB[S.argmax(1)])
        t2, t2c = topk(y, S, 2)
        res[name] = dict(macro_f1=m["macro_f1"], accuracy=m["accuracy"], top2_accuracy=t2, top2_recall_by_class=t2c,
                         f1_by_class={k: v["f1-score"] for k, v in m["per_class"].items()})
        print(f"[test] {name}: macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} top2={t2:.4f}", flush=True)
    for name in ["svm_decay", "ensemble"]:
        res[name]["diff_vs_svm_final"] = bootstrap_macro_f1(y, preds[name], preds["svm_final"], n=1000)
        res[name]["diff_vs_svm_final"]["point"] = res[name]["macro_f1"] - res["svm_final"]["macro_f1"]
    log["test"] = res
    save_json(log, OUT / "results.json")
    print(log)


if __name__ == "__main__":
    main()
