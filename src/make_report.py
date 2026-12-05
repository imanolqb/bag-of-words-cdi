"""Genera tablas, figuras y análisis de errores a partir de results/.

Uso:  python src/make_report.py

Requiere haber ejecutado antes build_corpus, exp_protocol, exp_classical (val y
test) y exp_neural (val y test). Escribe en docs/report/tables, docs/report/figures
y results/errors. Ninguna cifra de la memoria se escribe a mano: todas salen de aquí.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

from common import (FIGURES_DIR, LABELS, RESULTS_DIR, ROOT, SHORT_NAMES, TABLES_DIR,
                    bootstrap_macro_f1, evaluate, load_corpus, make_text, save_json, temporal_split)
from exp_classical import CONFIG_BY_ID, FINAL_CLASSICAL, make_pipeline
from exp_neural import FINAL_NEURAL
from features import add_text_columns

# Paleta categórica validada (una tonalidad fija por revista) y texto neutro.
COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894", 5: "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
TAGS = [f"{c} {SHORT_NAMES[c]}" for c in LABELS]


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def latex_table(df: pd.DataFrame, path, caption, label, colfmt=None):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    body = df.to_latex(index=False, escape=True, column_format=colfmt or "l" + "r" * (df.shape[1] - 1))
    path = TABLES_DIR / path
    path.write_text(f"% Generado por src/make_report.py\n\\begin{{table}}[htbp]\n\\centering\n\\small\n"
                    f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{adjustbox}}{{max width=\\textwidth}}\n{body}\\end{{adjustbox}}\n\\end{{table}}\n", encoding="utf-8")
    df.to_csv(path.with_suffix(".csv"), index=False)


# ----------------------------------------------------------------------------- tablas
def table_counts():
    c = pd.read_csv(RESULTS_DIR / "audit" / "counts_by_year.csv")
    c["journal_id"] = c["journal_id"].astype(str).map(
        lambda j: f"{j} {SHORT_NAMES[int(j)]}" if j.isdigit() else j)
    c = c.rename(columns={"journal_id": "Revista"})
    latex_table(c, "conteos.tex", "Artículos por revista y año en el corpus final (DOI propio de cada revista, sin duplicados).",
                "tab:conteos")
    return c


def table_protocol():
    p = pd.read_csv(RESULTS_DIR / "protocol" / "protocol_comparison.csv")
    out = pd.DataFrame({"Protocolo": p["protocol"], "Entrenamiento": p["n_train"], "Prueba": p["n_test"],
                        "F1 macro": p["macro_f1"].map(fmt), "Accuracy": p["accuracy"].map(fmt)})
    latex_table(out, "protocolo.tex", "Misma configuración del trabajo original (TF-IDF + LinearSVC) bajo distintos protocolos de evaluación.",
                "tab:protocolo", "p{7.5cm}rrrr")


def table_classical(test_preds):
    val = pd.read_csv(RESULTS_DIR / "classical" / "val_best_strict.csv")
    test = pd.read_csv(RESULTS_DIR / "classical" / "test_results_strict.csv").set_index("config")
    rows = []
    for _, r in val.iterrows():
        cid = r["config"]
        t = test.loc[cid] if cid in test.index else None
        ci = bootstrap_macro_f1(test_preds["y_true"], test_preds[cid], n=1000) if t is not None else None
        rows.append({"Id": cid, "Configuración": r["desc"], "C/alpha": f"{r['C']:g}".replace(".", ","),
                     "F1 macro val. 2023": fmt(r["macro_f1"]),
                     "F1 macro prueba 2024": fmt(t["macro_f1"]) if t is not None else "--",
                     "IC 95 % prueba": f"[{fmt(ci['low'])}; {fmt(ci['high'])}]" if ci else "--",
                     "Accuracy prueba": fmt(t["accuracy"]) if t is not None else "--"})
    out = pd.DataFrame(rows)
    latex_table(out.drop(columns="Id"), "clasico.tex",
                "Aproximación clásica: F1 macro en validación (2023, entrenando con 2020--2022) y en la prueba final (2024, entrenando con 2020--2023). IC por bootstrap (1000 remuestreos).",
                "tab:clasico", "p{6.2cm}rrrrr")
    out.to_csv(RESULTS_DIR / "classical" / "summary_table.csv", index=False)
    return out


def paired(test_preds, a, b):
    ci = bootstrap_macro_f1(test_preds["y_true"], test_preds[a], test_preds[b], n=1000)
    d = f1_score(test_preds["y_true"], test_preds[a], average="macro") - \
        f1_score(test_preds["y_true"], test_preds[b], average="macro")
    return d, ci


def table_comparisons(test_preds, val_preds):
    comps = [
        ("Palabras clave: T+A+K frente a T+A", "tfidf_linsvm_bal", "fields_TA"),
        ("Título: T+A frente a solo A", "fields_TA", "fields_A"),
        ("Resumen: T+A frente a solo T", "fields_TA", "fields_T"),
        ("TF-IDF+SVM frente a BoW+NB (punto de partida)", FINAL_CLASSICAL, "bow_mnb"),
        ("Final frente a configuración original", FINAL_CLASSICAL, "legacy_tfidf_linsvm"),
        ("Mantener stopwords frente a eliminarlas", FINAL_CLASSICAL, "tfidf_linsvm_bal"),
        ("Pesos de clase: balanced frente a ninguno", "tfidf_linsvm_bal", "tfidf_linsvm"),
        ("Stemming frente a sin stemming", "tfidf_linsvm_bal_stem", "tfidf_linsvm_bal"),
        ("Conceptos como términos frente a texto", "tfidf_linsvm_bal_concepts", "tfidf_linsvm_bal"),
        ("Umbrales por clase frente a sin umbrales", "tfidf_linsvm_bal_nostop_offsets", FINAL_CLASSICAL),
        ("SVM lineal frente a regresión logística", "tfidf_linsvm_bal", "tfidf_logreg"),
    ]
    rows = []
    for name, a, b in comps:
        dv, civ = paired(val_preds, a, b)
        dt, cit = paired(test_preds, a, b)
        rows.append({"Comparación (A frente a B)": name, "Delta val. 2023": fmt(dv, 4),
                     "Delta prueba 2024": fmt(dt, 4), "IC 95 % prueba": f"[{fmt(cit['low'], 4)}; {fmt(cit['high'], 4)}]",
                     "P(Delta<=0)": fmt(cit["p_le_0"], 2)})
    out = pd.DataFrame(rows)
    latex_table(out, "comparaciones.tex",
                "Diferencias pareadas de F1 macro (A $-$ B) sobre los mismos artículos. IC y probabilidad por bootstrap pareado.",
                "tab:comparaciones", "p{6cm}rrrr")
    return out


def table_neural():
    v = pd.read_csv(RESULTS_DIR / "neural" / "val_summary.csv", index_col=0)
    t = pd.read_csv(RESULTS_DIR / "neural" / "test_summary.csv", index_col=0)
    out = pd.DataFrame({"Modelo": v["desc"], "Épocas": v["epochs_selected"],
                        "F1 macro val. 2023": [f"{fmt(m)} ± {fmt(s)}" for m, s in zip(v.macro_f1_mean, v.macro_f1_std)],
                        "F1 macro prueba 2024": [f"{fmt(t.loc[i,'macro_f1_mean'])} ± {fmt(t.loc[i,'macro_f1_std'])}" if i in t.index else "--" for i in v.index],
                        "Accuracy prueba": [fmt(t.loc[i, "accuracy_mean"]) if i in t.index else "--" for i in v.index]})
    latex_table(out, "neuronal.tex", "Aproximación conexionista (PyTorch): media ± desviación típica sobre 3 semillas.",
                "tab:neuronal", "p{6.5cm}rrrr")
    return v, t


def neural_majority_preds(preds, name):
    """Predicción de la semilla 0 (la que se guarda como modelo)."""
    return preds[f"{name}_s0"].values


# ----------------------------------------------------------------------------- figuras
def fig_counts():
    df = load_corpus("strict")
    ct = pd.crosstab(df["year"], df["journal_id"])
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bottom = np.zeros(len(ct))
    for c in LABELS:
        ax.bar(ct.index, ct[c], bottom=bottom, color=COLORS[c], width=0.6, label=TAGS[LABELS.index(c)],
               edgecolor="white", linewidth=1)
        bottom += ct[c].values
    ax.set_ylabel("Artículos"); ax.set_xlabel("Año")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.axvspan(2023.5, 2024.5, color="#f3f3f3", zorder=-1)
    ax.text(2024, bottom.max() * 1.02, "prueba", ha="center", color=INK2, fontsize=9)
    ax.text(2023, bottom[3] * 1.02 + 40, "valid.", ha="center", color=INK2, fontsize=9)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.savefig(FIGURES_DIR / "conteos_por_anio.png"); plt.close(fig)


def fig_confusion(y, yp, name, title):
    cm = confusion_matrix(y, yp, labels=LABELS)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]*100:.0f} %", ha="center", va="center", fontsize=8.5,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(4), TAGS); ax.set_yticks(range(4), TAGS)
    ax.set_xlabel("Revista predicha"); ax.set_ylabel("Revista real"); ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(FIGURES_DIR / f"confusion_{name}.png"); plt.close(fig)


def fig_model_bars(rows):
    """rows: lista de (etiqueta, f1, err) ordenada."""
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(rows) + 0.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], xerr=[r[2] for r in rows], color=[r[3] for r in rows], height=0.6,
            error_kw=dict(ecolor=INK2, lw=1))
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.004 + r[2], yi, fmt(r[1]), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    lo = min(r[1] for r in rows)
    ax.set_xlim(max(0, lo - 0.08), max(r[1] + r[2] for r in rows) + 0.04)
    ax.set_xlabel("F1 macro en la prueba 2024")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.savefig(FIGURES_DIR / "comparacion_modelos.png"); plt.close(fig)


def fig_per_class(metrics: dict):
    """metrics: {etiqueta_modelo: {clase: f1}}"""
    names = list(metrics)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    w = 0.8 / len(names)
    shades = ["#9ccaf7", "#257de0", "#0b3f7a"][:len(names)]
    for k, n in enumerate(names):
        vals = [metrics[n][c] for c in LABELS]
        ax.bar(np.arange(4) + (k - (len(names) - 1) / 2) * w, vals, width=w * 0.92, color=shades[k], label=n)
    ax.set_xticks(range(4), TAGS); ax.set_ylabel("F1 en prueba 2024"); ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=len(names))
    fig.savefig(FIGURES_DIR / "f1_por_revista.png"); plt.close(fig)


def fig_learning_curves():
    h = pd.read_csv(RESULTS_DIR / "neural" / "val_histories.csv")
    g = h.groupby(["model", "epoch"])["val_macro_f1"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    shades = {"meanpool": "#bdbdbd", "meanpool_w": "#8c8c8c", "fasttext": "#f47230", "cnn": "#6a4ce2",
              "tfidf_mlp": "#257de0"}
    for m in g.columns:
        ax.plot(g.index, g[m], lw=2, color=shades.get(m, INK2), marker="o", ms=3, label=m)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    ax.set_xlabel("Época"); ax.set_ylabel("F1 macro validación 2023 (media 3 semillas)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlim(0.5, g.index.max() + 0.5)
    fig.savefig(FIGURES_DIR / "curvas_neuronal.png"); plt.close(fig)


# ----------------------------------------------------------------------------- deriva temporal
def drift_analysis():
    """Entrena el modelo final con 2020-2022 y lo evalúa por separado en 2023 y 2024."""
    df = load_corpus("strict")
    cfg = CONFIG_BY_ID[FINAL_CLASSICAL]
    tr = df[df.year <= 2022]
    pipe, cols = make_pipeline(cfg, 1.0)
    pipe.fit(add_text_columns(tr, cols), tr["journal_id"])
    rows = []
    seen = set(tr.title_norm) | set(tr.abstract_norm)
    for yr in (2023, 2024):
        ev = df[(df.year == yr) & ~df.title_norm.isin(seen) & ~df.abstract_norm.isin(seen)]
        m = evaluate(ev["journal_id"], pipe.predict(add_text_columns(ev, cols)))
        rows.append({"Entrenamiento": "2020-2022", "Evaluación": yr, "n": len(ev),
                     "F1 macro": fmt(m["macro_f1"]), "Accuracy": fmt(m["accuracy"]),
                     **{f"F1 {t}": fmt(m["per_class"][str(c)]["f1-score"]) for c, t in zip(LABELS, TAGS)}})
    out = pd.DataFrame(rows)
    latex_table(out, "deriva.tex", "Deriva temporal: el mismo modelo final, entrenado con 2020--2022, evaluado en 2023 y en 2024.",
                "tab:deriva", "lrrrrrrrr")
    return out


# ----------------------------------------------------------------------------- errores
def error_analysis(test_preds):
    df = load_corpus("strict")
    tr, te = temporal_split(df, final=True)
    y, yp = test_preds["y_true"].values, test_preds[FINAL_CLASSICAL].values
    te = te.set_index("doi").loc[test_preds["doi"]].reset_index()
    cm = confusion_matrix(y, yp, labels=LABELS)
    pairs = [(LABELS[i], LABELS[j], int(cm[i, j]), cm[i, j] / cm[i].sum())
             for i in range(4) for j in range(4) if i != j]
    pairs.sort(key=lambda p: -p[2])
    out_dir = RESULTS_DIR / "errors"; out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs, columns=["real", "predicha", "n", "fraccion_de_real"]).to_csv(out_dir / "pares_confundidos.csv", index=False)

    # Términos más discriminativos del modelo final (coeficientes del SVM lineal).
    model = joblib.load(ROOT / "models" / f"classical_{FINAL_CLASSICAL}.joblib")
    vec = model.named_steps["features"].named_transformers_["text"]
    svm = model.named_steps["clf"]
    vocab = np.array(vec.get_feature_names_out())
    top_terms = {}
    for k, c in enumerate(svm.classes_):
        idx = np.argsort(svm.coef_[k])[::-1][:20]
        top_terms[SHORT_NAMES[c]] = vocab[idx].tolist()
    save_json(top_terms, out_dir / "terminos_discriminativos.json")

    # Ejemplos de los dos pares más confundidos, con los términos que más empujan
    # hacia la revista predicha frente a la real.
    X = model.named_steps["features"].transform(add_text_columns(te, ["title", "abstract", "keywords"]))
    cls = list(svm.classes_)
    examples = []
    for real, pred, _, _ in pairs[:4]:
        mask = np.where((y == real) & (yp == pred))[0]
        rng = np.random.default_rng(0)
        for i in rng.choice(mask, size=min(8, len(mask)), replace=False):
            row = X[i].toarray().ravel()
            contrib = row * (svm.coef_[cls.index(pred)] - svm.coef_[cls.index(real)])
            terms = vocab[np.argsort(contrib)[::-1][:6]].tolist()
            examples.append({"real": SHORT_NAMES[real], "predicha": SHORT_NAMES[pred], "doi": te.loc[i, "doi"],
                             "titulo": te.loc[i, "title"], "conceptos": te.loc[i, "keywords"][:200],
                             "terminos_que_empujan_a_predicha": ", ".join(terms)})
    ex = pd.DataFrame(examples)
    ex.to_csv(out_dir / "ejemplos_errores.csv", index=False)
    sel = ex.groupby(["real", "predicha"], sort=False).head(3)
    latex_table(pd.DataFrame({"Real": sel["real"], "Pred.": sel["predicha"],
                              "Título del artículo (prueba 2024)": sel["titulo"],
                              "Términos que más empujan hacia la predicha": sel["terminos_que_empujan_a_predicha"]}),
                "ejemplos.tex", "Ejemplos de errores del modelo clásico final en los cuatro pares más confundidos (muestra aleatoria con semilla 0). Los términos son los que más contribuyen a la diferencia de puntuación entre la revista predicha y la real.",
                "tab:ejemplos", "llp{6.2cm}p{5.2cm}")
    latex_table(pd.DataFrame({k: v[:12] for k, v in top_terms.items()}), "terminos.tex",
                "Doce términos con mayor peso positivo para cada revista en la SVM lineal final.", "tab:terminos", "llll")

    # Solapamiento de vocabulario temático: fracción de artículos con términos clave
    themes = {"neural network": r"\bneural network", "deep learning": r"\bdeep learning",
              "image": r"\bimages?\b", "classification": r"\bclassification", "graph": r"\bgraph",
              "optimization": r"\boptimi[sz]ation", "large language model": r"language models?\b",
              "reinforcement learning": r"reinforcement learning", "spiking": r"\bspiking"}
    txt = df["title"] + " " + df["abstract"]
    over = pd.DataFrame({t: txt.str.contains(p, case=False, regex=True).groupby(df["journal_id"]).mean()
                         for t, p in themes.items()}).T
    for concept in ["Pattern recognition (psychology)", "Artificial neural network", "Computer vision"]:
        has = df["keywords"].str.split("; ").apply(lambda ks: concept in ks)
        over.loc[f"Concepto: {concept}"] = has.groupby(df["journal_id"]).mean()
    over.columns = [SHORT_NAMES[c] for c in over.columns]
    over.round(3).to_csv(out_dir / "solapamiento_tematico.csv")
    tab = over.reset_index().rename(columns={"index": "Expresión en título o resumen"})
    for c in tab.columns[1:]:
        tab[c] = (tab[c] * 100).map(lambda v: f"{v:.1f} %".replace(".", ","))
    latex_table(tab, "solapamiento.tex", "Porcentaje de artículos de cada revista (2020--2024) cuyo título o resumen contiene la expresión, o (filas «Concepto:») que tienen asignado ese concepto como palabra clave.",
                "tab:solapamiento")
    return pairs, top_terms, examples


def table_sensitivity():
    """Mismas configuraciones con las carpetas tal como se entregaron (incluye PR Letters)."""
    path = RESULTS_DIR / "classical" / "test_results_as_supplied.csv"
    if not path.exists():
        return None
    a = pd.read_csv(path).set_index("config")
    st = pd.read_csv(RESULTS_DIR / "classical" / "test_results_strict.csv").set_index("config")
    ids = ["bow_mnb", "legacy_tfidf_linsvm", "tfidf_logreg", FINAL_CLASSICAL, "fields_TA"]
    out = pd.DataFrame({"Configuración": [CONFIG_BY_ID[i]["desc"] for i in ids],
                        "F1 macro estricto": [fmt(st.loc[i, "macro_f1"]) for i in ids],
                        "F1 macro tal cual": [fmt(a.loc[i, "macro_f1"]) for i in ids],
                        "F1 PR estricto": [fmt(st.loc[i, "f1_5"]) for i in ids],
                        "F1 PR tal cual": [fmt(a.loc[i, "f1_5"]) for i in ids]})
    latex_table(out, "sensibilidad.tex", "Análisis de sensibilidad en la prueba 2024: corpus estricto frente a las carpetas tal como se entregaron (la revista 5 incluye Pattern Recognition Letters).",
                "tab:sensibilidad", "p{6.3cm}rrrr")
    return a


def table_extra():
    """Experimentos adicionales (src/exp_extra.py): ponderación temporal, ensamble y top-2."""
    path = RESULTS_DIR / "extra" / "results.json"
    if not path.exists():
        return None
    r = json.load(open(path))
    t = r["test"]
    names = {"svm_final": "TF-IDF + LinearSVC (final)",
             "svm_decay": f"TF-IDF + LinearSVC con ponderación temporal (decay {fmt(r['best_decay'], 2)})",
             "mlp_seed0": "MLP sobre TF-IDF (PyTorch, semilla 0)",
             "ensemble": f"Ensamble SVM + MLP (peso SVM {fmt(r['best_alpha'], 2)})"}
    rows = []
    for k, n in names.items():
        d = t[k].get("diff_vs_svm_final")
        rows.append({"Modelo": n, "F1 macro 2024": fmt(t[k]["macro_f1"]), "Accuracy": fmt(t[k]["accuracy"]),
                     "Acierto top-2": fmt(t[k]["top2_accuracy"]),
                     "Top-2 en NN": fmt(t[k]["top2_recall_by_class"]["2"]),
                     "Delta frente a la final (IC 95 %)": f"{fmt(d['point'], 4)} [{fmt(d['low'], 4)}; {fmt(d['high'], 4)}]" if d else "--"})
    latex_table(pd.DataFrame(rows), "extra.tex",
                "Experimentos adicionales en la prueba 2024. El acierto top-2 es la fracción de artículos cuya revista real está entre las dos primeras recomendadas. Decay y peso del ensamble elegidos en validación (2023).",
                "tab:extra", "p{6cm}rrrrr")
    return r


def write_cifras(c: dict):
    """Escribe macros LaTeX con todas las cifras citadas en el texto de la memoria."""
    lines = ["% Generado por src/make_report.py: no editar a mano."]
    for k, v in c.items():
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\cifra{k}}}{{{v}}}")
    (TABLES_DIR / "cifras.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(c, RESULTS_DIR / "cifras.json")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test_preds = pd.read_csv(RESULTS_DIR / "classical" / "test_predictions_strict.csv")
    val_preds = pd.read_csv(RESULTS_DIR / "classical" / "val_predictions_strict.csv")
    nv, nt = table_neural()
    npreds = pd.read_csv(RESULTS_DIR / "neural" / "test_predictions.csv")
    assert (npreds["doi"] == test_preds["doi"]).all(), "los modelos deben evaluarse sobre los mismos artículos"

    table_counts(); table_protocol(); fig_counts()
    table_classical(test_preds)
    comps = table_comparisons(test_preds, val_preds)
    drift = drift_analysis()

    # Comparación final clásico vs neuronal (mismos artículos de 2024)
    nn_pred = neural_majority_preds(npreds, FINAL_NEURAL)
    test_preds["neural_final"] = nn_pred
    d, ci = paired(test_preds, FINAL_CLASSICAL, "neural_final")
    final_cmp = {"classical": FINAL_CLASSICAL, "neural": FINAL_NEURAL + " (semilla 0)",
                 "macro_f1_classical": f1_score(test_preds.y_true, test_preds[FINAL_CLASSICAL], average="macro"),
                 "macro_f1_neural_seed0": f1_score(test_preds.y_true, nn_pred, average="macro"),
                 "diff_classical_minus_neural": d, "ci95": ci}
    save_json(final_cmp, RESULTS_DIR / "final_comparison.json")

    fig_confusion(test_preds.y_true, test_preds[FINAL_CLASSICAL], "clasico", "TF-IDF + LinearSVC (prueba 2024)")
    fig_confusion(test_preds.y_true, nn_pred, "neuronal", f"PyTorch {FINAL_NEURAL} (prueba 2024)")
    res = pd.read_csv(RESULTS_DIR / "classical" / "test_results_strict.csv").set_index("config")
    blue, gray, orange = "#257de0", "#bdbdbd", "#f47230"
    bars = [("BoW + MultinomialNB (punto de partida)", res.loc["bow_mnb", "macro_f1"], 0, gray),
            ("BoW + Regresión logística", res.loc["bow_logreg", "macro_f1"], 0, gray),
            ("Original: TF-IDF + LinearSVC", res.loc["legacy_tfidf_linsvm", "macro_f1"], 0, gray),
            ("TF-IDF + Regresión logística", res.loc["tfidf_logreg", "macro_f1"], 0, gray),
            ("TF-IDF + LinearSVC balanced (final)", res.loc[FINAL_CLASSICAL, "macro_f1"], 0, blue)]
    for m in nt.index:
        bars.append((f"PyTorch {m}", nt.loc[m, "macro_f1_mean"], nt.loc[m, "macro_f1_std"],
                     orange if m == FINAL_NEURAL else "#f8c3a6"))
    fig_model_bars(bars)
    m_c = json.load(open(RESULTS_DIR / "classical" / "test_metrics_strict.json"))
    pcs = {"BoW + MNB": {c: m_c["bow_mnb"]["per_class"][str(c)]["f1-score"] for c in LABELS},
           "TF-IDF + SVM (final)": {c: m_c[FINAL_CLASSICAL]["per_class"][str(c)]["f1-score"] for c in LABELS},
           f"PyTorch {FINAL_NEURAL}": {c: nt.loc[FINAL_NEURAL, f"f1_{c}"] for c in LABELS}}
    fig_per_class(pcs)
    fig_learning_curves()
    pairs, terms, _ = error_analysis(test_preds)
    sens = table_sensitivity()
    audit = json.load(open(RESULTS_DIR / "audit" / "audit.json"))
    prot = pd.read_csv(RESULTS_DIR / "protocol" / "protocol_comparison.csv")
    valb = pd.read_csv(RESULTS_DIR / "classical" / "val_best_strict.csv").set_index("config")
    rt = res
    fc = m_c[FINAL_CLASSICAL]
    pct = lambda x: f"{x*100:.1f}".replace(".", ",") + "~\\%"
    ci_final = bootstrap_macro_f1(test_preds.y_true, test_preds[FINAL_CLASSICAL], n=1000)
    def delta(a, b):
        d, ci = paired(test_preds, a, b)
        return fmt(d, 4), f"[{fmt(ci['low'], 4)}; {fmt(ci['high'], 4)}]"
    kwd, kwci = delta("tfidf_linsvm_bal", "fields_TA")
    tid, tici = delta("fields_TA", "fields_A")
    bowd, bowci = delta(FINAL_CLASSICAL, "bow_mnb")
    legd, legci = delta(FINAL_CLASSICAL, "legacy_tfidf_linsvm")
    rv = audit["excluded_by_reason"]
    c = {
        "NRaw": audit["n_raw_rows"], "NDupDOI": audit["n_duplicate_doi_rows"],
        "NOtherVenue": rv.get("other_venue", 0), "NMissing": rv.get("missing_title_or_abstract", 0),
        "NNonResearch": rv.get("non_research_item", 0), "NFinal": audit["n_final"],
        "NPRL": audit["doi_venue_by_folder"]["5"].get("patrec", 0),
        "KwMean": fmt(audit["keywords_mean_per_article"], 1),
        "KwLiteral": pct(audit["keywords_literally_in_title_or_abstract"]),
        "ProtAZero": fmt(prot.macro_f1[0]), "ProtA": fmt(prot.macro_f1[1]), "ProtB": fmt(prot.macro_f1[2]),
        "ProtC": fmt(prot.macro_f1[3]), "ProtDrop": fmt(prot.macro_f1[2] - prot.macro_f1[3]),
        "ClasVal": fmt(valb.loc[FINAL_CLASSICAL, "macro_f1"]), "ClasTest": fmt(fc["macro_f1"]),
        "ClasTestLow": fmt(ci_final["low"]), "ClasTestHigh": fmt(ci_final["high"]),
        "ClasTestAcc": fmt(fc["accuracy"]),
        "BowVal": fmt(valb.loc["bow_mnb", "macro_f1"]), "BowTest": fmt(rt.loc["bow_mnb", "macro_f1"]),
        "LegacyTest": fmt(rt.loc["legacy_tfidf_linsvm", "macro_f1"]),
        "LogregTest": fmt(rt.loc["tfidf_logreg", "macro_f1"]),
        "OffsetsTest": fmt(rt.loc["tfidf_linsvm_bal_nostop_offsets", "macro_f1"]),
        "KwDelta": kwd, "KwCI": kwci, "TitleDelta": tid, "TitleCI": tici, "BowDelta": bowd, "BowCI": bowci,
        "LegDelta": legd, "LegCI": legci,
        "TestT": fmt(rt.loc["fields_T", "macro_f1"]), "TestA": fmt(rt.loc["fields_A", "macro_f1"]),
        "TestK": fmt(rt.loc["fields_K", "macro_f1"]), "TestTA": fmt(rt.loc["fields_TA", "macro_f1"]),
        "TestTAK": fmt(rt.loc["tfidf_linsvm_bal", "macro_f1"]),
        "FAE": fmt(fc["per_class"]["1"]["f1-score"]), "FNN": fmt(fc["per_class"]["2"]["f1-score"]),
        "FESWA": fmt(fc["per_class"]["3"]["f1-score"]), "FPR": fmt(fc["per_class"]["5"]["f1-score"]),
        "PrecPR": fmt(fc["per_class"]["5"]["precision"]), "RecNN": fmt(fc["per_class"]["2"]["recall"]),
        "NeuVal": fmt(nv.loc[FINAL_NEURAL, "macro_f1_mean"]), "NeuValStd": fmt(nv.loc[FINAL_NEURAL, "macro_f1_std"]),
        "NeuTest": fmt(nt.loc[FINAL_NEURAL, "macro_f1_mean"]), "NeuTestStd": fmt(nt.loc[FINAL_NEURAL, "macro_f1_std"]),
        "NeuTestAcc": fmt(nt.loc[FINAL_NEURAL, "accuracy_mean"]),
        "FastTest": fmt(nt.loc["fasttext", "macro_f1_mean"]), "CnnTest": fmt(nt.loc["cnn", "macro_f1_mean"]),
        "MeanpoolTest": fmt(nt.loc["meanpool", "macro_f1_mean"]),
        "CnnVal": fmt(nv.loc["cnn", "macro_f1_mean"]), "FastVal": fmt(nv.loc["fasttext", "macro_f1_mean"]),
        "MeanpoolVal": fmt(nv.loc["meanpool", "macro_f1_mean"]),
        "ClasMinusNeu": fmt(final_cmp["diff_classical_minus_neural"], 4),
        "ClasMinusNeuCI": f"[{fmt(ci['low'], 4)}; {fmt(ci['high'], 4)}]",
        "DriftVal": drift["F1 macro"][0], "DriftTest": drift["F1 macro"][1],
    }
    kwv, _ = paired(val_preds, "tfidf_linsvm_bal", "fields_TA")
    c["KwDeltaVal"] = fmt(kwv, 4)
    c["KwP"] = fmt(bootstrap_macro_f1(test_preds.y_true, test_preds["tfidf_linsvm_bal"], test_preds["fields_TA"], n=1000)["p_le_0"], 2)
    ov = pd.read_csv(RESULTS_DIR / "errors" / "solapamiento_tematico.csv", index_col=0)
    for key, row in [("Nnet", "neural network"), ("Image", "image"), ("Deep", "deep learning"),
                     ("ConPR", "Concepto: Pattern recognition (psychology)")]:
        for j in ["NN", "ESWA", "PR"]:
            c[f"Ov{key}{j}"] = pct(ov.loc[row, j])
    for k, (r_, p_, n_, f_) in enumerate(pairs[:4]):
        tag = "ABCD"[k]
        c[f"Pair{tag}"] = f"{SHORT_NAMES[r_]}$\\rightarrow${SHORT_NAMES[p_]}"
        c[f"Pair{tag}N"] = n_
        c[f"Pair{tag}Pct"] = pct(f_)
    if sens is not None:
        c["SensTest"] = fmt(sens.loc[FINAL_CLASSICAL, "macro_f1"])
        c["SensPR"] = fmt(sens.loc[FINAL_CLASSICAL, "f1_5"])
    ex = table_extra()
    if ex is not None:
        t = ex["test"]
        c.update({"BestDecay": fmt(ex["best_decay"], 2), "BestAlpha": fmt(ex["best_alpha"], 2),
                  "DecayTest": fmt(t["svm_decay"]["macro_f1"]),
                  "DecayDelta": fmt(t["svm_decay"]["diff_vs_svm_final"]["point"], 4),
                  "DecayCI": f"[{fmt(t['svm_decay']['diff_vs_svm_final']['low'], 4)}; {fmt(t['svm_decay']['diff_vs_svm_final']['high'], 4)}]",
                  "EnsTest": fmt(t["ensemble"]["macro_f1"]),
                  "EnsDelta": fmt(t["ensemble"]["diff_vs_svm_final"]["point"], 4),
                  "EnsCI": f"[{fmt(t['ensemble']['diff_vs_svm_final']['low'], 4)}; {fmt(t['ensemble']['diff_vs_svm_final']['high'], 4)}]",
                  "TopTwoSVM": pct(t["svm_final"]["top2_accuracy"]), "TopTwoEns": pct(t["ensemble"]["top2_accuracy"]),
                  "TopTwoNN": pct(t["svm_final"]["top2_recall_by_class"]["2"]),
                  "TopTwoPR": pct(t["svm_final"]["top2_recall_by_class"]["5"])})
    write_cifras(c)
    print(comps.to_string()); print(drift.to_string())
    print(json.dumps(final_cmp, indent=1, default=float))
    print(pairs[:5]); print(json.dumps(terms, indent=0)[:1500])


if __name__ == "__main__":
    main()
