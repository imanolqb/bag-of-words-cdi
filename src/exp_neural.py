"""Aproximación conexionista (PyTorch).

Uso:
  python src/exp_neural.py --stage val    # entrena con 2020-2022, early stopping en 2023
  python src/exp_neural.py --stage test   # reentrena con 2020-2023 el nº de épocas elegido y evalúa 2024

Modelos (todos entrenados desde cero en CPU; no hay acceso a modelos preentrenados):
  meanpool   réplica del modelo original: embedding + media + MLP
  fasttext   embedding de unigramas y bigramas (hashing) + media + capa lineal
  cnn        CNN 1D con filtros de 3, 4 y 5 palabras + max-pooling
  tfidf_mlp  MLP sobre el vector TF-IDF (misma representación que el clásico)

Cada modelo se ejecuta con 3 semillas; se reporta media y desviación típica.
"""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

from common import LABELS, RESULTS_DIR, ROOT, evaluate, load_corpus, make_text, save_json, temporal_split

OUT = RESULTS_DIR / "neural"
TOKEN_RE = re.compile(r"[a-z][a-z0-9\-]+")
torch.set_num_threads(4)
L2I = {c: i for i, c in enumerate(LABELS)}


def tokenize(t: str):
    return TOKEN_RE.findall(t.lower())


# ----------------------------------------------------------------------------- datos
class Vocab:
    def __init__(self, texts, min_freq=2, max_size=40000):
        cnt = Counter(tok for t in texts for tok in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, f in cnt.most_common(max_size) if f >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, t, max_len):
        ids = [self.stoi.get(w, 1) for w in tokenize(t)][:max_len]
        return ids or [1]


def pad_batch(seqs):
    m = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), m, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x


def ngram_hash_ids(ids, buckets, vocab_size):
    """Unigramas + bigramas (hash) estilo fastText."""
    big = [vocab_size + (a * 1_000_003 + b) % buckets for a, b in zip(ids, ids[1:])]
    return ids + big


# ----------------------------------------------------------------------------- modelos
class MeanPool(nn.Module):
    def __init__(self, V, n_cls, emb=128, hid=128, drop=0.2):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(emb, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, n_cls))

    def forward(self, x):
        m = (x != 0).unsqueeze(-1).float()
        return self.mlp((self.emb(x) * m).sum(1) / m.sum(1).clamp(min=1))


class FastText(nn.Module):
    def __init__(self, V, n_cls, emb=100, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(emb, n_cls)

    def forward(self, x):
        m = (x != 0).unsqueeze(-1).float()
        return self.out(self.drop((self.emb(x) * m).sum(1) / m.sum(1).clamp(min=1)))


class CNN(nn.Module):
    def __init__(self, V, n_cls, emb=128, n_filters=128, ks=(3, 4, 5), drop=0.5):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, n_filters, k, padding=k // 2) for k in ks])
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(n_filters * len(ks), n_cls)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(e)).max(2).values for c in self.convs], 1)
        return self.out(self.drop(h))


class TfidfMLP(nn.Module):
    def __init__(self, D, n_cls, hid=256, drop=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(D, hid), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hid, n_cls))

    def forward(self, x):
        return self.net(x)


MODELS = {
    "meanpool": dict(desc="Réplica del original: embedding 128 + media + MLP (sin pesos de clase)",
                     lr=1e-3, epochs=12, max_len=256, weighted=False),
    "meanpool_w": dict(desc="Embedding 128 + media + MLP (pérdida ponderada por clase)",
                       lr=1e-3, epochs=12, max_len=256, weighted=True),
    "fasttext": dict(desc="Estilo fastText: uni+bigramas (hashing) + media + lineal (ponderada)",
                     lr=3e-3, epochs=10, max_len=400, weighted=True),
    "cnn": dict(desc="CNN 1D (filtros 3/4/5, 128 mapas) + max-pooling (ponderada)",
                lr=1e-3, epochs=8, max_len=320, weighted=True),
    "tfidf_mlp": dict(desc="MLP (256 ocultas) sobre TF-IDF 1-2g sin stopwords (ponderada)",
                      lr=1e-3, epochs=10, weighted=True),
}


# ----------------------------------------------------------------------------- entrenamiento
def prepare(name, tr_text, ev_text):
    """Ajusta vocabulario/representación SOLO con el texto de entrenamiento."""
    if name == "tfidf_mlp":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
                              max_features=100_000, dtype=np.float32)
        Xtr, Xev = vec.fit_transform(tr_text), vec.transform(ev_text)
        return Xtr, Xev, Xtr.shape[1]
    cfg = MODELS[name]
    voc = Vocab(tr_text)
    enc = lambda ts: [voc.encode(t, cfg["max_len"]) for t in ts]
    Xtr, Xev = enc(tr_text), enc(ev_text)
    V = len(voc.itos)
    if name == "fasttext":
        B = 200_000
        Xtr = [ngram_hash_ids(s, B, V) for s in Xtr]
        Xev = [ngram_hash_ids(s, B, V) for s in Xev]
        V += B
    return Xtr, Xev, V


def batches(X, y, bs, shuffle, rng):
    n = X.shape[0] if hasattr(X, "shape") else len(X)
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        b = idx[i:i + bs]
        if hasattr(X, "tocsr"):
            xb = torch.from_numpy(X[b].toarray())
        else:
            xb = pad_batch([X[j] for j in b])
        yield xb, (torch.from_numpy(y[b]) if y is not None else None)


def build(name, D):
    return {"meanpool": MeanPool, "meanpool_w": MeanPool, "fasttext": FastText,
            "cnn": CNN, "tfidf_mlp": TfidfMLP}[name](D, len(LABELS))


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in batches(X, None, 256, False, None):
            out.append(model(xb).argmax(1).numpy())
    return np.array(LABELS)[np.concatenate(out)]


def train(name, Xtr, ytr, D, seed, epochs, Xev=None, yev=None):
    """Entrena; si se da (Xev, yev) registra el F1 macro por época (early stopping)."""
    cfg = MODELS[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(name, D)
    yi = np.array([L2I[c] for c in ytr])
    w = None
    if cfg["weighted"]:
        cnt = np.bincount(yi, minlength=len(LABELS))
        w = torch.tensor(len(yi) / (len(LABELS) * cnt), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    hist, best = [], (-1, None, 0)
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in batches(Xtr, yi, 64, True, rng):
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
        rec = {"epoch": ep, "train_loss": tot / len(yi)}
        if Xev is not None:
            m = evaluate(yev, predict(model, Xev))
            rec.update(val_macro_f1=m["macro_f1"], val_accuracy=m["accuracy"])
            if m["macro_f1"] > best[0]:
                best = (m["macro_f1"], {k: v.clone() for k, v in model.state_dict().items()}, ep)
        hist.append(rec)
    if Xev is not None:
        model.load_state_dict(best[1])
    return model, hist, best[2]


SEEDS = [0, 1, 2]


def run(stage, names, variant):
    df = load_corpus(variant)
    final = stage == "test"
    tr, ev = temporal_split(df, final=final)
    tr_text, ev_text = make_text(tr, "TAK"), make_text(ev, "TAK")
    ytr, yev = tr["journal_id"].values, ev["journal_id"].values
    OUT.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(OUT / "val_summary.csv", index_col=0) if final else None
    summary, preds, histories = [], {"doi": ev["doi"], "y_true": yev}, []
    for name in names:
        t0 = time.time()
        Xtr, Xev, D = prepare(name, tr_text, ev_text)
        f1s, accs, eps, per_class = [], [], [], []
        for seed in SEEDS:
            if final:
                ep = int(sel.loc[name, "epochs_selected"])
                model, hist, _ = train(name, Xtr, ytr, D, seed, ep)
            else:
                model, hist, ep = train(name, Xtr, ytr, D, seed, MODELS[name]["epochs"], Xev, yev)
            yp = predict(model, Xev)
            m = evaluate(yev, yp)
            f1s.append(m["macro_f1"]); accs.append(m["accuracy"]); eps.append(ep)
            per_class.append([m["per_class"][str(c)]["f1-score"] for c in LABELS])
            preds[f"{name}_s{seed}"] = yp
            histories += [dict(model=name, seed=seed, **h) for h in hist]
            print(f"  {name:<11} seed={seed} epochs={ep:<3} macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f}", flush=True)
            if final and seed == 0 and name == FINAL_NEURAL:
                torch.save({"state_dict": model.state_dict(), "model": name}, ROOT / "models" / f"neural_{name}.pt")
        pc = np.mean(per_class, 0)
        summary.append(dict(model=name, desc=MODELS[name]["desc"], macro_f1_mean=np.mean(f1s),
                            macro_f1_std=np.std(f1s, ddof=1), accuracy_mean=np.mean(accs),
                            epochs_selected=int(np.median(eps)), seconds_total=time.time() - t0,
                            **{f"f1_{c}": v for c, v in zip(LABELS, pc)}))
    tag = "test" if final else "val"
    pd.DataFrame(summary).set_index("model").to_csv(OUT / f"{tag}_summary.csv")
    pd.DataFrame(preds).to_csv(OUT / f"{tag}_predictions.csv", index=False)
    if not final:
        pd.DataFrame(histories).to_csv(OUT / "val_histories.csv", index=False)
    print(pd.DataFrame(summary).drop(columns="desc").round(4).to_string())


FINAL_NEURAL = "tfidf_mlp"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--corpus", choices=["strict", "as_supplied"], default="strict")
    a = ap.parse_args()
    (ROOT / "models").mkdir(exist_ok=True)
    run(a.stage, a.models, a.corpus)
