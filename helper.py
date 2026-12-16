"""Shared helpers. Importing this file runs nothing."""
import csv
import math
import numpy as np


def load():
    with open("data/records.csv") as f:
        rows = list(csv.reader(f))[1:]
    X = np.array([[float(v) for v in r[1:8]] for r in rows])   # X1..X7
    y = np.array([int(r[8]) for r in rows])                    # outcome
    value = np.array([float(r[9]) for r in rows])              # value
    return X, y, value


def split(y):
    tr, te = [], []
    for cls in (0, 1):
        idx = [i for i in range(len(y)) if y[i] == cls]
        k = (7 * len(idx)) // 10
        tr += idx[:k]
        te += idx[k:]
    return np.array(sorted(tr)), np.array(sorted(te))


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.4f}"


def write_results(path, items):
    with open(path, "w") as f:
        for k, v in items:
            f.write(f"{k} = {fmt(v) if not isinstance(v, str) else v}\n")


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def bce(p, y):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train_logistic(Xs, y, eta=0.1, epochs=1000, record=()):
    n, d = Xs.shape
    w = np.zeros(d)
    b = 0.0
    losses = {}
    if 0 in record:
        losses[0] = bce(sig(Xs @ w + b), y)
    for t in range(1, epochs + 1):
        g = sig(Xs @ w + b) - y
        w = w - eta * (Xs.T @ g) / n
        b = b - eta * float(np.mean(g))
        if t in record:
            losses[t] = bce(sig(Xs @ w + b), y)
    return w, b, losses


def knn_predict(Xref, yref, Xq, K):
    """Returns (predicted label, share of positive neighbours) for each query row."""
    preds, shares = [], []
    for q in Xq:
        d2 = np.sum((Xref - q) ** 2, axis=1)
        order = np.argsort(d2, kind="stable")[:K]
        pos = int(np.sum(yref[order]))
        shares.append(pos / K)
        preds.append(1 if pos >= (K + 1) / 2 else 0)
    return np.array(preds), np.array(shares)


def confusion(pred, y):
    pred = np.asarray(pred).astype(int)
    y = np.asarray(y).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return tp, fp, tn, fn


def rates(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, spec, f1
