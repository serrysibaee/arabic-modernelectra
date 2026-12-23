"""Metrics. All return plain floats in [0, 1] (correlations in [-1, 1]); keys match `Task.metric`."""
from __future__ import annotations

import numpy as np


def classification(y_true, y_pred, label_names, f1_labels=None) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_f1_all": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}
    if f1_labels:
        ids = [label_names.index(str(x)) for x in f1_labels]
        out["macro_f1"] = float(f1_score(y_true, y_pred, labels=ids, average="macro", zero_division=0))
    else:
        out["macro_f1"] = out["macro_f1_all"]
    return out


def multilabel(y_true, y_pred) -> dict:
    """y_* : (n, k) 0/1. Jaccard is the SemEval-2018 E-c "accuracy" (an empty gold and empty prediction count as 1)."""
    from sklearn.metrics import f1_score, jaccard_score

    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    return {"jaccard": float(jaccard_score(y_true, y_pred, average="samples", zero_division=1.0)),
            "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


def regression(y_true, y_pred) -> dict:
    from scipy.stats import pearsonr, spearmanr

    return {"pearson": float(pearsonr(y_true, y_pred)[0]), "spearman": float(spearmanr(y_true, y_pred)[0])}


def entities(tags: list[str]) -> set[tuple[str, int, int]]:
    """conlleval-style chunks (type, start, end) from IOB1/IOB2 tags; a stray I- starts a new entity."""
    out, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        prefix, _, kind = t.partition("-") if t != "O" else ("O", "", "")
        begins = prefix == "B" or (prefix == "I" and kind != typ)
        if start is not None and (prefix == "O" or begins):
            out.add((typ, start, i))
            start, typ = None, None
        if prefix in ("B", "I") and start is None:
            start, typ = i, kind
    return out


def ner(true_tags: list[list[str]], pred_tags: list[list[str]]) -> dict:
    """Micro entity precision / recall / F1 (exact span and type), as in conlleval / seqeval's default mode."""
    tp = n_pred = n_true = 0
    for t, p in zip(true_tags, pred_tags):
        et, ep = entities(t), entities(p)
        tp += len(et & ep)
        n_pred += len(ep)
        n_true += len(et)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_true if n_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"entity_f1": f1, "precision": prec, "recall": rec}
