import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def safe_auroc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def safe_auprc(y, p):
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if 0 < y.sum() else float("nan")


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (choose it on validation data)."""
    y = np.asarray(y)
    if not 0 < y.sum() < len(y):
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    j = (tpr - fpr)[1:]  # thr[0] is +inf (predict nobody positive)
    return float(thr[1:][int(np.argmax(j))])


def threshold_metrics(y, p, thr):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= thr
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())

    def div(a, b):
        return a / b if b else float("nan")

    sens, spec, ppv = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    return {"threshold": float(thr), "sensitivity": sens, "specificity": spec, "ppv": ppv,
            "npv": div(tn, tn + fn), "f1": div(2 * tp, 2 * tp + fp + fn),
            "balanced_accuracy": (sens + spec) / 2, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def summarize(y, p, thr=None):
    y = np.asarray(y)
    out = {"n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()) if len(y) else float("nan"),
           "auroc": safe_auroc(y, p), "auprc": safe_auprc(y, p),
           "brier": float(brier_score_loss(y, p)) if len(y) else float("nan")}
    if thr is not None:
        out.update(threshold_metrics(y, p, thr))
    return out


# bootstrap
def patient_resamples(patients, n_boot, seed=0):
    """Resample patients with replacement; each yields the admission indices of the drawn patients."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patients, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[u] for u in pick])


def bootstrap(y, preds, patients, n_boot=2000, seed=0, metric=safe_auroc):
    y = np.asarray(y)
    out = {name: [] for name in preds}
    for idx in patient_resamples(patients, n_boot, seed):
        if not 0 < y[idx].sum() < len(idx):
            continue
        for name, p in preds.items():
            out[name].append(metric(y[idx], np.asarray(p)[idx]))
    return {name: np.asarray(v) for name, v in out.items()}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return adj
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    stepped = np.maximum.accumulate((m - np.arange(m)) * q[order])
    res = np.empty(m)
    res[order] = np.minimum(stepped, 1.0)
    adj[ok] = res
    return adj


def paired_contrasts(boots, point, reference, names=None):
    names = [n for n in (names or boots) if n != reference]
    rows = []
    for name in names:
        d = boots[name] - boots[reference]
        d = d[~np.isnan(d)]
        if len(d) == 0:
            rows.append({"compared": name, "reference": reference, "difference": np.nan,
                         "ci_low": np.nan, "ci_high": np.nan, "p_boot": np.nan})
            continue
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append({"compared": name, "reference": reference,
                     "difference": point[name] - point[reference],
                     "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
                     "p_boot": max(p, 1.0 / len(d)), "p_better": float((d > 0).mean())})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p_boot"].to_numpy())
    return df
