import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def flat_features(data):
    parts, names = [], []
    types, n_cat = data.ehr_meta["types"], data.ehr_meta["n_categories"]
    for t in range(data.ehr.shape[1]):
        for j, name in enumerate(data.ehr_names):
            col = data.ehr[:, t, j]
            if types[j] == "cat":
                k = max(int(n_cat[j]), 1)
                parts.append(np.eye(k, dtype=np.float32)[np.clip(col.astype(int), 0, k - 1)])
                names += [f"bin{t}:{name}={c}" for c in range(k)]
            else:
                parts.append(col[:, None])
                names.append(f"bin{t}:{name}")
    n = data.n
    valid = np.arange(data.ecg.shape[1])[None, :] < data.ecg_lengths[:, None]
    mean_ecg = (data.ecg * valid[..., None]).sum(1) / np.maximum(valid.sum(1), 1)[:, None]
    last = data.ecg[np.arange(n), data.ecg_lengths - 1]
    last_time = data.ecg_times[np.arange(n), data.ecg_lengths - 1][:, None]
    parts += [mean_ecg, last, last_time, data.ecg_lengths[:, None].astype(np.float32)]
    d = data.ecg.shape[-1]
    names += [f"ecg_mean_{i}" for i in range(d)] + [f"ecg_last_{i}" for i in range(d)]
    names += ["ecg_last_hours", "n_ecgs"]
    return np.hstack(parts).astype(np.float32), names


def make_baseline(kind, seed=0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              class_weight="balanced", random_state=seed)
    raise ValueError(f"unknown baseline {kind}")


def fit_predict(kind, X, y, train_idx, seed=0):
    model = make_baseline(kind, seed)
    model.fit(X[train_idx], y[train_idx])
    return model.predict_proba(X)[:, 1]
