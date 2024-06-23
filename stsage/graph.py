"""
Patient-similarity graph
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors


@dataclass
class Edges:
    src: np.ndarray
    dst: np.ndarray
    weight: np.ndarray
    num_nodes: int

    @property
    def is_self(self):
        return self.src == self.dst

    def permuted(self, rng):
        perm = rng.permutation(self.num_nodes)
        return Edges(perm[self.src], perm[self.dst], self.weight.copy(), self.num_nodes)

    @classmethod
    def self_loops_only(cls, n):
        idx = np.arange(n, dtype=np.int64)
        return cls(idx, idx.copy(), np.ones(n, np.float32), n)


def _condensed_to_pairs(k, n):
    k = np.asarray(k, dtype=np.int64)
    b = 2 * n - 1
    i = np.floor((b - np.sqrt(np.maximum(b * b - 8.0 * k, 0.0))) / 2).astype(np.int64)

    def start(r):
        return r * n - r * (r + 1) // 2

    i = np.where(start(i) > k, i - 1, i)            # guard against floating-point error
    i = np.where(start(i + 1) <= k, i + 1, i)
    j = k - start(i) + i + 1
    return i, j


def top_percent_pairs(X, top_perc, max_nodes=15000):
    n = len(X)
    if n > max_nodes:
        raise ValueError(f"top_perc needs all {n * (n - 1) // 2:,} pairwise distances; use "
                         f"--edge_method knn for more than {max_nodes} admissions")
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    d = pdist(np.asarray(X, dtype=np.float64)).astype(np.float32)
    sigma = float(d.std()) or 1.0
    thr = np.quantile(d, top_perc)
    k = np.flatnonzero(d <= thr)
    i, j = _condensed_to_pairs(k, n)
    w = np.exp(-(d[k].astype(np.float64) / sigma) ** 2)
    return i, j, w


def knn_pairs(X, k):
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    k = int(min(k, n - 1))
    if k < 1:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    is_self = idx == np.arange(n)[:, None]
    keep = ~is_self
    keep[~is_self.any(axis=1), -1] = False          # self not returned (ties): drop the farthest
    nbr, nd = idx[keep].reshape(n, k), dist[keep].reshape(n, k)
    a = np.repeat(np.arange(n), k)
    b = nbr.reshape(-1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs, first = np.unique(lo * n + hi, return_index=True)
    i, j = pairs // n, pairs % n
    dd = nd.reshape(-1)[first]
    sigma = float(dd.std()) or 1.0
    return i.astype(np.int64), j.astype(np.int64), np.exp(-(dd / sigma) ** 2)


def build_edges(X, method="top_perc", top_perc=0.15, k=15, self_loops=True, max_nodes=15000):
    n = len(X)
    if method == "top_perc":
        i, j, w = top_percent_pairs(X, top_perc, max_nodes)
    elif method == "knn":
        i, j, w = knn_pairs(X, k)
    elif method == "none":
        i, j, w = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    else:
        raise ValueError(f"unknown edge method {method}")
    src, dst, wt = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([w, w])
    if self_loops:
        loops = np.arange(n, dtype=np.int64)
        src, dst = np.concatenate([src, loops]), np.concatenate([dst, loops])
        wt = np.concatenate([wt, np.ones(n)])
    return Edges(src.astype(np.int64), dst.astype(np.int64), wt.astype(np.float32), n)


def graph_stats(edges, y=None, labelled_idx=None):
    n = edges.num_nodes
    ns = ~edges.is_self
    src, dst = edges.src[ns], edges.dst[ns]
    deg = np.bincount(dst, minlength=n)
    out = {
        "nodes": int(n),
        "undirected_edges": int(len(src) // 2),
        "density": float(len(src) / max(n * (n - 1), 1)),
        "mean_degree": float(deg.mean()) if n else 0.0,
        "isolated_nodes": int((deg == 0).sum()),
    }
    if y is not None and len(src):
        lab = np.zeros(n, bool)
        lab[np.arange(n) if labelled_idx is None else labelled_idx] = True
        m = lab[src] & lab[dst]
        if m.any():
            ys, yd = y[src[m]], y[dst[m]]
            h_edge = float((ys == yd).mean())
            d_lab = np.bincount(dst[m], minlength=n)
            classes = np.unique(y[lab])
            p_bar = np.array([d_lab[(y == c) & lab].sum() for c in classes]) / max(d_lab.sum(), 1)
            expected = float((p_bar ** 2).sum())
            out["edge_homophily"] = h_edge
            out["adjusted_homophily"] = (h_edge - expected) / (1 - expected) if expected < 1 else float("nan")
    return out
