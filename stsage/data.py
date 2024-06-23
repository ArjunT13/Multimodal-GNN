import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import load_json


@dataclass
class NodeData:
    cohort: pd.DataFrame
    y: np.ndarray
    split: np.ndarray
    patients: np.ndarray
    ecg: np.ndarray
    ecg_times: np.ndarray
    ecg_lengths: np.ndarray
    ehr: np.ndarray
    ehr_times: np.ndarray
    ehr_meta: dict

    @property
    def n(self):
        return len(self.y)

    @property
    def node_names(self):
        return self.cohort["node_name"].tolist()

    @property
    def ehr_names(self):
        return list(self.ehr_meta["names"])

    @property
    def ehr_cat_idxs(self):
        return [j for j, t in enumerate(self.ehr_meta["types"]) if t == "cat"]

    @property
    def ehr_cat_dims(self):
        return [int(self.ehr_meta["n_categories"][j]) for j in self.ehr_cat_idxs]

    @property
    def ehr_num_idxs(self):
        return [j for j, t in enumerate(self.ehr_meta["types"]) if t != "cat"]

    def split_idx(self, name):
        return np.flatnonzero(self.split == name)

    def demographics(self):
        """(N, 2): age min-max scaled to [0, 1] and male indicator. Used to build the graph."""
        age = self.cohort["age"].to_numpy(dtype=float)
        lo, hi = np.nanmin(age), np.nanmax(age)
        age01 = (age - lo) / (hi - lo) if hi > lo else np.zeros_like(age)
        male = (self.cohort["gender"].astype(str) == "M").to_numpy(dtype=float)
        return np.column_stack([np.nan_to_num(age01), male])


def standardize_numeric(ehr, num_idxs, train_idx):
    ehr = ehr.copy()
    if num_idxs:
        vals = ehr[train_idx][:, :, num_idxs].reshape(-1, len(num_idxs))
        mu, sd = vals.mean(0), vals.std(0)
        sd[sd < 1e-6] = 1.0
        ehr[:, :, num_idxs] = (ehr[:, :, num_idxs] - mu) / sd
    return ehr


def standardize_ecg(ecg, lengths, train_idx):
    valid = np.arange(ecg.shape[1])[None, :] < np.asarray(lengths)[:, None]
    vals = ecg[train_idx][valid[train_idx]]
    mu, sd = vals.mean(0), vals.std(0)
    sd[sd < 1e-6] = 1.0
    out = ((ecg - mu) / sd).astype(np.float32)
    out[~valid] = 0.0
    return out


def load_data(cohort_dir, ecg_emb_dir, ehr_dir, max_ecgs=2, verbose=True):
    cohort = pd.read_csv(os.path.join(cohort_dir, "cohort.csv"))
    ecgs = pd.read_csv(os.path.join(cohort_dir, "cohort_ecgs.csv"))
    cohort = cohort.sort_values(["subject_id", "hadm_id"]).reset_index(drop=True)
    ecgs["ecg_time"] = pd.to_datetime(ecgs["ecg_time"])
    ecgs = ecgs.sort_values(["hadm_id", "ecg_time", "study_id"]).reset_index(drop=True)

    # ECG embeddings
    available = {f[:-4] for f in os.listdir(ecg_emb_dir) if f.endswith(".npy")}
    has_emb = ecgs["study_id"].astype("int64").astype(str).isin(available)
    if verbose and (~has_emb).any():
        n_miss = int((~has_emb).sum())
        print(f"[data] WARNING: {n_miss} of {len(ecgs)} ECGs have no embedding file in {ecg_emb_dir} "
              "and are skipped. If extract_ecg_features.py was run with --limit or was interrupted, "
              "rerun it without --limit (finished files are skipped); otherwise see its manifest.csv")
    ecgs = ecgs[has_emb.to_numpy()]
    groups = ecgs.groupby("hadm_id").indices

    keep = cohort["hadm_id"].isin(groups.keys()).to_numpy()
    if verbose and (~keep).any():
        print(f"[data] dropping {int((~keep).sum())} admissions with no usable ECG")
    cohort = cohort[keep].reset_index(drop=True)

    first = ecgs["study_id"].iloc[0] if len(ecgs) else None
    if first is None:
        raise RuntimeError("no ECG embeddings found for the cohort")
    dim = np.load(os.path.join(ecg_emb_dir, f"{int(first)}.npy")).shape[-1]
    n, t_ecg = len(cohort), int(max_ecgs)
    ecg = np.zeros((n, t_ecg, dim), np.float32)
    ecg_times = np.zeros((n, t_ecg), np.float32)
    ecg_lengths = np.zeros(n, np.int64)
    study = ecgs["study_id"].to_numpy(dtype=np.int64)
    hours = ecgs["ecg_hours"].to_numpy(dtype=np.float32)
    for i, hadm in enumerate(cohort["hadm_id"]):
        rows = groups[hadm][-t_ecg:]  # most recent t_ecg ECGs, oldest first
        k = len(rows)
        ecg[i, :k] = np.stack([np.load(os.path.join(ecg_emb_dir, f"{study[r]}.npy")) for r in rows])
        ecg_times[i, :k] = hours[rows]
        ecg_times[i, k:] = hours[rows[-1]]  # padding (masked in the model)
        ecg_lengths[i] = k

    # EHR
    z = np.load(os.path.join(ehr_dir, "ehr_features.npz"))
    meta = load_json(os.path.join(ehr_dir, "ehr_meta.json"))
    row_of = {int(h): i for i, h in enumerate(z["hadm_id"])}
    missing = [h for h in cohort["hadm_id"] if int(h) not in row_of]
    if missing:
        raise RuntimeError(f"{len(missing)} cohort admissions are missing from ehr_features.npz "
                           "(rerun extract_ehr_features.py on this cohort)")
    ehr = z["X"][[row_of[int(h)] for h in cohort["hadm_id"]]].astype(np.float32)
    ehr_times = np.asarray(meta["bin_centers_hours"], dtype=np.float32)

    data = NodeData(
        cohort=cohort,
        y=cohort["label"].to_numpy(dtype=np.int64),
        split=cohort["split"].astype(str).to_numpy(),
        patients=cohort["subject_id"].to_numpy(dtype=np.int64),
        ecg=ecg, ecg_times=ecg_times, ecg_lengths=ecg_lengths,
        ehr=ehr, ehr_times=ehr_times, ehr_meta=meta,
    )
    if verbose:
        counts = {s: int((data.split == s).sum()) for s in ("train", "val", "test")}
        print(f"[data] {data.n} admissions ({counts}), positives {int(data.y.sum())} "
              f"({data.y.mean():.1%}); ECG {ecg.shape}, EHR {ehr.shape}")
    return data
