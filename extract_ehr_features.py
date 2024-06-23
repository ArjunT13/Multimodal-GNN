"""
Extract EHR features from the first W hours (default 48 h) of each admission.
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

from stsage.common import save_json

LAB_NOT_MEASURED, LAB_NORMAL, LAB_ABNORMAL = 0, 1, 2


def read_filtered(path, usecols, hadm_ids, chunksize, dtype=None):
    """Read a large MIMIC csv.gz in chunks and keep rows of cohort admissions."""
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in usecols if c in header]
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, dtype=dtype):
        chunk = chunk[chunk["hadm_id"].isin(hadm_ids)]
        if len(chunk):
            parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=usecols)
    df = pd.concat(parts, ignore_index=True)
    df["hadm_id"] = df["hadm_id"].astype("int64")
    return df


def normalize_text(s):
    return s.astype("string").str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def normalize_ndc(s):
    s = s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return s.str.replace(r"\D", "", regex=True)


def assign_bins(event_time, avail_time, admittime, args, n_bins):
    """Bin index per event, -1 if the event is outside the feature window."""
    hours = (event_time - admittime).dt.total_seconds() / 3600.0
    avail_hours = (avail_time - admittime).dt.total_seconds() / 3600.0
    inside = hours.notna() & avail_hours.notna()
    inside &= (avail_hours <= args.window_hours) & (hours >= -args.lookback_hours)
    if args.bin_mode == "hours":
        b = np.floor(hours.to_numpy(dtype=float) / args.bin_hours)
        b = np.clip(b, 0, n_bins - 1)
    else:  # calendar days from the admission date: 0 = admission day
        day = (event_time.dt.normalize() - admittime.dt.normalize()).dt.days
        inside &= (day >= 0) & (day < n_bins)
        b = day.to_numpy(dtype=float)
    inside = inside.to_numpy(dtype=bool)
    return np.where(inside, np.nan_to_num(b, nan=-1), -1).astype(np.int64)


def choose_vocab(keys, hadm, train_hadm, top_k):
    """Top-k keys by the fraction of training admissions in which they occur."""
    df = pd.DataFrame({"key": keys, "hadm_id": hadm})
    df = df[df["hadm_id"].isin(train_hadm)].drop_duplicates()
    if df.empty:
        return pd.DataFrame(columns=["key", "train_frac"])
    freq = df.groupby("key")["hadm_id"].nunique().sort_values(ascending=False, kind="stable")
    freq = freq.head(top_k)
    return pd.DataFrame({"key": freq.index, "train_frac": (freq / max(len(train_hadm), 1)).to_numpy()})


# labs
def lab_features(args, hosp_dir, cohort, n_bins, row_of, train_hadm):
    labs = read_filtered(os.path.join(hosp_dir, "labevents.csv.gz"),
                         ["hadm_id", "itemid", "charttime", "storetime", "flag"],
                         set(cohort["hadm_id"]), args.chunksize, dtype={"flag": "string"})
    print(f"Lab rows for cohort admissions: {len(labs)}")
    if labs.empty:
        print("[warn] no lab rows for the cohort: lab features are all 'not measured'")
        return np.zeros((len(cohort), n_bins, 0), np.float32), [], _empty_vocab(["itemid", "name"]), labs
    labs["charttime"] = pd.to_datetime(labs["charttime"])
    if "storetime" in labs.columns and args.lab_time == "storetime":
        avail = pd.to_datetime(labs["storetime"]).fillna(labs["charttime"])
    else:
        avail = labs["charttime"]
    admit = labs["hadm_id"].map(cohort.set_index("hadm_id")["admittime"])
    labs["bin"] = assign_bins(labs["charttime"], avail, admit, args, n_bins)
    n_out = int((labs["bin"] < 0).sum())
    labs = labs[labs["bin"] >= 0].copy()
    print(f"Lab rows inside the window: {len(labs)} (dropped {n_out})")

    vocab = choose_vocab(labs["itemid"], labs["hadm_id"], train_hadm, args.top_k_labs)
    items = pd.read_csv(os.path.join(hosp_dir, "d_labitems.csv.gz"))
    items = items.set_index("itemid")
    names = []
    for itemid in vocab["key"]:
        if itemid in items.index:
            label, fluid = items.at[itemid, "label"], items.at[itemid, "fluid"]
            names.append(f"lab: {label} ({fluid})")
        else:
            names.append(f"lab: item {itemid}")
    names = _dedupe(names, [f"item {i}" for i in vocab["key"]])

    X = np.zeros((len(cohort), n_bins, len(vocab)), dtype=np.float32)
    col_of = {k: j for j, k in enumerate(vocab["key"])}
    labs = labs[labs["itemid"].isin(list(col_of))]
    if len(labs):
        abnormal = labs["flag"].astype("string").str.strip().str.lower().eq("abnormal").fillna(False)
        state = np.where(abnormal.to_numpy(dtype=bool), LAB_ABNORMAL, LAB_NORMAL).astype(np.float32)
        rows = labs["hadm_id"].map(row_of).to_numpy(dtype=np.int64)
        cols = labs["itemid"].map(col_of).to_numpy(dtype=np.int64)
        np.maximum.at(X, (rows, labs["bin"].to_numpy(dtype=np.int64), cols), state)
    vocab = vocab.assign(name=names, itemid=vocab["key"])
    events = labs[["hadm_id", "itemid", "charttime", "bin", "flag"]] if args.save_events else None
    return X, names, vocab, events


# medications
def med_features(args, hosp_dir, cohort, n_bins, row_of, train_hadm):
    meds = read_filtered(os.path.join(hosp_dir, "prescriptions.csv.gz"),
                         ["hadm_id", "starttime", "drug", "ndc"],
                         set(cohort["hadm_id"]), args.chunksize,
                         dtype={"ndc": "string", "drug": "string"})
    print(f"Prescription rows for cohort admissions: {len(meds)}")
    if meds.empty:
        print("[warn] no prescription rows for the cohort: no medication features")
        return np.zeros((len(cohort), n_bins, 0), np.float32), [], _empty_vocab(["key", "name"]), meds
    meds["starttime"] = pd.to_datetime(meds["starttime"])
    admit = meds["hadm_id"].map(cohort.set_index("hadm_id")["admittime"])
    meds["bin"] = assign_bins(meds["starttime"], meds["starttime"], admit, args, n_bins)
    n_out = int((meds["bin"] < 0).sum())
    meds = meds[meds["bin"] >= 0].copy()
    print(f"Prescription rows inside the window: {len(meds)} (dropped {n_out}, incl. missing starttime)")

    if args.med_map_csv:
        mapping = pd.read_csv(args.med_map_csv, dtype="string")
        key_col, group_col = mapping.columns[:2]
        norm = normalize_ndc if args.med_map_on == "ndc" else normalize_text
        lookup = dict(zip(norm(mapping[key_col]), mapping[group_col]))
        meds["key"] = norm(meds[args.med_map_on]).map(lookup)
        n_unmapped = int(meds["key"].isna().sum())
        print(f"Prescriptions without a group in {args.med_map_csv}: {n_unmapped}")
        meds = meds[meds["key"].notna()]
    else:
        meds["key"] = normalize_text(meds["drug"])
        meds = meds[meds["key"].notna() & (meds["key"] != "")]

    vocab = choose_vocab(meds["key"], meds["hadm_id"], train_hadm, args.top_k_meds)
    names = [f"med: {k}" for k in vocab["key"]]
    X = np.zeros((len(cohort), n_bins, len(vocab)), dtype=np.float32)
    col_of = {k: j for j, k in enumerate(vocab["key"])}
    meds = meds[meds["key"].isin(list(col_of))]
    if len(meds):
        rows = meds["hadm_id"].map(row_of).to_numpy(dtype=np.int64)
        cols = meds["key"].map(col_of).to_numpy(dtype=np.int64)
        np.add.at(X, (rows, meds["bin"].to_numpy(dtype=np.int64), cols), 1.0)
    vocab = vocab.assign(name=names)
    events = meds[["hadm_id", "key", "starttime", "bin"]] if args.save_events else None
    return X, names, vocab, events


def _empty_vocab(cols):
    return pd.DataFrame({c: [] for c in cols + ["train_frac"]})


def _dedupe(names, suffixes):
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
    for n, s in zip(names, suffixes):
        out.append(f"{n} [{s}]" if seen[n] > 1 else n)
    return out


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    hosp_dir = os.path.join(args.mimic_dir, "hosp")

    cohort = pd.read_csv(os.path.join(args.cohort_dir, "cohort.csv"))
    cohort["admittime"] = pd.to_datetime(cohort["admittime"])
    cohort = cohort.sort_values(["subject_id", "hadm_id"]).reset_index(drop=True)
    row_of = {h: i for i, h in enumerate(cohort["hadm_id"])}
    train_hadm = set(cohort.loc[cohort["split"] == "train", "hadm_id"])
    n_bins = int(math.ceil(args.window_hours / args.bin_hours - 1e-9))
    if args.bin_mode == "calendar":
        n_bins = int(math.ceil(args.window_hours / 24.0 - 1e-9))
    print(f"{len(cohort)} admissions, {n_bins} bins ({args.bin_mode}), "
          f"vocabularies chosen on {len(train_hadm)} training admissions")

    X_lab, lab_names, lab_vocab, lab_events = lab_features(args, hosp_dir, cohort, n_bins, row_of, train_hadm)
    X_med, med_names, med_vocab, med_events = med_features(args, hosp_dir, cohort, n_bins, row_of, train_hadm)

    age = cohort["age"].to_numpy(dtype=np.float32)
    gender_levels = sorted(cohort["gender"].dropna().astype(str).unique().tolist())
    gender_code = cohort["gender"].astype(str).map({g: i for i, g in enumerate(gender_levels)})
    gender_code = gender_code.fillna(0).to_numpy(dtype=np.float32)
    X_demo = np.stack([np.repeat(age[:, None], n_bins, 1), np.repeat(gender_code[:, None], n_bins, 1)], -1)

    X = np.concatenate([X_demo, X_lab, X_med], axis=-1).astype(np.float32)
    names = ["age", "gender"] + lab_names + med_names
    types = ["num", "cat"] + ["cat"] * len(lab_names) + ["num"] * len(med_names)
    n_cat = [0, max(len(gender_levels), 1)] + [3] * len(lab_names) + [0] * len(med_names)
    if args.bin_mode == "hours":
        edges = [min(b * args.bin_hours, args.window_hours) for b in range(n_bins + 1)]
        edges[0] = -args.lookback_hours
        centers = [(max(edges[b], 0.0) + edges[b + 1]) / 2 for b in range(n_bins)]
    else:
        centers = [(b + 0.5) * 24.0 for b in range(n_bins)]

    np.savez_compressed(os.path.join(args.out_dir, "ehr_features.npz"), X=X,
                        hadm_id=cohort["hadm_id"].to_numpy(dtype=np.int64))
    meta = {
        "names": names, "types": types, "n_categories": n_cat,
        "bin_mode": args.bin_mode, "n_bins": n_bins, "bin_centers_hours": centers,
        "gender_levels": gender_levels,
        "lab_states": {"0": "not measured", "1": "measured, no abnormal flag", "2": "abnormal"},
        "lab_vocab": lab_vocab[["itemid", "name", "train_frac"]].to_dict("records"),
        "med_vocab": med_vocab[["key", "name", "train_frac"]].to_dict("records"),
        "settings": vars(args),
    }
    save_json(meta, os.path.join(args.out_dir, "ehr_meta.json"))
    if args.save_events:
        lab_events.to_csv(os.path.join(args.out_dir, "lab_events_in_window.csv.gz"), index=False)
        med_events.to_csv(os.path.join(args.out_dir, "med_events_in_window.csv.gz"), index=False)

    measured = (X_lab > 0).mean() if X_lab.size else float("nan")
    print(f"\nX shape {X.shape}: {len(lab_names)} labs, {len(med_names)} drugs, 2 demographics")
    print(f"Fraction of (admission, bin, lab) cells measured: {measured:.3f}")
    print(f"Saved to {args.out_dir}")
    return X, meta

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mimic_dir", required=True, help="MIMIC-IV root (contains hosp/)")
    p.add_argument("--cohort_dir", required=True, help="output folder of build_cohort.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--window_hours", type=float, default=48.0)
    p.add_argument("--bin_hours", type=float, default=24.0)
    p.add_argument("--lookback_hours", type=float, default=12.0,
                   help="events up to this many hours before admittime go into the first bin")
    p.add_argument("--bin_mode", choices=["hours", "calendar"], default="hours",
                   help="hours: bins counted from admittime (default). calendar: calendar days "
                        "from the admission date, as in the original notebook (events on a third "
                        "calendar day inside the window are dropped)")
    p.add_argument("--lab_time", choices=["storetime", "charttime"], default="storetime",
                   help="time used for the hour-W cutoff of lab results")
    p.add_argument("--top_k_labs", type=int, default=50)
    p.add_argument("--top_k_meds", type=int, default=100)
    p.add_argument("--med_map_csv", default=None,
                   help="optional 2-column CSV (key, group) mapping drugs to groups, e.g. classes")
    p.add_argument("--med_map_on", choices=["drug", "ndc"], default="drug",
                   help="prescriptions column matched against the first column of --med_map_csv")
    p.add_argument("--chunksize", type=int, default=2_000_000)
    p.add_argument("--save_events", action="store_true",
                   help="also write the in-window lab/medication events for auditing")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
