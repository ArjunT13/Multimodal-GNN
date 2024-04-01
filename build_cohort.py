"""
At hour W after admission (default 48 h), predict whether the patient is discharged
within the next H hours (default 24 h), i.e. total length of stay <= W + H.
Only admissions still in hospital at hour W are eligible (LOS >= W).
"""
import argparse
import os

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

OBSERVATION_TYPES = ["AMBULATORY OBSERVATION", "EU OBSERVATION", "DIRECT OBSERVATION"]
EXCLUDED_DISCHARGE_LOCATIONS = ["AGAINST ADVICE"]
TRANSFER_LOCATIONS = ["ACUTE HOSPITAL", "HEALTHCARE FACILITY"]

def node_name(subject_id, hadm_id):
    return f"{int(subject_id)}_{int(hadm_id)}"

def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)

def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)

def load_admissions(hosp_dir):
    cols = ["subject_id", "hadm_id", "admittime", "dischtime", "admission_type",
            "discharge_location", "hospital_expire_flag"]
    df = pd.read_csv(os.path.join(hosp_dir, "admissions.csv.gz"), usecols=cols)
    df["admittime"] = pd.to_datetime(df["admittime"])
    df["dischtime"] = pd.to_datetime(df["dischtime"])
    df["los_hours"] = (df["dischtime"] - df["admittime"]).dt.total_seconds() / 3600.0
    return df


def filter_admissions(df, args):
    """Apply the exclusions in order and record how many admissions each one removed."""
    counts = {"admissions_total": int(len(df))}

    def drop(mask, name):
        nonlocal df
        counts[name] = int(mask.sum())
        df = df.loc[~mask]

    drop(df["admission_type"].isin(OBSERVATION_TYPES), "excluded_observation_admission")
    drop(df["discharge_location"].isin(EXCLUDED_DISCHARGE_LOCATIONS), "excluded_against_advice")
    drop(df["los_hours"] < args.window_hours, "excluded_los_below_window")
    if not args.keep_inhospital_deaths:
        drop(df["hospital_expire_flag"] == 1, "excluded_inhospital_death")
    if args.exclude_transfers:
        drop(df["discharge_location"].isin(TRANSFER_LOCATIONS), "excluded_transfer")
    counts["admissions_after_exclusions"] = int(len(df))
    return df.copy(), counts


def load_ecg_records(ecg_dir):
    df = pd.read_csv(os.path.join(ecg_dir, "record_list.csv"))
    df.columns = [c.lower() for c in df.columns]
    if "path" not in df.columns:
        df["path"] = df["file_name"]
    df["ecg_time"] = pd.to_datetime(df["ecg_time"])
    return df[["subject_id", "study_id", "ecg_time", "path"]]


def match_ecgs(adm, ecg, lookback_hours, window_hours, chunk_subjects=20000):
    """All (admission, ECG) pairs with the ECG in [admittime - lookback, admittime + W]."""
    subjects = adm["subject_id"].unique()
    ecg = ecg[ecg["subject_id"].isin(subjects)]
    parts = []
    for start in range(0, len(subjects), chunk_subjects):
        subj = subjects[start:start + chunk_subjects]
        a = adm.loc[adm["subject_id"].isin(subj), ["subject_id", "hadm_id", "admittime"]]
        e = ecg.loc[ecg["subject_id"].isin(subj)]
        m = a.merge(e, on="subject_id", how="inner")
        hours = (m["ecg_time"] - m["admittime"]).dt.total_seconds() / 3600.0
        keep = (hours >= -lookback_hours) & (hours <= window_hours)
        m = m.loc[keep].copy()
        m["ecg_hours"] = hours[keep]
        parts.append(m)
    if not parts:
        return pd.DataFrame(columns=["subject_id", "hadm_id", "admittime", "study_id",
                                     "ecg_time", "path", "ecg_hours"])
    out = pd.concat(parts, ignore_index=True).drop_duplicates(["hadm_id", "study_id"])
    return out.sort_values(["hadm_id", "ecg_time", "study_id"]).reset_index(drop=True)


def _split(items, labels, frac, seed):
    labels = np.asarray(labels, dtype=int)
    stratify = labels if np.bincount(labels, minlength=2).min() >= 2 else None
    if stratify is None:
        print("[warn] fewer than 2 patients in one class: using an unstratified split")
    return train_test_split(items, test_size=frac, random_state=seed, stratify=stratify)


def patient_level_split(df, test_frac, val_frac, seed):
    patient_label = df.groupby("subject_id")["label"].max().astype(int)  # any positive admission
    patients = patient_label.index.to_numpy()
    train_val, test = _split(patients, patient_label.to_numpy(), test_frac, seed)
    train, val = _split(train_val, patient_label.loc[train_val].to_numpy(), val_frac, seed)
    split_of = {}
    split_of.update({p: "train" for p in train})
    split_of.update({p: "val" for p in val})
    split_of.update({p: "test" for p in test})
    return df["subject_id"].map(split_of)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    hosp_dir = os.path.join(args.mimic_dir, "hosp")

    print("Loading admissions...")
    adm = load_admissions(hosp_dir)
    print("Discharge locations (all admissions):")
    print(adm["discharge_location"].value_counts(dropna=False).to_string())
    adm, counts = filter_admissions(adm, args)

    print("Matching ECGs...")
    ecg = load_ecg_records(args.ecg_dir)
    pairs = match_ecgs(adm, ecg, args.ecg_lookback_hours, args.window_hours, args.chunk_subjects)
    n_ecgs = pairs.groupby("hadm_id")["study_id"].nunique()
    counts["admissions_with_any_ecg"] = int(len(n_ecgs))
    keep_hadm = n_ecgs.index[n_ecgs >= args.min_ecgs]
    counts[f"admissions_with_at_least_{args.min_ecgs}_ecgs"] = int(len(keep_hadm))

    cohort = adm[adm["hadm_id"].isin(keep_hadm)].copy()
    cohort["n_ecgs"] = cohort["hadm_id"].map(n_ecgs).astype(int)
    cohort["transfer_flag"] = cohort["discharge_location"].isin(TRANSFER_LOCATIONS)

    cutoff = args.window_hours + args.horizon_hours
    label = cohort["los_hours"] <= cutoff
    if args.keep_inhospital_deaths:
        label &= cohort["hospital_expire_flag"] == 0
    cohort["label"] = label.astype(int)

    patients = pd.read_csv(os.path.join(hosp_dir, "patients.csv.gz"),
                           usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    cohort = cohort.merge(patients, on="subject_id", how="left")
    cohort["age"] = cohort["anchor_age"] + (cohort["admittime"].dt.year - cohort["anchor_year"])
    cohort = cohort.drop(columns=["anchor_age", "anchor_year"])

    cohort = cohort.sort_values(["subject_id", "hadm_id"]).reset_index(drop=True)
    cohort["split"] = patient_level_split(cohort, args.test_frac, args.val_frac, args.seed)
    cohort.insert(0, "node_name", [node_name(s, h) for s, h in zip(cohort["subject_id"], cohort["hadm_id"])])

    ecgs = pairs[pairs["hadm_id"].isin(cohort["hadm_id"])][
        ["subject_id", "hadm_id", "study_id", "ecg_time", "ecg_hours", "path"]]

    cohort.to_csv(os.path.join(args.out_dir, "cohort.csv"), index=False)
    ecgs.to_csv(os.path.join(args.out_dir, "cohort_ecgs.csv"), index=False)

    counts.update({
        "cohort_admissions": int(len(cohort)),
        "cohort_patients": int(cohort["subject_id"].nunique()),
        "cohort_ecgs": int(len(ecgs)),
        "positive_rate": float(cohort["label"].mean()) if len(cohort) else float("nan"),
        "transfers_in_cohort": int(cohort["transfer_flag"].sum()),
    })
    save_json({"settings": vars(args), "counts": counts}, os.path.join(args.out_dir, "cohort_summary.json"))

    print("\n=== Cohort ===")
    for k, v in counts.items():
        print(f"{k:45s} {v}")
    if len(cohort):
        print("\nAdmissions by split and label:")
        print(cohort.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    print(f"\nSaved to {args.out_dir}")
    return cohort, ecgs

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mimic_dir", required=True, help="MIMIC-IV root (contains hosp/)")
    p.add_argument("--ecg_dir", required=True, help="MIMIC-IV-ECG root (contains record_list.csv)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--window_hours", type=float, default=48.0, help="prediction time W")
    p.add_argument("--horizon_hours", type=float, default=24.0, help="positive if discharged by W + H")
    p.add_argument("--ecg_lookback_hours", type=float, default=12.0,
                   help="also use ECGs recorded up to this many hours before admission (ED ECGs)")
    p.add_argument("--min_ecgs", type=int, default=2, help="minimum number of ECGs in the window")
    p.add_argument("--keep_inhospital_deaths", action="store_true",
                   help="keep admissions ending in death (labelled negative: not discharged alive)")
    p.add_argument("--exclude_transfers", action="store_true",
                   help="drop discharges to another acute hospital / healthcare facility "
                        "(default: keep them, flagged in transfer_flag)")
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--val_frac", type=float, default=0.2, help="fraction of the non-test patients")
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--chunk_subjects", type=int, default=20000,
                   help="patients per chunk when matching ECGs (limits memory on full MIMIC)")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
