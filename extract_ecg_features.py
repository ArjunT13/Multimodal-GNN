"""
Extract ECG features
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from stsage.common import save_json
from stsage.ecg_encoders import get_encoder, read_wfdb


def main(argv=None, reader=None):
    """`reader(ecg_dir, path) -> (signal, fs, lead_names)` can be replaced in tests."""
    args = parse_args(argv)
    reader = reader or read_wfdb
    os.makedirs(args.out_dir, exist_ok=True)

    ecgs = pd.read_csv(os.path.join(args.cohort_dir, "cohort_ecgs.csv"))
    todo = ecgs.drop_duplicates("study_id")[["study_id", "path"]].reset_index(drop=True)
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(todo)} unique ECGs")

    encoder = get_encoder(args.encoder, checkpoint=args.checkpoint, device=args.device,
                          repo=args.repo, merl_arch=args.merl_arch)
    print(f"Encoder: {encoder.describe()}")

    manifest = []
    views, ids, counts = [], [], []

    def flush():
        if not ids:
            return
        try:
            emb = encoder.embed(np.concatenate(views, axis=0))
            per_record = np.split(emb, np.cumsum(counts)[:-1])
        except ValueError:  # records of different shapes: embed one at a time
            per_record = [encoder.embed(v) for v in views]
        for sid, e in zip(ids, per_record):
            np.save(os.path.join(args.out_dir, f"{sid}.npy"), e.mean(axis=0).astype(np.float32))
        views.clear()
        ids.clear()
        counts.clear()

    t0 = time.time()
    for k, (sid, path) in enumerate(todo.itertuples(index=False)):
        sid = int(sid)
        if os.path.exists(os.path.join(args.out_dir, f"{sid}.npy")) and not args.overwrite:
            manifest.append((sid, path, "exists", 0, ""))
            continue
        try:
            signal, fs, lead_names = reader(args.ecg_dir, path)
            n_nonfinite = int((~np.isfinite(signal)).sum())
            v = encoder.preprocess(signal, fs, lead_names)
        except Exception as err:
            manifest.append((sid, path, "error", -1, f"{type(err).__name__}: {err}"))
            continue
        views.append(v)
        ids.append(sid)
        counts.append(len(v))
        manifest.append((sid, path, "ok", n_nonfinite, ""))
        if len(ids) >= args.batch_size:
            flush()
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(todo)} ECGs ({time.time() - t0:.0f}s)", flush=True)
    flush()

    man = pd.DataFrame(manifest, columns=["study_id", "path", "status", "n_nonfinite", "error"])
    man.to_csv(os.path.join(args.out_dir, "manifest.csv"), index=False)
    save_json({"encoder": encoder.describe(), "settings": vars(args)}, os.path.join(args.out_dir, "encoder.json"))
    print("\nStatus counts:")
    print(man["status"].value_counts().to_string())
    print(f"Records containing NaN/inf samples (set to 0): {int((man['n_nonfinite'] > 0).sum())}")
    if (man["status"] == "error").any():
        print("First errors:")
        print(man.loc[man["status"] == "error", ["path", "error"]].head().to_string(index=False))
    print(f"Saved to {args.out_dir}")
    return man

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ecg_dir", required=True, help="MIMIC-IV-ECG root (paths in record_list.csv are relative to it)")
    p.add_argument("--cohort_dir", required=True, help="output folder of build_cohort.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--encoder", choices=["pclr", "merl"], default="pclr")
    p.add_argument("--checkpoint", required=True, help="PCLR.h5, or the MERL checkpoint")
    p.add_argument("--repo", default=None, help="clone of the MERL repository (--encoder merl)")
    p.add_argument("--merl_arch", choices=["resnet", "vit"], default="resnet")
    p.add_argument("--batch_size", type=int, default=32, help="records per forward pass")
    p.add_argument("--device", default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="only the first N ECGs (quick test)")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
