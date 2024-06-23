"""
train ST-SAGE
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from stsage import engine
from stsage.common import add_data_args, add_model_args, config_from_args
from stsage.common import save_json
from stsage.data import load_data
from stsage.graph import graph_stats
from stsage.stats import summarize, youden_threshold


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    add_model_args(p)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--verbose", action="store_true", help="print every epoch")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = config_from_args(args)
    data = load_data(args.cohort_dir, args.ecg_emb_dir, args.ehr_dir, max_ecgs=args.max_ecgs)
    tr, va, te = data.split_idx("train"), data.split_idx("val"), data.split_idx("test")
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        if len(idx) == 0 or len(np.unique(data.y[idx])) < 2:
            raise SystemExit(f"the {name} split has {len(idx)} admissions and "
                             f"{int(data.y[idx].sum()) if len(idx) else 0} positives: it needs both classes. "
                             "Check the [data] messages above (missing ECG embeddings?), or use cv.py "
                             "for small cohorts.")

    edges = engine.make_edges(data, cfg)
    gstats = graph_stats(edges, data.y, tr)
    print(f"[graph] {gstats}")

    res = engine.train_and_predict(data, edges, tr, va, cfg, verbose=args.verbose)
    probs = res["probs"]
    thr = youden_threshold(data.y[va], probs[va])
    metrics = {
        "train": summarize(data.y[tr], probs[tr], thr),
        "val": summarize(data.y[va], probs[va], thr),
        "test": summarize(data.y[te], probs[te], thr),
        "threshold_from_val": thr,
        "best_epoch": res["best_epoch"],
        "graph": gstats,
    }

    save_json(metrics, os.path.join(args.out_dir, "metrics.json"))
    save_json({"config": cfg.to_dict(),
               "data": {"cohort_dir": os.path.abspath(args.cohort_dir),
                        "ecg_emb_dir": os.path.abspath(args.ecg_emb_dir),
                        "ehr_dir": os.path.abspath(args.ehr_dir), "max_ecgs": args.max_ecgs}},
              os.path.join(args.out_dir, "config.json"))
    pd.DataFrame(res["history"]).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)
    pd.DataFrame({
        "node_name": data.node_names, "subject_id": data.cohort["subject_id"],
        "hadm_id": data.cohort["hadm_id"], "split": data.split, "label": data.y, "prob": probs,
    }).to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)
    torch.save(res["model"].state_dict(), os.path.join(args.out_dir, "model.pt"))

    print(f"\nbest epoch {res['best_epoch']}, threshold {thr:.3f} (from validation)")
    for split in ("val", "test"):
        m = metrics[split]
        print(f"{split:5s} n={m['n']:5d} pos={m['positives']:4d}  AUROC {m['auroc']:.3f}  "
              f"AUPRC {m['auprc']:.3f} (prevalence {m['prevalence']:.3f})  Brier {m['brier']:.3f}  "
              f"sens {m['sensitivity']:.2f} spec {m['specificity']:.2f}")
    print(f"Saved to {args.out_dir}")
    return metrics


if __name__ == "__main__":
    main()
