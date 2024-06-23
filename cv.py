"""
Ablation and cross-validation
"""
import argparse
import os
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from stsage import baselines
from stsage.common import add_data_args, add_model_args, config_from_args
from stsage.common import markdown_table, save_json
from stsage.data import load_data
from stsage.graph import build_edges, graph_stats
from stsage.stats import bootstrap, paired_contrasts, safe_auprc, safe_auroc

ARMS = {
    "main": {},
    "no_time_enc": {"use_time_enc": False},
    "time_before_graph": {"time_position": "before_graph"},
    "tcn": {"t_model": "tcn"},
    "mlp_time": {"t_model": "mlp"},
    "mlp_index": {"t_model": "mlp", "use_time_enc": False},
    "pool_last": {"pool": "last"},
    "pool_mean": {"pool": "mean"},
    "no_graph": {"edge_method": "none"},
    "knn_graph": {"edge_method": "knn"},
    "gcn2": {"num_gcn_layers": 2},
    "ecg_only": {"modalities": ("ecg",)},
    "ehr_only": {"modalities": ("ehr",)},
    "graph_perm": {"graph_perm": True},
    "label_perm": {"label_perm": True},
    "logreg": {"baseline": "logreg"},
    "gbm": {"baseline": "gbm"},
}
DEFAULT_ARMS = ["main", "no_time_enc", "mlp_time", "no_graph", "ecg_only", "ehr_only",
                "graph_perm", "label_perm", "logreg", "gbm"]


def assign_folds(y, patients, k, seed):
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1)
    for f, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, patients)):
        fold[te] = f
    for f in range(k):
        n_pos, n_all = int(y[fold == f].sum()), int((fold == f).sum())
        if n_pos == 0 or n_pos == n_all:
            raise RuntimeError(f"fold {f} has {n_pos}/{n_all} positives (seed {seed}): use fewer folds")
    return fold


def edges_for(cfg, data, cache):
    key = (cfg.edge_method, cfg.top_perc, cfg.knn_k, cfg.self_loops, cfg.graph_perm,
           cfg.seed if cfg.graph_perm else None)
    if key not in cache:
        edges = build_edges(data.demographics(), method=cfg.edge_method, top_perc=cfg.top_perc,
                            k=cfg.knn_k, self_loops=cfg.self_loops)
        if cfg.graph_perm:
            edges = edges.permuted(np.random.default_rng(cfg.seed + 7919))
        cache[key] = edges
    return cache[key]


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    base = config_from_args(args)
    arms = list(dict.fromkeys(args.arms))
    if args.reference not in arms:
        arms.insert(0, args.reference)
    data = load_data(args.cohort_dir, args.ecg_emb_dir, args.ehr_dir, max_ecgs=args.max_ecgs)
    y, patients, n = data.y, data.patients, data.n
    R, K = args.repeats, args.folds

    need_torch = any(not ARMS[a].get("baseline") for a in arms)
    if need_torch:
        from stsage import engine  # imported lazily so baseline-only runs work without PyTorch
    flat = baselines.flat_features(data)[0] if any(ARMS[a].get("baseline") for a in arms) else None
    perturbations = []
    if args.perturb:
        if ARMS[args.reference].get("baseline"):
            raise SystemExit("--perturb needs a graph model as --reference")
        perturbations = list(engine.PERTURBATIONS)

    edge_cache = {}
    gstats = graph_stats(edges_for(base, data, edge_cache), y)
    print(f"[graph] {gstats}")

    oof = {a: np.full((R, n), np.nan) for a in arms}
    pert = {k: np.full((R, n), np.nan) for k in perturbations}
    best_epochs = {a: [] for a in arms}
    for r in range(R):
        fold = assign_folds(y, patients, K, seed=r)
        for f in range(K):
            te = np.flatnonzero(fold == f)
            va = np.flatnonzero(fold == (f + 1) % K)
            tr = np.flatnonzero((fold != f) & (fold != (f + 1) % K))
            for arm in arms:
                cfg = replace(base, **ARMS[arm])
                cfg = replace(cfg, seed=base.seed + r)
                if cfg.baseline:
                    oof[arm][r, te] = baselines.fit_predict(cfg.baseline, flat, y, tr, seed=cfg.seed)[te]
                    continue
                y_train = None
                if cfg.label_perm:
                    rng = np.random.default_rng(10_000 + 100 * r + f)
                    y_train = y.copy()
                    tv = np.concatenate([tr, va])
                    y_train[tv] = rng.permutation(y[tv])
                res = engine.train_and_predict(
                    data, edges_for(cfg, data, edge_cache), tr, va, cfg, y_train=y_train,
                    perturbations=perturbations if arm == args.reference else ())
                oof[arm][r, te] = res["probs"][te]
                best_epochs[arm].append(res["best_epoch"])
                for kind, p in res.get("perturbed", {}).items():
                    pert[kind][r, te] = p[te]
            print(f"repeat {r + 1}/{R} fold {f + 1}/{K} done", flush=True)

    for arm in arms:
        assert not np.isnan(oof[arm]).any(), f"{arm}: some admissions have no out-of-fold prediction"

    avg = {a: oof[a].mean(axis=0) for a in arms}  # repeat-averaged, still out-of-fold
    names = arms + [f"perturb:{k}" for k in perturbations]
    preds = dict(avg)
    preds.update({f"perturb:{k}": pert[k].mean(axis=0) for k in perturbations})
    boots = bootstrap(y, preds, patients, n_boot=args.n_boot, seed=0)
    point = {name: safe_auroc(y, preds[name]) for name in names}

    rows = []
    for a in arms:
        aucs = [safe_auroc(y, oof[a][r]) for r in range(R)]
        aps = [safe_auprc(y, oof[a][r]) for r in range(R)]
        lo, hi = (np.percentile(boots[a], [2.5, 97.5]) if len(boots[a]) else (np.nan, np.nan))
        rows.append({"arm": a, "auroc_mean": np.mean(aucs), "auroc_sd": np.std(aucs),
                     "auprc_mean": np.mean(aps), "auprc_sd": np.std(aps),
                     "auroc_avg_pred": point[a], "ci_low": lo, "ci_high": hi,
                     "best_epoch_median": float(np.median(best_epochs[a])) if best_epochs[a] else np.nan})
    summary = pd.DataFrame(rows)
    contrasts = paired_contrasts(boots, point, args.reference, names=arms)
    reliance = paired_contrasts(boots, point, args.reference,
                                names=[f"perturb:{k}" for k in perturbations]) if perturbations else pd.DataFrame()

    np.savez_compressed(os.path.join(args.out_dir, "oof_predictions.npz"), y=y, patients=patients,
                        node_names=np.array(data.node_names), arms=np.array(arms),
                        **{f"arm__{a}": oof[a] for a in arms},
                        **{f"perturb__{k}": pert[k] for k in perturbations})
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    contrasts.to_csv(os.path.join(args.out_dir, "contrasts.csv"), index=False)
    if len(reliance):
        reliance.to_csv(os.path.join(args.out_dir, "reliance.csv"), index=False)
    save_json({"config": base.to_dict(), "arms": {a: ARMS[a] for a in arms}, "folds": K, "repeats": R,
               "reference": args.reference, "graph": gstats, "valid_bootstrap_resamples": len(boots[arms[0]])},
              os.path.join(args.out_dir, "cv_config.json"))

    report = ["# Cross-validation report\n",
              f"{n} admissions, {int(y.sum())} positives ({y.mean():.1%}), "
              f"{len(np.unique(patients))} patients; {K} folds x {R} repeats; "
              f"{len(boots[arms[0]])} valid patient-level bootstrap resamples.\n",
              f"AUPRC chance level = prevalence = {y.mean():.3f}.\n",
              "## Arms\n", markdown_table(summary), "",
              f"## Difference in AUROC vs `{args.reference}` (paired bootstrap)\n",
              markdown_table(contrasts) if len(contrasts) else "(no other arms)", ""]
    if len(reliance):
        report += [f"## Reliance tests on `{args.reference}` (AUROC change when the input is perturbed)\n",
                   markdown_table(reliance), ""]
    report.append("A difference is only worth reporting when its interval excludes 0; with a few hundred "
                  "admissions, intervals of +-0.05 AUROC or more are normal.")
    with open(os.path.join(args.out_dir, "report.md"), "w") as fh:
        fh.write("\n".join(report) + "\n")

    print("\n" + markdown_table(summary))
    print(f"\nvs {args.reference}:\n" + (markdown_table(contrasts) if len(contrasts) else "-"))
    if len(reliance):
        print("\nreliance:\n" + markdown_table(reliance))
    print(f"\nSaved to {args.out_dir}")
    return summary, contrasts, reliance


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(p)
    add_model_args(p)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=sorted(ARMS))
    p.add_argument("--reference", default="main", help="arm the others are compared with")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--perturb", action="store_true", help="reliance tests on the reference arm")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
