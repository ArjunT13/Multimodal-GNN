import json
import os
import random

import torch
import numpy as np
from .config import Config

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_json(path):
    with open(path) as f:
        return json.load(f)


def markdown_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def add_data_args(p, required=True):
    g = p.add_argument_group("data")
    g.add_argument("--cohort_dir", required=required, help="output of build_cohort.py")
    g.add_argument("--ecg_emb_dir", required=required, help="output of extract_ecg_features.py")
    g.add_argument("--ehr_dir", required=required, help="output of extract_ehr_features.py")
    g.add_argument("--max_ecgs", type=int, default=2, help="keep the most recent N ECGs before hour W")


def add_model_args(p):
    d = Config()
    g = p.add_argument_group("model")
    g.add_argument("--hidden_dim", type=int, default=d.hidden_dim)
    g.add_argument("--joint_hidden", type=int, nargs="+", default=list(d.joint_hidden))
    g.add_argument("--num_gcn_layers", type=int, default=d.num_gcn_layers)
    g.add_argument("--t_model", choices=["transformer", "tcn", "mlp"], default=d.t_model)
    g.add_argument("--pool", choices=["attn", "last", "mean"], default=d.pool)
    g.add_argument("--no_time_enc", action="store_true",
                   help="replace the Time2Vec encoding of real hours by a step-index embedding")
    g.add_argument("--time_position", choices=["after_graph", "before_graph"], default=d.time_position,
                   help="add the time encoding after the GraphSAGE step (original) or before it")
    g.add_argument("--num_t_layers", type=int, default=d.num_t_layers)
    g.add_argument("--num_heads", type=int, default=d.num_heads)
    g.add_argument("--cat_emb_dim", type=int, default=d.cat_emb_dim)
    g.add_argument("--dropout", type=float, default=d.dropout)
    g.add_argument("--modalities", nargs="+", choices=["ecg", "ehr"], default=list(d.modalities))

    g = p.add_argument_group("graph")
    g.add_argument("--edge_method", choices=["top_perc", "knn", "none"], default=d.edge_method,
                   help="top_perc: keep the most similar pairs (quadratic, small cohorts); "
                        "knn: k nearest neighbours (scales to full MIMIC); none: no edges")
    g.add_argument("--top_perc", type=float, default=d.top_perc)
    g.add_argument("--knn_k", type=int, default=d.knn_k)

    g = p.add_argument_group("training")
    g.add_argument("--lr", type=float, default=d.lr)
    g.add_argument("--weight_decay", type=float, default=d.weight_decay)
    g.add_argument("--epochs", type=int, default=d.epochs)
    g.add_argument("--patience", type=int, default=d.patience, help="early stopping on validation loss")
    g.add_argument("--pos_weight", type=float, default=d.pos_weight)
    g.add_argument("--seed", type=int, default=d.seed)
    g.add_argument("--device", default=d.device)


def config_from_args(args):
    return Config(
        hidden_dim=args.hidden_dim, joint_hidden=tuple(args.joint_hidden),
        num_gcn_layers=args.num_gcn_layers, t_model=args.t_model, pool=args.pool,
        use_time_enc=not args.no_time_enc, time_position=args.time_position,
        num_t_layers=args.num_t_layers, num_heads=args.num_heads, cat_emb_dim=args.cat_emb_dim,
        dropout=args.dropout, modalities=tuple(args.modalities),
        edge_method=args.edge_method, top_perc=args.top_perc, knn_k=args.knn_k,
        lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs, patience=args.patience,
        pos_weight=args.pos_weight, seed=args.seed, device=args.device,
    )
