import copy

import numpy as np
import torch
import torch.nn as nn

from .common import set_seed
from .data import standardize_ecg, standardize_numeric
from .graph import Edges, build_edges
from .model import STSageFusion, build_adj
from .stats import safe_auroc

PERTURBATIONS = ("graph_off", "ecg_shuffle", "ehr_shuffle", "ecg_times_zero", "drop_last_ecg",
                 "ecg_jitter_1h", "ecg_jitter_2h", "ecg_jitter_4h", "ecg_jitter_8h")


def resolve_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_edges(data, cfg):
    edges = build_edges(data.demographics(), method=cfg.edge_method, top_perc=cfg.top_perc,
                        k=cfg.knn_k, self_loops=cfg.self_loops)
    if cfg.graph_perm:
        edges = edges.permuted(np.random.default_rng(cfg.seed + 7919))
    return edges


def make_inputs(data, train_idx, device):
    n = data.n
    ehr = standardize_numeric(data.ehr, data.ehr_num_idxs, train_idx)
    ecg = standardize_ecg(data.ecg, data.ecg_lengths, train_idx)
    ehr_times = np.broadcast_to(data.ehr_times[None, :], (n, len(data.ehr_times))).copy()
    return {
        "ecg": torch.as_tensor(ecg, dtype=torch.float32, device=device),
        "ecg_times": torch.as_tensor(data.ecg_times, dtype=torch.float32, device=device),
        "ecg_lengths": torch.as_tensor(data.ecg_lengths, dtype=torch.long, device=device),
        "ehr": torch.as_tensor(ehr, dtype=torch.float32, device=device),
        "ehr_times": torch.as_tensor(ehr_times, dtype=torch.float32, device=device),
    }


def build_model(cfg, data):
    return STSageFusion(
        ecg_in_dim=data.ecg.shape[-1], ehr_in_dim=data.ehr.shape[-1], modalities=cfg.modalities,
        hidden_dim=cfg.hidden_dim, num_gcn_layers=cfg.num_gcn_layers, t_model=cfg.t_model,
        use_time_enc=cfg.use_time_enc, time_position=cfg.time_position, pool=cfg.pool,
        causal=cfg.causal, num_t_layers=cfg.num_t_layers, num_heads=cfg.num_heads,
        cat_idxs=data.ehr_cat_idxs, cat_dims=data.ehr_cat_dims, cat_emb_dim=cfg.cat_emb_dim,
        joint_hidden=cfg.joint_hidden, dropout=cfg.dropout,
        max_seq_len=max(data.ecg.shape[1], data.ehr.shape[1]),
    )


def forward(model, adj, inp, ecg_mask=None, ehr_mask=None):
    return model(adj, ecg=inp["ecg"], ehr=inp["ehr"], ecg_times=inp["ecg_times"],
                 ehr_times=inp["ehr_times"], ecg_lengths=inp["ecg_lengths"],
                 ecg_mask=ecg_mask, ehr_mask=ehr_mask)


def fit(model, adj, inp, y, train_idx, val_idx, cfg, verbose=False):
    device = next(model.parameters()).device
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    tr = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    va = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(cfg.pos_weight), device=device))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y_val = np.asarray(y)[val_idx]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(f"need training and validation nodes (got {len(train_idx)} train, {len(val_idx)} val)")

    best_loss, best_state, best_epoch, bad, history = float("inf"), None, -1, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        logits = forward(model, adj, inp)
        loss = loss_fn(logits[tr], y_t[tr])
        loss.backward()
        opt.step()
        train_loss = loss.item()

        model.eval()
        with torch.no_grad():
            logits = forward(model, adj, inp)
            val_loss = float(loss_fn(logits[va], y_t[va]))
            val_auc = safe_auroc(y_val, torch.sigmoid(logits[va]).cpu().numpy())
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auroc": val_auc})
        if verbose:
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  val AUROC {val_auc:.3f}")
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch


@torch.no_grad()
def predict(model, adj, inp):
    model.eval()
    return torch.sigmoid(forward(model, adj, inp)).cpu().numpy()


def perturb(inp, kind, rng):
    out = dict(inp)
    n = inp["ecg"].shape[0]
    dev = inp["ecg"].device
    if kind == "ecg_shuffle":       
        p = torch.as_tensor(rng.permutation(n), device=dev)
        for key in ("ecg", "ecg_times", "ecg_lengths"):
            out[key] = inp[key][p]
    elif kind == "ehr_shuffle":
        p = torch.as_tensor(rng.permutation(n), device=dev)
        out["ehr"] = inp["ehr"][p]
    elif kind == "ecg_times_zero":  
        out["ecg_times"] = torch.zeros_like(inp["ecg_times"])
    elif kind == "drop_last_ecg":   
        out["ecg_lengths"] = (inp["ecg_lengths"] - 1).clamp(min=1)
    elif kind.startswith("ecg_jitter_"):
        h = float(kind[len("ecg_jitter_"):].rstrip("h"))
        noise = rng.uniform(-h, h, size=tuple(inp["ecg_times"].shape))
        out["ecg_times"] = inp["ecg_times"] + torch.as_tensor(noise, dtype=torch.float32, device=dev)
    else:
        raise ValueError(f"unknown perturbation {kind}")
    return out


def train_and_predict(data, edges, train_idx, val_idx, cfg, y_train=None, perturbations=(),
                      verbose=False):
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    inp = make_inputs(data, train_idx, device)
    adj = build_adj(edges.src, edges.dst, edges.num_nodes, device=device)
    model = build_model(cfg, data).to(device)
    y = data.y if y_train is None else y_train
    history, best_epoch = fit(model, adj, inp, y, train_idx, val_idx, cfg, verbose)
    out = {"probs": predict(model, adj, inp), "history": history, "best_epoch": best_epoch,
           "model": model, "adj": adj, "inputs": inp}
    if perturbations:
        rng = np.random.default_rng(cfg.seed + 1)
        out["perturbed"] = {}
        for kind in perturbations:
            if kind == "graph_off":
                eye = Edges.self_loops_only(data.n)
                eye_adj = build_adj(eye.src, eye.dst, eye.num_nodes, device=device)
                out["perturbed"][kind] = predict(model, eye_adj, inp)
            else:
                out["perturbed"][kind] = predict(model, adj, perturb(inp, kind, rng))
    return out
