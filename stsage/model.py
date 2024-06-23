import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Graph helpers
def build_adj(src, dst, num_nodes, weight=None, device=None):
    src = torch.as_tensor(src, dtype=torch.long, device=device)
    dst = torch.as_tensor(dst, dtype=torch.long, device=device)
    if weight is None:
        w = torch.ones(src.numel(), dtype=torch.float32, device=src.device)
    else:
        w = torch.as_tensor(weight, dtype=torch.float32, device=src.device)
    row_sum = torch.zeros(num_nodes, dtype=w.dtype, device=w.device).index_add_(0, dst, w)
    w = w / row_sum.clamp(min=1e-12)[dst]
    adj = torch.sparse_coo_tensor(torch.stack([dst, src]), w, (num_nodes, num_nodes))
    return adj.coalesce()


def dense_adj(src, dst, num_nodes, weight):
    W = torch.zeros(num_nodes, num_nodes, dtype=weight.dtype, device=weight.device)
    W = W.index_put((dst, src), weight, accumulate=True)
    return W / W.sum(dim=1, keepdim=True).clamp(min=1e-12)


def spmm(adj, h):
    return torch.sparse.mm(adj, h) if adj.is_sparse else adj @ h


class MeanSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.fc_self = nn.Linear(in_dim, out_dim, bias=bias)
        self.fc_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, adj, h, valid=None):
        # valid: optional (N, 1) float mask; neighbours whose step is padding are ignored
        if valid is None:
            neigh = spmm(adj, h)
        else:
            num = spmm(adj, h * valid)
            den = spmm(adj, valid).clamp(min=1e-6)
            neigh = num / den
        return self.fc_self(h) + self.fc_neigh(neigh)


class SharedSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=1, dropout=0.0):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList([MeanSAGELayer(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, adj, x, mask=None):
        # x: (N, T, D) -> (N, T, hidden); mask: (N, T) bool, True = real step
        outs = []
        for t in range(x.size(1)):
            h = x[:, t]
            valid = None if mask is None else mask[:, t:t + 1].to(h.dtype)
            for i, layer in enumerate(self.layers):
                h = layer(adj, h, valid)
                if i < len(self.layers) - 1:
                    h = self.drop(F.relu(h))
            outs.append(h)
        return torch.stack(outs, dim=1)


# Inputs
class CategoricalEmbedder(nn.Module):
    """Learned embedding per categorical column; numeric columns pass through.
    Output layout: [embeddings of categorical columns..., numeric columns...]."""

    def __init__(self, num_features, cat_idxs, cat_dims, emb_dim):
        super().__init__()
        assert len(cat_idxs) == len(cat_dims)
        self.cat_idxs = [int(j) for j in cat_idxs]
        self.cat_dims = [max(int(d), 1) for d in cat_dims]
        cat_set = set(self.cat_idxs)
        self.num_idxs = [j for j in range(num_features) if j not in cat_set]
        self.embs = nn.ModuleList([nn.Embedding(d, emb_dim) for d in self.cat_dims])
        self.register_buffer("num_index", torch.tensor(self.num_idxs, dtype=torch.long), persistent=False)
        self.out_dim = len(self.cat_idxs) * emb_dim + len(self.num_idxs)
        # output dimension -> source column (used to expand per-column masks in explain.py)
        col_of_dim = []
        for j in self.cat_idxs:
            col_of_dim += [j] * emb_dim
        col_of_dim += self.num_idxs
        self.register_buffer("col_of_dim", torch.tensor(col_of_dim, dtype=torch.long), persistent=False)

    def forward(self, x):  # x: (..., F) float, categorical columns hold integer codes
        parts = [emb(x[..., j].long().clamp(0, d - 1))
                 for emb, j, d in zip(self.embs, self.cat_idxs, self.cat_dims)]
        if self.num_idxs:
            parts.append(x.index_select(-1, self.num_index))
        return torch.cat(parts, dim=-1)


class Time2Vec(nn.Module):
    def __init__(self, dim, scale_hours=24.0, min_period_days=0.25, max_period_days=8.0):
        super().__init__()
        assert dim >= 2
        self.scale = scale_hours
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, dim - 1)
        with torch.no_grad():
            periods = torch.logspace(math.log10(min_period_days), math.log10(max_period_days), dim - 1)
            self.per.weight.copy_((2 * math.pi / periods).unsqueeze(1))
            self.per.bias.uniform_(0, 2 * math.pi)

    def forward(self, times):
        # times: (N, T) hours since admission -> (N, T, dim)
        t = times.unsqueeze(-1) / self.scale
        return torch.cat([self.lin(t), torch.sin(self.per(t))], dim=-1)


class TCNTemporal(nn.Module):
    def __init__(self, dim, num_layers=2, kernel_size=2, dropout=0.1):
        super().__init__()
        self.k = kernel_size
        self.convs = nn.ModuleList(
            [nn.Conv1d(dim, dim, kernel_size, dilation=2 ** i) for i in range(num_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask=None):
        x = h.transpose(1, 2)  # (N, H, T)
        for i, conv in enumerate(self.convs):
            pad = (self.k - 1) * (2 ** i)
            y = conv(F.pad(x, (pad, 0)))  # left padding only -> causal
            x = x + self.drop(F.relu(y))
        return x.transpose(1, 2)


class TransformerTemporal(nn.Module):
    def __init__(self, dim, num_layers=1, num_heads=4, dropout=0.1, causal=True):
        super().__init__()
        assert dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, dim_feedforward=2 * dim,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.causal = causal

    def forward(self, h, mask=None):
        T = h.size(1)
        attn_mask = None
        if self.causal:
            attn_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=h.device), diagonal=1)
        kpm = None if mask is None else ~mask
        return self.enc(h, mask=attn_mask, src_key_padding_mask=kpm)


class MLPTemporal(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, h, mask=None):
        return h + self.net(h)


class MaskedPool(nn.Module):
    def __init__(self, dim, mode="attn"):
        super().__init__()
        assert mode in ("attn", "last", "mean")
        self.mode = mode
        if mode == "attn":
            self.score = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1, bias=False))

    def forward(self, h, mask):
        if self.mode == "last":
            idx = mask.long().sum(1).clamp(min=1) - 1
            return h[torch.arange(h.size(0), device=h.device), idx]
        if self.mode == "mean":
            m = mask.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        s = self.score(h).squeeze(-1).masked_fill(~mask, -1e9)
        a = torch.softmax(s, dim=1).unsqueeze(-1)
        return (a * h).sum(1)


# Encoder for one modality, and the two-branch model
class STSageEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, num_gcn_layers=1, t_model="transformer",
                 use_time_enc=True, time_position="after_graph", pool="attn", causal=True,
                 num_t_layers=1, num_heads=4, dropout=0.1, max_seq_len=16,
                 cat_idxs=None, cat_dims=None, cat_emb_dim=3):
        super().__init__()
        assert time_position in ("after_graph", "before_graph")
        self.use_time_enc = use_time_enc
        self.time_position = time_position
        self.embedder = None
        if cat_idxs:
            self.embedder = CategoricalEmbedder(in_dim, cat_idxs, cat_dims, cat_emb_dim)
            in_dim = self.embedder.out_dim
        self.input_dim = in_dim  # size after the embedder; input masks act on this

        self.proj = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.sage = SharedSAGE(hidden_dim, hidden_dim, num_gcn_layers, dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        if use_time_enc:
            self.time_enc = Time2Vec(hidden_dim)
        else:
            self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)

        if t_model == "transformer":
            self.temporal = TransformerTemporal(hidden_dim, num_t_layers, num_heads, dropout, causal)
        elif t_model == "tcn":
            self.temporal = TCNTemporal(hidden_dim, num_t_layers + 1, 2, dropout)
        elif t_model == "mlp":
            self.temporal = MLPTemporal(hidden_dim, dropout)
        else:
            raise ValueError(f"unknown t_model: {t_model}")
        self.pool = MaskedPool(hidden_dim, pool)

    @staticmethod
    def _mask(lengths, N, T, device):
        if lengths is None:
            return torch.ones(N, T, dtype=torch.bool, device=device)
        steps = torch.arange(T, device=device).unsqueeze(0)
        return steps < lengths.to(device).clamp(min=1).unsqueeze(1)

    def _time(self, times, T, device, dtype):
        if self.use_time_enc:
            if times is None:
                raise ValueError("times (hours since admission) are required for the time encoding")
            return self.time_enc(times.to(dtype))
        return self.pos_emb(torch.arange(T, device=device)).unsqueeze(0)

    def forward(self, adj, x, times=None, lengths=None, input_mask=None, return_sequence=False):
        N, T, _ = x.shape
        mask = self._mask(lengths, N, T, x.device)
        if self.embedder is not None:
            x = self.embedder(x)
        if input_mask is not None:
            x = x * input_mask
        z = self.drop(F.relu(self.proj(x)))
        if self.time_position == "before_graph":
            z = z + self._time(times, T, x.device, z.dtype)
            h = self.norm(self.sage(adj, z, mask))
        else:
            h = self.norm(self.sage(adj, z, mask))
            h = h + self._time(times, T, x.device, h.dtype)
        h = self.temporal(h, mask)
        return h if return_sequence else self.pool(h, mask)


class STSageFusion(nn.Module):
    def __init__(self, ecg_in_dim, ehr_in_dim, modalities=("ecg", "ehr"), hidden_dim=64,
                 num_gcn_layers=1, t_model="transformer", use_time_enc=True,
                 time_position="after_graph", pool="attn", causal=True, num_t_layers=1,
                 num_heads=4, cat_idxs=None, cat_dims=None, cat_emb_dim=3,
                 joint_hidden=(128,), dropout=0.2, max_seq_len=16):
        super().__init__()
        self.modalities = tuple(modalities)
        if not self.modalities or not set(self.modalities) <= {"ecg", "ehr"}:
            raise ValueError(f"modalities must be a non-empty subset of (ecg, ehr), got {modalities}")
        common = dict(hidden_dim=hidden_dim, num_gcn_layers=num_gcn_layers, t_model=t_model,
                      use_time_enc=use_time_enc, time_position=time_position, pool=pool,
                      causal=causal, num_t_layers=num_t_layers, num_heads=num_heads,
                      dropout=dropout, max_seq_len=max_seq_len)
        self.encoders = nn.ModuleDict()
        if "ecg" in self.modalities:
            self.encoders["ecg"] = STSageEncoder(ecg_in_dim, **common)
        if "ehr" in self.modalities:
            self.encoders["ehr"] = STSageEncoder(ehr_in_dim, cat_idxs=cat_idxs, cat_dims=cat_dims,
                                                 cat_emb_dim=cat_emb_dim, **common)
        layers, d = [], hidden_dim * len(self.encoders)
        for width in joint_hidden:
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, adj, ecg=None, ehr=None, ecg_times=None, ehr_times=None,
                ecg_lengths=None, ehr_lengths=None, ecg_mask=None, ehr_mask=None):
        reps = []
        if "ecg" in self.encoders:
            reps.append(self.encoders["ecg"](adj, ecg, ecg_times, ecg_lengths, input_mask=ecg_mask))
        if "ehr" in self.encoders:
            if ehr_times is None:  # bin centres of 24-h bins: 12 h, 36 h, ...
                N, T = ehr.shape[:2]
                ehr_times = ((torch.arange(T, device=ehr.device, dtype=ehr.dtype) + 0.5) * 24.0)
                ehr_times = ehr_times.unsqueeze(0).expand(N, -1)
            reps.append(self.encoders["ehr"](adj, ehr, ehr_times, ehr_lengths, input_mask=ehr_mask))
        return self.head(torch.cat(reps, dim=-1)).squeeze(-1)
