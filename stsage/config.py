"""Run configuration"""
from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    hidden_dim: int = 64
    joint_hidden: tuple = (128,)
    num_gcn_layers: int = 1
    t_model: str = "transformer"        # transformer | tcn | mlp
    pool: str = "attn"                
    use_time_enc: bool = True           
    time_position: str = "after_graph"  
    causal: bool = True
    num_t_layers: int = 1
    num_heads: int = 4
    cat_emb_dim: int = 3
    dropout: float = 0.2
    modalities: tuple = ("ecg", "ehr")

    edge_method: str = "top_perc"      
    top_perc: float = 0.15
    knn_k: int = 15
    self_loops: bool = True

    lr: float = 3e-3
    weight_decay: float = 5e-4
    epochs: int = 100
    patience: int = 10
    pos_weight: float = 4.0
    seed: int = 0
    device: str = "auto"
    label_perm: bool = False
    graph_perm: bool = False
    baseline: str = ""                 

    def to_dict(self):
        d = asdict(self)
        d["joint_hidden"] = list(self.joint_hidden)
        d["modalities"] = list(self.modalities)
        return d

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        for key in ("joint_hidden", "modalities"):
            if key in d:
                d[key] = tuple(d[key])
        return cls(**d)
