"""
Frozen PCLR ECG encoder for extract_ecg_features.py.
"""
import os

import numpy as np
import wfdb
import tensorflow as tf

STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
_TO_MILLIVOLT = {"mv": 1.0, "uv": 1e-3, "µv": 1e-3, "μv": 1e-3, "v": 1e3}


# signal helpers
def reorder_leads(signal, sig_names, order=STANDARD_LEADS):
    lookup = {str(n).strip().lower(): i for i, n in enumerate(sig_names)}
    missing = [name for name in order if name.lower() not in lookup]
    if missing:
        raise ValueError(f"leads {missing} not found in record leads {list(sig_names)}")
    return signal[:, [lookup[name.lower()] for name in order]]


def fixed_length(x, n):
    if x.shape[1] >= n:
        return x[:, :n]
    return np.pad(x, ((0, 0), (0, n - x.shape[1])))


def read_wfdb(ecg_dir, rel_path):
    base = os.path.join(ecg_dir, str(rel_path))
    for ext in (".hea", ".dat"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    signal, fields = wfdb.rdsamp(base)
    units = fields.get("units") or ["mV"] * signal.shape[1]
    scale = np.array([_TO_MILLIVOLT.get(str(u).strip().lower(), 1.0) for u in units], dtype=np.float64)
    return (signal * scale).astype(np.float32), float(fields["fs"]), list(fields["sig_name"])


class ECGEncoder:
    name = "base"
    dim = None

    def preprocess(self, signal, fs, sig_names):
        raise NotImplementedError

    def embed(self, batch):
        raise NotImplementedError

    def describe(self):
        return {"name": self.name, "dim": self.dim}


# PCLR
PCLR_SAMPLES = 4096


def pclr_preprocess(signal, fs, sig_names):
    x = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = fixed_length(reorder_leads(x, sig_names).T, int(round(10 * fs)))  # (12, samples)
    src = np.linspace(0.0, 1.0, x.shape[1])
    dst = np.linspace(0.0, 1.0, PCLR_SAMPLES)
    out = np.stack([np.interp(dst, src, lead) for lead in x], axis=1)  # (4096, 12)
    return out[None].astype(np.float32)


class PCLREncoder(ECGEncoder):
    name = "pclr"

    def __init__(self, checkpoint, device="auto"):
        if device == "cpu":
            tf.config.set_visible_devices([], "GPU")
        self.tf = tf
        self.model = tf.keras.models.load_model(checkpoint, compile=False)
        self.dim = int(self.embed(np.zeros((1, PCLR_SAMPLES, 12), np.float32)).shape[1])

    def preprocess(self, signal, fs, sig_names):
        return pclr_preprocess(signal, fs, sig_names)

    def embed(self, batch):
        out = self.model(self.tf.convert_to_tensor(batch, dtype=self.tf.float32), training=False)
        return np.asarray(out, dtype=np.float32)

    def describe(self):
        return {"name": self.name, "dim": self.dim, "input": "(4096, 12) channels-last, millivolts",
                "lead_order": STANDARD_LEADS, "samples": PCLR_SAMPLES,
                "preprocessing": "first 10 s, linear interpolation to 4096 samples per lead, no filtering",
                "output": "global-average-pooled 'embed' layer"}


def get_encoder(name="pclr", checkpoint=None, device="auto"):
    if name != "pclr":
        raise ValueError(f"unknown encoder {name}")
    return PCLREncoder(checkpoint, device=device)
