"""Loading the shards written by scripts/build_data.py (same layout as the Deliverable 2 notebook).
Windows are returned in the shared model format: [1024,6], normalized with norm_stats.npz.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_dataset_protocol(proc):
    """Read the protocol marker written only after a complete dataset build."""
    manifest_path = Path(proc) / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing {manifest_path}; rebuild the paired dataset with scripts/build_data.py"
        )
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int:
        raise ValueError(f"{manifest_path} must contain an integer protocol version")
    return manifest


def load_raw(proc, name):
    """Physical-unit arrays and metadata of one set: x_corrupt [N,1024,6], x_clean [N,1024,6], y [N,1024], meta."""
    proc = Path(proc)
    d = [np.load(f) for f in sorted((proc / name).glob("shard_*.npz"))]
    if not d:
        raise FileNotFoundError(f"no shards in {proc / name}; run scripts/build_data.py first")
    xin = np.concatenate([a["x_corrupt"] for a in d]); xt = np.concatenate([a["x_clean"] for a in d])
    y = np.concatenate([a["y_state"] for a in d])
    m = pd.read_csv(proc / name / "meta.csv")
    m["family"] = m.source_id.str.split(":").str[0]
    m["group"] = m.case
    if name == "test_unseen_source":
        m["group"] = "real_source (" + m.family + ")"
    return xin, xt, y, m


class VibDataset(Dataset):
    """(input, target, state): [1024,6] float32, [1024,6] float32, [1024] int64. Same normalization on both."""

    def __init__(self, proc, name, mean, std, limit=None):
        xin, xt, y, self.meta = load_raw(proc, name)
        if limit:
            xin, xt, y, self.meta = xin[:limit], xt[:limit], y[:limit], self.meta.iloc[:limit].reset_index(drop=True)
        self.x = torch.from_numpy(((xin - mean) / std).astype(np.float32))
        self.t = torch.from_numpy(((xt - mean) / std).astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.t[i], self.y[i]
