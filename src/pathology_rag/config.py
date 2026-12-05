import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# torch and faiss-cpu each ship their own libomp on macOS. With both loaded and more than
# one OpenMP thread, whichever runs second segfaults. One thread avoids it; PLIP runs on
# MPS and our FAISS searches are single threaded anyway.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["OMP_NUM_THREADS"] = "1"
import faiss  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
# keep Hugging Face downloads inside the project
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))


def load_config(path=None, overrides=None):
    path = Path(path or ROOT / "configs" / "default.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, value in (overrides or {}).items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    # relative paths are relative to the repo root
    for k, v in cfg["paths"].items():
        if not Path(v).is_absolute():
            cfg["paths"][k] = str(ROOT / v)
    return cfg


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def pick_device(name="auto"):
    import torch
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def run_info(cfg):
    """Everything we save next to a result file so it can be reproduced."""
    versions = {}
    for mod in ["numpy", "faiss", "torch", "transformers", "datasets"]:
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": cfg.get("seed"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "versions": versions,
        "config": relative_paths(cfg),
    }


def relative_paths(cfg):
    # don't write absolute paths from this laptop into result files
    out = dict(cfg)
    out["paths"] = {k: os.path.relpath(v, ROOT) for k, v in cfg["paths"].items()}
    return out


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
