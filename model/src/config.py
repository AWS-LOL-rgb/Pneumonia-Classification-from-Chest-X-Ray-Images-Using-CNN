"""Shared configuration, deterministic runtime, and atomic I/O helpers for CXR V10."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_ROOT = PROJECT_ROOT.parent
V9_ROOT = STUDY_ROOT / "cxr_v9_scratch_binary"
V9_MANIFESTS_DIR = V9_ROOT / "manifests"
V9_EVAL_JSON = V9_ROOT / "results" / "evaluation" / "locked_eval_v9.json"

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
EVAL_DIR = RESULTS_DIR / "evaluation"
GALLERIES_DIR = RESULTS_DIR / "galleries"
TESTS_DIR = PROJECT_ROOT / "tests"

IMG_SIZE = 224
SEEDS = (20261205, 20261206, 20261207)
ABLATION_SEED = 20261205
THRESHOLDS = np.linspace(0.20, 0.80, 61)
AGE_BINS = ("<1y", "1-5y", "6-17y", "18-39y", "40-64y", "65+y")


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU expected for V10 study but unavailable.")
    return torch.device("cuda")


def configure_determinism(seed: int) -> torch.device:
    device = get_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return device


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path: Path | str, value: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(p)
    return p


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_torch_save(path: Path | str, payload: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p
