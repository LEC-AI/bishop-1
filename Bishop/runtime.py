"""CUDA inference defaults and opt-in deterministic process settings."""

import os
import sys


def lock_process():
    values = dict(
        PYTHONHASHSEED="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if any(os.environ.get(k) != v for k, v in values.items()):
        os.environ.update(values)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


def reset_rng(*, deterministic=False):
    import random
    import numpy as np
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if not deterministic:
        # Keep the embedding application's math and algorithm settings.
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def create_estimator(
    kind, *, model_path=None, inference_config_path=None, autobatch=False,
    mix_precision=True, adaptive_svd=True, deterministic=False,
):
    """Inherit CUDA autocast and backend settings. Select the SVD solver by matrix size."""
    from pathlib import Path
    import torch
    from .weights import CONFIG, WEIGHTS, NAMES, read_bundle
    from .engine import Estimator

    if not isinstance(autobatch, bool):
        raise TypeError("autobatch must be a bool")
    if not isinstance(adaptive_svd, bool):
        raise TypeError("adaptive_svd must be a bool")
    if not isinstance(mix_precision, bool):
        raise TypeError("mix_precision must be a bool")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a bool")
    reset_rng(deterministic=deterministic)
    if kind not in NAMES:
        raise ValueError(f"Unknown task: {kind}. Use classification or regression.")
    path = Path(model_path) if model_path is not None else WEIGHTS / NAMES[kind]
    config = (
        Path(inference_config_path)
        if inference_config_path is not None
        else CONFIG / f"{kind}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Weights not found: {path.name}. Specify model_path.")
    if not config.is_file():
        raise FileNotFoundError(f"Configuration not found: {config.name}")
    return Estimator(
        tensors=read_bundle(path, kind),
        device=torch.device("cuda:0"),
        inference_config=str(config),
        autobatch=autobatch,
        mix_precision=mix_precision,
        adaptive_svd=adaptive_svd,
        deterministic=deterministic,
    )
