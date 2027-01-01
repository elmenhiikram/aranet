import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path: Path, model, optimizer, scheduler, **metadata):
    name, keys, pos, gauss, cached = np.random.get_state()
    state = {
        **metadata,
        "model_state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_rng": random.getstate(),
        "numpy_rng": (name, keys.tolist(), pos, gauss, cached),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, model, optimizer, scheduler, config, digest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config or state["manifest_sha256"] != digest:
        raise ValueError("Resume requires the original configuration and manifest")
    model.load_state_dict(state["model_state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    return state["epoch"], state["step"], state["best"]
