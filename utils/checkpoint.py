"""Shared serialization for already-selected training weights."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from models import get_model_type


def save_training_checkpoint(path: str | Path, model: torch.nn.Module,
                             optimizer: torch.optim.Optimizer, config: dict, *,
                             epoch: int, selection: str, seed: int | None,
                             model_config: dict | None = None, **extra) -> None:
    """Save the effective settings and states at the caller's selection point."""
    snapshot = copy.deepcopy(config)
    metadata = copy.deepcopy(config.get('run_metadata', {}))
    if model_config is None:
        model_config = config['model']
    checkpoint = dict(
        model_type=get_model_type(snapshot), model_state_dict=model.state_dict(),
        optimizer_state_dict=optimizer.state_dict(), model_config=copy.deepcopy(model_config),
        config=snapshot, epoch=epoch, selection=selection, seed=seed,
        run_metadata=metadata, processed_data=metadata.get('processed_data'),
        **extra,
    )
    torch.save(checkpoint, path)
