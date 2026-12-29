"""Explicit model selection for training interfaces and the shared evaluator."""
from __future__ import annotations

from typing import Any
from torch import nn

from models.contrastive_hi import ContrastiveHI
from models.frame_projections import FrameProjections
from models.hcde import HCDE
from models.kgld import KGLD
from models.ocald import OCALD
from models.proposal_cnn import ProposalCNN
from models.residual import ResidualModel
from models.uihae import UIHAE
from models.vae import build_cvae_model, build_knowledge_ablation, build_vae_model


def get_model_type(config: dict[str, Any]) -> str:
    """Use KGLD as the current name, accepting the old saved model_type only."""
    name = config.get('model_type', 'kgld')
    return 'kgld' if name == 'oc_ivae' else name


def build_model(raw_config: dict[str, Any], model_config: dict[str, Any]) -> nn.Module:
    """Build one explicitly supported model without imposing a common forward tuple.

    Args:
        raw_config: Nested experiment configuration with optional baseline_type.
        model_config: Model dimensions and decoder conditioning settings.
    Returns:
        Model with its own forward interface.
    """
    model_type = get_model_type(raw_config)
    if model_type == 'hcde':
        return HCDE(model_config)
    if model_type == 'uihae':
        return UIHAE(model_config)
    if model_type == 'contrastive_hi':
        return ContrastiveHI(model_config)
    if model_type == 'frame_projections':
        return FrameProjections(model_config)
    if model_type == 'ocald':
        return OCALD(model_config)
    if model_type == 'proposal_cnn':
        return ProposalCNN(model_config)
    if model_type == 'residual':
        return ResidualModel(model_config)
    if model_type != 'kgld':
        raise ValueError(f'unknown model_type: {model_type}')
    baseline_type = raw_config.get("experiment", {}).get("baseline_type") or None
    if baseline_type is None:
        if model_config.get('disable_zc_film', False):
            return build_knowledge_ablation(model_config, 'no_film')
        return KGLD(model_config)
    if baseline_type == "cvae":
        return build_cvae_model(model_config)
    if baseline_type == "vae":
        return build_vae_model(model_config)
    raise ValueError(
        f"Unknown baseline_type {baseline_type!r}. "
        "Supported values: None, 'cvae', 'vae'."
    )


def get_method_name(config: dict) -> str:
    """Name the actual saved model variant, never infer it from the directory name."""
    model_type = get_model_type(config)
    if model_type == 'kgld':
        baseline = config.get('experiment', {}).get('baseline_type')
        if not baseline:
            return 'KGLD'
        return {'vae': 'VAE', 'cvae': 'cVAE'}[baseline]
    if model_type == 'ocald':
        pipeline = config['training']['pipeline']
        decoder_w = config['model'].get('decoder_use_w', False)
        return f'OCALD ({pipeline}, decoder W={decoder_w})'
    if model_type == 'hcde':
        return 'H-CDE (DS03)'
    if model_type == 'uihae':
        return 'UIHAE (DS03)'
    if model_type == 'contrastive_hi':
        return 'Contrastive HI (DS03)'
    if model_type == 'frame_projections':
        return 'Frame Projections'
    if model_type == 'proposal_cnn':
        return 'Proposal-C'
    if model_type == 'residual':
        return f"Residual-{config['model']['variant']} ({config['data'].get('input_mode', 'flight')})"
    raise ValueError(f'unknown model_type: {model_type}')
