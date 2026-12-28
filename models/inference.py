"""Single-batch flight inference. Callers set eval mode and disable gradients."""
from __future__ import annotations

from torch import Tensor, nn

from models.contrastive_hi import ContrastiveHI
from models.frame_projections import FrameProjections
from models.kgld import KGLD
from models.ocald import OCALD, to_valid_prefix
from models.proposal_cnn import ProposalCNN
from models.uihae import UIHAE
from dataset import resample_flights


def predict_health_score(model: nn.Module, x: Tensor, mask: Tensor, u: Tensor,
                         w: Tensor, device: str = 'cpu') -> Tensor:
    """Return one raw health score per flight, before dev scaling."""
    if isinstance(model, UIHAE):
        return model.encode(x.to(device))
    if isinstance(model, ContrastiveHI):
        return model.health_score(x.to(device), mask.to(device))
    if isinstance(model, OCALD):
        return model.health_score(x.to(device), w.to(device), mask.to(device))
    if isinstance(model, ProposalCNN):
        return model.encode(x.to(device))
    if isinstance(model, KGLD):
        # VAE, cVAE and knowledge ablations replace modules on a KGLD instance.
        return model(x.to(device), mask.to(device), u.to(device), w.to(device))['hi_raw']
    raise ValueError(f'unsupported flight health score model: {type(model).__name__}')


def extract_representation(model: nn.Module, x: Tensor, mask: Tensor, w: Tensor,
                           device: str = 'cpu', *, u: Tensor | None = None,
                           branch: str | None = None) -> Tensor:
    """Return a [batch, features] matrix for the frozen linear probe."""
    x, mask = x.to(device), mask.to(device)
    if isinstance(model, ContrastiveHI):
        return model.encoder(resample_flights(x, mask, model.length))
    if isinstance(model, FrameProjections):
        return model.representation(x, mask)
    if isinstance(model, OCALD):
        x, _, mask = to_valid_prefix(x, w.to(device), mask)
        return model.encode(x, mask)[0]  # mu_I only
    if isinstance(model, ProposalCNN):
        return model.encode(x)[:, None]
    if isinstance(model, KGLD):
        h = model.backbone(x, mask)
        if branch == 'condition':
            return model.zc_branch(h, mask, u.to(device))[0]
        return model.zd_branch(h, mask)[0]
    raise ValueError(f'unsupported linear probe model: {type(model).__name__}')


def score_description(model_type: str, window_mode: bool) -> str:
    """Describe the raw score recorded in evaluation metadata."""
    if model_type == 'kgld':
        return ('deterministic posterior mean, existing decreasing-health linear HI head, '
                'no sigmoid or sign selection')
    if model_type == 'ocald':
        return '-score(mu_I), deterministic posterior mean'
    if model_type == 'uihae':
        return 'mean X-only UIHAE window bottleneck per flight, higher is healthier'
    if model_type == 'contrastive_hi':
        return 'signed Euclidean distance to train healthy-prefix linear OC-SVM plane, positive toward inliers'
    if model_type == 'proposal_cnn':
        return 'Proposal-C scalar Z, no sign conversion'
    if model_type == 'residual':
        if window_mode:
            return 'window absolute residual -> dev PCA -> dev direction -> mean per flight'
        return 'oriented PCA of time-first absolute residuals including padding'
    raise ValueError(f'unknown model_type: {model_type}')
