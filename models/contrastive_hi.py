"""Contrastive HI from operating-time triplets and a linear one-class SVM."""
from sklearn.svm import OneClassSVM
import torch
from torch import Tensor, nn

from dataset import resample_flights


def temporal_triplet_loss(embedding: Tensor, positives: Tensor, margin: float) -> Tensor:
    """Mean positive distance, with a negative mined outside the positive sphere."""
    distances = torch.cdist(embedding, embedding, compute_mode='donot_use_mm_for_euclid_dist')
    negatives = ~(positives | torch.eye(len(embedding), dtype=torch.bool, device=embedding.device))
    mean_positive = (distances * positives).sum(dim=1) / positives.sum(dim=1)
    radius = distances.masked_fill(~positives, 0).amax(dim=1)
    outside = negatives & (distances > radius[:, None])
    semi_hard = distances.masked_fill(~outside, torch.inf).amin(dim=1)
    # If the sphere contains all negatives, use the farthest temporal negative.
    farthest = distances.masked_fill(~negatives, -torch.inf).amax(dim=1)
    negative = torch.where(outside.any(dim=1), semi_hard, farthest)
    return (mean_positive - negative + margin).relu().mean()


class ContrastiveHI(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.length = config['resample_length']
        dim = config['embedding_dim']
        if self.length < 10 or dim < 1:
            raise ValueError('Contrastive HI requires resample_length >= 10 and positive embedding_dim')
        self.encoder = nn.Sequential(
            nn.Conv1d(config['in_features'], 32, 4, stride=2), nn.ReLU(),
            nn.Conv1d(32, 64, 4, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(64 * 4, dim),
        )
        self.register_buffer('svm_normal', torch.full((dim,), torch.nan, dtype=torch.float64))
        self.register_buffer('svm_intercept', torch.tensor(torch.nan, dtype=torch.float64))

    def fit_reference(self, embeddings: Tensor, nu: float) -> None:
        """Store the signed decision-plane parameters as part of the state dict."""
        svm = OneClassSVM(kernel='linear', nu=nu).fit(embeddings.detach().cpu().double().numpy())
        normal = torch.tensor(svm.coef_[0])
        norm = torch.linalg.vector_norm(normal)
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError('healthy reference OC-SVM has no finite nonzero normal')
        self.svm_normal.copy_(normal)
        self.svm_intercept.fill_(float(svm.intercept_[0]))

    def health_score(self, x: Tensor, mask: Tensor) -> Tensor:
        embedding = self.encoder(resample_flights(x, mask, self.length)).double()
        return (embedding @ self.svm_normal + self.svm_intercept) / self.svm_normal.norm()
