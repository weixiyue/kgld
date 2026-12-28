"""UIHAE health-indicator module for synchronized sensor and condition windows."""
import torch
from torch import Tensor, nn


class GatedFusion(nn.Module):
    def __init__(self, condition_dim: int, width: int):
        super().__init__()
        self.health_candidate = nn.Linear(1, width)
        self.condition_candidate = nn.Linear(condition_dim, width)
        self.health_gate = nn.Linear(1, width)
        self.condition_gate = nn.Linear(condition_dim, width)
        self.condition_skip = nn.Linear(condition_dim, width)

    def forward(self, z: Tensor, w: Tensor) -> Tensor:
        health = z[:, None, None]
        candidate = (self.health_candidate(health) + self.condition_candidate(w)).tanh()
        gate = (self.health_gate(health) + self.condition_gate(w)).sigmoid()
        return gate * candidate + (1 - gate) * self.condition_skip(w)


class UIHAE(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        features = config['in_features']
        self.encoder = nn.Sequential(
            nn.Conv1d(features, 64, 9, padding=4), nn.ReLU(),
            nn.Conv1d(64, 32, 7, padding=3), nn.ReLU(),
        )
        self.encoder_lstm = nn.LSTM(32, 8, batch_first=True)
        self.attention = nn.MultiheadAttention(8, 4, batch_first=True)
        self.health = nn.Linear(config['window_length'] * 8, 1)
        self.fusion = GatedFusion(config['condition_dim'], 32)
        self.decoder_lstm = nn.LSTM(32, 8, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Conv1d(8, 32, 7, padding=3), nn.ReLU(),
            nn.Conv1d(32, 64, 9, padding=4), nn.ReLU(),
            nn.Conv1d(64, features, 1),
        )

    def encode(self, x: Tensor) -> Tensor:
        h, _ = self.encoder_lstm(self.encoder(x.transpose(1, 2)).transpose(1, 2))
        h, _ = self.attention(h, h, h, need_weights=False)
        return self.health(h.flatten(1)).squeeze(-1)

    def forward(self, x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encode(x)
        h, _ = self.decoder_lstm(self.fusion(z, w))
        return self.decoder(h.transpose(1, 2)).transpose(1, 2), z


def within_unit_correlation(z: Tensor, time: Tensor, membership: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Average the positive Pearson correlations over units in this batch."""
    weights = membership.to(z)
    count = weights.sum(dim=1, keepdim=True)
    z_centered = weights * (z - (weights @ z[:, None]) / count)
    t_centered = weights * (time - (weights @ time[:, None]) / count)
    numerator = (z_centered * t_centered).sum(dim=1)
    variance = z_centered.square().sum(dim=1) * t_centered.square().sum(dim=1)
    valid = variance > 0
    # A constant group has zero penalty and zero gradient.
    correlation = numerator.masked_fill(~valid, 0) / variance.masked_fill(~valid, 1).sqrt()
    return correlation.relu().mean(), (correlation > 0).sum(), (~valid).sum()
