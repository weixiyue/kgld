"""Independent DS03 adaptation of the full three-view IsoAlign objective."""
from itertools import combinations
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def resample_flights(x: Tensor, mask: Tensor, length: int) -> Tensor:
    """Interpolate the ordered valid samples onto a normalized flight-time grid."""
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError('Frame Projections requires at least one valid sample per flight')
    indices = torch.arange(x.shape[1], device=x.device).expand_as(mask)
    valid = indices.masked_fill(~mask, x.shape[1]).sort(dim=1).values
    position = (counts[:, None] - 1) * torch.linspace(0, 1, length, device=x.device)
    left = position.long()
    right = torch.minimum(left + 1, counts[:, None] - 1)
    batch = torch.arange(len(x), device=x.device)[:, None]
    a = x[batch, valid.gather(1, left)]
    b = x[batch, valid.gather(1, right)]
    return torch.lerp(a, b, (position - left).unsqueeze(-1)).transpose(1, 2).contiguous()


def gabor_spectrum(length: int, scales: Tensor) -> Tensor:
    """FFT of the sampled cmor1-1 kernel, arranged by signed lag."""
    lags = torch.arange(2 * length, dtype=scales.dtype, device=scales.device)
    lags = torch.where(lags < length, lags, lags - 2 * length)
    t = lags / scales[:, None]
    envelope = torch.exp(-t.square()) / torch.sqrt(math.pi * scales[:, None])
    return torch.fft.fft(torch.polar(envelope, 2 * math.pi * t))


def frame_views(signal: Tensor, spectrum: Tensor) -> tuple[Tensor, Tensor]:
    """Orthonormal real FFT and magnitude of zero-boundary Gabor coefficients."""
    length = signal.shape[-1]
    fourier = torch.fft.rfft(signal, norm='ortho')
    padded_fft = torch.fft.fft(signal, n=2 * length)
    gabor = torch.fft.ifft(padded_fft.unsqueeze(-2) * spectrum)[..., :length].abs()
    return fourier, gabor


def instance_contrast(left: Tensor, right: Tensor, temperature: float) -> Tensor:
    """Each sample's other view is positive, all non-self others are candidates."""
    batch = len(left)
    views = torch.cat((left, right))
    logits = views @ views.T / temperature
    indices = torch.arange(2 * batch, device=views.device)
    logits = logits.masked_fill(torch.eye(2 * batch, device=views.device, dtype=torch.bool), -torch.inf)
    return F.cross_entropy(logits, (indices + batch) % (2 * batch))


def temporal_encoder(channels: int, width: int, features: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(channels, width, 5, stride=2, padding=2), nn.GELU(),
        nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU(),
        nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(4 * width, features),
    )


class LatentMapper(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mapping = nn.Sequential(
            nn.Conv1d(1, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(width, 1, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, embedding: Tensor) -> Tensor:
        return self.mapping(embedding.unsqueeze(1)).squeeze(1)


class FrameProjections(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.length = config['resample_length']
        self.temperature = config['temperature']
        channels, width, features = (config[k] for k in ('in_features', 'encoder_width', 'embedding_dim'))
        if self.length < 16 or features < 2 or features % 2 or self.temperature <= 0:
            raise ValueError('need resample_length >= 16, positive even embedding_dim and positive temperature')
        scales = torch.logspace(math.log10(config['gabor_min_scale']),
                                math.log10(config['gabor_max_scale']), config['gabor_scales'])
        self.register_buffer('gabor_spectrum', gabor_spectrum(self.length, scales))
        self.time_encoder = temporal_encoder(channels, width, features)
        self.amplitude_encoder = temporal_encoder(channels, width, features // 2)
        self.phase_encoder = temporal_encoder(channels, width, features // 2)
        self.gabor_encoder = nn.Sequential(
            nn.Conv2d(channels, width, 5, stride=4, padding=2), nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(12 * width, features),
        )
        self.projectors = nn.ModuleList([
            nn.Sequential(nn.Linear(features, features), nn.ReLU(), nn.Linear(features, features))
            for _ in range(3)
        ])
        self.projected_mappers = nn.ModuleList([LatentMapper(64), LatentMapper(64)])
        self.fourier_mapper = LatentMapper(1)
        self.gabor_mapper = LatentMapper(1)

    def encode_views(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        signal = resample_flights(x, mask, self.length)
        fourier, gabor = frame_views(signal, self.gabor_spectrum)
        frequency = torch.cat((self.amplitude_encoder(fourier.abs()),
                               self.phase_encoder(fourier.angle())), dim=1)
        return self.time_encoder(signal), frequency, self.gabor_encoder(gabor.contiguous())

    def pretraining_losses(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        views = [F.normalize(project(embedding), dim=1)
                 for project, embedding in zip(self.projectors, self.encode_views(x, mask), strict=True)]
        contrast = sum(instance_contrast(a, b, self.temperature) for a, b in combinations(views, 2))
        time, *targets = views
        mapping = sum(F.l1_loss(mapper(time), target)
                      for mapper, target in zip(self.projected_mappers, targets, strict=True)) / len(x)
        return contrast, mapping

    def representation(self, x: Tensor, mask: Tensor) -> Tensor:
        time = self.time_encoder(resample_flights(x, mask, self.length))
        return torch.cat((self.fourier_mapper(time), time, self.gabor_mapper(time)), dim=1)
