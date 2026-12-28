"""Hierarchical controlled differential equations for DS03 flight trajectories.

Architecture reference: Zhao and Fink, arXiv:2509.00639, and EPFL-IMOS/hcde
b5cfa1e069bd824ad65fc0ad427dd0e828ebf936 (MIT).
"""
import torch
from torch import Tensor, nn


class CDEField(nn.Module):
    def __init__(self, state_dim: int, control_dim: int, width: int, gamma: float | None):
        super().__init__()
        self.state_dim, self.control_dim = state_dim, control_dim
        self.gamma = gamma
        self.network = nn.Sequential(nn.Linear(state_dim, width), nn.ReLU(),
                                     nn.Linear(width, state_dim * control_dim))

    def forward(self, state: Tensor, derivative: Tensor) -> Tensor:
        matrix = self.network(state).unflatten(-1, (self.state_dim, self.control_dim))
        if self.gamma is None:
            matrix = matrix.tanh()
        product = (matrix @ derivative.unsqueeze(-1)).squeeze(-1)
        if self.gamma is None:
            return product
        return (self.gamma * product).sigmoid() * product.tanh()


def hermite_step(field: CDEField, state: Tensor, delta: Tensor, left: Tensor) -> Tensor:
    """One RK4 step for a unit-index cubic Hermite interval with backward slopes."""
    # The right slope is the current backward difference. The midpoint slope
    # follows by differentiating the Hermite polynomial on [0, 1].
    middle = (5 * delta - left) / 4
    k1 = field(state, left)
    k2 = field(state + k1 / 2, middle)
    k3 = field(state + k2 / 2, middle)
    k4 = field(state + k3, delta)
    return state + (k1 + 2 * k2 + 2 * k3 + k4) / 6


class HCDE(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        width = config['hidden_dim']
        slow, fast, path = (config[k] for k in ('slow_dim', 'fast_dim', 'path_dim'))
        self.fast_length = config['fast_length']
        self.cycle_scale = config['cycle_scale']
        self.condition_dim = config['condition_dim']
        if self.fast_length < 2 or self.cycle_scale <= 0 or min(slow, fast, path - 1, width) < 1:
            raise ValueError('invalid H-CDE dimensions or time grid')
        self.path_transform = nn.Sequential(
            nn.Linear(config['in_features'] + self.condition_dim, width), nn.ReLU(),
            nn.Linear(width, path - 1),
        )
        fast_control = 1 + slow + self.condition_dim
        self.slow_initial = nn.Sequential(nn.Linear(path, width), nn.SiLU(), nn.Linear(width, slow))
        self.fast_initial = nn.Sequential(nn.Linear(fast_control, width), nn.SiLU(), nn.Linear(width, fast))
        self.slow_field = CDEField(slow, path, width, config['gamma'])
        self.fast_field = CDEField(fast, fast_control, width, None)
        self.readout = nn.Sequential(nn.Linear(fast, width), nn.SiLU(),
                                     nn.Linear(width, config['in_features']))

    def forward(self, means: Tensor, cycles: Tensor, valid: Tensor,
                fast: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return forecast and slow/fast states in packed unit/cycle order.

        A completed flight updates the slow path. Its *incoming* slow state
        conditions the within-flight forecast, so the target sensor sample
        cannot reach that forecast through the current flight summary.
        """
        counts = valid.sum(dim=1)
        first = fast[counts.cumsum(dim=0) - counts, 0]
        summary = torch.cat((first[:, None], means), dim=1)
        cycle_time = torch.nn.functional.pad(cycles / self.cycle_scale, (1, 0))
        path = torch.cat((cycle_time[..., None], self.path_transform(summary)), dim=-1)
        slow = self.slow_initial(path[:, 0])
        states = [slow]
        deltas = path.diff(dim=1).unbind(dim=1)
        left = deltas[0]
        for delta in deltas:
            slow = hermite_step(self.slow_field, slow, delta, left)
            states.append(slow)
            left = delta
        d = torch.stack(states, dim=1)
        incoming = d[:, :-1][valid]
        time = torch.linspace(0, 1, self.fast_length, dtype=fast.dtype, device=fast.device)
        control = torch.cat((time[None, :, None].expand(len(fast), -1, -1),
                             incoming[:, None].expand(-1, self.fast_length, -1),
                             fast[..., :self.condition_dim]), dim=-1)
        z = self.fast_initial(control[:, 0])
        states = [z]
        deltas = control.diff(dim=1).unbind(dim=1)
        left = deltas[0]
        for delta in deltas:
            z = hermite_step(self.fast_field, z, delta, left)
            states.append(z)
            left = delta
        return self.readout(torch.stack(states[:-1], dim=1)), d[:, 1:][valid], z
