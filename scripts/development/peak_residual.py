"""Offline in-band residual experiment on the frozen contrast waveform."""

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d
from scripts.development import routing179 as r
from torch import nn


def band(n: int, rate: int, low: int) -> np.ndarray:
    """Use smooth shoulders on both edges of the residual band.

    Physical Basis:
        Zero gain outside the band prevents inference of ultrasonic content.
    """
    if n < 1 or rate not in r.RATES.values() or not 0 < low < rate / 2 - 2000:
        raise ValueError("Invalid band")
    f = np.fft.rfftfreq(n, 1 / (2 * rate))
    return (
        r.ramp(f, low, low + 3700) ** 2
        * (1 - r.ramp(f, rate / 2 - 3700, rate / 2)) ** 2
    )


def fit(base: np.ndarray, x: np.ndarray, rate: int, low: int) -> nn.Module:
    """Fit to noisy clicks with random polarity, level and controller phase.

    Physical Basis:
        Penalize sidelobes around the central lobe, with higher weight before
        the attack. Anchor the central amplitude and limit distant tails.
    """
    if base.shape != (2 * x.size,) or x.ndim != 1:
        raise ValueError("Expected 2x baseline")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        model = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 33), nn.Tanh())
    ids = np.flatnonzero(abs(x) > 0.2)
    if (
        not ids.size
        or ids.min() < 64
        or ids.max() + 64 >= len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(base).all()
    ):
        raise ValueError("Expected finite isolated training events with context")
    features = torch.tensor(
        x[ids[:, None] + np.arange(-4, 5)] / x[ids, None], dtype=torch.float32
    )
    t = np.arange(-128, 128)
    wave = torch.tensor(base[2 * ids[:, None] + t] / x[ids, None], dtype=torch.float32)
    mask = torch.tensor(band(1024, rate, low), dtype=torch.float32)
    weights = torch.tensor(
        np.select(
            [t == 0, abs(t) == 1, abs(t) == 2, abs(t) > 17, t == -3, t < 0],
            [120.0, 2.0, 0.2, 25.0, 18.0, 6.0],
            default=5.0,
        ),
        dtype=torch.float32,
    )
    target = wave.clone()
    target[:, abs(t) >= 3] = 0
    opt = torch.optim.Adam(model.parameters(), lr=0.006)
    for _ in range(350):
        raw = nn.functional.pad(0.12 * model(features), (112, 111))
        d = torch.fft.irfft(torch.fft.rfft(raw, n=1024) * mask)[:, :256]
        loss = (
            (
                (wave + d - target).square() * weights
                + torch.where(torch.tensor(abs(t) > 17), 55.0, 0.15) * d.square()
                + 12000 * d.square() * torch.tensor(abs(t) >= 42)
                + 350
                * torch.relu(-d - 0.001).square()
                * torch.tensor((t >= 3) & (t <= 4))
                + 0.004 * raw.square()
            )
            .sum(1)
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def residual(x: np.ndarray, model: nn.Module, rate: int, low: int) -> np.ndarray:
    """Predict an additive 2x signal only near isolated sample peaks.

    Physical Basis:
        Signed peak normalization preserves polarity and level. Project after
        overlap-add so changes in activation cannot bypass the spectral bound.
    """
    if x.ndim != 1 or len(x) < 9 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono input")
    a = abs(x)
    side = maximum_filter1d(a, 9, mode="nearest")
    left = np.roll(side, 5)
    right = np.roll(side, -5)
    ratio = np.maximum(left, right) / np.maximum(a, 1e-20)
    ids = np.flatnonzero((a > 1e-12) & (ratio < 0.64))
    ids = ids[(ids >= 9) & (ids < len(x) - 9)]
    raw = np.zeros(2 * len(x))
    if not len(ids):
        return raw
    features = torch.tensor(
        x[ids[:, None] + np.arange(-4, 5)] / x[ids, None], dtype=torch.float32
    )
    gain = x[ids] * (1 - r.ramp(ratio[ids], 0.24, 0.64))
    np.add.at(
        raw,
        2 * ids[:, None] + np.arange(-16, 17),
        0.12 * gain[:, None] * model(features).numpy(),
    )
    return np.fft.irfft(np.fft.rfft(raw) * band(len(raw), rate, low))


def train_input(rate: int) -> np.ndarray:
    """Generate independent synthetic training events with quiet backgrounds."""
    if rate not in r.RATES.values():
        raise ValueError("Unsupported rate")
    rng = np.random.default_rng(rate)
    x = rng.normal(0, 0.009, rate)
    ids = np.arange(300, rate - 300, 521)
    x[ids] = rng.uniform(0.3, 0.95, len(ids)) * rng.choice([-1, 1], len(ids))
    return x
