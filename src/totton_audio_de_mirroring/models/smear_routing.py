"""Sample-rate smear routing for CAPB blend weights.

After the frame-rate controller weights are interpolated to the output rate,
four deterministic rules move mass between prototypes so that the gentle
prototype only carries the edge core and an apodizing middle prototype carries
everything around it. The rules follow from where each prototype's time-domain
smear lives, not from learned behaviour, and they keep the weights convex.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal as sp_signal

DEFAULT_GENTLE_CORE_MS = 0.8
DEFAULT_LOOKAHEAD_MS = 1.5
DEFAULT_TEXTURE_TRAILING_MS = 5.0
DEFAULT_ISOLATED_GENTLE_LOW = 0.2
DEFAULT_ISOLATED_GENTLE_HIGH = 0.4
_SLOPE_RELATIVE = 0.25
_SLOPE_EPS = 1.0e-12
_POWER_EPS = 1.0e-20
_ACTIVITY_NEAR_MS = 0.2
_SCOPE_MS = 20.0
_DENSITY_WINDOW_MS = 20.0
_POWER_WINDOW_MS = 10.0
_CORE_SMOOTH_MS = 0.2
_LOOKAHEAD_SMOOTH_MS = 1.0
_LOOKAHEAD_GENTLE_THRESHOLD = 0.1
_ISOLATED_DENSITY_RANGE = (0.1, 0.2)
_TEXTURE_DENSITY_RANGE = (0.2, 0.4)
_TEXTURE_SHARE_RANGE = (0.6, 0.85)
_HIGH_BAND_SPLIT_HZ = 4_000.0
_HIGH_BAND_SPLIT_TAPS = 101


@dataclass(frozen=True)
class SmearRoutingConfig:
    """Constants of the smear routing saved with a checkpoint.

    Args:
        enabled: Apply the rules to the interpolated blend weights.
        gentle_core_ms: Half-width around local slope maxima in which the
            gentle weight is kept; outside it moves to the middle prototype.
        lookahead_ms: Distance around gentle activity within which sharp
            weight moves to the middle prototype.
        texture_trailing_ms: Length of the past window whose event density
            marks a dense texture (gentle moves to the middle prototype).
        isolated_gentle_low: Gentle weight below which an isolated event
            keeps its middle mass.
        isolated_gentle_high: Gentle weight above which an isolated event
            hands all of its middle mass to gentle.

    Physical Basis:
        On band-limited material the long ringing sits in the last kilohertz
        below the source band edge. A middle prototype that rolls off across
        that band removes it at about 1 dB of 16-20 kHz, while the gentle
        prototype pays 7 dB there. Gentle is still the only prototype that
        shortens the swing within +-0.3 ms of an edge, so it keeps the core;
        a 0.8 ms core keeps the G1 margin of the unprojected controller
        (0.6 ms leaves 5 to 18 percent, 0.3 ms fails G1).
    """

    enabled: bool = False
    gentle_core_ms: float = DEFAULT_GENTLE_CORE_MS
    lookahead_ms: float = DEFAULT_LOOKAHEAD_MS
    texture_trailing_ms: float = DEFAULT_TEXTURE_TRAILING_MS
    isolated_gentle_low: float = DEFAULT_ISOLATED_GENTLE_LOW
    isolated_gentle_high: float = DEFAULT_ISOLATED_GENTLE_HIGH

    def __post_init__(self) -> None:
        if not 0.0 <= self.isolated_gentle_low < self.isolated_gentle_high <= 1.0:
            raise ValueError(
                "isolated gentle bounds must satisfy 0 <= low < high <= 1."
            )
        if self.gentle_core_ms <= 0.0:
            raise ValueError("gentle_core_ms must be positive.")
        if self.lookahead_ms <= 0.0:
            raise ValueError("lookahead_ms must be positive.")
        if self.texture_trailing_ms <= 0.0:
            raise ValueError("texture_trailing_ms must be positive.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/torch.save friendly mapping."""
        return {
            "enabled": bool(self.enabled),
            "gentle_core_ms": float(self.gentle_core_ms),
            "lookahead_ms": float(self.lookahead_ms),
            "texture_trailing_ms": float(self.texture_trailing_ms),
            "isolated_gentle_low": float(self.isolated_gentle_low),
            "isolated_gentle_high": float(self.isolated_gentle_high),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> SmearRoutingConfig:
        """Build a config from checkpoint or YAML data (disabled when absent)."""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("smear_routing must be a mapping.")
        defaults = cls()
        return cls(
            enabled=bool(raw.get("enabled", True)),
            gentle_core_ms=float(raw.get("gentle_core_ms", defaults.gentle_core_ms)),
            lookahead_ms=float(raw.get("lookahead_ms", defaults.lookahead_ms)),
            texture_trailing_ms=float(
                raw.get("texture_trailing_ms", defaults.texture_trailing_ms)
            ),
            isolated_gentle_low=float(
                raw.get("isolated_gentle_low", defaults.isolated_gentle_low)
            ),
            isolated_gentle_high=float(
                raw.get("isolated_gentle_high", defaults.isolated_gentle_high)
            ),
        )


def _samples(duration_ms: float, sample_rate: int) -> int:
    return int(round(duration_ms * 1.0e-3 * sample_rate))


def _max_filter(values: torch.Tensor, size: int) -> torch.Tensor:
    """Centred running maximum of a non-negative (batch, 1, time) tensor.

    Physical Basis:
        Running maxima compose: a window of ``a`` followed by a window of
        ``b`` dilated by ``a`` covers ``a * b`` contiguous samples. Factoring
        the window near its square root keeps the 20 ms scope affordable at
        the output rate without changing the result.
    """
    if size <= 1:
        return values
    first = max(int(size**0.5), 1)
    second = size // first
    rest = size - first * second
    padded = F.pad(values, (size // 2, size // 2))
    pooled = F.max_pool1d(padded, kernel_size=first, stride=1)
    if second > 1:
        pooled = F.max_pool1d(pooled, kernel_size=second, stride=1, dilation=first)
    if rest > 0:
        pooled = F.max_pool1d(pooled, kernel_size=rest + 1, stride=1)
    return pooled


def _box_mean(values: torch.Tensor, size: int) -> torch.Tensor:
    """Centred moving average that ignores samples beyond the signal ends.

    Args:
        values: Tensor shaped (batch, channel, time).
        size: Odd window length in samples.

    Returns:
        Tensor with the shape and dtype of ``values``.

    Raises:
        ValueError: If the window length is not a positive odd number.

    Physical Basis:
        A box mean is the difference of two running sums, so its cost does not
        depend on the window length. The routing windows are 10 to 20 ms
        (hundreds to thousands of samples), and a pooling kernel of that length
        costs time x window on a CPU, which exceeds the real-time budget of an
        embedded core. The running sum is accumulated in float64 so the
        difference of two large totals keeps float32 accuracy.
    """
    if size <= 0 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd number, got {size}.")
    half = size // 2
    total = _window_sum(values.to(torch.float64), half)
    count = _window_sum(torch.ones_like(values, dtype=torch.float64), half)
    return (total / count).to(values.dtype)


def _window_sum(values: torch.Tensor, half: int) -> torch.Tensor:
    """Sum over ``[i - half, i + half]`` clipped to the signal."""
    running = F.pad(torch.cumsum(values, dim=-1), (1, 0))
    padded = F.pad(F.pad(running, (half, 0)), (0, half), mode="replicate")
    return padded[..., 2 * half + 1 :] - padded[..., : -(2 * half + 1)]


def _trailing_count(flags: torch.Tensor, span: int) -> torch.Tensor:
    """Number of set flags in the last ``span`` samples (current included)."""
    total = torch.cumsum(flags.to(torch.int64), dim=-1)
    lagged = F.pad(total, (span, 0))[..., :-span]
    return total - lagged


def _smooth(mask: torch.Tensor, window: np.ndarray) -> torch.Tensor:
    kernel = torch.as_tensor(
        window / window.sum(), dtype=mask.dtype, device=mask.device
    ).view(1, 1, -1)
    smoothed = F.conv1d(mask, kernel, padding=kernel.shape[-1] // 2)
    return smoothed.clamp(0.0, 1.0)


def _repeat_twice(values: torch.Tensor) -> torch.Tensor:
    """Hold each source-rate sample for two output samples (traceable)."""
    return torch.stack((values, values), dim=-1).flatten(start_dim=-2)


def _ramp(values: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    low, high = bounds
    return ((values - low) / (high - low)).clamp(0.0, 1.0)


@lru_cache(maxsize=4)
def _high_band_split(source_rate: int) -> np.ndarray:
    return np.asarray(
        sp_signal.firwin(_HIGH_BAND_SPLIT_TAPS, _HIGH_BAND_SPLIT_HZ, fs=source_rate)
    )


def _high_band_share(waveform: torch.Tensor, source_rate: int) -> torch.Tensor:
    """Square-root share of short-time energy above 4 kHz, at the source rate."""
    kernel = torch.as_tensor(
        _high_band_split(source_rate), dtype=waveform.dtype, device=waveform.device
    ).view(1, 1, -1)
    low = F.conv1d(waveform, kernel, padding=kernel.shape[-1] // 2)
    span = _samples(_POWER_WINDOW_MS, source_rate) | 1
    high_power = _box_mean((waveform - low).square(), span)
    power = _box_mean(waveform.square(), span) + _POWER_EPS
    return torch.sqrt((high_power / power).clamp(0.0, 1.0))


def _move(
    channels: list[torch.Tensor],
    source_index: int,
    target_index: int,
    share: torch.Tensor,
) -> None:
    moved = share * channels[source_index]
    channels[source_index] = channels[source_index] - moved
    channels[target_index] = channels[target_index] + moved


def apply_smear_routing(
    weights: torch.Tensor,
    normalized_source: torch.Tensor,
    prototype_names: tuple[str, ...],
    target_sample_rate: int,
    config: SmearRoutingConfig,
) -> torch.Tensor:
    """Re-route interpolated blend weights to confine time-domain smear.

    Args:
        weights: Convex weights (batch, prototypes, time * 2) at the output
            rate, after interpolation of the controller frames.
        normalized_source: Peak-normalized waveform (batch, time).
        prototype_names: Prototype order of the weight axis.
        target_sample_rate: Output sample rate in Hz (twice the source rate).
        config: Rule constants; weights are returned unchanged when disabled.

    Returns:
        New convex weights of the same shape. The input is not modified.

    Raises:
        ValueError: If shapes, names or the sample rate are invalid.

    Physical Basis:
        Whatever prototype is active around an event renders that event's
        pre- and post-ringing. Four moves follow from that. (1) An isolated
        event has no neighbour to mask its near swing, so middle mass joins
        gentle there. (2) A dense high-band texture has no isolated edge for
        gentle to clean up, so gentle only costs level and moves to middle;
        density counts past samples only, so the first edge of a texture
        still looks isolated. (3) Gentle is kept within the core around the
        local slope maxima and handed to middle outside it. (4) Sharp mass
        near gentle activity moves to middle so the apodizer is already
        engaged before the event. Mass only moves between prototypes.
    """
    if not config.enabled:
        return weights
    if weights.dim() != 3 or weights.shape[1] != len(prototype_names):
        raise ValueError("weights must be (batch, prototypes, time).")
    if normalized_source.dim() != 2 or normalized_source.shape[-1] == 0:
        raise ValueError("normalized_source must be a non-empty (batch, time) tensor.")
    if weights.shape[-1] != 2 * normalized_source.shape[-1]:
        raise ValueError("weights must be sampled at twice the source rate.")
    if set(prototype_names) != {"sharp", "mid", "gentle"}:
        raise ValueError("Smear routing requires sharp, mid and gentle prototypes.")
    if target_sample_rate <= 0 or target_sample_rate % 2 != 0:
        raise ValueError("target_sample_rate must be a positive even integer.")
    rate = target_sample_rate
    sharp_index = prototype_names.index("sharp")
    mid_index = prototype_names.index("mid")
    gentle_index = prototype_names.index("gentle")

    waveform = normalized_source.to(weights.dtype).unsqueeze(1)
    difference = torch.abs(
        waveform - F.pad(waveform, (1, 0), mode="replicate")[..., :-1]
    )
    slope = _repeat_twice(difference)
    ceiling = _max_filter(slope, 2 * _samples(_SCOPE_MS, rate) + 1)
    near = _max_filter(slope, 2 * _samples(_ACTIVITY_NEAR_MS, rate) + 1)
    active = near >= _SLOPE_RELATIVE * ceiling + _SLOPE_EPS
    density = _box_mean(
        active.to(weights.dtype), _samples(_DENSITY_WINDOW_MS, rate) | 1
    )
    trailing_span = _samples(config.texture_trailing_ms, rate)
    trailing = _trailing_count(active, trailing_span).to(weights.dtype) / trailing_span
    share = _repeat_twice(_high_band_share(waveform, rate // 2))

    channels = [weights[:, index : index + 1, :] for index in range(weights.shape[1])]
    isolated = 1.0 - _ramp(density, _ISOLATED_DENSITY_RANGE)
    _move(
        channels,
        mid_index,
        gentle_index,
        isolated
        * _ramp(
            channels[gentle_index],
            (config.isolated_gentle_low, config.isolated_gentle_high),
        ),
    )
    texture = _ramp(trailing, _TEXTURE_DENSITY_RANGE) * _ramp(
        share, _TEXTURE_SHARE_RANGE
    )
    _move(channels, gentle_index, mid_index, texture)

    local = _max_filter(slope, 2 * _samples(config.gentle_core_ms, rate) + 1)
    core_flag = (local >= _SLOPE_RELATIVE * (ceiling + _SLOPE_EPS)).to(weights.dtype)
    core_window = np.hanning((_samples(_CORE_SMOOTH_MS, rate) | 1) + 2)[1:-1]
    _move(channels, gentle_index, mid_index, 1.0 - _smooth(core_flag, core_window))

    gentle_active = (channels[gentle_index] > _LOOKAHEAD_GENTLE_THRESHOLD).to(
        weights.dtype
    )
    engaged = _max_filter(gentle_active, 2 * _samples(config.lookahead_ms, rate) + 1)
    look_window = np.hanning(_samples(_LOOKAHEAD_SMOOTH_MS, rate) | 1)
    _move(channels, sharp_index, mid_index, _smooth(engaged, look_window))
    return torch.cat(channels, dim=1)
