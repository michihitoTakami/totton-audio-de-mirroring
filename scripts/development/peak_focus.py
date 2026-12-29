"""Offline peak correction for an aligned contrast Stage 1 render.

Run with python -m scripts.development.peak_focus source.wav out.wav [--ringing-first | --decay] [--contrast contrast_2x.wav].
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize
from scripts.development import routing179 as r
from scripts.development.peak_decay import design_decay, energy_bound, taper
from scripts.development.peak_residual import band

LOW = 12000
RADIUS = 29
RING_LOW = 10000


def design(
    reference: np.ndarray, rate: int, low: int = LOW, *, symmetric: bool = False
) -> np.ndarray:
    """Find 59 coefficients using the actual Stage 2 interpolation cascade.

    Physical Basis:
        The symmetric mode uses equal weights on both sides and an even
        correction kernel. Both modes bound the center and distant tails.
    """
    if reference.shape != (1024,) or not np.isfinite(reference).all():
        raise ValueError("Expected a centered 1024-sample impulse response")
    h = np.fft.fftshift(np.fft.irfft(band(1024, rate, low)))
    taps = r.load_stage_taps(r.ROOT / "cpp/configs")
    a = r.final_audio(reference, taps)
    b = np.stack(
        [r.final_audio(np.roll(h, i), taps) for i in range(-RADIUS, RADIUS + 1)], 1
    )
    if symmetric:
        # Pair each shifted basis function with its time reversal.
        b = (b + b[:, ::-1]) / 2
    t = np.arange(-4096, 4096)
    tail = abs(t) > int(rate * 16 * 0.0002)
    far = abs(t) >= int(rate * 16 * 0.0005)
    post = (t > 16) & ~tail
    w = np.select([(t < -16) & ~tail, post], [1.0, 0.35], default=0.0)
    w += 0.75 * ((t <= -21) & (t >= -29))
    if symmetric:
        w = ((abs(t) > 16) & ~tail).astype(float)
        w += (abs(t) >= 21) & (abs(t) <= 29)
    hess = b.T @ ((w + tail * 15 + far * 10000 + 0.06)[:, None] * b) + 0.0001 * np.eye(
        b.shape[1]
    )
    z = b.T @ (w * a)
    constraints = [energy_bound(b[post], a[post], 0.97)]
    if symmetric:
        pre = (t < -16) & ~tail
        constraints.append(energy_bound(b[pre], a[pre], 0.97))
    for side in (t < 0, t > 0):
        for window, limit in ((tail, 0.96), (far, 0.9)):
            region = side & window
            constraints.append(energy_bound(b[region], a[region], limit))
    k = np.vstack([b[t == 0], -b[t == 0], b[post][:20]])
    drop = 0.10 * a[4096] if symmetric else 0.008
    c = np.r_[drop, 0.001, a[post][:20] - min(a[post]) - 0.001]
    constraints.append({"type": "ineq", "fun": lambda x: k @ x + c, "jac": lambda _: k})
    sol = minimize(
        lambda x: x @ hess @ x + 2 * z @ x,
        np.zeros(b.shape[1]),
        jac=lambda x: 2 * (hess @ x + z),
        method="SLSQP",
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError(f"Peak calibration failed: {sol.message}")
    return (sol.x + sol.x[::-1]) * 0.5 if symmetric else sol.x


@lru_cache(maxsize=2)
def load_model(rate: int) -> r.CAPB:
    """Load the frozen contrast backbone for short offline renders."""
    if rate not in r.RATES.values():
        raise ValueError("Expected 44100 or 48000 Hz")
    family = next(f for f, s in r.RATES.items() if s == rate)
    path = r.ROOT / r.run17_path(family)
    try:
        return r.capb_from_checkpoint(
            torch.load(path, map_location="cpu", weights_only=True)
        ).eval()
    except OSError as exc:
        raise RuntimeError(f"Cannot read run17 checkpoint {path}") from exc


@lru_cache(maxsize=4)
def calibration(rate: int, symmetric: bool = False, decay: bool = False) -> np.ndarray:
    """Calibrate once per input rate on the frozen run17 contrast render.

    Physical Basis:
        An isolated impulse measures the phase-aligned transient response.
    """
    model = load_model(rate)
    x = np.zeros(rate)
    x[rate // 2] = 1
    y = r.render(model, x, rate)["contrast"]
    coeff = (
        design_decay(y[rate - 512 : rate + 512], rate)
        if decay
        else design(
            y[rate - 512 : rate + 512],
            rate,
            RING_LOW if symmetric else LOW,
            symmetric=symmetric,
        )
    )
    coeff.setflags(write=False)
    return coeff


def events(x: np.ndarray, symmetric: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return isolated peaks and signed gains, tapering in busy sections.

    Physical Basis:
        Nearby competing peaks and a high background make attribution of
        sidelobes unreliable. Avoid correcting extended or ambiguous attacks.
    """
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio")
    a = abs(x)
    local = maximum_filter1d(a, 9, mode="nearest")
    before = np.roll(local, 5) / np.maximum(a, 1e-20)
    after = np.roll(local, -5) / np.maximum(a, 1e-20)
    ids = np.flatnonzero((a > 1e-12) & (before < 0.91) & (after < 1))
    ids = ids[(ids >= 64) & (ids < len(x) - 64)]
    context = x[ids[:, None] + np.arange(-24, 0)] / a[ids, None]
    rms = np.sqrt(np.mean(context**2, axis=1))
    if symmetric:
        before, after = np.maximum(before, after), np.minimum(before, after)
        right = x[ids[:, None] + np.arange(1, 25)] / a[ids, None]
        rms = np.maximum(rms, np.sqrt(np.mean(right**2, axis=1)))
    gain = (1 - r.ramp(before[ids], 0.22, 0.91)) * (1 - r.ramp(rms, 0.065, 0.42))
    gain *= 1 - r.ramp(after[ids], 0.45, 1.0)
    return ids[gain > 0], (gain * x[ids])[gain > 0]


@lru_cache(maxsize=4)
def preview(
    rate: int, symmetric: bool = False, decay: bool = False
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a small Stage 2 preview and its response to one correction.

    Physical Basis:
        The first negative trough falls between samples at 2x. Preview the
        final grid using the finite support of all three interpolation stages.
    """
    coef = calibration(rate, symmetric, decay)
    radius = len(coef) // 2
    ref = np.pad(coef, (512 - radius, 511 - radius))
    d = np.fft.irfft(
        np.fft.rfft(ref)
        * (
            taper(1024, rate)
            if decay
            else band(1024, rate, RING_LOW if symmetric else LOW)
        )
    )
    taps = r.load_stage_taps(r.ROOT / "cpp/configs")
    offsets = np.arange(-int(0.0002 * 16 * rate), -16)
    matrix = np.stack(
        [r.final_audio(row, taps)[128 * 8 + offsets] for row in np.eye(257)], axis=0
    )
    template = r.final_audio(d, taps)[4096 + offsets]
    matrix.setflags(write=False)
    template.setflags(write=False)
    return matrix, template, float(d[512])


def bounded_gain(
    y: np.ndarray,
    ids: np.ndarray,
    gain: np.ndarray,
    rate: int,
    symmetric: bool = False,
    decay: bool = False,
) -> np.ndarray:
    """Reduce correction strength when its shape does not match the pre-lobe.

    Physical Basis:
        The quadratic energy bound uses the projection onto the opposing
        lobe. For an even correction, reversing the centered 2x window
        also previews the post-lobe. The stricter of the two bounds wins.
    """
    matrix, template, center = preview(rate, symmetric, decay)
    length = np.linalg.norm(template)
    blocks = []
    offsets = np.arange(-128, 129)
    for start in range(0, len(ids), 2048):
        sub = slice(start, start + 2048)
        values = y[2 * ids[sub, None] + offsets]
        bound = abs(gain[sub])
        views = (values, values[:, ::-1]) if symmetric else (values,)
        for view in views:
            front = view @ matrix
            projection = -(front @ template) * np.sign(gain[sub])
            agreement = projection / np.maximum(
                np.linalg.norm(front, axis=1) * length, 1e-20
            )
            maximum = np.maximum(0, 1.6 * projection / length**2)
            proposed = abs(gain[sub]) * r.ramp(agreement, 0.07, 0.26)
            bound = np.minimum(bound, np.minimum(maximum, proposed))
        blocks.append(bound)
    headroom = (
        (0.10 if symmetric else 0.0096)
        * np.maximum(0, y[2 * ids] * np.sign(gain))
        / abs(center)
    )
    return np.sign(gain) * np.minimum(np.concatenate(blocks), headroom)


def correction(
    x: np.ndarray,
    y: np.ndarray,
    rate: int,
    *,
    symmetric: bool = False,
    decay: bool = False,
) -> np.ndarray:
    """Compute the residual for a complete aligned mono file.

    Physical Basis:
        Bound each event using measured pre-lobe energy and peak headroom.
        Apply the spectral taper last to suppress out-of-band modulation.
    """
    if (
        rate not in r.RATES.values()
        or x.ndim != 1
        or not x.size
        or y.shape != (2 * x.size,)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected aligned finite 2x audio and a supported rate")
    symmetric = symmetric or decay
    ids, gain = events(x, symmetric)
    if not ids.size:
        return np.zeros_like(y, dtype=float)
    coef = calibration(rate, symmetric, decay)
    radius = len(coef) // 2
    gain = bounded_gain(y, ids, gain, rate, symmetric, decay)
    if not gain.any():
        return np.zeros_like(y, dtype=float)
    raw = np.zeros_like(y, dtype=float)
    np.add.at(
        raw, 2 * ids[:, None] + np.arange(-radius, radius + 1), gain[:, None] * coef
    )
    return np.fft.irfft(
        np.fft.rfft(raw)
        * (
            taper(len(y), rate)
            if decay
            else band(len(y), rate, RING_LOW if symmetric else LOW)
        )
    )


def main() -> None:
    """Write a new 2x float WAV without overwriting input files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contrast",
        type=Path,
        help="Aligned 2x waveform, otherwise render run17 contrast locally",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--decay",
        action="store_true",
        help="Constrain the envelope of successive lobes on both sides",
    )
    modes.add_argument(
        "--ringing-first",
        action="store_true",
        help="Use symmetric correction and allow up to 10% peak loss per isolated event",
    )
    for name in ("source", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        x, s = sf.read(args.source, always_2d=True)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite nonempty source")
        if args.contrast is None:
            model = load_model(s)
            y = np.stack([r.render(model, a, s)["contrast"] for a in x.T], axis=1)
            t = 2 * s
        else:
            y, t = sf.read(args.contrast, always_2d=True)
        if t != 2 * s or y.shape != (len(x) * 2, x.shape[1]) or not len(x):
            raise ValueError("Duration, channels and 2x sample rate must match")
        out = y + np.stack(
            [
                correction(a, b, s, symmetric=args.ringing_first, decay=args.decay)
                for a, b in zip(x.T, y.T, strict=True)
            ],
            1,
        )
        with args.output.open("xb") as f:
            sf.write(f, out, t, format="WAV", subtype="FLOAT")
    except (OSError, sf.LibsndfileError) as exc:
        raise RuntimeError(
            f"Check input WAV paths and new output path {args.output}: {exc}"
        ) from exc


if __name__ == "__main__":
    main()
