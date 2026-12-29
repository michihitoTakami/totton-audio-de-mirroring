"""Symmetric in-band correction with a decreasing transient envelope."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scripts.development import routing179 as r

RADIUS = 44


def taper(n: int, rate: int) -> np.ndarray:
    """Apply smooth, compact frequency support.

    Physical Basis:
        Use the existing input band more fully, without changing the low
        band or projecting new energy beyond the input Nyquist frequency.
    """
    if rate not in r.RATES.values() or n < 1:
        raise ValueError("Expected a positive length and a supported rate")
    freq = np.fft.rfftfreq(n, 1 / (2 * rate))
    return (
        r.ramp(freq, 10000, 10900) ** 2
        * (1 - r.ramp(freq, rate / 2 - 600, rate / 2)) ** 2
    )


def envelope(trace: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return linear constraints on one side of an impulse response.

    Physical Basis:
        Bound every sample of a lobe by the previous lobe's signed
        reference extremum after correction. Also limit later lobes
        relative to their own uncorrected peak. Locate lobes from the
        reference zero crossings, which differ between sample rates.
    """
    if trace.ndim != 1 or basis.shape[0] != trace.size or not np.isfinite(trace).all():
        raise ValueError("Invalid response or basis")
    edges = np.flatnonzero(np.diff(np.signbit(trace))) + 1
    if edges.size < 10:
        raise ValueError("Expected at least nine reference lobes")
    rows, constants = [], []
    for i in range(1, 9):
        start, mid, end = edges[i - 1 : i + 2]
        prev = start + np.argmax(abs(trace[start:mid]))
        slope = np.sign(trace[prev]) * 0.935
        window = slice(mid, end)
        for sign in (-1, 1):
            rows.append(slope * basis[prev] + sign * basis[window])
            constants.append(slope * trace[prev] + sign * trace[window])
            if i >= 3:
                rows.append(sign * basis[window])
                constants.append(0.995 * max(abs(trace[window])) + sign * trace[window])
    return np.vstack(rows), np.concatenate(constants)


def energy_bound(
    matrix: np.ndarray, signal: np.ndarray, ratio: float
) -> dict[str, object]:
    """Constrain energy relative to the uncorrected impulse in one time region.

    Physical Basis:
        A quadratic bound prevents moving pre-echo energy into a later tail.
    """
    power = float(signal @ signal)
    if not power > 0 or not 0 < ratio <= 1:
        raise ValueError("Invalid reference energy or bound")
    h = matrix.T @ matrix / power
    v = signal @ matrix / power
    return {
        "type": "ineq",
        "fun": lambda x: ratio - 1 - x @ h @ x - 2 * v @ x,
        "jac": lambda x: -2 * (h @ x + v),
    }


def design_decay(reference: np.ndarray, rate: int) -> np.ndarray:
    """Fit a symmetric residual to a centered Stage 1 reference impulse.

    Physical Basis:
        The actual Stage 2 cascade measures both near lobes and distant
        tails. Pair time-reversed basis functions before optimization so
        that the correction cannot shift ringing from one side to the other.
    """
    if reference.shape != (1024,) or not np.isfinite(reference).all():
        raise ValueError("Expected a centered 1024-point impulse response")
    h = np.fft.fftshift(np.fft.irfft(taper(1024, rate)))
    taps = r.load_stage_taps(r.ROOT / "cpp/configs")
    a = r.final_audio(reference, taps)
    b = np.stack(
        [
            r.final_audio((np.roll(h, i) + np.roll(h, -i)) * 0.5, taps)
            for i in range(RADIUS + 1)
        ],
        1,
    )
    center = len(a) // 2
    t = np.arange(-center, center)
    tail = abs(t) > int(rate * 16 * 0.0002)
    far = abs(t) >= int(rate * 16 * 0.0005)
    w = ((abs(t) > 16) & ~tail).astype(float)
    w += (abs(t) >= 21) & (abs(t) <= 29)
    hess = b.T @ ((w + tail * 15 + far * 10000 + 0.06)[:, None] * b) + 1e-5 * np.eye(
        b.shape[1]
    )
    z = b.T @ (w * a)
    constraints = []
    rows = [b[center], -b[center]]
    constants = [np.array([0.1 * a[center], 0.001])]
    for direction in (-1, 1):
        ids = center + direction * np.arange(256)
        matrix, intercept = envelope(a[ids], b[ids])
        rows.append(matrix)
        constants.append(intercept)
        for window, limit in ((tail, 0.94), (far, 0.75)):
            m = (direction * t > 0) & window
            constraints.append(energy_bound(b[m], a[m], limit))
    k, c = np.vstack(rows), np.concatenate(constants)
    constraints.append({"type": "ineq", "fun": lambda x: k @ x + c, "jac": lambda _: k})
    res = minimize(
        lambda x: x @ hess @ x + 2 * z @ x,
        np.zeros(RADIUS + 1),
        jac=lambda x: 2 * (hess @ x + z),
        method="SLSQP",
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError(f"Envelope calibration failed: {res.message}")
    return np.r_[res.x[:0:-1] * 0.5, res.x[0], res.x[1:] * 0.5]
