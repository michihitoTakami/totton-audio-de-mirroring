"""Plot Stage 2 impulse responses and optional pairs of Stage 1 listening files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal
from scripts.development import peak_focus as focus
from scripts.development import peak_residual as nn
from scripts.development import routing179 as r

COLORS = {
    "Bessel": "#7298bf",
    "Polyphase": "#8a929e",
    "Contrast": "#d55a08",
    "Neural residual": "#7560ba",
    "Focus": "#00846b",
    "Symmetric": "#ac2358",
}


def impulse(rate: int) -> dict[str, np.ndarray]:
    """Compare a half-scale isolated click with the previous neural experiment.

    Physical Basis:
        Normalize to input amplitude so a reduction in output peak remains visible.
        Retain the Bessel delay and evaluate all paths on the final 16x grid.
    """
    model = focus.load_model(rate)
    train = nn.train_input(rate)
    net = nn.fit(r.render(model, train, rate)["contrast"], train, rate, focus.LOW)
    x = np.zeros(rate)
    x[rate // 2] = 0.5
    base = r.render(model, x, rate)["contrast"]
    waveforms = {
        "Bessel": r.upsample_bessel_reference(
            signal=x, source_sr=rate, target_sr=rate * 2, cutoff_hz=20000.0, order=6
        ),
        "Polyphase": signal.resample_poly(x, 2, 1),
        "Contrast": base,
        "Neural residual": base + nn.residual(x, net, rate, focus.LOW),
        "Focus": base + focus.correction(x, base, rate),
        "Symmetric": base + focus.correction(x, base, rate, symmetric=True),
    }
    taps = r.load_stage_taps(r.ROOT / "cpp/configs")
    return {
        name: 2 * r.final_audio(y, taps)[8 * rate - 160 : 8 * rate + 161]
        for name, y in waveforms.items()
    }


def plot_clicks(
    path: Path, responses: dict[int, dict[str, np.ndarray]], *, symmetric: bool = False
) -> None:
    """Compare both sides at equal scale or zoom in on the peak tip."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), layout="constrained")
    domains = [(-110, 110), (-64, -22), (-6, 6)]
    limits = [(-0.24, 1.04), (-0.22, 0.15), (0.72, 1.02)]
    titles = ["Stage 2 output", "Before the peak", "Peak height"]
    if symmetric:
        domains = [(-140, 140), (-145, -22), (22, 145)]
        limits = [(-0.24, 1.04), (-0.225, 0.17), (-0.225, 0.17)]
        titles = ["Stage 2 output", "Before the peak", "After the peak"]
    for row, rate in enumerate(r.RATES.values()):
        t = np.arange(-160, 161) * 1e6 / (rate * 16)
        for name, y in responses[rate].items():
            if name == ("Neural residual" if symmetric else "Symmetric"):
                continue
            for ax in axes[row]:
                ax.plot(
                    t,
                    y,
                    color=COLORS[name],
                    label=name,
                    lw=2.3 if name == ("Symmetric" if symmetric else "Focus") else 1.6,
                    ls="--"
                    if name in ("Polyphase", "Bessel", "Neural residual")
                    else "-",
                )
        for ax, domain, ylim in zip(
            axes[row],
            domains,
            limits,
            strict=True,
        ):
            ax.set(xlim=domain, ylim=ylim, xlabel="Time from input peak (µs)")
            ax.grid(alpha=0.2)
        axes[row, 0].set_ylabel(
            f"{rate / 1000:g} kHz   /   Amplitude relative to input"
        )
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, loc="left", weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def band_change(
    a: np.ndarray, b: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the candidate / reference energy ratio in non-overlapping 1 kHz bands.

    Physical Basis:
        Sum squared FFT magnitudes over both channels, preserving stereo energy.
        Discard any partial high band above the input Nyquist.
    """
    if (
        rate not in (88200, 96000)
        or a.shape != b.shape
        or a.ndim != 2
        or len(a) < rate // 100
    ):
        raise ValueError("Expected aligned 88.2 or 96 kHz files of equal shape")
    edges = np.arange(rate // 4000 + 1) * 1000
    indices = np.searchsorted(np.fft.rfftfreq(len(a), 1 / rate), edges)

    def energy(x: np.ndarray) -> np.ndarray:
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite audio")
        power = np.sum(abs(np.fft.rfft(x, axis=0)) ** 2, axis=1)
        return np.add.reduceat(power, indices)[:-1]

    ref = energy(a)
    new = energy(b)
    valid = (ref > ref.max() * 1e-10) & (new > 0)
    if not valid.any():
        raise ValueError("No shared active frequency bands")
    return edges[:-1][valid] / 1000 + 0.5, 10 * np.log10(new[valid] / ref[valid])


def plot_trios(trios: list[list[Path]], path: Path) -> None:
    """Compare both corrections against the same level-matched Contrast render."""
    if not trios or any(len(group) != 3 for group in trios):
        raise ValueError("Supply aligned Contrast, Focus and Symmetric WAVs")
    fig, axes = plt.subplots(
        len(trios),
        2,
        figsize=(12, 3.15 * len(trios) + 0.45),
        sharey="col",
        squeeze=False,
        width_ratios=(2.5, 1),
        layout="constrained",
    )
    for (source, classic, even), row in zip(trios, axes, strict=True):
        a, rate = sf.read(source, always_2d=True)
        for target, name, offset in (
            (classic, "Focus", -0.2),
            (even, "Symmetric", 0.2),
        ):
            b, other = sf.read(target, always_2d=True)
            if rate != other:
                raise ValueError("Different sampling rates")
            x, db = band_change(a, b, rate)
            for ax, lo, hi in zip(row, (10, 20), (20, 24), strict=True):
                use = (x > lo) & (x < hi)
                ax.bar(
                    x[use] + offset, db[use], width=0.37, color=COLORS[name], label=name
                )
        for ax, lo, hi in zip(row, (10, 20), (20, 24), strict=True):
            ax.axhline(0, color="#333", lw=0.8)
            ax.grid(axis="y", alpha=0.2)
            ax.set(
                xlim=(lo, hi),
                xticks=np.arange(lo, hi + 1),
                ylabel="Change vs Contrast (dB)",
            )
            if hi > rate / 4000:
                ax.axvspan(int(rate / 4000), hi, color="#eee", zorder=-1)
        row[0].set_title(
            f"{rate / 1000:g} kHz output    /    10–20 kHz", loc="left", weight="bold"
        )
        row[1].set_title("Above 20 kHz   /   separate scale", loc="left", weight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("Frequency (kHz)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_pairs(pairs: list[list[Path]], path: Path) -> None:
    """Compare level-matched stereo listening files without extra normalization."""
    if not pairs:
        raise ValueError("Supply at least one Contrast / Focus pair")
    fig, axes = plt.subplots(
        len(pairs),
        2,
        figsize=(12, 3.1 * len(pairs)),
        squeeze=False,
        sharey="col",
        width_ratios=(2, 1),
        layout="constrained",
    )
    for (source, target), row in zip(pairs, axes, strict=True):
        a, rate = sf.read(source, always_2d=True)
        b, other = sf.read(target, always_2d=True)
        if rate != other:
            raise ValueError("Different sampling rates")
        x, db = band_change(a, b, rate)
        delta = np.linalg.norm(b - a) / np.linalg.norm(a)
        relative = 20 * np.log10(delta) if delta else -np.inf
        for ax, lo, hi in zip(row, (12, 20), (20, 24), strict=True):
            use = (x > lo) & (x < hi)
            ax.bar(
                x[use],
                db[use],
                width=0.8,
                color=np.where(db[use] >= 0, COLORS["Focus"], COLORS["Contrast"]),
            )
            ax.axhline(0, color="#333", lw=0.8)
            ax.grid(axis="y", alpha=0.2)
            ax.set(
                xlim=(lo, hi),
                xticks=np.arange(lo, hi + 1),
                ylabel="Focus / Contrast (dB)",
            )
            if hi > rate / 4000:
                ax.axvspan(int(rate / 4000), hi, color="#eee", zorder=-1)
        row[0].set_title(
            f"{rate / 1000:g} kHz output    |    Difference RMS   {relative:.2f} dB vs Contrast",
            loc="left",
            weight="bold",
        )
        row[1].set_title("Above 20 kHz   /   separate scale", loc="left", weight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("Frequency (kHz)")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main() -> None:
    """Generate the comparison figures from frozen checkpoints and local pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pair", nargs=2, action="append", type=Path, metavar=("CONTRAST", "FOCUS")
    )
    parser.add_argument(
        "--trio",
        nargs=3,
        action="append",
        type=Path,
        metavar=("CONTRAST", "FOCUS", "SYMMETRIC"),
    )
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        responses = {rate: impulse(rate) for rate in r.RATES.values()}
        plot_clicks(args.output / "peak_focus.png", responses)
        plot_clicks(args.output / "peak_symmetric.png", responses, symmetric=True)
        if args.trio:
            plot_trios(args.trio, args.output / "peak_symmetric_bands.png")
        if args.pair:
            plot_pairs(args.pair, args.output / "peak_focus_bands.png")
    except (OSError, sf.LibsndfileError) as exc:
        raise RuntimeError(
            f"Check paired WAV paths and output folder {args.output}"
        ) from exc


if __name__ == "__main__":
    main()
