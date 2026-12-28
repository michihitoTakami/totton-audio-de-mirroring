"""Check the comparative peak figures and stereo band measurements."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scripts.development import plot_peak_focus as plots


def test_energy() -> None:
    """Channel cancellation must not hide a tone or change the reported gain."""
    tone = np.sin(2 * np.pi * 15500 * np.arange(9600) / 96000)
    stereo = np.stack([tone, -tone], axis=1)
    x, db = plots.band_change(stereo, stereo * 0.5, 96000)
    np.testing.assert_allclose(x, [15.5])
    np.testing.assert_allclose(db, 20 * np.log10(0.5))
    for other in (stereo[:500], stereo * np.nan, stereo * 0):
        with pytest.raises(ValueError):
            plots.band_change(stereo, other, 96000)


@pytest.mark.slow
def test_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate all figures with a local stereo fixture."""
    path = tmp_path / "a.wav"
    sf.write(path, np.random.default_rng(27).normal(0, 0.01, (4096, 2)), 88200)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plot",
            "--output",
            str(tmp_path),
            "--pair",
            str(path),
            str(path),
            "--trio",
            str(path),
            str(path),
            str(path),
        ],
    )
    plots.main()
    for name in (
        "peak_focus",
        "peak_focus_bands",
        "peak_symmetric",
        "peak_symmetric_bands",
    ):
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")
