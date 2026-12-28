"""Regression tests for experimental run17 routing."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from scipy import signal
from scripts.development.routing179 import (
    METHODS,
    RATES,
    ROOT,
    final_audio,
    levels,
    masks,
    programme,
    render,
    run17_path,
)

from totton_audio_de_mirroring.models.capb import capb_from_checkpoint
from totton_audio_de_mirroring.stage2.overshoot import load_stage_taps


@pytest.mark.parametrize("rate", RATES.values())
def test_permissions(rate: int) -> None:
    """Sparse steps stay protected and dense signals remain convex."""
    x = np.zeros(rate // 10)
    x[len(x) // 2 :] = 0.5
    for mask in masks(x, rate).values():
        assert not mask.any()
    noise = np.random.default_rng(39).normal(size=x.size)
    source = noise.copy()
    weights = masks(noise, rate)
    for name, w in weights.items():
        assert w.shape == (2 * len(x),)
        assert 0 <= w.min() <= w.max() <= 1
        np.testing.assert_allclose(w, masks(-noise * 0.2, rate)[name], atol=1e-12)
    assert np.all(weights["guarded"] <= weights["density"])
    assert weights["guarded"].mean() > 0.5
    np.testing.assert_array_equal(noise, source)


@pytest.mark.parametrize("x", [np.array([]), np.array([np.nan]), np.ones((2, 10))])
def test_invalid_source(x: np.ndarray) -> None:
    """Reject invalid waveforms."""
    with pytest.raises(ValueError):
        masks(x, 44100)


@pytest.mark.parametrize("family", RATES)
def test_render(family: str) -> None:
    """Check the exact baseline and convex bounds against frozen prototypes."""
    path = run17_path(family)
    model = capb_from_checkpoint(
        torch.load(ROOT / path, map_location="cpu", weights_only=True)
    ).eval()
    x = np.random.default_rng(179).normal(size=4096)
    signals = render(model, x, RATES[family])
    with torch.inference_mode():
        y, _, bank = model.forward_with_details(
            torch.tensor(x, dtype=torch.float32)[None]
        )
    np.testing.assert_array_equal(signals["run17"], y[0].numpy())
    for name in METHODS:
        assert np.all(signals[name] >= bank[0].amin(0).numpy() - 1e-6)
        assert np.all(signals[name] <= bank[0].amax(0).numpy() + 1e-6)


def test_final_audio() -> None:
    """Match centered convolution including both boundaries and 16–20 kHz gain."""
    taps = load_stage_taps(ROOT / "cpp/configs")
    x = np.sin(2 * np.pi * 18000 * np.arange(4800) / 96000)
    expected = x.copy()
    for h in taps:
        stuffed = np.zeros(2 * len(expected))
        stuffed[::2] = expected
        expected = signal.fftconvolve(stuffed, 2 * h, mode="same")
    y = final_audio(x, taps)
    np.testing.assert_allclose(y, expected, atol=1e-12)
    high, images, audible = levels(y, 48000)
    assert high == pytest.approx(audible)
    assert images < audible - 80


@pytest.mark.parametrize("rate", RATES.values())
def test_noise_masked_step(rate: int) -> None:
    """The adjacent-mean detector should veto a noisy step."""
    rng = np.random.default_rng(906)
    x = rng.normal(scale=0.05, size=rate // 5)
    pivot = len(x) // 2
    x[pivot:] += 0.5
    w = masks(x, rate)
    assert w["density"][2 * pivot] > 0
    assert not w["contrast"][2 * pivot - 300 : 2 * pivot + 300].any()
    assert w["contrast"].mean() > 0.5


def test_dual_protects_narrow_pulses() -> None:
    """A short rectangular pulse should disable the extra sharp contribution."""
    x = np.random.default_rng(408).normal(scale=0.05, size=4800)
    x[2400:2412] += 0.5
    weights = masks(x, 48000)
    assert weights["contrast"][4800] > 0.5
    assert weights["dual"][4800] == 0
    assert np.all(weights["dual"] <= weights["contrast"])


def test_programme(tmp_path: Path) -> None:
    """Exercise downmix, rate conversion, onset windows and final-rate metrics."""
    family = "48k"
    path = run17_path(family)
    model = capb_from_checkpoint(
        torch.load(ROOT / path, map_location="cpu", weights_only=True)
    ).eval()
    x = np.random.default_rng(404).normal(scale=0.1, size=(4410, 2))
    audio = tmp_path / "audio.wav"
    sf.write(audio, x, 44100)
    taps = load_stage_taps(ROOT / "cpp/configs")
    data = programme(model, 48000, audio, taps)
    assert data["samples"] == 4800
    assert data["native_rate"] == 44100
    assert set(data["results"]) == set(METHODS)
    assert all(
        np.isfinite(list(row.values())).all() for row in data["results"].values()
    )


def test_silent_programme(tmp_path: Path) -> None:
    """Reject undefined peak ratios after downmix."""
    audio = tmp_path / "silence.wav"
    sf.write(audio, np.zeros(4096), 44100)
    model = capb_from_checkpoint(
        torch.load(ROOT / run17_path("44k1"), map_location="cpu", weights_only=True)
    ).eval()
    with pytest.raises(ValueError, match="non-silent"):
        programme(model, 44100, audio, load_stage_taps(ROOT / "cpp/configs"))


@pytest.mark.slow
def test_comparison_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check real gate decisions and diagnostics with synthetic local audio."""
    import sys

    from scripts.development import routing179

    source = np.random.default_rng(809).normal(scale=0.1, size=4096)
    for prefix in routing179.MATERIALS:
        sf.write(tmp_path / f"{prefix}__test.wav", source, 44100)
    folder = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "routing179",
            "--family",
            "44k1",
            "--audio-dir",
            str(tmp_path),
            "--output",
            str(folder),
        ],
    )
    threads = torch.get_num_threads()
    try:
        routing179.main()
    finally:
        torch.set_num_threads(threads)
    data = json.loads((folder / "44k1" / "metrics.json").read_text())
    assert max(data["pulse_delta"]["dual"].values()) < 0.002
    for seed in data["stress"].values():
        assert seed["0.05"]["dual"]["post_pct"] == pytest.approx(
            seed["0.05"]["run17"]["post_pct"], abs=1e-3
        )
    for name in METHODS:
        report = json.loads((folder / "44k1" / name / "gate_report.json").read_text())
        assert report["all_passed"] == (name != "spectrum")
