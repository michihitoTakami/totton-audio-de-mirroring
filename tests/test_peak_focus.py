"""Offline focus checks for both frozen rate families."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scripts.development import peak_focus as pf


@pytest.mark.parametrize("rate", [44100, 48000])
def test_impulse(rate: int) -> None:
    """Preserve the main lobe and reduce both tails on the final grid."""
    x = np.zeros(rate)
    x[rate // 2] = 1.0
    y = pf.r.render(pf.load_model(rate), x, rate)["contrast"]
    before = x.copy(), y.copy()
    d = pf.correction(x, y, rate)
    np.testing.assert_array_equal(before[0], x)
    np.testing.assert_array_equal(before[1], y)
    np.testing.assert_allclose(pf.correction(-x, -y, rate), -d, atol=1e-12)
    f = np.fft.rfftfreq(len(y), 1 / (2 * rate))
    assert max(abs(np.fft.rfft(d))[(f <= 12000) | (f >= rate / 2)]) < 1e-12
    taps = pf.r.load_stage_taps(pf.r.ROOT / "cpp/configs")
    t = np.arange(-8 * rate, 8 * rate)
    a = pf.r.final_audio(y, taps)
    b = pf.r.final_audio(y + d, taps)
    assert a.argmax() == b.argmax() == 8 * rate
    assert 0.99 <= max(b) / max(a) <= 1.001
    for side in [1, -1]:
        near = (side * t > 16) & (side * t <= 0.0002 * 16 * rate)
        assert min(b[near]) > min(a[near])
        assert np.linalg.norm(b[near]) < np.linalg.norm(a[near])
        far = side * t >= 0.0005 * 16 * rate
        assert np.linalg.norm(b[far]) <= np.linalg.norm(a[far])


def test_bypass() -> None:
    """Bypass flat or mismatched events and reject malformed pairs."""
    x = np.ones(256)
    assert not pf.correction(x, x.repeat(2), 48000).any()
    x[100] = 100
    assert not pf.correction(x, np.zeros(512), 48000).any()
    for a, b in [(x, x), (x, np.full(512, np.nan)), (x * np.nan, x.repeat(2))]:
        with pytest.raises(ValueError):
            pf.correction(a, b, 48000)
    with pytest.raises(ValueError):
        pf.load_model(32000)
    with pytest.raises(ValueError):
        pf.design(x, 48000)
    with pytest.raises(ValueError):
        pf.energy_bound(x, x, 2)


def test_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render stereo through both paths and refuse to overwrite files."""
    source, base, out, other = [
        tmp_path / (name + ".wav") for name in ("source", "base", "out", "other")
    ]
    x = np.zeros(4096)
    x[2048] = 0.5
    y = pf.r.render(pf.load_model(44100), x, 44100)["contrast"]
    sf.write(source, np.stack([x, x], 1), 44100, subtype="FLOAT")
    sf.write(base, np.stack([y, y], 1), 88200, subtype="FLOAT")
    monkeypatch.setattr(sys, "argv", ["focus", str(source), str(out)])
    pf.main()
    with pytest.raises(RuntimeError):
        pf.main()
    monkeypatch.setattr(
        sys, "argv", ["focus", str(source), str(other), "--contrast", str(base)]
    )
    pf.main()
    a, s = sf.read(out)
    assert a.shape == (8192, 2) and s == 88200
    np.testing.assert_allclose(a, sf.read(other)[0], atol=1e-7)
    np.testing.assert_array_equal(a[:, 0], a[:, 1])
    assert a[4096, 0] < y[4096]


@pytest.mark.parametrize("rate", [44100, 48000])
def test_symmetric(rate: int) -> None:
    """Verify two-sided suppression with no shift or out-of-band residual."""
    x = np.zeros(rate)
    x[rate // 2] = 1.0
    y = pf.r.render(pf.load_model(rate), x, rate)["contrast"]
    d = pf.correction(x, y, rate, symmetric=True)
    np.testing.assert_allclose(d[1:], d[:0:-1], atol=1e-12)
    freq = np.fft.rfftfreq(len(d), 1 / (2 * rate))
    assert max(abs(np.fft.rfft(d))[(freq <= 10000) | (freq >= rate / 2)]) < 1e-12
    taps = pf.r.load_stage_taps(pf.r.ROOT / "cpp/configs")
    ref = pf.r.final_audio(y, taps)
    out = pf.r.final_audio(y + d, taps)
    assert out.argmax() == ref.argmax() == 8 * rate
    assert 0.90 - 1e-6 <= max(out) / max(ref) <= 1.0
    for side in (-1, 1):
        offset = side * np.arange(-8 * rate, 8 * rate)
        near = (offset > 16) & (offset <= 0.0002 * 16 * rate)
        assert abs(min(out[near])) < 0.65 * abs(min(ref[near]))
        assert np.sum(out[near] ** 2) < 0.60 * np.sum(ref[near] ** 2)
        far = offset >= 0.0005 * 16 * rate
        assert np.linalg.norm(out[far]) <= np.linalg.norm(ref[far])
    # A proposed correction that would reinforce the opposite lobe must be vetoed.
    one_sided = y.copy()
    one_sided[rate + 1 :] = -y[rate + 1 :]
    assert not pf.correction(x, one_sided, rate, symmetric=True).any()
