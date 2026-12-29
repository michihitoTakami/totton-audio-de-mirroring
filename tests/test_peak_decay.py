"""Ensure the revised correction decreases successive impulse lobes."""

import numpy as np
import pytest
from scipy.signal import find_peaks
from scripts.development import peak_decay as decay
from scripts.development import peak_focus as pf


@pytest.mark.parametrize("rate", [44100, 48000])
def test_decay(rate: int) -> None:
    """Verify the calibrated decay on both sides of the final sample grid."""
    x = np.zeros(rate)
    x[rate // 2] = 0.5
    y = pf.r.render(pf.load_model(rate), x, rate)["contrast"]
    d = pf.correction(x, y, rate, decay=True)
    np.testing.assert_allclose(d[1:], d[:0:-1], atol=1e-12)
    f = np.fft.rfftfreq(len(d), 1 / (2 * rate))
    assert max(abs(np.fft.rfft(d))[(f <= 10000) | (f >= rate / 2)]) < 1e-12
    taps = pf.r.load_stage_taps(pf.r.ROOT / "cpp/configs")
    base = pf.r.final_audio(y, taps)
    out = pf.r.final_audio(y + d, taps)
    assert base.argmax() == out.argmax() == 8 * rate
    assert 0.9 - 1e-6 <= max(out) / max(base) <= 1.0
    for side in (-1, 1):
        ids = 8 * rate + side * np.arange(256)
        orig = abs(base[ids])
        revised = abs(out[ids])
        peaks = revised[find_peaks(revised)[0][:9]]
        assert len(peaks) == 9 and np.all(np.diff(peaks) < 0)
        assert np.all(peaks < orig[find_peaks(orig)[0][:9]])
        times = np.arange(len(ids)) * 1e6 / (16 * rate)
        for start, end in [(1e6 / rate, 55), (55, 110), (110, 200)]:
            m = (times > start) & (times <= end)
            assert np.sum(revised[m] ** 2) < np.sum(orig[m] ** 2)
        far = (np.arange(len(out)) - 8 * rate) * side >= 0.0002 * 16 * rate
        assert np.linalg.norm(out[far]) < np.linalg.norm(base[far])


def test_invalid_calibration() -> None:
    """Reject templates that cannot define a lobe envelope."""
    with pytest.raises(ValueError):
        decay.taper(1024, 32000)
    with pytest.raises(ValueError):
        decay.design_decay(np.zeros(10), 44100)
    with pytest.raises(ValueError):
        decay.envelope(np.ones(256), np.ones((256, 45)))
