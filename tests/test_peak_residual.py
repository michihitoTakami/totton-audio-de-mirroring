"""Checks for the experimental peak residual."""

import numpy as np
import pytest
from scripts.development.peak_residual import band, fit, residual, train_input


@pytest.mark.parametrize("rate", [44100, 48000])
def test_residual(rate: int) -> None:
    """Check scale, support and bypass independently of the frozen ONNX model."""
    x = train_input(rate)
    m = fit(np.repeat(x, 2), x, rate, 12000)
    a = np.zeros(4096)
    a[2048] = 0.5
    saved = a.copy()
    d = residual(a, m, rate, 12000)
    np.testing.assert_array_equal(a, saved)
    assert np.max(abs(d)) > 1e-5
    np.testing.assert_allclose(residual(-0.5 * a, m, rate, 12000), -0.5 * d, atol=1e-12)
    hz = np.fft.rfftfreq(len(d), 1 / (2 * rate))
    assert np.max(abs(np.fft.rfft(d))[(hz <= 12000) | (hz >= rate / 2)]) < 1e-12
    assert not residual(np.ones(100), m, rate, 12000).any()
    assert not residual(np.zeros(101), m, rate, 12000).any()
    with pytest.raises(ValueError):
        residual(np.full(100, np.nan), m, rate, 12000)


def test_invalid_inputs() -> None:
    """Reject unsupported rates and lengths."""
    with pytest.raises(ValueError):
        band(128, 44100, 23000)
    with pytest.raises(ValueError):
        train_input(32000)
    with pytest.raises(ValueError):
        fit(np.ones(100), np.ones(100), 48000, 12000)
