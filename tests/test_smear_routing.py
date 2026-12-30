"""Tests for the sample-rate smear routing."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

from totton_audio_de_mirroring.models.capb import (
    CAPB,
    RoutingPriorConfig,
    capb_candidate_from_checkpoint,
    capb_from_checkpoint,
)
from totton_audio_de_mirroring.models.proto_bank import (
    build_prototype_bank_for_profile,
)
from totton_audio_de_mirroring.models.smear_routing import (
    SmearRoutingConfig,
    _max_filter,
    apply_smear_routing,
)
from totton_audio_de_mirroring.models.transient_dwell import TransientDwellConfig

NAMES = ("sharp", "mid", "gentle")
ENABLED = SmearRoutingConfig(enabled=True)
RATE = 88_200
PROFILE = "v6_sharp1023_midapod18k21"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _weights(length: int, sharp: float, mid: float, gentle: float) -> torch.Tensor:
    weights = torch.zeros(1, 3, 2 * length)
    weights[:, 0], weights[:, 1], weights[:, 2] = sharp, mid, gentle
    return weights


def _step(length: int = 8_192) -> torch.Tensor:
    source = torch.zeros(1, length)
    source[:, length // 2 :] = 1.0
    return source


def _noise(length: int = 8_192, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(1, length, generator=generator)
    return noise / noise.abs().max()


def _route(weights: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    return apply_smear_routing(weights, source, NAMES, RATE, ENABLED)


def test_disabled_config_returns_the_input_weights() -> None:
    weights = _weights(1_024, 0.2, 0.3, 0.5)
    routed = apply_smear_routing(
        weights, _step(1_024), NAMES, RATE, SmearRoutingConfig()
    )
    assert routed is weights


@pytest.mark.parametrize("source", [_step(), _noise(), torch.zeros(1, 8_192)])
def test_routed_weights_stay_convex(source: torch.Tensor) -> None:
    routed = _route(_weights(source.shape[-1], 0.2, 0.3, 0.5), source)
    assert torch.allclose(routed.sum(dim=1), torch.ones_like(routed[:, 0]), atol=1e-6)
    assert torch.all(routed >= 0.0)


def test_routing_does_not_modify_its_input() -> None:
    weights = _weights(8_192, 0.2, 0.3, 0.5)
    original = weights.clone()
    _route(weights, _step())
    assert torch.equal(weights, original)


def test_gentle_survives_only_in_the_edge_core() -> None:
    source = _step()
    routed = _route(_weights(source.shape[-1], 0.0, 0.0, 1.0), source)[0]
    edge = source.shape[-1]
    core = int(0.5e-3 * RATE)
    outside = int(1.5e-3 * RATE)
    assert routed[2, edge - core : edge + core].min() == pytest.approx(1.0)
    assert routed[2, edge + outside :].max() == pytest.approx(0.0)
    assert routed[2, : edge - outside].max() == pytest.approx(0.0)
    assert routed[1, edge + outside] == pytest.approx(1.0)


def test_sharp_moves_to_mid_ahead_of_gentle_activity() -> None:
    source = _step()
    weights = _weights(source.shape[-1], 1.0, 0.0, 0.0)
    edge = source.shape[-1]
    weights[:, 0, edge - 20 : edge + 20] = 0.0
    weights[:, 2, edge - 20 : edge + 20] = 1.0
    routed = _route(weights, source)[0]
    ahead = edge - int(0.8e-3 * RATE)
    far = edge - int(4.0e-3 * RATE)
    assert routed[1, ahead] == pytest.approx(1.0)
    assert routed[0, far] == pytest.approx(1.0)


def test_isolated_event_moves_mid_to_gentle() -> None:
    source = _step()
    routed = _route(_weights(source.shape[-1], 0.0, 0.5, 0.5), source)[0]
    assert routed[2, source.shape[-1]] == pytest.approx(1.0)


def test_dense_high_band_texture_moves_gentle_to_mid() -> None:
    source = _noise()
    routed = _route(_weights(source.shape[-1], 0.0, 0.0, 1.0), source)[0]
    middle = slice(source.shape[-1] - 2_000, source.shape[-1] + 2_000)
    assert routed[2, middle].max() < 0.05


def test_silence_keeps_sharp_and_drops_gentle() -> None:
    source = torch.zeros(1, 4_096)
    routed = _route(_weights(4_096, 1.0, 0.0, 0.0), source)[0]
    assert routed[0].min() == pytest.approx(1.0)


@pytest.mark.parametrize("size", [1, 7, 141, 353, 3_529])
def test_max_filter_matches_a_direct_running_maximum(size: int) -> None:
    values = torch.rand(1, 1, 9_000, generator=torch.Generator().manual_seed(size))
    expected = ndimage.maximum_filter1d(
        values[0, 0].numpy(), size, mode="constant", cval=0.0, origin=0
    )
    actual = _max_filter(values, size)[0, 0].numpy()
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "kwargs",
    [{"gentle_core_ms": 0.0}, {"lookahead_ms": -1.0}, {"texture_trailing_ms": 0.0}],
)
def test_config_rejects_non_positive_durations(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        SmearRoutingConfig(enabled=True, **kwargs)


def test_config_roundtrips_and_defaults_to_disabled() -> None:
    config = SmearRoutingConfig(enabled=True, gentle_core_ms=1.0)
    assert SmearRoutingConfig.from_mapping(config.to_dict()) == config
    assert not SmearRoutingConfig.from_mapping(None).enabled
    with pytest.raises(ValueError, match="mapping"):
        SmearRoutingConfig.from_mapping([1])  # type: ignore[arg-type]


def test_routing_rejects_invalid_inputs() -> None:
    weights = _weights(1_024, 1.0, 0.0, 0.0)
    source = _step(1_024)
    with pytest.raises(ValueError, match="twice the source rate"):
        apply_smear_routing(weights[..., :-2], source, NAMES, RATE, ENABLED)
    with pytest.raises(ValueError, match="sharp, mid and gentle"):
        apply_smear_routing(weights[:, :2], source, NAMES[:2], RATE, ENABLED)
    with pytest.raises(ValueError, match="target_sample_rate"):
        apply_smear_routing(weights, source, NAMES, 0, ENABLED)
    with pytest.raises(ValueError, match="non-empty"):
        apply_smear_routing(weights, source[0], NAMES, RATE, ENABLED)


def _model(smear: SmearRoutingConfig) -> CAPB:
    return CAPB(
        bank=build_prototype_bank_for_profile(RATE, PROFILE),
        controller_dilation=2,
        controller_feature_mode="physics_routing",
        routing_prior=RoutingPriorConfig(
            focused_gentle_fraction=0.3, level_change_threshold=0.30
        ),
        transient_dwell=TransientDwellConfig(enabled=True),
        smear_routing=smear,
    )


def test_capb_output_equals_the_blend_of_its_reported_weights() -> None:
    model = _model(ENABLED)
    source = _step(4_096)
    with torch.no_grad():
        output, _, prototypes = model.forward_with_details(source)
        weights = model.blend_weights(source)
    assert weights.shape == (1, 3, 8_192)
    assert torch.allclose(output, (weights * prototypes).sum(dim=1), atol=1e-6)


def test_capb_blend_weights_match_interpolation_when_disabled() -> None:
    model = _model(SmearRoutingConfig())
    source = _step(4_096)
    with torch.no_grad():
        frames = model.controller_weights(source)
        expected = torch.nn.functional.interpolate(
            frames, size=8_192, mode="linear", align_corners=False
        )
        assert torch.equal(model.blend_weights(source), expected)


def test_smear_routing_roundtrips_through_checkpoint() -> None:
    model = _model(ENABLED)
    checkpoint = {
        "model_state": model.state_dict(),
        "prototype_profile": model.prototype_profile,
        "prototype_hash": model.prototype_hash,
        "controller_dilation": 2,
        "controller_feature_mode": "physics_routing",
        "routing_prior": model.routing_prior.to_dict(),
        "transient_dwell": model.transient_dwell.to_dict(),
        "smear_routing": ENABLED.to_dict(),
        "target_sample_rate": RATE,
    }
    assert capb_from_checkpoint(checkpoint).smear_routing == ENABLED
    del checkpoint["smear_routing"]
    assert not capb_from_checkpoint(checkpoint).smear_routing.enabled
    candidate = capb_candidate_from_checkpoint(
        checkpoint, prototype_profile=PROFILE, smear_routing=ENABLED
    )
    assert candidate.smear_routing == ENABLED


@pytest.mark.parametrize("target_rate", [88_200, 96_000])
def test_apodizing_mid_is_flat_to_16k_and_stopped_at_21k(target_rate: int) -> None:
    bank = build_prototype_bank_for_profile(target_rate, PROFILE)
    kernel = bank.kernels[bank.names.index("mid")]
    response = np.abs(np.fft.rfft(kernel, 1 << 16)) / bank.upsample_ratio
    freqs = np.fft.rfftfreq(1 << 16, 1.0 / target_rate)
    passband = 20 * np.log10(response[freqs <= 16_000.0])
    stopband = 20 * np.log10(response[freqs >= 21_000.0] + 1e-12)
    assert np.max(np.abs(passband)) < 0.01
    assert stopband.max() < -75.0
    assert np.allclose(kernel, kernel[::-1])


def _load_script(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_derived_checkpoint_keeps_the_controller_and_records_provenance() -> None:
    script = _load_script("derive_capb_checkpoint")
    source_model = CAPB(
        bank=build_prototype_bank_for_profile(RATE, "v5b_sharp1023_midflat70"),
        controller_dilation=2,
        controller_feature_mode="physics_routing",
    )
    source = {
        "model_state": source_model.state_dict(),
        "prototype_profile": source_model.prototype_profile,
        "prototype_hash": source_model.prototype_hash,
        "controller_dilation": 2,
        "controller_feature_mode": "physics_routing",
        "target_sample_rate": RATE,
        "record": {"val_total": 1.0},
    }
    derived = script.derive_checkpoint(source, PROFILE, ENABLED, "source.pt", "abc")
    model = capb_from_checkpoint(derived)
    assert model.prototype_profile == PROFILE
    assert model.smear_routing == ENABLED
    assert derived["derived_from"] == {"checkpoint": "source.pt", "sha256": "abc"}
    assert "record" not in derived
    for name, value in source_model.controller.state_dict().items():
        assert torch.equal(model.controller.state_dict()[name], value)
    with pytest.raises(ValueError, match="Unknown prototype profile"):
        script.derive_checkpoint(source, "nope", ENABLED, "source.pt", "abc")


def test_controller_export_returns_sample_rate_weights_with_smear_routing() -> None:
    script = _load_script("export_capb_to_onnx")
    model = _model(ENABLED)
    source = _step(2_048)
    with torch.no_grad():
        exported = script.CAPBControllerOnly(model)(source)
        assert torch.equal(exported, model.blend_weights(source))
    metadata = script._capb_metadata(44_100, model, script.CONTROLLER_MODEL_ROLE)
    assert metadata[script.METADATA_KEY_WEIGHT_LAYOUT] == script.SAMPLE_WEIGHT_LAYOUT
    assert (
        metadata[script.METADATA_KEY_WEIGHT_INTERPOLATION]
        == script.SAMPLE_WEIGHT_INTERPOLATION
    )


def test_applied_blend_weights_report_the_sample_rate_path() -> None:
    """Diagnostics must see the smear routing, not only the frame weights."""
    from totton_audio_de_mirroring.evaluation.routing_analysis import (
        applied_blend_weights,
    )

    torch.manual_seed(0)
    model = _model(ENABLED).eval()
    signal = np.zeros(8_192, dtype=np.float32)
    signal[4_096:] = 0.5

    with torch.no_grad():
        frames = model.controller_weights(torch.from_numpy(signal).unsqueeze(0))
    pooled = applied_blend_weights(model, signal)
    fine = applied_blend_weights(model, signal, 2_048)

    assert pooled.shape == (len(model.prototype_names), frames.shape[-1])
    assert fine.shape == (len(model.prototype_names), 2_048)
    np.testing.assert_allclose(pooled.sum(axis=0), 1.0, atol=1e-6)
    np.testing.assert_allclose(fine.sum(axis=0), 1.0, atol=1e-6)
    assert np.all(fine >= 0.0)


def test_applied_blend_weights_reject_invalid_input() -> None:
    """Empty signals and out-of-range bin counts are rejected."""
    from totton_audio_de_mirroring.evaluation.routing_analysis import (
        applied_blend_weights,
    )

    model = _model(ENABLED).eval()
    with pytest.raises(ValueError, match="non-empty finite"):
        applied_blend_weights(model, np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError, match="bin_count"):
        applied_blend_weights(model, np.zeros(4_096, dtype=np.float32), 0)


@pytest.mark.parametrize(
    ("length", "size"), [(7, 3), (50, 441), (4_000, 441), (9_000, 1_765)]
)
def test_box_mean_matches_edge_aware_average_pooling(length: int, size: int) -> None:
    """The running-sum box mean is the pooling mean it replaced."""
    from totton_audio_de_mirroring.models.smear_routing import _box_mean

    torch.manual_seed(length + size)
    values = torch.rand(2, 1, length)
    expected = torch.nn.functional.avg_pool1d(
        values, kernel_size=size, stride=1, padding=size // 2, count_include_pad=False
    )

    actual = _box_mean(values, size)

    assert actual.dtype == values.dtype
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2.0e-6)


def test_box_mean_rejects_even_windows() -> None:
    """A centred window needs an odd length."""
    from totton_audio_de_mirroring.models.smear_routing import _box_mean

    with pytest.raises(ValueError, match="odd"):
        _box_mean(torch.zeros(1, 1, 16), 4)
