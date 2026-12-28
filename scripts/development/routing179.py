"""Compare post-controller routing on frozen run17 without changing release code.

Pass --output for synthetic probes. Add --audio-dir for the four recordings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from torch.nn import functional as F

from totton_audio_de_mirroring.data.reference import upsample_bessel_reference
from totton_audio_de_mirroring.evaluation.gates import (
    evaluate_gates,
    evaluate_probe,
    render_markdown_report,
    report_to_dict,
)
from totton_audio_de_mirroring.evaluation.probe_suite import (
    build_default_probe_suite,
    generate_probe,
    manifest_hash,
    suite_manifest,
)
from totton_audio_de_mirroring.models.capb import CAPB, capb_from_checkpoint
from totton_audio_de_mirroring.stage2.overshoot import load_stage_taps
from totton_audio_de_mirroring.torch_precision import configure_torch_precision

ROOT = Path(__file__).resolve().parents[2]
RATES = {"44k1": 44100, "48k": 48000}
METHODS = ("run17", "density", "spectrum", "guarded", "contrast", "dual")
MATERIALS = ("863823", "863856", "865041", "863857")


def ramp(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Smoothly map a feature interval onto a unit weight."""
    if low >= high:
        raise ValueError("Invalid ramp interval")
    z = np.clip((x - low) / (high - low), 0, 1)
    return z * z * (3 - 2 * z)


def edge_permission(x: np.ndarray, hop: int, *, short: bool = False) -> np.ndarray:
    """Protect abrupt changes in local mean over the FIR support.

    Physical Basis:
        A step separates two plateaus even in broadband noise. Compare
        adjacent 1 ms means relative to their pooled standard deviation.
        A crest test protects isolated impulses. Short windows catch narrow
        pulses but require an abrupt jump to reject smooth oscillations.
    """
    if hop < 1 or not x.size or x.ndim != 1:
        raise ValueError("Expected mono audio and a positive hop")
    radius = 4 if short else hop
    width = 2 * radius
    padded = np.pad(x.astype(float), radius, mode="edge")
    mean = uniform_filter1d(padded, width, mode="nearest")
    var = np.maximum(uniform_filter1d(padded**2, width, mode="nearest") - mean**2, 0)
    ratio = abs(mean[width:] - mean[:-width]) / np.sqrt(
        0.5 * (var[width:] + var[:-width]) + 1e-20
    )
    crest = abs(x - mean[radius:-radius]) / np.sqrt(var[radius:-radius] + 1e-20)
    safe = (1 - ramp(ratio, 2.0, 3.0)) * (1 - ramp(crest, 4.5, 5.5))
    if short:
        jump = abs(np.diff(x, prepend=x[0])) / (
            abs(mean[width:] - mean[:-width]) + 1e-20
        )
        safe = 1 - ramp(ratio, 3.5, 5.0) * ramp(jump, 0.35, 0.65)
    return minimum_filter1d(safe, 26 * hop + 1)[::hop]


def masks(x: np.ndarray, rate: int) -> dict[str, np.ndarray]:
    """Compute per-sample permission to move gentle weight to sharp.

    Physical Basis:
        Sparse slopes indicate discrete jumps. Diffuse high-frequency noise
        occupies many FFT bins and persists across subwindows. The guarded
        alternative vetoes isolated jumps within the long FIR support.
    """
    if (
        rate not in RATES.values()
        or x.ndim != 1
        or not x.size
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite mono samples at 44100 or 48000 Hz")
    hop = round(rate * 0.0005)
    half = 4 * hop
    d = np.diff(x.astype(float), prepend=float(x[0]))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(d, half), 2 * half)[::hop]
    mag = np.abs(frames)
    power = frames**2
    eps = 1e-30
    density = mag.mean(1) ** 2 / (power.mean(1) + eps)
    fft = np.abs(np.fft.rfft(frames * np.hanning(2 * half), axis=1)) ** 2
    band = fft[:, np.fft.rfftfreq(2 * half, 1 / rate) >= 12000]
    spread = band.mean(1) ** 2 / ((band**2).mean(1) + eps)
    hf = band.sum(1) / (fft.sum(1) + eps)
    blocks = power.reshape(-1, 8, hop).mean(2)
    occupancy = blocks.mean(1) / (blocks.max(1) + eps)
    typical = np.median(mag, axis=1) / (mag.max(1) + eps)
    veto = minimum_filter1d(ramp(typical, 0.04, 0.14), size=25)
    safe = edge_permission(x, hop)
    gains = {
        "contrast": np.pad(safe, (0, len(density) - len(safe)), mode="edge")
        * ramp(density, 0.27, 0.55),
        "density": ramp(density, 0.27, 0.55),
        "spectrum": ramp(spread, 0.22, 0.46)
        * ramp(hf, 0.1, 0.35)
        * ramp(occupancy, 0.16, 0.4),
        "guarded": veto * ramp(density, 0.27, 0.55),
    }
    narrow = edge_permission(x, hop, short=True)
    gains["dual"] = gains["contrast"] * np.pad(
        narrow, (0, len(density) - len(narrow)), mode="edge"
    )
    return {
        k: np.interp(np.arange(2 * x.size) * 0.5, np.arange(len(v)) * hop, v)
        for k, v in gains.items()
    }


@torch.inference_mode()
def render(model: CAPB, x: np.ndarray, rate: int) -> dict[str, np.ndarray]:
    """Render every alternative from one shared forward pass.

    Physical Basis:
        Transfer only existing gentle mass to the aligned sharp prototype.
        The mid weight and all three FIR kernels remain unchanged.
    """
    permissions = masks(x, rate)
    y, frames, bank = model.forward_with_details(
        torch.tensor(x, dtype=torch.float32)[None]
    )
    weights = (
        F.interpolate(frames, size=y.shape[-1], mode="linear", align_corners=False)[0]
        .double()
        .numpy()
    )
    sharp = model.prototype_names.index("sharp")
    gentle = model.prototype_names.index("gentle")
    outputs = {"run17": y[0].double().numpy(), "sharp": bank[0, sharp].double().numpy()}
    for name, mask in permissions.items():
        routed = weights.copy()
        routed[sharp] += mask * weights[gentle]
        routed[gentle] *= 1 - mask
        outputs[name] = (
            (torch.as_tensor(routed, dtype=bank.dtype) * bank[0])
            .sum(0)
            .double()
            .numpy()
        )
    return outputs


def gates(model: CAPB, rate: int, out: Path) -> None:
    """Evaluate the entire frozen suite at 2x and retain each worst case."""
    suite = build_default_probe_suite()
    records = {name: [] for name in METHODS}
    for spec in suite:
        x = generate_probe(spec, rate)
        bessel = upsample_bessel_reference(
            signal=x, source_sr=rate, target_sr=2 * rate, cutoff_hz=20000.0, order=6
        )
        ideal = signal.resample_poly(x, 2, 1).astype(float)
        audio = render(model, x, rate)
        for name in METHODS:
            records[name].append(
                evaluate_probe(
                    spec=spec,
                    source=x,
                    source_sample_rate=rate,
                    bessel_reference=bessel,
                    ideal_reference=ideal,
                    output=audio[name],
                    target_sample_rate=2 * rate,
                )
            )
    for name, rows in records.items():
        report = evaluate_gates(
            rows, manifest_hash=manifest_hash(suite_manifest(suite, rate))
        )
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "gate_report.json").write_text(
            json.dumps(report_to_dict(report), indent=2)
        )
        (folder / "gate_report.md").write_text(render_markdown_report(report))
        print(rate, name, report.all_passed, flush=True)


def final_audio(y: np.ndarray, taps: tuple[np.ndarray, ...]) -> np.ndarray:
    """Apply centered Stage 2 interpolation.

    Physical Basis:
        Compensate each odd symmetric FIR delay and zero-insertion gain.
    """
    if not taps or y.ndim != 1 or not y.size:
        raise ValueError("Expected Stage 2 taps and nonempty mono audio")
    for h in taps:
        start = len(h) // 2
        y = signal.upfirdn(2 * h, y, up=2)[start : start + 2 * len(y)]
    return y


def levels(y: np.ndarray, rate: int) -> np.ndarray:
    """Measure Hann-windowed energy at the final 16x sample rate.

    Physical Basis:
        Separating input images from the audible HF band prevents counting
        residual image energy as recovery.
    """
    from scipy.fft import rfft

    if not y.size or rate not in RATES.values():
        raise ValueError("Expected nonempty audio and a supported source rate")
    p = np.abs(rfft(y * np.hanning(len(y)))) ** 2
    a, b, c = np.ceil(np.array([16000, 20000, rate / 2]) * len(y) / (16 * rate)).astype(
        int
    )
    return 10 * np.log10(np.array([p[a:b].sum(), p[c:].sum(), p[:b].sum()]) + 1e-100)


def onset_energy(y: np.ndarray, rate: int) -> np.ndarray:
    """Return 16–20 kHz energy in overlapping 5 ms Stage 1 frames.

    Physical Basis:
        Short windows localize attacks hidden by whole-recording averages.
    """
    if rate not in RATES.values() or len(y) < rate // 100:
        raise ValueError("Need at least 5 ms of Stage 1 audio")
    size = rate // 100
    frames = np.lib.stride_tricks.sliding_window_view(y, size)[:: size // 2]
    freq = np.fft.rfftfreq(size, 1 / (2 * rate))
    band = (freq >= 16000) & (freq < 20000)
    spectrum = np.fft.rfft(frames * np.hanning(size), axis=1)
    return (abs(spectrum[:, band]) ** 2).sum(1)


def programme(model: CAPB, rate: int, path: Path, taps: tuple[np.ndarray, ...]) -> dict:
    """Compare the first eight seconds, downmixed before resampling."""
    with sf.SoundFile(path) as recording:
        sr = recording.samplerate
        x = recording.read(8 * sr, always_2d=True).mean(1)
    if not x.size or not np.isfinite(x).all() or not x.any():
        raise ValueError(f"Expected finite, non-silent mono content in {path}")
    if sr != rate:
        x = signal.resample_poly(x, rate, sr)
    signals = render(model, x, rate)
    sharp = final_audio(signals["sharp"], taps)
    reference = levels(sharp, rate)
    energy = onset_energy(signals["sharp"], rate)
    flux = np.diff(energy, prepend=0.0)
    attacks = flux > np.quantile(flux, 0.9)
    rows = {}
    for name in METHODS:
        y = final_audio(signals[name], taps)
        high, ultra, audible = levels(y, rate)
        rows[name] = {
            "hf_vs_sharp_db": high - reference[0],
            "attack_vs_sharp_db": 10
            * np.log10(
                (onset_energy(signals[name], rate)[attacks].sum() + 1e-100)
                / (energy[attacks].sum() + 1e-100)
            ),
            "image_db": ultra - audible,
            "peak_vs_sharp_db": 20 * np.log10(np.max(abs(y)) / np.max(abs(sharp))),
        }
    print(
        rate,
        path.name[:6],
        {k: round(float(v["hf_vs_sharp_db"]), 3) for k, v in rows.items()},
        flush=True,
    )
    return {"native_rate": sr, "samples": len(x), "results": rows}


def stress(model: CAPB, rate: int, taps: tuple[np.ndarray, ...], seed: int) -> dict:
    """Measure isolated and noise-masked step responses, outside formal gates.

    Physical Basis:
        Subtract the output for the same noise alone to retain any nonlinear
        routing interaction with the step. Measure both sides of the edge.
    """
    n = rate // 2
    edge = n // 2
    step = (np.arange(n) >= edge) * 0.5
    noise = np.random.default_rng(seed).standard_normal(n)
    window = int(0.005 * 16 * rate)
    pivot = edge * 16
    rows = {}
    for rms in (0.0, 0.005, 0.015, 0.05) if seed == 179 else (0.05,):
        bg = render(model, rms * noise, rate)
        mix = render(model, step + rms * noise, rate)
        rows[str(rms)] = {}
        for name in METHODS:
            y = final_audio(mix[name] - bg[name], taps) / 0.5
            region = y[pivot - window : pivot + window]
            lowpass = signal.butter(3, 20000, fs=16 * rate, output="sos")
            filtered = signal.sosfilt(lowpass, region)
            rows[str(rms)][name] = {
                "pre_pct": -100 * region.min(),
                "post_pct": 100 * (region.max() - 1),
                "bw20_post_pct": 100 * (filtered.max() - 1),
            }
    return rows


def pulses(model: CAPB, rate: int) -> dict:
    """Measure worst local deviation from run17 on noisy rectangular pulses.

    Physical Basis:
        A narrow pulse can end before a long averaging window settles.
        Report change separately from signed overshoot as the noise is shared.
    """
    if rate not in RATES.values():
        raise ValueError("Unsupported rate")
    x = np.random.default_rng(267).normal(0, 0.05, rate // 2)
    widths = (1, 2, 3, 4, 6, 8, 12, 16, 24, 48)
    starts = np.arange(1, 11) * int(0.04 * rate)
    for t, width in zip(starts, widths, strict=True):
        x[t : t + width] += 0.5
    outputs = render(model, x, rate)
    rows = {}
    for name in METHODS:
        diff = abs(outputs[name] - outputs["run17"])
        rows[name] = {
            str(w): float(diff[t * 2 - 60 : t * 2 + 140].max())
            for t, w in zip(starts, widths, strict=True)
        }
    return rows


def run17_path(family: str) -> str:
    """Resolve the frozen baseline even if the recommended pair changes."""
    if family not in RATES:
        raise ValueError(f"Unsupported family: {family}")
    manifest = json.loads((ROOT / "reports/release/release_manifest.json").read_text())
    return manifest["candidates"]["run17_transient_dwell_20260922"]["families"][family]


def main() -> None:
    """Evaluate locally with the two tracked run17 checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-dir", type=Path, help="Optional directory of Freesound recordings"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=RATES)
    args = parser.parse_args()
    configure_torch_precision("cpu")
    torch.set_num_threads(1)
    taps = load_stage_taps(ROOT / "cpp/configs")
    for family, rate in RATES.items():
        if args.family and args.family != family:
            continue
        folder = args.output / family
        folder.mkdir(parents=True, exist_ok=True)
        path = run17_path(family)
        checkpoint = torch.load(ROOT / path, map_location="cpu", weights_only=True)
        if checkpoint["expected_input_rate"] != rate:
            raise ValueError(f"Incorrect sample rate for {path}")
        model = capb_from_checkpoint(checkpoint).eval()
        results = {
            "checkpoint": path,
            "stress": {
                str(seed): stress(model, rate, taps, seed) for seed in range(179, 185)
            },
        }
        results["pulse_delta"] = pulses(model, rate)
        for prefix in MATERIALS if args.audio_dir is not None else ():
            files = sorted(args.audio_dir.glob(prefix + "__*"))
            if len(files) != 1:
                raise ValueError(
                    f"Expected one recording {prefix}__* in {args.audio_dir}"
                )
            results[prefix] = programme(model, rate, files[0], taps)
        (folder / "metrics.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )
        gates(model, rate, folder)


if __name__ == "__main__":
    try:
        main()
    except (OSError, sf.LibsndfileError) as exc:
        raise SystemExit(f"Check audio, checkpoint and output paths: {exc}") from exc
