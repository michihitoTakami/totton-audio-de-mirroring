#!/usr/bin/env python3
"""Derive a CAPB checkpoint by re-pairing a trained controller.

The controller weights of the source checkpoint are kept bit-identical. Only
the fixed prototype profile and the deterministic smear routing constants
change, so the result needs no training but must pass every gate on its own.

Usage:
    uv run python scripts/derive_capb_checkpoint.py \
        --source data/checkpoints/capb/run17_transient_dwell_20260922_44k1/capb_best.pt \
        --prototype-profile v6_sharp1023_midapod18k21 --smear-routing \
        --output data/checkpoints/capb/run18_smear_routing_20261230_44k1/capb_best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from totton_audio_de_mirroring.models.capb import (
    capb_candidate_from_checkpoint,
    capb_from_checkpoint,
)
from totton_audio_de_mirroring.models.proto_bank import supported_prototype_profiles
from totton_audio_de_mirroring.models.smear_routing import SmearRoutingConfig


def derive_checkpoint(
    source: dict[str, Any],
    prototype_profile: str,
    smear_routing: SmearRoutingConfig,
    source_label: str,
    source_sha256: str,
) -> dict[str, Any]:
    """Return a new checkpoint that reuses the source controller.

    Args:
        source: Loaded source checkpoint (not modified).
        prototype_profile: Prototype profile of the derived checkpoint.
        smear_routing: Smear routing constants of the derived checkpoint.
        source_label: Human-readable source identifier stored as provenance.
        source_sha256: SHA-256 of the source checkpoint file.

    Returns:
        Checkpoint dictionary loadable by ``capb_from_checkpoint``.

    Raises:
        ValueError: If the profile is unknown.

    Physical Basis:
        The prototype bank and the routing rules are deterministic DSP, so a
        derived checkpoint is fully described by the trained controller plus
        two named constants. Recording the source hash keeps the pairing
        auditable.
    """
    if prototype_profile not in supported_prototype_profiles():
        raise ValueError(f"Unknown prototype profile: {prototype_profile!r}.")
    fir_dtype = str(source.get("fir_compute_dtype", "float32"))
    model = capb_candidate_from_checkpoint(
        source,
        prototype_profile=prototype_profile,
        fir_compute_dtype=fir_dtype,  # type: ignore[arg-type]
        smear_routing=smear_routing,
    )
    derived = {
        key: value
        for key, value in source.items()
        if key not in {"model_state", "record"}
    }
    derived.update(
        {
            "model_state": model.state_dict(),
            "prototype_names": list(model.prototype_names),
            "prototype_profile": model.prototype_profile,
            "prototype_hash": model.prototype_hash,
            "smear_routing": smear_routing.to_dict(),
            "derived_from": {"checkpoint": source_label, "sha256": source_sha256},
        }
    )
    capb_from_checkpoint(derived)
    return derived


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prototype-profile", required=True)
    parser.add_argument("--smear-routing", action="store_true")
    parser.add_argument(
        "--isolated-gentle-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=None,
        help="Gentle-weight bounds of the isolated-event rule.",
    )
    return parser.parse_args()


def main() -> None:
    """Write the derived checkpoint and a summary next to it."""
    args = _parse_args()
    if not args.source.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {args.source}")
    if args.output.resolve() == args.source.resolve():
        raise ValueError("--output must differ from --source.")
    try:
        source = torch.load(args.source, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError(f"Failed to load checkpoint: {error}") from error
    defaults = SmearRoutingConfig()
    low, high = args.isolated_gentle_range or (
        defaults.isolated_gentle_low,
        defaults.isolated_gentle_high,
    )
    routing = SmearRoutingConfig(
        enabled=args.smear_routing, isolated_gentle_low=low, isolated_gentle_high=high
    )
    derived = derive_checkpoint(
        source, args.prototype_profile, routing, str(args.source), _sha256(args.source)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(derived, args.output)
    summary = {
        "checkpoint": str(args.output),
        "sha256": _sha256(args.output),
        "derived_from": derived["derived_from"],
        "prototype_profile": derived["prototype_profile"],
        "prototype_hash": derived["prototype_hash"],
        "transient_dwell": derived.get("transient_dwell"),
        "smear_routing": derived["smear_routing"],
        "training": "none (controller weights reused bit-identically)",
    }
    (args.output.parent / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
