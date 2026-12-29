# CAPB transient robustness

- Checkpoint: `data/checkpoints/capb_48k/run18_smear_routing_20261230_48k/capb_best.pt`
- Overall: **PASS**
- Direct 64-phase worst: -28.52 dB at offset 33
- OLA-boundary worst: -33.76 dB at offset -15

Negative margin is below the unchanged G2b threshold. Each offset must pass
both the canonical 0.5--4 ms window and the supplemental 4--12 ms tail window.
