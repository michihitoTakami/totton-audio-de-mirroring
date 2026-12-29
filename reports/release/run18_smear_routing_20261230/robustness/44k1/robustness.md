# CAPB transient robustness

- Checkpoint: `data/checkpoints/capb/run18_smear_routing_20261230_44k1/capb_best.pt`
- Overall: **PASS**
- Direct 64-phase worst: -19.04 dB at offset 13
- OLA-boundary worst: -18.78 dB at offset -26

Negative margin is below the unchanged G2b threshold. Each offset must pass
both the canonical 0.5--4 ms window and the supplemental 4--12 ms tail window.
