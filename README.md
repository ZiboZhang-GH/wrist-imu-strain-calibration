# Disentangling Calibration and Sensing Complementarity in Wrist-Worn Inertial-Textile Measurement Systems

> **Companion Code Repository:** This repository provides the core calibration, capacity-matched temporal decoder, and statistical inference code accompanying the *IEEE Transactions on Instrumentation and Measurement* manuscript.

## Repository Structure

```text
wrist-imu-strain-calibration/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── calibration.py        # Causal strain normalization (C3 & EF), IMU neutral & 3D gravity alignment, low-motion quiet gate
│   ├── models.py             # Capacity-matched Multi-Scale Temporal Encoder (MTE), FiLM, and Dilated 1D-TCN (exact parameter counts)
│   └── statistics.py         # Participant-level bootstrap CIs, exact two-sided Wilcoxon tests, and Holm-Bonferroni correction
└── scripts/
    └── run_minimal_demo.py   # Self-contained synthetic demo of calibration, 7-model exact parameter checks, 1-thread CPU timing, and statistics
```

## Environment Setup

Install dependencies in Python 3.10+:

```bash
pip install -r requirements.txt
```

## Running the Self-Contained Code Check

Run the end-to-end synthetic verification script (requires no external data files):

```bash
python3 scripts/run_minimal_demo.py
```

The script verifies:
1. Causal 3-s neutral-rest strain normalization (C3 and EF policies), neutral IMU re-centering (Cond. A), 3D Rodrigues gravity alignment (Cond. B+), and the low-motion IMU quiet gate.
2. Exact parameter counts for all seven evaluated architectures (MTE: 449,582 / 470,548 / 449,914 / 450,080 / 466,224; Dilated 1D-TCN: 454,040 / 445,976) and single-window (1.0 s) 1-thread CPU inference timing.
3. Participant-level percentile bootstrap confidence intervals, exact two-sided Wilcoxon signed-rank tests, and Holm-Bonferroni step-down adjustment.

## Data Availability

De-identified cohort summaries and raw human participant recordings are not redistributed in this public code repository due to institutional human-subjects ethics governance and are available upon reasonable academic request under institutional ethics approval.

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
