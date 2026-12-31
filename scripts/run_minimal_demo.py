"""Minimal self-contained demonstration of the calibration, temporal decoding,
exact model parameter-count verification, single-window CPU latency, and
participant-level statistical inference utilities.

Runs end-to-end on synthetic 100 Hz tensors without requiring external data files.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import (
    build_c3_strain_features,
    build_strain_features,
    compute_strain_reference,
    detect_quiet_samples,
    gravity_aligned_recentered_imu,
    neutral_calibrate_imu,
)
from src.models import DilatedTCNClassifier, MultiScaleTemporalClassifier
from src.statistics import bootstrap_mean_ci, exact_wilcoxon_p, holm_bonferroni


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def benchmark_single_window_cpu(model: torch.nn.Module, x: torch.Tensor, warmup: int = 20, iters: int = 100) -> float:
    """Measure average single-window inference latency (ms) on 1-thread CPU."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return elapsed_ms


def main() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    print("1. Causal 3-s Calibration (C3 & EF) & Low-Motion Quiet Detection Demo (100 Hz)")
    rest_strain = 1.65 + 0.002 * rng.standard_normal((300, 2))
    dyn_strain = 1.65 + 0.12 * rng.standard_normal((200, 2))
    win_strain = 1.65 + 0.08 * rng.standard_normal((100, 2))
    train_strain_std = np.array([0.10, 0.10], dtype=np.float64)

    b_j, a_j = compute_strain_reference(rest_strain, dyn_strain)
    assert a_j is not None
    strain_ef_feats = build_strain_features(win_strain, b_j, a_j)
    strain_c3_feats = build_c3_strain_features(win_strain, rest_strain, train_strain_std)
    print(f"   EF baseline b_j (V): {np.round(b_j, 4)}, dynamic scale a_j (V): {np.round(a_j, 4)}")
    print(f"   C3/EF normalized strain + backward diff shapes: {strain_c3_feats.shape}, {strain_ef_feats.shape}")

    train_gravity = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    theta = np.deg2rad(7.0)
    tilted_g = np.array([np.sin(theta), 0.0, np.cos(theta)], dtype=np.float64)
    rest_acc = tilted_g[None, :] + 0.005 * rng.standard_normal((300, 3))
    rest_gyro = np.array([0.8, -0.5, 0.3])[None, :] + 0.4 * rng.standard_normal((300, 3))
    win_acc = tilted_g[None, :] + 0.05 * rng.standard_normal((100, 3))
    win_gyro = np.array([0.8, -0.5, 0.3])[None, :] + 15.0 * rng.standard_normal((100, 3))

    acc_a, gyro_a = neutral_calibrate_imu(win_acc, win_gyro, rest_acc, rest_gyro)
    acc_bplus, gyro_bplus = gravity_aligned_recentered_imu(win_acc, win_gyro, rest_acc, rest_gyro, train_gravity)
    quiet_rest_mask = detect_quiet_samples(rest_acc, rest_gyro)
    quiet_active_mask = detect_quiet_samples(win_acc, win_gyro)
    print(f"   Cond. A calibrated IMU shapes: acc={acc_a.shape}, gyro={gyro_a.shape}")
    print(f"   Cond. B+ rotated & zeroed IMU shapes: acc={acc_bplus.shape}, gyro={gyro_bplus.shape}")
    print(f"   Quiet gate coverage: rest={quiet_rest_mask.mean()*100:.1f}%, active={quiet_active_mask.mean()*100:.1f}%")

    print("\n2. Capacity-Matched Temporal Decoders, Exact Param Checks & 1-Thread CPU Timing (1.0 s)")
    imu_tensor = torch.from_numpy(np.concatenate([acc_a, gyro_a], axis=-1).T).float().unsqueeze(0)
    strain_tensor = torch.from_numpy(strain_c3_feats.T).float().unsqueeze(0)
    single_strain_tensor = strain_tensor[:, [0, 2], :]
    imu_single_tensor = torch.cat([imu_tensor, single_strain_tensor], dim=1)
    dual_tensor = torch.cat([imu_tensor, strain_tensor], dim=1)
    ctx_tensor = torch.randn(1, 4, 240)

    configs = [
        ("MTE Strain Only (4ch)", MultiScaleTemporalClassifier(in_channels=4, hidden_width=83), strain_tensor, None, 449582),
        ("MTE Pure IMU (6ch)", MultiScaleTemporalClassifier(in_channels=6, hidden_width=85), imu_tensor, None, 470548),
        ("MTE IMU + Single Strain (8ch)", MultiScaleTemporalClassifier(in_channels=8, hidden_width=83), imu_single_tensor, None, 449914),
        ("MTE Dual 3-s C3 (10ch)", MultiScaleTemporalClassifier(in_channels=10, hidden_width=83), dual_tensor, None, 450080),
        ("MTE Full-Ref. EF (10ch)", MultiScaleTemporalClassifier(in_channels=10, hidden_width=83, use_film=True), dual_tensor, ctx_tensor, 466224),
        ("Dilated 1D-TCN Pure IMU (6ch)", DilatedTCNClassifier(in_channels=6, width=105), imu_tensor, None, 454040),
        ("Dilated 1D-TCN Dual 3-s C3 (10ch)", DilatedTCNClassifier(in_channels=10, width=104), dual_tensor, None, 445976),
    ]
    for name, model, x, ctx, expected_params in configs:
        model.eval()
        with torch.no_grad():
            logits = model(x, ctx) if ctx is not None else model(x)
        n_params = count_parameters(model)
        assert n_params == expected_params, f"{name}: got {n_params}, expected {expected_params}"
        if "Dual 3-s C3" in name:
            ms = benchmark_single_window_cpu(model, x)
            print(f"   {name:34s} | params={n_params:7,d} (OK) | logits={tuple(logits.shape)} | 1-thread CPU={ms:.2f} ms/window")
        else:
            print(f"   {name:34s} | params={n_params:7,d} (OK) | logits={tuple(logits.shape)}")

    print("\n3. Statistical Inference API Self-Check (Illustrative Toy Vector, N = 12)")
    toy_diffs = np.linspace(1.0, 6.5, 12)
    mean, lo, hi = bootstrap_mean_ci(toy_diffs, n_draws=20000, seed=0)
    p_exact = exact_wilcoxon_p(toy_diffs)
    p_holm = holm_bonferroni([p_exact, 0.02, 0.10])
    print(f"   Toy vector mean: {mean:.2f} (95% bootstrap CI [{lo:.2f}, {hi:.2f}])")
    print(f"   Exact two-sided Wilcoxon p = {p_exact:.4f}; Holm-adjusted = {[round(p, 4) for p in p_holm]}")
    print("\nMINIMAL CODE CHECK PASSED.")


if __name__ == "__main__":
    main()
