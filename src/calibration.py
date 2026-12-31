"""Causal per-session strain normalization (C3 and EF policies), IMU neutral calibration,
3D gravity alignment, and label-free low-motion quiet detection.
"""

from __future__ import annotations

import numpy as np


def compute_strain_reference(
    rest_voltages: np.ndarray,
    dynamic_voltages: np.ndarray | None = None,
    train_strain_std: np.ndarray | None = None,
    min_scale_v: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Estimate per-channel neutral baseline b_j (Eq. 1) and scale a_j (Eq. 2 or C3 training SD).

    - Under full-reference policies (C20/EF), ``dynamic_voltages`` provides the 95th-percentile
      excursion scale a_j (Eq. 2).
    - Under the 3-s neutral-only policy (C3), ``b_j`` is retained from the session 3-s neutral hold
      and ``a_j`` is replaced by ``max(min_scale_v, train_strain_std)`` estimated strictly on the
      training-split windows (donor pretraining windows or target source-session windows).

    Args:
        rest_voltages: Array of shape (T_rest, C) from the initial 3-s neutral hold.
        dynamic_voltages: Optional array of shape (T_dyn, C) from dynamic reference gestures.
        train_strain_std: Optional per-channel training-split strain SD (shape (C,)) for C3 scaling.
        min_scale_v: Lower floor in volts to prevent division by zero.
    """
    baseline = np.mean(rest_voltages, axis=0)
    if dynamic_voltages is not None:
        scale = np.maximum(min_scale_v, np.quantile(np.abs(dynamic_voltages - baseline), 0.95, axis=0))
        return baseline, scale
    if train_strain_std is not None:
        scale = np.maximum(min_scale_v, np.asarray(train_strain_std, dtype=np.float64))
        return baseline, scale
    return baseline, None


def build_strain_features(
    voltages: np.ndarray,
    baseline: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Compute normalized strain levels z_j(t) (Eq. 3) and causal backward first differences."""
    z = (voltages - baseline) / scale
    dz = np.zeros_like(z)
    dz[1:] = z[1:] - z[:-1]
    return np.concatenate([z, dz], axis=-1)


def build_c3_strain_features(
    voltages: np.ndarray,
    rest_voltages: np.ndarray,
    train_strain_std: np.ndarray,
    min_scale_v: float = 1e-3,
) -> np.ndarray:
    """3-s neutral-referenced strain policy (C3): subtract session baseline b_j, divide by
    training-split strain SD (floored at min_scale_v), and append causal backward first differences.
    """
    baseline, scale = compute_strain_reference(
        rest_voltages=rest_voltages,
        dynamic_voltages=None,
        train_strain_std=train_strain_std,
        min_scale_v=min_scale_v,
    )
    assert scale is not None
    return build_strain_features(voltages, baseline, scale)


def neutral_calibrate_imu(
    acc: np.ndarray,
    gyro: np.ndarray,
    rest_acc: np.ndarray,
    rest_gyro: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal 3-s neutral-rest IMU re-centering and gyroscope bias subtraction (Eq. 4)."""
    acc_mean = np.mean(rest_acc, axis=0)
    gyro_bias = np.mean(rest_gyro, axis=0)
    return acc - acc_mean, gyro - gyro_bias


def minimal_rodrigues_rotation(source_vec: np.ndarray, target_vec: np.ndarray) -> np.ndarray:
    """Compute minimal 3D rotation matrix R in SO(3) mapping unit vector source_vec to target_vec."""
    u = source_vec / np.linalg.norm(source_vec)
    v = target_vec / np.linalg.norm(target_vec)
    cross = np.cross(u, v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    sin_norm = float(np.linalg.norm(cross))
    if sin_norm < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree rotation around an arbitrary orthogonal axis
        axis = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - np.dot(axis, u) * u
        axis = axis / np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    k = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - dot) / (sin_norm ** 2))


def gravity_aligned_recentered_imu(
    acc: np.ndarray,
    gyro: np.ndarray,
    rest_acc: np.ndarray,
    rest_gyro: np.ndarray,
    train_gravity_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """3D Rodrigues gravity alignment followed by rotated resting-mean removal (Eq. 5)."""
    acc_mean = np.mean(rest_acc, axis=0)
    gyro_bias = np.mean(rest_gyro, axis=0)
    rot = minimal_rodrigues_rotation(acc_mean, train_gravity_ref)
    acc_cal = (acc - acc_mean) @ rot.T
    gyro_cal = (gyro - gyro_bias) @ rot.T
    return acc_cal, gyro_cal


def detect_quiet_samples(
    acc: np.ndarray,
    gyro: np.ndarray,
    window_samples: int = 30,
    gyro_thresh_dps: float = 5.0,
    acc_sd_thresh_g: float = 0.020,
) -> np.ndarray:
    """Label-free low-motion IMU gate for periodic offline baseline re-centering.

    Causal invocation boundary: at scheduled update time t (e.g., every K trials or every 90 s),
    this function is applied strictly to the completed historical lookback buffer ending at t
    (e.g., the five prior trials or preceding 15 s). Samples flagged within that past buffer are
    averaged to update the baseline, which takes effect only on subsequent trials (> t); if no
    window passes the gate, the previous baseline is retained (fallback).
    """
    n = len(acc)
    mask = np.zeros(n, dtype=bool)
    if n < window_samples:
        return mask
    gyro_norm = np.linalg.norm(gyro, axis=1)
    for start in range(0, n - window_samples + 1):
        end = start + window_samples
        if np.mean(gyro_norm[start:end]) < gyro_thresh_dps and np.mean(np.std(acc[start:end], axis=0)) < acc_sd_thresh_g:
            mask[start:end] = True
    return mask
