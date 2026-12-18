#!/usr/bin/env python3
"""
Convert raw logger CSV into a fixed-rate identification CSV.

The raw logger stores synchronized snapshots plus metadata. This exporter:

- resamples onto a fixed master clock
- applies field-specific interpolation rules
- recomputes derived quantities for identification
- writes an identification-ready CSV
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml


STRING_FIELDS = {
    "frame_id",
    "exp_id",
    "segment_id",
    "event_code",
    "flight_mode",
    "corridor_id",
    "wind_level",
    "aircon_state",
    "fan_state",
    "door_state",
    "speed_level",
    "trajectory_type",
    "battery_level",
    "comment",
}


RAW_FIELDS: List[str] = [
    "t",
    "frame_id",
    "exp_id",
    "segment_id",
    "event_code",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "roll",
    "pitch",
    "yaw",
    "qx",
    "qy",
    "qz",
    "qw",
    "wx",
    "wy",
    "wz",
    "ax_imu",
    "ay_imu",
    "az_imu",
    "gx_imu",
    "gy_imu",
    "gz_imu",
    "ax_meas",
    "ay_meas",
    "az_meas",
    "alpha_x_meas",
    "x_ref",
    "y_ref",
    "z_ref",
    "vx_ref",
    "vy_ref",
    "vz_ref",
    "yaw_ref",
    "ax_nom",
    "ay_nom",
    "az_nom",
    "alpha_x_nom",
    "thrust_cmd",
    "roll_cmd",
    "pitch_cmd",
    "yaw_cmd",
    "wx_cmd",
    "wy_cmd",
    "wz_cmd",
    "motor_1",
    "motor_2",
    "motor_3",
    "motor_4",
    "battery_v",
    "battery_i",
    "d_L_center",
    "d_R_center",
    "g_L",
    "g_R",
    "d_min",
    "flight_mode",
    "corridor_id",
    "wind_level",
    "aircon_state",
    "fan_state",
    "door_state",
    "speed_level",
    "trajectory_type",
    "battery_level",
    "comment",
]


OUTPUT_FIELDS: List[str] = list(RAW_FIELDS) + ["g_min", "xi_L", "xi_R"]


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def detect_meta_path(csv_path: Path) -> Optional[Path]:
    if csv_path.name.endswith(".raw.csv"):
        candidate = csv_path.parent.parent / "meta" / csv_path.name.replace(".raw.csv", ".yaml")
    else:
        candidate = csv_path.with_suffix(".yaml")
    return candidate if candidate.exists() else None


def read_raw_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row: Dict[str, Any] = {}
            for field in RAW_FIELDS:
                value = raw_row.get(field, "")
                if field in STRING_FIELDS:
                    row[field] = str(value).strip()
                else:
                    row[field] = to_float(value)
            rows.append(row)
    return rows


def normalize_angle(angle: float) -> float:
    if math.isnan(angle):
        return angle
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def unwrap_angles(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    return np.unwrap(values)


def quaternion_to_euler(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, normalize_angle(yaw)


def quaternion_to_rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def body_to_world_acceleration(
    quat: Sequence[float],
    accel_body: Sequence[float],
    imu_accel_mode: str,
    gravity_mps2: float,
) -> np.ndarray:
    qx, qy, qz, qw = [float(v) for v in quat]
    rot = quaternion_to_rotation_matrix(qx, qy, qz, qw)
    accel_world = rot @ np.asarray(accel_body, dtype=np.float64)
    if imu_accel_mode == "specific_force":
        accel_world[2] -= gravity_mps2
    return accel_world


def build_time_grid(raw_times: np.ndarray, target_rate_hz: float) -> np.ndarray:
    if raw_times.size == 0:
        return np.zeros(0, dtype=np.float64)
    dt = 1.0 / max(target_rate_hz, 1e-6)
    t0 = float(raw_times[0])
    t1 = float(raw_times[-1])
    count = max(1, int(math.floor((t1 - t0) / dt)) + 1)
    return t0 + np.arange(count, dtype=np.float64) * dt


def nearest_hold_numeric(
    source_t: np.ndarray,
    source_v: np.ndarray,
    target_t: np.ndarray,
    max_gap_sec: float,
) -> np.ndarray:
    out = np.full(target_t.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(source_v)
    if not np.any(valid):
        return out
    src_t = source_t[valid]
    src_v = source_v[valid]
    idx = np.searchsorted(src_t, target_t, side="right") - 1
    good = idx >= 0
    out[good] = src_v[idx[good]]
    age = np.full(target_t.shape, np.inf, dtype=np.float64)
    age[good] = target_t[good] - src_t[idx[good]]
    out[age > max_gap_sec] = np.nan
    return out


def nearest_hold_string(
    source_t: np.ndarray,
    source_v: Sequence[str],
    target_t: np.ndarray,
    max_gap_sec: float,
) -> List[str]:
    out = ["" for _ in range(len(target_t))]
    valid_idx = [idx for idx, value in enumerate(source_v) if str(value).strip()]
    if not valid_idx:
        return out
    src_t = source_t[valid_idx]
    src_v = [str(source_v[idx]).strip() for idx in valid_idx]
    insert_idx = np.searchsorted(src_t, target_t, side="right") - 1
    for row_idx, src_idx in enumerate(insert_idx):
        if src_idx < 0:
            continue
        age = float(target_t[row_idx] - src_t[src_idx])
        if age <= max_gap_sec:
            out[row_idx] = src_v[src_idx]
    return out


def linear_interp_with_gaps(
    source_t: np.ndarray,
    source_v: np.ndarray,
    target_t: np.ndarray,
    max_gap_sec: float,
    angular: bool = False,
) -> np.ndarray:
    out = np.full(target_t.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(source_v)
    if np.count_nonzero(valid) < 2:
        return nearest_hold_numeric(source_t, source_v, target_t, max_gap_sec)

    src_t = source_t[valid]
    src_v = source_v[valid]
    if angular:
        src_v = unwrap_angles(src_v)

    interp = np.interp(target_t, src_t, src_v)
    left_idx = np.searchsorted(src_t, target_t, side="right") - 1
    right_idx = left_idx + 1
    good = (left_idx >= 0) & (right_idx < len(src_t))
    if np.any(good):
        gap = src_t[right_idx[good]] - src_t[left_idx[good]]
        interp_good = interp[good]
        interp_good[gap > max_gap_sec] = np.nan
        out[good] = interp_good
    if angular:
        out = np.vectorize(normalize_angle)(out)
    return out


def window_average(
    source_t: np.ndarray,
    source_v: np.ndarray,
    target_t: np.ndarray,
    window_sec: float,
    max_gap_sec: float,
) -> np.ndarray:
    out = np.full(target_t.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(source_v)
    if not np.any(valid):
        return out

    src_t = source_t[valid]
    src_v = source_v[valid]
    half = 0.5 * window_sec
    for idx, center in enumerate(target_t):
        left = np.searchsorted(src_t, center - half, side="left")
        right = np.searchsorted(src_t, center + half, side="right")
        if right > left:
            out[idx] = float(np.mean(src_v[left:right]))
        else:
            nearest = np.searchsorted(src_t, center, side="left")
            candidates = []
            if 0 <= nearest < len(src_t):
                candidates.append(nearest)
            if nearest - 1 >= 0:
                candidates.append(nearest - 1)
            if not candidates:
                continue
            best = min(candidates, key=lambda j: abs(src_t[j] - center))
            if abs(src_t[best] - center) <= max_gap_sec:
                out[idx] = src_v[best]
    return out


def safe_min(values: Iterable[float]) -> float:
    valid = [float(v) for v in values if np.isfinite(v)]
    if not valid:
        return float("nan")
    return min(valid)


def derive_columns(
    data: Dict[str, np.ndarray],
    meta: Dict[str, Any],
) -> None:
    geometry = meta.get("geometry", {})
    imu_cfg = meta.get("imu_processing", {})
    rotor_radius_m = float(geometry.get("rotor_radius_m", 0.05))
    clearance_offset_m = float(
        geometry.get("clearance_offset_m", geometry.get("arm_length_m", 0.15) + geometry.get("rotor_radius_m", 0.05))
    )
    gravity_mps2 = float(imu_cfg.get("gravity_mps2", 9.81))
    imu_accel_mode = str(imu_cfg.get("imu_accel_mode", "specific_force")).strip().lower()

    if all(name in data for name in ("d_L_center", "d_R_center")):
        data["g_L"] = np.where(np.isfinite(data["d_L_center"]), data["d_L_center"] - clearance_offset_m, np.nan)
        data["g_R"] = np.where(np.isfinite(data["d_R_center"]), data["d_R_center"] - clearance_offset_m, np.nan)
        data["d_min"] = np.fmin(data["d_L_center"], data["d_R_center"])
        data["g_min"] = np.fmin(data["g_L"], data["g_R"])
        if rotor_radius_m > 1e-6:
            data["xi_L"] = data["g_L"] / rotor_radius_m
            data["xi_R"] = data["g_R"] / rotor_radius_m
        else:
            data["xi_L"] = np.full_like(data["g_L"], np.nan)
            data["xi_R"] = np.full_like(data["g_R"], np.nan)

    if all(name in data for name in ("qx", "qy", "qz", "qw")):
        q_stack = np.vstack([data["qx"], data["qy"], data["qz"], data["qw"]]).T
        q_norm = np.linalg.norm(q_stack, axis=1)
        valid_q = q_norm > 1e-8
        q_stack[valid_q] = q_stack[valid_q] / q_norm[valid_q, None]
        data["qx"] = q_stack[:, 0]
        data["qy"] = q_stack[:, 1]
        data["qz"] = q_stack[:, 2]
        data["qw"] = q_stack[:, 3]

        roll = np.full(len(q_stack), np.nan, dtype=np.float64)
        pitch = np.full(len(q_stack), np.nan, dtype=np.float64)
        yaw = np.full(len(q_stack), np.nan, dtype=np.float64)
        for idx, quat in enumerate(q_stack):
            if not valid_q[idx]:
                continue
            roll[idx], pitch[idx], yaw[idx] = quaternion_to_euler(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        data["roll"] = roll
        data["pitch"] = pitch
        data["yaw"] = yaw

        if all(name in data for name in ("ax_imu", "ay_imu", "az_imu")):
            ax = np.full(len(q_stack), np.nan, dtype=np.float64)
            ay = np.full(len(q_stack), np.nan, dtype=np.float64)
            az = np.full(len(q_stack), np.nan, dtype=np.float64)
            for idx, quat in enumerate(q_stack):
                if not valid_q[idx]:
                    continue
                accel_body = np.array([data["ax_imu"][idx], data["ay_imu"][idx], data["az_imu"][idx]], dtype=np.float64)
                if not np.isfinite(accel_body).all():
                    continue
                accel_world = body_to_world_acceleration(quat, accel_body, imu_accel_mode, gravity_mps2)
                ax[idx], ay[idx], az[idx] = accel_world
            data["ax_meas"] = ax
            data["ay_meas"] = ay
            data["az_meas"] = az

    source = None
    for name in ("gx_imu", "wx"):
        if name in data and np.isfinite(data[name]).any():
            source = data[name]
            break
    if source is not None and "t" in data and len(data["t"]) > 1:
        alpha = np.full_like(source, np.nan)
        valid = np.isfinite(source) & np.isfinite(data["t"])
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size >= 2:
            alpha_valid = np.gradient(source[valid_idx], data["t"][valid_idx])
            alpha[valid_idx] = alpha_valid
        data["alpha_x_meas"] = alpha


def resample_rows(
    rows: List[Dict[str, Any]],
    meta: Dict[str, Any],
    target_rate_hz: float,
    max_gap_sec: float,
) -> Dict[str, Any]:
    raw_times = np.asarray([float(row["t"]) for row in rows if np.isfinite(row["t"])], dtype=np.float64)
    if raw_times.size == 0:
        raise ValueError("Raw CSV contains no valid timestamps.")
    target_times = build_time_grid(raw_times, target_rate_hz)

    export_cfg = meta.get("export", {})
    linear_fields = set(export_cfg.get("linear_fields", []))
    nearest_fields = set(export_cfg.get("nearest_fields", []))
    window_average_fields = set(export_cfg.get("window_average_fields", []))

    source_t = np.asarray([float(row["t"]) for row in rows], dtype=np.float64)
    output: Dict[str, Any] = {"t": target_times}

    for field in RAW_FIELDS:
        if field == "t":
            continue

        if field in STRING_FIELDS:
            source_values = [str(row.get(field, "")).strip() for row in rows]
            output[field] = nearest_hold_string(source_t, source_values, target_times, max_gap_sec)
            continue

        source_values = np.asarray([to_float(row.get(field, float("nan"))) for row in rows], dtype=np.float64)
        if field in window_average_fields:
            output[field] = window_average(
                source_t,
                source_values,
                target_times,
                window_sec=1.0 / max(target_rate_hz, 1e-6),
                max_gap_sec=max_gap_sec,
            )
        elif field in linear_fields:
            output[field] = linear_interp_with_gaps(
                source_t,
                source_values,
                target_times,
                max_gap_sec=max_gap_sec,
                angular=(field in {"yaw", "yaw_ref"}),
            )
        elif field in nearest_fields:
            output[field] = nearest_hold_numeric(source_t, source_values, target_times, max_gap_sec)
        else:
            output[field] = nearest_hold_numeric(source_t, source_values, target_times, max_gap_sec)

    derive_columns(output, meta)
    return output


def write_output_csv(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row_count = len(data["t"])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for idx in range(row_count):
            row: Dict[str, Any] = {}
            for field in OUTPUT_FIELDS:
                value = data.get(field, "")
                if field in STRING_FIELDS:
                    if isinstance(value, list):
                        row[field] = value[idx]
                    else:
                        row[field] = ""
                else:
                    if isinstance(value, np.ndarray):
                        row[field] = value[idx]
                    else:
                        row[field] = float("nan")
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export raw logger CSV to fixed-rate identification CSV.")
    parser.add_argument("--raw-csv", required=True, help="Path to *.raw.csv produced by state_logger_node.py.")
    parser.add_argument("--meta", default=None, help="Optional metadata YAML path. Auto-detected if omitted.")
    parser.add_argument("--out", default=None, help="Output CSV path. Defaults to <raw>.id.csv")
    parser.add_argument("--target-rate-hz", type=float, default=None, help="Override export.target_rate_hz")
    parser.add_argument("--max-gap-sec", type=float, default=None, help="Override export.max_gap_sec")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_csv_path = Path(args.raw_csv).expanduser().resolve()
    if not raw_csv_path.exists():
        raise FileNotFoundError(raw_csv_path)

    meta_path = Path(args.meta).expanduser().resolve() if args.meta else detect_meta_path(raw_csv_path)
    meta = load_yaml(meta_path) if meta_path and meta_path.exists() else {}

    export_cfg = meta.get("export", {})
    if not isinstance(export_cfg, dict):
        export_cfg = {}

    target_rate_hz = float(args.target_rate_hz or export_cfg.get("target_rate_hz", 100.0))
    max_gap_sec = float(args.max_gap_sec or export_cfg.get("max_gap_sec", 0.20))

    rows = read_raw_csv(raw_csv_path)
    data = resample_rows(rows, meta, target_rate_hz=target_rate_hz, max_gap_sec=max_gap_sec)

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    elif raw_csv_path.name.endswith(".raw.csv"):
        out_path = raw_csv_path.with_name(raw_csv_path.name.replace(".raw.csv", ".id.csv"))
    else:
        out_path = raw_csv_path.with_name(raw_csv_path.stem + ".id.csv")

    write_output_csv(out_path, data)
    print(f"[export_identification_csv] wrote {out_path}")
    print(f"[export_identification_csv] target_rate_hz={target_rate_hz:.3f} max_gap_sec={max_gap_sec:.3f}")
    if meta_path and meta_path.exists():
        print(f"[export_identification_csv] metadata={meta_path}")


if __name__ == "__main__":
    main()
