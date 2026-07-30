#!/usr/bin/env python3
"""
ROS1 logger for real-to-sim data collection.

This node is designed for identification-oriented logging rather than only
control-side debugging. It records:

- synchronized CSV snapshots on a fixed logging clock
- rosbag for raw replay
- metadata YAML describing topics, geometry, and export rules

The resulting raw CSV is intended to be post-processed by
`export_identification_csv.py` into a fixed-rate identification dataset.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import math
import numbers
import signal
import subprocess
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

try:
    import roslib.message as roslib_message
    import rospy
    import rostopic
except Exception:  # pragma: no cover - depends on local ROS environment
    roslib_message = None
    rospy = None
    rostopic = None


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


CSV_FIELDS: List[str] = [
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


def is_scalar(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def to_float(value: Any, default: float = float("nan")) -> float:
    if is_scalar(value):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def safe_min(values: Iterable[Any]) -> float:
    valid = [to_float(v) for v in values if has_value(v)]
    valid = [v for v in valid if not math.isnan(v)]
    if not valid:
        return float("nan")
    return min(valid)


def sanitize_token(value: str) -> str:
    value = str(value).strip()
    if not value:
        return ""
    kept = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_"):
            kept.append(ch)
        else:
            kept.append("_")
    collapsed = "".join(kept).strip("_")
    while "__" in collapsed:
        collapsed = collapsed.replace("__", "_")
    return collapsed


def get_attr_path(obj: Any, path: str) -> Any:
    current = obj
    for name in path.split("."):
        if current is None or not hasattr(current, name):
            return None
        current = getattr(current, name)
    return current


def extract_scalar(obj: Any, paths: Sequence[str]) -> Optional[float]:
    for path in paths:
        value = get_attr_path(obj, path)
        if value is None:
            continue
        if is_scalar(value):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                continue
    return None


def extract_string(obj: Any, paths: Sequence[str]) -> Optional[str]:
    for path in paths:
        value = get_attr_path(obj, path)
        if value is None:
            continue
        if isinstance(value, str):
            return value
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore")
        if isinstance(value, (bool, int, float)):
            return str(value)
    return None


def extract_vector3(obj: Any) -> Tuple[float, float, float]:
    if obj is None:
        return float("nan"), float("nan"), float("nan")
    return (
        to_float(getattr(obj, "x", float("nan"))),
        to_float(getattr(obj, "y", float("nan"))),
        to_float(getattr(obj, "z", float("nan"))),
    )


def normalize_angle(angle: float) -> float:
    if math.isnan(angle):
        return angle
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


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
    return roll, pitch, yaw


def quaternion_to_rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> List[List[float]]:
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def rotate_body_to_world(
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    vec_body: Sequence[float],
) -> Tuple[float, float, float]:
    rot = quaternion_to_rotation_matrix(qx, qy, qz, qw)
    vx, vy, vz = [to_float(v) for v in vec_body]
    return (
        rot[0][0] * vx + rot[0][1] * vy + rot[0][2] * vz,
        rot[1][0] * vx + rot[1][1] * vy + rot[1][2] * vz,
        rot[2][0] * vx + rot[2][1] * vy + rot[2][2] * vz,
    )


def parse_orientation(orientation: Any) -> Dict[str, Any]:
    if orientation is None:
        return {}

    qx = to_float(getattr(orientation, "x", float("nan")))
    qy = to_float(getattr(orientation, "y", float("nan")))
    qz = to_float(getattr(orientation, "z", float("nan")))
    qw = to_float(getattr(orientation, "w", float("nan")))
    if any(math.isnan(value) for value in (qx, qy, qz, qw)):
        return {}

    roll, pitch, yaw = quaternion_to_euler(qx, qy, qz, qw)
    return {
        "qx": qx,
        "qy": qy,
        "qz": qz,
        "qw": qw,
        "roll": roll,
        "pitch": pitch,
        "yaw": normalize_angle(yaw),
    }


def structured_text_to_mapping(text: str) -> Dict[str, Any]:
    stripped = str(text).strip()
    if not stripped:
        return {}

    try:
        parsed = yaml.safe_load(stripped)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        return dict(parsed)

    result: Dict[str, Any] = {}
    if "," in stripped or "=" in stripped or ":" in stripped:
        tokens = [part.strip() for part in stripped.replace("\n", ",").split(",") if part.strip()]
        for token in tokens:
            if "=" in token:
                key, value = token.split("=", 1)
            elif ":" in token:
                key, value = token.split(":", 1)
            else:
                continue
            result[key.strip()] = value.strip()
        if result:
            return result

    return {"event_code": stripped}


def extract_header_info(msg: Any) -> Dict[str, Any]:
    header = getattr(msg, "header", None)
    frame_id = getattr(header, "frame_id", None)
    return {"frame_id": str(frame_id)} if frame_id else {}


def extract_pose_parts(msg: Any) -> Tuple[Optional[Any], Dict[str, Any]]:
    pose_obj = None
    info = extract_header_info(msg)
    if hasattr(msg, "pose"):
        pose_obj = getattr(msg, "pose")
        if hasattr(pose_obj, "pose"):
            pose_obj = pose_obj.pose
    elif hasattr(msg, "position") and hasattr(msg, "orientation"):
        pose_obj = msg
    elif hasattr(msg, "poses") and getattr(msg, "poses"):
        last_pose = getattr(msg, "poses")[-1]
        info = extract_header_info(last_pose) or info
        pose_obj = getattr(last_pose, "pose", None)
    return pose_obj, info


def extract_twist_parts(msg: Any) -> Tuple[Optional[Any], Dict[str, Any]]:
    twist_obj = None
    info = extract_header_info(msg)
    if hasattr(msg, "twist"):
        twist_obj = getattr(msg, "twist")
        if hasattr(twist_obj, "twist"):
            twist_obj = twist_obj.twist
    elif hasattr(msg, "linear") and hasattr(msg, "angular"):
        twist_obj = msg
    return twist_obj, info


def extract_header_stamp(msg: Any) -> Optional[float]:
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    try:
        return float(stamp.to_sec())
    except AttributeError:
        return None


def parse_pose(msg: Any) -> Dict[str, Any]:
    pose_obj, info = extract_pose_parts(msg)
    if pose_obj is None:
        return {}

    position = getattr(pose_obj, "position", None)
    orientation = getattr(pose_obj, "orientation", None)
    if position is None or orientation is None:
        return {}

    values = {
        "x": to_float(getattr(position, "x", float("nan"))),
        "y": to_float(getattr(position, "y", float("nan"))),
        "z": to_float(getattr(position, "z", float("nan"))),
    }
    values.update(parse_orientation(orientation))
    values.update(info)
    return values


def parse_velocity(msg: Any) -> Dict[str, Any]:
    twist_obj, _ = extract_twist_parts(msg)
    if twist_obj is None:
        if hasattr(msg, "velocity") and hasattr(msg, "body_rate"):
            vx, vy, vz = extract_vector3(getattr(msg, "velocity"))
            wx, wy, wz = extract_vector3(getattr(msg, "body_rate"))
            return {"vx": vx, "vy": vy, "vz": vz, "wx": wx, "wy": wy, "wz": wz}
        return {}

    linear = getattr(twist_obj, "linear", None)
    angular = getattr(twist_obj, "angular", None)
    vx, vy, vz = extract_vector3(linear)
    wx, wy, wz = extract_vector3(angular)
    return {"vx": vx, "vy": vy, "vz": vz, "wx": wx, "wy": wy, "wz": wz}


def parse_imu(msg: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    if hasattr(msg, "orientation"):
        values.update(parse_orientation(getattr(msg, "orientation")))
    values.update(extract_header_info(msg))

    angular_velocity = getattr(msg, "angular_velocity", None)
    linear_acc = getattr(msg, "linear_acceleration", None)
    gx, gy, gz = extract_vector3(angular_velocity)
    ax, ay, az = extract_vector3(linear_acc)
    values.update(
        {
            "gx_imu": gx,
            "gy_imu": gy,
            "gz_imu": gz,
            "wx": gx,
            "wy": gy,
            "wz": gz,
            "ax_imu": ax,
            "ay_imu": ay,
            "az_imu": az,
        }
    )
    return values


def parse_reference(msg: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}

    pose_values = parse_pose(msg)
    if pose_values:
        values["x_ref"] = pose_values.get("x")
        values["y_ref"] = pose_values.get("y")
        values["z_ref"] = pose_values.get("z")
        values["yaw_ref"] = pose_values.get("yaw")

    vel_values = parse_velocity(msg)
    if vel_values:
        values["vx_ref"] = vel_values.get("vx")
        values["vy_ref"] = vel_values.get("vy")
        values["vz_ref"] = vel_values.get("vz")

    if not values:
        values["x_ref"] = extract_scalar(msg, ["x_ref", "ref_pos.x", "position_ref.x", "position.x", "goal_pos.x"])
        values["y_ref"] = extract_scalar(msg, ["y_ref", "ref_pos.y", "position_ref.y", "position.y", "goal_pos.y"])
        values["z_ref"] = extract_scalar(msg, ["z_ref", "ref_pos.z", "position_ref.z", "position.z", "goal_pos.z"])
        values["vx_ref"] = extract_scalar(msg, ["vx_ref", "ref_vel.x", "velocity_ref.x", "velocity.x"])
        values["vy_ref"] = extract_scalar(msg, ["vy_ref", "ref_vel.y", "velocity_ref.y", "velocity.y"])
        values["vz_ref"] = extract_scalar(msg, ["vz_ref", "ref_vel.z", "velocity_ref.z", "velocity.z"])
        values["yaw_ref"] = extract_scalar(msg, ["yaw_ref", "target_yaw", "heading", "yaw"])
        values = {k: v for k, v in values.items() if has_value(v)}

    return values


def parse_command(msg: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}

    pose_values = parse_pose(msg)
    if pose_values:
        values["roll_cmd"] = pose_values.get("roll")
        values["pitch_cmd"] = pose_values.get("pitch")
        values["yaw_cmd"] = pose_values.get("yaw")

    twist_values = parse_velocity(msg)
    if twist_values:
        values["wx_cmd"] = twist_values.get("wx")
        values["wy_cmd"] = twist_values.get("wy")
        values["wz_cmd"] = twist_values.get("wz")

    thrust_cmd = extract_scalar(
        msg,
        [
            "thrust_cmd",
            "thrust",
            "collective_thrust",
            "normalized_thrust",
            "throttle_cmd",
            "throttle",
            "u1",
            "twist.linear.z",
            "acceleration.z",
        ],
    )
    if thrust_cmd is not None:
        values["thrust_cmd"] = thrust_cmd

    for field_name, candidates in [
        ("roll_cmd", ["roll_cmd", "roll", "attitude.roll", "desired.roll"]),
        ("pitch_cmd", ["pitch_cmd", "pitch", "attitude.pitch", "desired.pitch"]),
        ("yaw_cmd", ["yaw_cmd", "yaw", "attitude.yaw", "desired.yaw", "heading"]),
        ("wx_cmd", ["wx_cmd", "body_rate.x", "body_rates.x", "angular_velocity.x", "rates.x", "p"]),
        ("wy_cmd", ["wy_cmd", "body_rate.y", "body_rates.y", "angular_velocity.y", "rates.y", "q"]),
        ("wz_cmd", ["wz_cmd", "body_rate.z", "body_rates.z", "angular_velocity.z", "rates.z", "r"]),
    ]:
        if field_name in values and has_value(values[field_name]):
            continue
        value = extract_scalar(msg, candidates)
        if value is not None:
            values[field_name] = value

    return values


def parse_motor(msg: Any) -> Dict[str, Any]:
    candidates: Optional[Sequence[Any]] = None
    for attr_name in (
        "data",
        "angular_velocities",
        "motor_speed",
        "motor_speeds",
        "rpm",
        "rpms",
        "omega",
        "omegas",
    ):
        value = getattr(msg, attr_name, None)
        if value is not None and not isinstance(value, str):
            try:
                candidates = list(value)
                break
            except TypeError:
                continue

    if candidates is None:
        candidates = [
            extract_scalar(msg, [f"motor_{idx}", f"m{idx}", f"omega_{idx}", f"rpm_{idx}"])
            for idx in range(1, 5)
        ]

    motors = [to_float(v) for v in list(candidates)[:4]]
    while len(motors) < 4:
        motors.append(float("nan"))
    return {f"motor_{idx + 1}": motors[idx] for idx in range(4)}


def parse_distance(msg: Any, field_name: str) -> Dict[str, Any]:
    value = extract_scalar(msg, ["data", "range", "distance", "dist", "value"])
    if value is None:
        return {}
    return {field_name: value}


def parse_wall_metrics(msg: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    dist_left = extract_scalar(msg, ["dist_left", "left_distance", "d_L_center"])
    dist_right = extract_scalar(msg, ["dist_right", "right_distance", "d_R_center"])
    d_min = extract_scalar(msg, ["min_wall_distance", "d_min", "distance_min"])
    if dist_left is not None:
        values["d_L_center"] = dist_left
    if dist_right is not None:
        values["d_R_center"] = dist_right
    if d_min is not None:
        values["d_min"] = d_min
    return values


def parse_mode(msg: Any) -> Dict[str, Any]:
    mode = extract_string(msg, ["mode", "data", "current_mode"])
    if mode is None:
        return {}
    return {"flight_mode": mode}


def parse_battery(msg: Any) -> Dict[str, Any]:
    voltage = extract_scalar(msg, ["voltage", "battery_voltage", "data"])
    current = extract_scalar(msg, ["current", "battery_current"])
    battery_level = extract_string(msg, ["battery_level", "level", "soc_level"])
    values: Dict[str, Any] = {}
    if voltage is not None:
        values["battery_v"] = voltage
    if current is not None:
        values["battery_i"] = current
    if battery_level:
        values["battery_level"] = battery_level
    return values


def parse_nominal(msg: Any) -> Dict[str, Any]:
    values = {
        "ax_nom": extract_scalar(msg, ["ax_nom", "accel_nom.x", "acceleration_nominal.x", "accel_cmd.x"]),
        "ay_nom": extract_scalar(msg, ["ay_nom", "accel_nom.y", "acceleration_nominal.y", "accel_cmd.y"]),
        "az_nom": extract_scalar(msg, ["az_nom", "accel_nom.z", "acceleration_nominal.z", "accel_cmd.z"]),
        "alpha_x_nom": extract_scalar(
            msg,
            ["alpha_x_nom", "angular_accel_nom.x", "angular_acceleration_nominal.x", "alpha_nom.x"],
        ),
    }
    return {key: value for key, value in values.items() if has_value(value)}


def parse_event(msg: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    event_code = extract_string(msg, ["event_code", "code", "event", "name"])
    segment_id = extract_string(msg, ["segment_id", "segment", "segment_name"])
    comment = extract_string(msg, ["comment", "note", "description"])
    if event_code:
        values["event_code"] = event_code
    if segment_id:
        values["segment_id"] = segment_id
    if comment:
        values["comment"] = comment

    text = extract_string(msg, ["data"])
    if text:
        parsed = structured_text_to_mapping(text)
        for src_key, dst_key in [
            ("event_code", "event_code"),
            ("code", "event_code"),
            ("segment_id", "segment_id"),
            ("segment", "segment_id"),
            ("comment", "comment"),
            ("note", "comment"),
        ]:
            if src_key in parsed and parsed[src_key] not in (None, ""):
                values[dst_key] = str(parsed[src_key])
        if "event_code" not in values and len(parsed) == 1 and "event_code" in parsed:
            values["event_code"] = str(parsed["event_code"])
    return values


def parse_environment(msg: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    direct_mapping = [
        ("wind_level", ["wind_level", "wind"]),
        ("aircon_state", ["aircon_state", "aircon"]),
        ("fan_state", ["fan_state", "fan"]),
        ("door_state", ["door_state", "door"]),
        ("speed_level", ["speed_level", "speed_tag"]),
        ("trajectory_type", ["trajectory_type", "trajectory"]),
        ("battery_level", ["battery_level", "battery_tag"]),
        ("segment_id", ["segment_id", "segment"]),
        ("corridor_id", ["corridor_id", "corridor"]),
        ("comment", ["comment", "note"]),
    ]
    for field_name, paths in direct_mapping:
        value = extract_string(msg, paths)
        if value:
            values[field_name] = value

    text = extract_string(msg, ["data"])
    if text:
        parsed = structured_text_to_mapping(text)
        for field_name, aliases in direct_mapping:
            for alias in aliases:
                if alias in parsed and parsed[alias] not in (None, ""):
                    values[field_name] = str(parsed[alias])
                    break
    return values


def build_scan_wall_parser(scan_cfg: Dict[str, Any]) -> Callable[[Any], Dict[str, Any]]:
    distance_min_m = float(scan_cfg.get("distance_min_m", 0.05))
    distance_max_m = float(scan_cfg.get("distance_max_m", 10.0))
    left_sector_deg = scan_cfg.get("left_sector_deg", [45.0, 135.0])
    right_sector_deg = scan_cfg.get("right_sector_deg", [-135.0, -45.0])
    smoothing_alpha = float(scan_cfg.get("smoothing_alpha", 0.4))
    reduction = str(scan_cfg.get("reduction", "percentile")).strip().lower()
    percentile = float(scan_cfg.get("percentile", 10.0))

    left_min_rad = math.radians(float(left_sector_deg[0]))
    left_max_rad = math.radians(float(left_sector_deg[1]))
    right_min_rad = math.radians(float(right_sector_deg[0]))
    right_max_rad = math.radians(float(right_sector_deg[1]))
    percentile = min(max(percentile, 0.0), 100.0)
    state: Dict[str, Optional[Dict[str, Any]]] = {"last": None}

    def reduce_side(values: np.ndarray) -> Optional[float]:
        if values.size == 0:
            return None
        if reduction == "min":
            return float(np.min(values))
        return float(np.percentile(values, percentile))

    def parser(msg: Any) -> Dict[str, Any]:
        ranges = np.asarray(getattr(msg, "ranges", []), dtype=np.float32)
        if ranges.size == 0:
            return dict(state["last"]) if state["last"] else {}

        angle_min = to_float(getattr(msg, "angle_min", float("nan")))
        angle_increment = to_float(getattr(msg, "angle_increment", float("nan")))
        if not np.isfinite(angle_min) or not np.isfinite(angle_increment) or abs(angle_increment) < 1e-12:
            return dict(state["last"]) if state["last"] else {}

        range_min_msg = to_float(getattr(msg, "range_min", float("nan")))
        range_max_msg = to_float(getattr(msg, "range_max", float("nan")))
        effective_min = max(distance_min_m, range_min_msg) if np.isfinite(range_min_msg) else distance_min_m
        effective_max = min(distance_max_m, range_max_msg) if np.isfinite(range_max_msg) else distance_max_m

        angles = angle_min + np.arange(ranges.size, dtype=np.float32) * angle_increment
        valid = np.isfinite(ranges) & (ranges >= effective_min) & (ranges <= effective_max)
        if not np.any(valid):
            return dict(state["last"]) if state["last"] else {}

        clipped = np.clip(ranges[valid], effective_min, effective_max)
        valid_angles = angles[valid]
        left_mask = (valid_angles >= left_min_rad) & (valid_angles <= left_max_rad)
        right_mask = (valid_angles >= right_min_rad) & (valid_angles <= right_max_rad)

        dist_left = reduce_side(clipped[left_mask])
        dist_right = reduce_side(clipped[right_mask])
        last = state["last"]

        if dist_left is None:
            dist_left = to_float(last["d_L_center"]) if last and has_value(last.get("d_L_center")) else float("nan")
        if dist_right is None:
            dist_right = to_float(last["d_R_center"]) if last and has_value(last.get("d_R_center")) else float("nan")
        if not np.isfinite(dist_left) and not np.isfinite(dist_right):
            return dict(last) if last else {}

        values: Dict[str, Any] = extract_header_info(msg)
        values.update({"d_L_center": dist_left, "d_R_center": dist_right})

        if last is not None:
            alpha = min(max(smoothing_alpha, 0.0), 1.0)
            for key in ("d_L_center", "d_R_center"):
                if has_value(values.get(key)) and has_value(last.get(key)):
                    values[key] = alpha * to_float(values[key]) + (1.0 - alpha) * to_float(last[key])

        state["last"] = dict(values)
        return values

    return parser


TOPIC_SPECS: List[Tuple[str, Optional[Callable[[Any], Dict[str, Any]]], bool]] = [
    ("pose", parse_pose, False),
    ("vel", parse_velocity, False),
    ("imu", parse_imu, True),
    ("ref", parse_reference, False),
    ("cmd", parse_command, False),
    ("motor", parse_motor, False),
    ("scan", None, False),
    ("wall_metrics", parse_wall_metrics, False),
    ("left_wall", lambda msg: parse_distance(msg, "d_L_center"), False),
    ("right_wall", lambda msg: parse_distance(msg, "d_R_center"), False),
    ("mode", parse_mode, False),
    ("battery", parse_battery, False),
    ("nominal", parse_nominal, False),
    ("event", parse_event, False),
    ("environment", parse_environment, False),
]


@dataclass
class TopicCache:
    key: str
    topic_name: str
    parser: Callable[[Any], Dict[str, Any]]
    required: bool = False
    msg_type: Optional[str] = None
    subscriber: Any = None
    last_stamp: float = float("nan")
    last_wall_time: float = float("nan")
    last_values: Dict[str, Any] = field(default_factory=dict)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def resolve_message_class(topic_name: str, configured_type: Optional[str], wait_timeout: float) -> Optional[type]:
    if roslib_message is None or rostopic is None or rospy is None:
        raise RuntimeError("ROS1 Python packages are not available. Please source your ROS environment first.")

    if configured_type:
        msg_class = roslib_message.get_message_class(configured_type)
        if msg_class is None:
            raise ValueError(f"Could not resolve configured message type {configured_type} for {topic_name}")
        return msg_class

    deadline = rospy.Time.now().to_sec() + max(wait_timeout, 0.0)
    while not rospy.is_shutdown():
        msg_class, _, _ = rostopic.get_topic_class(topic_name, blocking=False)
        if msg_class is not None:
            return msg_class
        if wait_timeout <= 0.0:
            break
        if rospy.Time.now().to_sec() >= deadline:
            break
        rospy.sleep(0.2)
    return None


class StateLoggerNode:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = dict(config)
        self.node_name = str(self.config.get("node_name", "state_logger_node"))
        self.output_root = Path(self.config.get("output_root", "logs")).expanduser().resolve()
        self.log_rate_hz = float(self.config.get("log_rate_hz", 100.0))
        self.clock_source = str(self.config.get("clock_source", "imu")).strip().lower()
        self.wait_topic_timeout = float(self.config.get("wait_topic_timeout_sec", 5.0))
        self.stale_warn_threshold = float(self.config.get("stale_warn_threshold_sec", 0.5))
        self.save_csv = bool(self.config.get("save_csv", True))
        self.save_rosbag = bool(self.config.get("save_rosbag", True))
        self.rosbag_extra_args = list(self.config.get("rosbag_extra_args", []))

        self.gravity_mps2 = float(self.config.get("gravity_mps2", 9.81))
        self.imu_accel_mode = str(self.config.get("imu_accel_mode", "specific_force")).strip().lower()
        self.arm_length_m = float(self.config.get("arm_length_m", 0.15))
        self.rotor_radius_m = float(self.config.get("rotor_radius_m", 0.05))
        clearance_offset = self.config.get("clearance_offset_m", None)
        self.clearance_offset_m = (
            float(clearance_offset) if clearance_offset is not None else (self.arm_length_m + self.rotor_radius_m)
        )
        self.alpha_source = str(self.config.get("alpha_source", "gx_imu")).strip()
        self.scan_cfg = {
            "distance_min_m": float(self.config.get("scan_distance_min_m", 0.05)),
            "distance_max_m": float(self.config.get("scan_distance_max_m", 10.0)),
            "left_sector_deg": list(self.config.get("scan_left_sector_deg", [45.0, 135.0])),
            "right_sector_deg": list(self.config.get("scan_right_sector_deg", [-135.0, -45.0])),
            "smoothing_alpha": float(self.config.get("scan_smoothing_alpha", 0.4)),
            "reduction": str(self.config.get("scan_reduction", "percentile")).strip().lower(),
            "percentile": float(self.config.get("scan_percentile", 10.0)),
        }

        export_cfg = self.config.get("export", {})
        if not isinstance(export_cfg, dict):
            export_cfg = {}
        self.export_cfg = export_cfg

        self.row_defaults = {
            "frame_id": str(self.config.get("frame_id", "W_ENU")),
            "exp_id": str(self.config.get("exp_id", "exp_unknown")),
            "segment_id": str(self.config.get("segment_id", "preflight")),
            "event_code": str(self.config.get("event_code", "")),
            "corridor_id": str(self.config.get("corridor_id", "corridor_unknown")),
            "wind_level": str(self.config.get("wind_level", "unknown")),
            "aircon_state": str(self.config.get("aircon_state", "unknown")),
            "fan_state": str(self.config.get("fan_state", "unknown")),
            "door_state": str(self.config.get("door_state", "unknown")),
            "speed_level": str(self.config.get("speed_level", "unknown")),
            "trajectory_type": str(self.config.get("trajectory_type", "unknown")),
            "battery_level": str(self.config.get("battery_level", "unknown")),
            "comment": str(self.config.get("comment", "")),
        }
        self.run_prefix = str(self.config.get("run_prefix", "")).strip()
        self.log_dir_csv = self.output_root / "csv"
        self.log_dir_bag = self.output_root / "rosbag"
        self.log_dir_meta = self.output_root / "meta"

        self._lock = threading.Lock()
        self._topic_caches: Dict[str, TopicCache] = {}
        self._sample_count = 0
        self._last_write_time = float("-inf")
        self._timer = None
        self._csv_file = None
        self._csv_writer = None
        self._rosbag_proc: Optional[subprocess.Popen] = None
        self._shutdown_done = False
        self._prev_alpha_sample: Optional[Tuple[float, float]] = None

        timestamp = rospy.get_time()
        if timestamp <= 0.0:
            timestamp = rospy.Time.now().to_sec()
        human_tag = rospy.get_param("~run_tag", "")
        if human_tag:
            base_name = human_tag
        else:
            parts = [
                self.run_prefix,
                self.row_defaults["exp_id"],
                self.row_defaults["trajectory_type"],
                self.row_defaults["speed_level"],
                datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S"),
            ]
            base_name = "_".join(token for token in (sanitize_token(part) for part in parts) if token)
        self.run_name = base_name

        self._prepare_output_dirs()
        self.csv_path = self.log_dir_csv / f"{self.run_name}.raw.csv"
        self.bag_path = self.log_dir_bag / f"{self.run_name}.bag"
        self.meta_path = self.log_dir_meta / f"{self.run_name}.yaml"

        if self.save_csv:
            self._open_csv()

        self._subscribe_topics()
        if self.save_rosbag:
            self._start_rosbag_recording()
        self._write_metadata()

        atexit.register(self.shutdown)
        rospy.on_shutdown(self.shutdown)

        if self.clock_source != "imu":
            period = 1.0 / max(self.log_rate_hz, 1e-6)
            self._timer = rospy.Timer(rospy.Duration(period), self._on_timer)

        rospy.loginfo(
            "[state_logger_node] ready | run=%s csv=%s rosbag=%s rate=%.1fHz clock=%s",
            self.run_name,
            self.save_csv,
            self.save_rosbag,
            self.log_rate_hz,
            self.clock_source,
        )

    def _prepare_output_dirs(self) -> None:
        self.log_dir_csv.mkdir(parents=True, exist_ok=True)
        self.log_dir_bag.mkdir(parents=True, exist_ok=True)
        self.log_dir_meta.mkdir(parents=True, exist_ok=True)

    def _open_csv(self) -> None:
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        self._csv_writer.writeheader()
        self._csv_file.flush()

    def _subscribe_topics(self) -> None:
        for key, parser, default_required in TOPIC_SPECS:
            topic_name = self.config.get(f"{key}_topic", "")
            if not topic_name:
                continue
            parser_fn = build_scan_wall_parser(self.scan_cfg) if key == "scan" else parser
            cache = TopicCache(
                key=key,
                topic_name=str(topic_name),
                parser=parser_fn,
                required=bool(self.config.get(f"{key}_topic_required", default_required)),
                msg_type=self.config.get(f"{key}_topic_type"),
            )
            msg_class = resolve_message_class(cache.topic_name, cache.msg_type, self.wait_topic_timeout)
            if msg_class is None:
                if cache.required:
                    raise RuntimeError(f"Required topic not available: {cache.topic_name}")
                rospy.logwarn("[state_logger_node] skip unresolved optional topic: %s", cache.topic_name)
                continue

            cache.subscriber = rospy.Subscriber(
                cache.topic_name,
                msg_class,
                lambda msg, topic_key=key: self._topic_callback(topic_key, msg),
                queue_size=100,
                tcp_nodelay=True,
            )
            self._topic_caches[key] = cache
            rospy.loginfo(
                "[state_logger_node] subscribed %s -> %s (%s)",
                key,
                cache.topic_name,
                msg_class.__name__,
            )

        if "imu" not in self._topic_caches and self.clock_source == "imu":
            rospy.logwarn("[state_logger_node] imu clock requested but imu topic is not available, falling back to timer")
            period = 1.0 / max(self.log_rate_hz, 1e-6)
            self._timer = rospy.Timer(rospy.Duration(period), self._on_timer)
            self.clock_source = "timer"

    def _topic_callback(self, key: str, msg: Any) -> None:
        wall_time = rospy.get_time()
        stamp = extract_header_stamp(msg) or wall_time

        with self._lock:
            cache = self._topic_caches.get(key)
            if cache is None:
                return
            cache.last_stamp = stamp
            cache.last_wall_time = wall_time
            try:
                cache.last_values = cache.parser(msg)
            except Exception as exc:  # pragma: no cover - defensive logging
                rospy.logwarn_throttle(2.0, "[state_logger_node] parse failed for %s: %s", key, exc)
                return

            if self.clock_source == "imu" and key == "imu":
                self._write_sample_locked(stamp)

    def _on_timer(self, _event: Any) -> None:
        with self._lock:
            self._write_sample_locked(rospy.get_time())

    def _write_sample_locked(self, sample_time: float) -> None:
        min_period = 1.0 / max(self.log_rate_hz, 1e-6)
        if sample_time <= self._last_write_time:
            return
        if (sample_time - self._last_write_time) + 1e-9 < min_period:
            return

        row = self._build_row_locked(sample_time)
        if self._csv_writer is not None:
            self._csv_writer.writerow(row)
            self._csv_file.flush()

        self._sample_count += 1
        self._last_write_time = sample_time

    def _empty_row(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for field_name in CSV_FIELDS:
            row[field_name] = "" if field_name in STRING_FIELDS else float("nan")
        return row

    def _build_row_locked(self, sample_time: float) -> Dict[str, Any]:
        row = self._empty_row()
        row["t"] = sample_time

        for field_name, value in self.row_defaults.items():
            if field_name in row:
                row[field_name] = value

        for cache in self._topic_caches.values():
            if not cache.last_values:
                continue
            age = sample_time - cache.last_stamp if has_value(cache.last_stamp) else float("inf")
            if age > self.stale_warn_threshold:
                rospy.logwarn_throttle(
                    2.0,
                    "[state_logger_node] topic %s is stale by %.3fs",
                    cache.topic_name,
                    age,
                )
            for field_name, value in cache.last_values.items():
                if field_name not in row or not has_value(value):
                    continue
                row[field_name] = value

        self._populate_derived_fields(row)
        return row

    def _populate_derived_fields(self, row: Dict[str, Any]) -> None:
        if not row.get("frame_id"):
            row["frame_id"] = self.row_defaults.get("frame_id", "")

        d_left = row.get("d_L_center")
        d_right = row.get("d_R_center")
        if has_value(d_left):
            row["g_L"] = to_float(d_left) - self.clearance_offset_m
        if has_value(d_right):
            row["g_R"] = to_float(d_right) - self.clearance_offset_m
        row["d_min"] = safe_min([d_left, d_right])

        if all(has_value(row.get(name)) for name in ("qx", "qy", "qz", "qw")):
            qx = to_float(row["qx"])
            qy = to_float(row["qy"])
            qz = to_float(row["qz"])
            qw = to_float(row["qw"])

            if not has_value(row.get("roll")) or not has_value(row.get("pitch")) or not has_value(row.get("yaw")):
                roll, pitch, yaw = quaternion_to_euler(qx, qy, qz, qw)
                row["roll"] = roll
                row["pitch"] = pitch
                row["yaw"] = normalize_angle(yaw)

            if all(has_value(row.get(name)) for name in ("ax_imu", "ay_imu", "az_imu")):
                ax_imu = to_float(row["ax_imu"])
                ay_imu = to_float(row["ay_imu"])
                az_imu = to_float(row["az_imu"])
                ax_w, ay_w, az_w = rotate_body_to_world(qx, qy, qz, qw, (ax_imu, ay_imu, az_imu))
                if self.imu_accel_mode == "specific_force":
                    az_w -= self.gravity_mps2
                row["ax_meas"] = ax_w
                row["ay_meas"] = ay_w
                row["az_meas"] = az_w

        wx_source = row.get(self.alpha_source)
        if not has_value(wx_source):
            wx_source = row.get("gx_imu")
        if not has_value(wx_source):
            wx_source = row.get("wx")

        if has_value(wx_source):
            t_now = to_float(row["t"])
            wx_now = to_float(wx_source)
            if self._prev_alpha_sample is not None:
                prev_t, prev_wx = self._prev_alpha_sample
                dt = t_now - prev_t
                if dt > 1e-6:
                    row["alpha_x_meas"] = (wx_now - prev_wx) / dt
            self._prev_alpha_sample = (t_now, wx_now)

    def _rosbag_topics(self) -> List[str]:
        configured = self.config.get("rosbag_topics")
        if configured:
            return list(dict.fromkeys(str(topic) for topic in configured))
        return list(dict.fromkeys(cache.topic_name for cache in self._topic_caches.values()))

    def _start_rosbag_recording(self) -> None:
        topics = self._rosbag_topics()
        if not topics:
            rospy.logwarn("[state_logger_node] no topics available for rosbag recording, skip rosbag")
            return

        cmd = ["rosbag", "record"]
        cmd.extend(self.rosbag_extra_args)
        cmd.extend(["-O", str(self.bag_path)])
        cmd.extend(topics)
        rospy.loginfo("[state_logger_node] starting rosbag: %s", " ".join(cmd))
        self._rosbag_proc = subprocess.Popen(cmd)

    def _write_metadata(self) -> None:
        metadata = {
            "run_name": self.run_name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "csv_path": str(self.csv_path) if self.save_csv else "",
            "bag_path": str(self.bag_path) if self.save_rosbag else "",
            "field_names": list(CSV_FIELDS),
            "row_defaults": dict(self.row_defaults),
            "geometry": {
                "arm_length_m": self.arm_length_m,
                "rotor_radius_m": self.rotor_radius_m,
                "clearance_offset_m": self.clearance_offset_m,
            },
            "scan_wall_estimator": dict(self.scan_cfg),
            "imu_processing": {
                "imu_accel_mode": self.imu_accel_mode,
                "gravity_mps2": self.gravity_mps2,
                "alpha_source": self.alpha_source,
            },
            "logging": {
                "log_rate_hz": self.log_rate_hz,
                "clock_source": self.clock_source,
                "stale_warn_threshold_sec": self.stale_warn_threshold,
            },
            "export": {
                "target_rate_hz": float(self.export_cfg.get("target_rate_hz", 100.0)),
                "max_gap_sec": float(self.export_cfg.get("max_gap_sec", 0.20)),
                "linear_fields": list(self.export_cfg.get("linear_fields", [])),
                "nearest_fields": list(self.export_cfg.get("nearest_fields", [])),
                "window_average_fields": list(self.export_cfg.get("window_average_fields", [])),
            },
            "topics": {
                key: {
                    "name": cache.topic_name,
                    "type": cache.msg_type or "",
                    "required": cache.required,
                }
                for key, cache in self._topic_caches.items()
            },
            "config": self.config,
        }
        with self.meta_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(metadata, f, sort_keys=False, allow_unicode=False)

    def shutdown(self) -> None:
        with self._lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True

            if self._timer is not None:
                self._timer.shutdown()
                self._timer = None

            if self._csv_file is not None and not self._csv_file.closed:
                self._csv_file.flush()
                self._csv_file.close()

            if self._rosbag_proc is not None and self._rosbag_proc.poll() is None:
                rospy.loginfo("[state_logger_node] stopping rosbag recorder")
                self._rosbag_proc.send_signal(signal.SIGINT)
                try:
                    self._rosbag_proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self._rosbag_proc.terminate()
                self._rosbag_proc = None

        rospy.loginfo("[state_logger_node] shutdown complete | samples=%d", self._sample_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROS1 logger for real-to-sim data collection.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--exp-id", default=None, help="Override exp_id from config.")
    parser.add_argument("--corridor-id", default=None, help="Override corridor_id from config.")
    parser.add_argument("--wind-level", default=None, help="Override wind_level from config.")
    parser.add_argument("--speed-level", default=None, help="Override speed_level from config.")
    parser.add_argument("--trajectory-type", default=None, help="Override trajectory_type from config.")
    parser.add_argument("--segment-id", default=None, help="Override segment_id from config.")
    parser.add_argument("--battery-level", default=None, help="Override battery_level from config.")
    parser.add_argument("--comment", default=None, help="Override comment from config.")
    parser.add_argument("--output-root", default=None, help="Override output_root from config.")
    parser.add_argument("--run-prefix", default=None, help="Optional prefix added to output filenames.")
    parser.add_argument("--save-rosbag", dest="save_rosbag", action="store_true", default=None)
    parser.add_argument("--no-rosbag", dest="save_rosbag", action="store_false")
    parser.add_argument("--save-csv", dest="save_csv", action="store_true", default=None)
    parser.add_argument("--no-csv", dest="save_csv", action="store_false")
    return parser.parse_args()


def merge_cli_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    merged = dict(config)
    for arg_name, config_name in [
        ("exp_id", "exp_id"),
        ("corridor_id", "corridor_id"),
        ("wind_level", "wind_level"),
        ("speed_level", "speed_level"),
        ("trajectory_type", "trajectory_type"),
        ("segment_id", "segment_id"),
        ("battery_level", "battery_level"),
        ("comment", "comment"),
        ("output_root", "output_root"),
        ("run_prefix", "run_prefix"),
    ]:
        value = getattr(args, arg_name)
        if value is not None:
            merged[config_name] = value

    if args.save_rosbag is not None:
        merged["save_rosbag"] = args.save_rosbag
    if args.save_csv is not None:
        merged["save_csv"] = args.save_csv
    return merged


def main() -> None:
    args = parse_args()
    if roslib_message is None or rostopic is None or rospy is None:
        raise RuntimeError("ROS1 Python packages are not available. Please source your ROS environment first.")
    config_path = Path(args.config).expanduser().resolve()
    config = merge_cli_overrides(load_yaml(config_path), args)

    rospy.init_node(str(config.get("node_name", "state_logger_node")), anonymous=False)
    node = StateLoggerNode(config)
    try:
        rospy.spin()
    finally:
        node.shutdown()


if __name__ == "__main__":
    main()
