#!/usr/bin/env python3
"""
Quality checks for identification CSV exported from export_identification_csv.py.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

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


REQUIRED_WALL_FIELDS = ["d_L_center", "d_R_center", "g_L", "g_R", "xi_L", "xi_R"]
REQUIRED_MEAS_FIELDS = ["ay_meas"]
REQUIRED_NOMINAL_FIELDS = ["ay_nom"]
REQUIRED_EVENT_FIELDS = ["segment_id", "event_code"]


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row: Dict[str, Any] = {}
            for key, value in raw_row.items():
                if key in STRING_FIELDS:
                    row[key] = str(value).strip()
                else:
                    row[key] = to_float(value)
            rows.append(row)
    return rows


def finite_ratio(rows: List[Dict[str, Any]], field: str) -> float:
    if not rows:
        return 0.0
    finite = 0
    for row in rows:
        value = row.get(field, float("nan"))
        if isinstance(value, str):
            if value:
                finite += 1
        elif np.isfinite(value):
            finite += 1
    return finite / max(len(rows), 1)


def distinct_nonempty(rows: List[Dict[str, Any]], field: str) -> List[str]:
    values = []
    for row in rows:
        value = str(row.get(field, "")).strip()
        if value and value not in values:
            values.append(value)
    return values


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"status": "empty"}

    t = np.asarray([to_float(row.get("t", float("nan"))) for row in rows], dtype=np.float64)
    dt = np.diff(t)
    finite_dt = dt[np.isfinite(dt)]
    median_dt = float(np.median(finite_dt)) if finite_dt.size else float("nan")
    median_rate_hz = float(1.0 / median_dt) if median_dt > 1e-9 else float("nan")
    max_gap = float(np.max(finite_dt)) if finite_dt.size else float("nan")

    wall_ok = min(finite_ratio(rows, field) for field in REQUIRED_WALL_FIELDS)
    meas_ok = min(finite_ratio(rows, field) for field in REQUIRED_MEAS_FIELDS)
    nominal_ok = min(finite_ratio(rows, field) for field in REQUIRED_NOMINAL_FIELDS)
    event_ok = max(finite_ratio(rows, field) for field in REQUIRED_EVENT_FIELDS)

    monotonic = bool(np.all(finite_dt > 0.0)) if finite_dt.size else False
    fixed_rate = bool(finite_dt.size > 0 and np.nanstd(finite_dt) <= 0.002)

    g_left = np.asarray([to_float(row.get("g_L", float("nan"))) for row in rows], dtype=np.float64)
    g_right = np.asarray([to_float(row.get("g_R", float("nan"))) for row in rows], dtype=np.float64)
    wall_positive_ratio = float(np.mean((g_left > -0.05) & (g_right > -0.05))) if len(rows) else 0.0

    summary = {
        "status": "ok",
        "samples": len(rows),
        "duration_sec": float(t[-1] - t[0]) if len(t) >= 2 and np.isfinite(t[[0, -1]]).all() else 0.0,
        "median_dt_sec": median_dt,
        "median_rate_hz": median_rate_hz,
        "max_gap_sec": max_gap,
        "monotonic_t": monotonic,
        "fixed_rate": fixed_rate,
        "finite_ratio": {
            "wall_core": wall_ok,
            "measured_core": meas_ok,
            "nominal_core": nominal_ok,
            "event_or_segment": event_ok,
        },
        "wall_positive_ratio": wall_positive_ratio,
        "distinct_labels": {
            "segment_id": distinct_nonempty(rows, "segment_id"),
            "event_code": distinct_nonempty(rows, "event_code"),
            "trajectory_type": distinct_nonempty(rows, "trajectory_type"),
            "wind_level": distinct_nonempty(rows, "wind_level"),
        },
    }

    checks = {
        "can_determine_wall_geometry": wall_ok >= 0.95,
        "can_recover_measured_and_nominal": (meas_ok >= 0.95) and (nominal_ok >= 0.80),
        "can_slice_segments": event_ok >= 0.50 or len(summary["distinct_labels"]["segment_id"]) >= 2,
        "can_use_fixed_master_clock": monotonic and fixed_rate and (max_gap <= 0.25),
    }
    summary["checks"] = checks
    summary["quality_label"] = "valid_for_id" if all(checks.values()) else "invalid_for_id"
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print("Quality summary")
    print(f"  status: {summary.get('status')}")
    print(f"  samples: {summary.get('samples')}")
    print(f"  duration_sec: {summary.get('duration_sec'):.3f}")
    print(f"  median_rate_hz: {summary.get('median_rate_hz'):.3f}")
    print(f"  max_gap_sec: {summary.get('max_gap_sec'):.3f}")
    print(f"  monotonic_t: {summary.get('monotonic_t')}")
    print(f"  fixed_rate: {summary.get('fixed_rate')}")
    print(f"  quality_label: {summary.get('quality_label')}")
    print("  finite_ratio:")
    for key, value in summary.get("finite_ratio", {}).items():
        print(f"    {key}: {value:.3f}")
    print("  checks:")
    for key, value in summary.get("checks", {}).items():
        print(f"    {key}: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check identification log quality.")
    parser.add_argument("--csv", required=True, help="Path to *.id.csv")
    parser.add_argument("--report-out", default=None, help="Optional YAML report output path.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if the log is not valid_for_id.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    rows = load_csv(csv_path)
    summary = summarize(rows)
    print_summary(summary)

    if args.report_out:
        report_path = Path(args.report_out).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(summary, f, sort_keys=False, allow_unicode=False)
        print(f"  report_out: {report_path}")

    if args.strict and summary.get("quality_label") != "valid_for_id":
        sys.exit(2)


if __name__ == "__main__":
    main()
