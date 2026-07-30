import argparse
import csv
from pathlib import Path
from typing import Iterable

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def find_run_dirs(log_path: Path) -> list[Path]:
    if log_path.is_file() and log_path.name.startswith("events.out.tfevents"):
        return [log_path.parent]

    if log_path.is_dir():
        direct_events = list(log_path.glob("events.out.tfevents*"))
        if direct_events:
            return [log_path]

        run_dirs = sorted({event.parent for event in log_path.rglob("events.out.tfevents*")})
        return run_dirs

    return []


def tag_selected(tag: str, prefixes: Iterable[str] | None) -> bool:
    if not prefixes:
        return True
    return any(tag.startswith(prefix) for prefix in prefixes)


def export_run(run_dir: Path, out_dir: Path, prefixes: list[str] | None) -> tuple[Path, int]:
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()

    scalar_tags = sorted(tag for tag in accumulator.Tags().get("scalars", []) if tag_selected(tag, prefixes))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_dir.name}_scalars.csv"

    row_count = 0
    with out_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "tag", "step", "value", "wall_time"])
        for tag in scalar_tags:
            for event in accumulator.Scalars(tag):
                writer.writerow([run_dir.name, tag, event.step, event.value, event.wall_time])
                row_count += 1

    return out_file, row_count


def main():
    parser = argparse.ArgumentParser(description="Export TensorBoard scalar events to CSV.")
    parser.add_argument(
        "log_path",
        nargs="?",
        default="/home/pc/NavRL/isaac-training/logs",
        help="TensorBoard log root or a single run directory.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for CSV files. Defaults to <log_path>/csv_exports.",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        default=None,
        help="Only export tags starting with this prefix. Can be passed multiple times.",
    )
    args = parser.parse_args()

    log_path = Path(args.log_path).resolve()
    run_dirs = find_run_dirs(log_path)
    if not run_dirs:
        raise SystemExit(f"No TensorBoard event files found under: {log_path}")

    default_out_root = log_path if log_path.is_dir() else log_path.parent
    out_dir = Path(args.out_dir).resolve() if args.out_dir else default_out_root / "csv_exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    manifest_rows = []
    for run_dir in run_dirs:
        out_file, row_count = export_run(run_dir, out_dir, args.prefix)
        manifest_rows.append((run_dir.name, str(out_file), row_count))
        print(f"[export] {run_dir.name} -> {out_file} ({row_count} rows)")

    with manifest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "csv_path", "rows"])
        writer.writerows(manifest_rows)

    print(f"[export] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
