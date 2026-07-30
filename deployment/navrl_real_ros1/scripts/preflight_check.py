#!/usr/bin/env python3
"""Minimal ROS/MAVROS preflight checker for navrl_real_ros1.

Checks ROS master connectivity and verifies that required MAVROS topics and services
are visible before the controller is launched.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

try:
    import rosgraph
    import rosservice
except Exception as exc:  # pragma: no cover
    rosgraph = None
    rosservice = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def load_topics(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def wait_for_master(timeout_sec: float) -> bool:
    if rosgraph is None:
        print(f"[preflight] ROS python modules unavailable: {IMPORT_ERROR}")
        return False
    master = rosgraph.Master('/navrl_preflight')
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            master.getPid()
            return True
        except Exception:
            time.sleep(0.2)
    return False


def get_topic_names() -> set[str]:
    master = rosgraph.Master('/navrl_preflight')
    return {name for name, _ in master.getPublishedTopics('')}


def get_service_names() -> set[str]:
    if rosservice is None:
        return set()
    try:
        return set(rosservice.get_service_list())
    except Exception:
        return set()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--topics', required=True, help='Path to topics.yaml')
    parser.add_argument('--timeout', type=float, default=5.0, help='ROS master wait timeout in seconds')
    parser.add_argument('--allow-missing-scan', action='store_true', help='Allow /scan to be absent for hover-only tests')
    args = parser.parse_args()

    if not wait_for_master(args.timeout):
        print('[preflight] ROS master is not reachable.')
        return 2

    topics_cfg = load_topics(args.topics)
    topic_names = get_topic_names()
    service_names = get_service_names()

    required_topics = [
        topics_cfg['mavros_state'],
        topics_cfg['odom'],
        topics_cfg['imu'],
    ]
    optional_topics = [topics_cfg.get('scan', '/scan')]
    required_services = [
        topics_cfg['set_mode_srv'],
        topics_cfg['arm_srv'],
    ]

    missing_topics = [name for name in required_topics if name not in topic_names]
    missing_services = [name for name in required_services if name not in service_names]

    scan_topic = optional_topics[0]
    missing_scan = scan_topic not in topic_names

    print('[preflight] required topics:')
    for name in required_topics:
        print(f"  - {name}: {'OK' if name in topic_names else 'MISSING'}")

    print('[preflight] required services:')
    for name in required_services:
        print(f"  - {name}: {'OK' if name in service_names else 'MISSING'}")

    print('[preflight] optional wall-sensing topic:')
    print(f"  - {scan_topic}: {'OK' if scan_topic in topic_names else 'MISSING'}")

    if missing_topics or missing_services:
        print('[preflight] core MAVROS interfaces are incomplete.')
        return 1

    if missing_scan and not args.allow_missing_scan:
        print('[preflight] scan topic is missing. Use --allow-missing-scan for hover-only bring-up.')
        return 1

    print('[preflight] checks passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
