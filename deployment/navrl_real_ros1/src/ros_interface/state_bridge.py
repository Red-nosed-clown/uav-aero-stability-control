"""Bridge ROS and MAVROS topics into a controller-friendly internal state."""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

try:
    import rospy
    from sensor_msgs.msg import Imu, LaserScan
    from nav_msgs.msg import Odometry
    from mavros_msgs.msg import State as MavrosState
except Exception:  # pragma: no cover - ROS is not available in the current workspace
    rospy = None
    Imu = LaserScan = Odometry = MavrosState = Any


@dataclass
class ControlState:
    stamp: float = 0.0
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    rpy: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    armed: bool = False
    flight_mode: str = ""
    connected: bool = False
    scan_ranges: Optional[np.ndarray] = None
    scan_angles: Optional[np.ndarray] = None
    wall_metrics: Dict[str, float] = field(default_factory=dict)


class StateBridge:
    """Collect state from ROS topics and expose a consistent snapshot."""

    def __init__(self, topics: Dict[str, str]) -> None:
        self._topics = topics
        self._lock = threading.Lock()
        self._state = ControlState(stamp=time.time())
        self._logger = logging.getLogger(self.__class__.__name__)
        self._subscribers = []

    def start(self) -> None:
        if rospy is None:
            raise RuntimeError("rospy is required to start StateBridge subscribers.")
        self._subscribers = [
            rospy.Subscriber(self._topics["mavros_state"], MavrosState, self._mavros_state_cb, queue_size=10),
            rospy.Subscriber(self._topics["odom"], Odometry, self._odom_cb, queue_size=10),
            rospy.Subscriber(self._topics["imu"], Imu, self._imu_cb, queue_size=10),
            rospy.Subscriber(self._topics["scan"], LaserScan, self._scan_cb, queue_size=10),
        ]
        self._logger.info("StateBridge subscribers started.")

    def update_wall_metrics(self, wall_metrics: Dict[str, float]) -> None:
        with self._lock:
            self._state.wall_metrics = dict(wall_metrics)

    def get_snapshot(self) -> ControlState:
        with self._lock:
            state = self._state
            return ControlState(
                stamp=state.stamp,
                position=state.position.copy(),
                velocity=state.velocity.copy(),
                rpy=state.rpy.copy(),
                angular_velocity=state.angular_velocity.copy(),
                armed=state.armed,
                flight_mode=state.flight_mode,
                connected=state.connected,
                scan_ranges=None if state.scan_ranges is None else state.scan_ranges.copy(),
                scan_angles=None if state.scan_angles is None else state.scan_angles.copy(),
                wall_metrics=dict(state.wall_metrics),
            )

    def _mavros_state_cb(self, msg: Any) -> None:
        with self._lock:
            self._state.stamp = self._now()
            self._state.armed = bool(msg.armed)
            self._state.connected = bool(msg.connected)
            self._state.flight_mode = str(msg.mode)

    def _odom_cb(self, msg: Any) -> None:
        with self._lock:
            self._state.stamp = self._now()
            self._state.position = np.array([
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                msg.pose.pose.position.z,
            ], dtype=np.float32)
            self._state.velocity = np.array([
                msg.twist.twist.linear.x,
                msg.twist.twist.linear.y,
                msg.twist.twist.linear.z,
            ], dtype=np.float32)
            quat = msg.pose.pose.orientation
            self._state.rpy = self._quat_to_euler(quat.x, quat.y, quat.z, quat.w)

    def _imu_cb(self, msg: Any) -> None:
        with self._lock:
            self._state.stamp = self._now()
            self._state.angular_velocity = np.array([
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z,
            ], dtype=np.float32)

    def _scan_cb(self, msg: Any) -> None:
        angles = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32) * msg.angle_increment
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        with self._lock:
            self._state.stamp = self._now()
            self._state.scan_ranges = ranges
            self._state.scan_angles = angles

    @staticmethod
    def _quat_to_euler(x: float, y: float, z: float, w: float) -> np.ndarray:
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        pitch = math.asin(max(-1.0, min(1.0, sinp)))

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return np.array([roll, pitch, yaw], dtype=np.float32)

    @staticmethod
    def _now() -> float:
        if rospy is not None:
            return rospy.Time.now().to_sec()
        return time.time()
