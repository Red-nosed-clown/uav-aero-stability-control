"""Send high-level Offboard setpoints through MAVROS."""
from __future__ import annotations

import logging
from typing import Any, Dict

try:
    import rospy
    from geometry_msgs.msg import Vector3
    from mavros_msgs.msg import AttitudeTarget
    from mavros_msgs.srv import CommandBool, SetMode
except Exception:  # pragma: no cover - ROS is not available in the current workspace
    rospy = None
    Vector3 = AttitudeTarget = CommandBool = SetMode = Any


class OffboardSender:
    """Own the MAVROS publishers and service calls for Offboard control."""

    def __init__(self, topics: Dict[str, str]) -> None:
        self._topics = topics
        self._logger = logging.getLogger(self.__class__.__name__)
        self._pub = None
        self._set_mode_srv = None
        self._arm_srv = None

    def start(self) -> None:
        if rospy is None:
            raise RuntimeError("rospy is required to start OffboardSender.")
        topic = self._topics.get("setpoint_raw_attitude", "/mavros/setpoint_raw/attitude")
        self._pub = rospy.Publisher(topic, AttitudeTarget, queue_size=20)
        self._set_mode_srv = rospy.ServiceProxy(self._topics["set_mode_srv"], SetMode)
        self._arm_srv = rospy.ServiceProxy(self._topics["arm_srv"], CommandBool)
        self._logger.info("OffboardSender ready on %s.", topic)
        self._logger.warning(
            "AttitudeTarget mode requires MAVROS setpoint_raw thrust scaling to be configured; "
            "otherwise PX4 may ignore non-zero thrust commands."
        )

    def send(self, setpoint: Dict[str, Any]) -> None:
        if self._pub is None:
            raise RuntimeError("OffboardSender has not been started.")
        self._pub.publish(self._build_attitude_target(setpoint))

    def prestream(self, setpoint: Dict[str, Any], count: int, rate_hz: float) -> None:
        if rospy is None:
            raise RuntimeError("rospy is required to prestream Offboard setpoints.")
        rate = rospy.Rate(rate_hz)
        for _ in range(max(0, int(count))):
            self.send(setpoint)
            rate.sleep()
        self._logger.info("Prestream complete: count=%s rate_hz=%.1f", count, rate_hz)

    def set_offboard(self) -> bool:
        if self._set_mode_srv is None:
            raise RuntimeError("SetMode service is not initialized.")
        try:
            response = self._set_mode_srv(custom_mode="OFFBOARD")
            success = bool(getattr(response, "mode_sent", True))
            if success:
                self._logger.warning("Requested PX4 OFFBOARD mode.")
            else:
                self._logger.error("PX4 OFFBOARD mode request was rejected.")
            return success
        except Exception as exc:
            self._logger.error("Failed to request OFFBOARD mode: %s", exc)
            return False

    def arm(self, value: bool = True) -> bool:
        if self._arm_srv is None:
            raise RuntimeError("Arm service is not initialized.")
        try:
            response = self._arm_srv(value)
            success = bool(getattr(response, "success", True))
            if success:
                self._logger.warning("Arm request sent: %s", value)
            else:
                self._logger.error("Arm request rejected: %s", value)
            return success
        except Exception as exc:
            self._logger.error("Failed to send arm request %s: %s", value, exc)
            return False

    def _build_attitude_target(self, setpoint: Dict[str, Any]) -> Any:
        msg = AttitudeTarget()
        if rospy is not None:
            msg.header.stamp = rospy.Time.now()
        msg.type_mask = (
            AttitudeTarget.IGNORE_ROLL_RATE
            | AttitudeTarget.IGNORE_PITCH_RATE
            | AttitudeTarget.IGNORE_YAW_RATE
        )
        desired_quat = setpoint.get("desired_quat", [0.0, 0.0, 0.0, 1.0])
        msg.orientation.x = float(desired_quat[0])
        msg.orientation.y = float(desired_quat[1])
        msg.orientation.z = float(desired_quat[2])
        msg.orientation.w = float(desired_quat[3])
        body_rate = setpoint.get("body_rate", [0.0, 0.0, 0.0])
        msg.body_rate = Vector3(*[float(v) for v in body_rate])
        msg.thrust = float(setpoint.get("thrust_cmd", 0.0))
        return msg
