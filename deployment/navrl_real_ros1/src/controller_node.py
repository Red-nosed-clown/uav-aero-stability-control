"""Main deployment control loop integrating bridge, observation, policy, MPC, and safety."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from control.attitude_setpoint_builder import AttitudeSetpointBuilder, AttitudeSetpointConfig
from control.mode_manager import ModeManager
from control.mpc_core import MPCConfig, MPCController
from observation.obs_builder import ObservationBuilder, ObservationConfig
from ros_interface.offboard_sender import OffboardSender
from policy_runtime import PolicyRuntime, PolicyRuntimeConfig
from control.safety_filter import SafetyConfig, SafetyFilter
from ros_interface.state_bridge import StateBridge
from observation.wall_distance_estimator import WallDistanceEstimator, WallEstimatorConfig

try:
    import rospy
    from geometry_msgs.msg import Point, PoseStamped, Quaternion as GeoQuaternion, Vector3
    from navrl_real_ros1.msg import ControllerDebug, ObservationDebug, WallMetrics
except Exception:  # pragma: no cover - ROS is not available in the current workspace
    rospy = None
    Point = PoseStamped = GeoQuaternion = Vector3 = ControllerDebug = ObservationDebug = WallMetrics = None


def normalize_angle(angle: float) -> float:
    while angle > np.pi:
        angle -= 2.0 * np.pi
    while angle < -np.pi:
        angle += 2.0 * np.pi
    return float(angle)


class ControllerNode:
    """Top-level node for offboard hover, pure MPC, and MPC+RL deployment modes."""

    def __init__(self, deploy_cfg: Dict[str, Any], topics_cfg: Dict[str, Any], safety_cfg: Dict[str, Any]) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)
        self.deploy_cfg = deploy_cfg
        self.topics_cfg = topics_cfg
        self.safety_cfg = safety_cfg

        self.mode_manager = ModeManager(default_mode=deploy_cfg.get("default_mode", "offboard_hover"))
        self.state_bridge = StateBridge(topics_cfg)
        self.wall_estimator = WallDistanceEstimator(WallEstimatorConfig())
        self.obs_builder = ObservationBuilder(
            ObservationConfig(
                lidar_vbeams=deploy_cfg["observation"]["lidar_vbeams"],
                lidar_hbeams=deploy_cfg["observation"]["lidar_hbeams"],
                lidar_fill_value=deploy_cfg["observation"]["lidar_fill_value"],
                wall_margin=deploy_cfg["mpc"]["wall_margin"],
                risk_activation_margin=deploy_cfg["mpc"]["risk_activation_margin"],
                max_speed_xy=deploy_cfg["mpc"]["max_speed_xy"],
                risk_speed_weight=deploy_cfg["mpc"]["risk_speed_weight"],
            )
        )
        self.policy_runtime = PolicyRuntime(PolicyRuntimeConfig(**deploy_cfg["policy"]))
        self.mpc = MPCController(MPCConfig(**deploy_cfg["mpc"]))
        self.safety_filter = SafetyFilter(SafetyConfig(**safety_cfg))
        vehicle_cfg = dict(deploy_cfg.get("vehicle", {}))
        self.attitude_builder = AttitudeSetpointBuilder(
            AttitudeSetpointConfig(
                gravity_mps2=float(vehicle_cfg.get("gravity_mps2", 9.81)),
                hover_thrust=float(vehicle_cfg.get("hover_thrust", 0.5)),
                min_thrust=float(vehicle_cfg.get("min_thrust", 0.1)),
                max_thrust=float(vehicle_cfg.get("max_thrust", 0.9)),
                max_tilt_rad=float(vehicle_cfg.get("max_tilt_rad", safety_cfg.get("max_tilt_rad", 0.35))),
            )
        )
        self.offboard_sender = OffboardSender(topics_cfg)
        self.control_rate_hz = float(deploy_cfg.get("control_rate_hz", 20.0))
        self.hover_altitude_m = float(deploy_cfg.get("hover_altitude_m", 1.5))
        self.hover_altitude_relative_to_takeoff = bool(deploy_cfg.get("hover_altitude_relative_to_takeoff", True))
        self.loop_timeout_sec = float(deploy_cfg.get("loop_timeout_sec", 0.25))
        self.auto_request_offboard = bool(deploy_cfg.get("auto_request_offboard", False))
        self.auto_arm = bool(deploy_cfg.get("auto_arm", False))
        self.offboard_prestream_count = int(deploy_cfg.get("offboard_prestream_count", 40))
        self.offboard_prestream_rate_hz = float(deploy_cfg.get("offboard_prestream_rate_hz", self.control_rate_hz))
        self.startup_state_wait_sec = float(deploy_cfg.get("startup_state_wait_sec", 2.5))
        self.hover_takeoff_ramp_sec = float(deploy_cfg.get("hover_takeoff_ramp_sec", 3.0))
        self.takeoff_hold_release_margin_m = float(deploy_cfg.get("takeoff_hold_release_margin_m", 0.20))
        self.hover_to_tracking_ramp_sec = float(deploy_cfg.get("hover_to_tracking_ramp_sec", 2.0))
        self.hover_to_tracking_initial_speed_scale = float(
            deploy_cfg.get("hover_to_tracking_initial_speed_scale", 0.15)
        )
        self.log_every_n = max(1, int(deploy_cfg.get("log_every_n", 20)))
        self._step = 0
        self._mission_origin_x: Optional[float] = None
        self._mission_origin_y: Optional[float] = None
        self._external_goal_pos: Optional[np.ndarray] = None
        self._external_goal_stamp: float = 0.0
        self._goal_origin_pos: Optional[np.ndarray] = None
        self._hover_origin_pos: Optional[np.ndarray] = None
        self._hover_origin_yaw: float = 0.0
        self._hover_origin_stamp: float = 0.0
        self._tracking_transition_start: Optional[float] = None
        self._tracking_active_last: bool = False
        self._obs_pub = None
        self._ctrl_pub = None
        self._wall_pub = None
        self._goal_sub = None

    def start(self) -> None:
        self.state_bridge.start()
        self.offboard_sender.start()
        self._init_debug_publishers()
        self._init_goal_subscriber()
        startup_snapshot = self._wait_for_valid_state(self.startup_state_wait_sec)
        if startup_snapshot is not None:
            self._ensure_hover_origin(startup_snapshot)
            hover_setpoint = self._hover_setpoint(startup_snapshot)
            if self.offboard_prestream_count > 0:
                self.offboard_sender.prestream(hover_setpoint, self.offboard_prestream_count, self.offboard_prestream_rate_hz)
        else:
            self.logger.warning(
                "No valid state received within %.1fs; skipping startup prestream until state becomes available.",
                self.startup_state_wait_sec,
            )
        if self.auto_request_offboard and startup_snapshot is not None:
            self.offboard_sender.set_offboard()
        elif self.auto_request_offboard:
            self.logger.warning("Skipping OFFBOARD request because startup state is not ready.")
        if self.auto_arm and startup_snapshot is not None:
            self.offboard_sender.arm(True)
        elif self.auto_arm:
            self.logger.warning("Skipping arm request because startup state is not ready.")
        self.logger.info("ControllerNode started in mode=%s", self.mode_manager.get_status().mode)

    def spin(self) -> None:
        if rospy is None:
            raise RuntimeError("rospy is required to spin ControllerNode.")
        rate = rospy.Rate(self.control_rate_hz)
        while not rospy.is_shutdown():
            tic = time.time()
            try:
                self.run_once()
            except Exception as exc:
                self.logger.exception("Controller loop failure: %s", exc)
                self.mode_manager.force_pure_mpc(reason="controller_exception")
            elapsed = time.time() - tic
            if elapsed > self.loop_timeout_sec:
                self.logger.warning("Controller loop overrun: %.3fs > %.3fs", elapsed, self.loop_timeout_sec)
            rate.sleep()

    def run_once(self) -> Dict[str, Any]:
        self._step += 1
        snapshot = self.state_bridge.get_snapshot()
        status = self.mode_manager.get_status()
        obs_fresh = (self._now() - snapshot.stamp) <= self.safety_cfg["observation_stale_timeout_sec"]
        state_finite = np.isfinite(snapshot.position).all() and np.isfinite(snapshot.velocity).all()
        obs_valid = bool(obs_fresh and state_finite)

        wall_metrics = snapshot.wall_metrics
        if not wall_metrics:
            wall_metrics = self.wall_estimator.estimate(snapshot.scan_ranges, snapshot.scan_angles)
            self.state_bridge.update_wall_metrics(wall_metrics)

        if obs_valid:
            self._ensure_hover_origin(snapshot)

        if self._mission_origin_x is None and obs_valid:
            self._mission_origin_x = float(snapshot.position[0])
            self._mission_origin_y = float(snapshot.position[1])

        takeoff_hold_active = self._should_hold_takeoff(snapshot, obs_valid, status.mode)
        tracking_active = bool(status.mode in ("pure_mpc", "mpc_rl") and obs_valid and (not takeoff_hold_active))
        self._update_tracking_transition(tracking_active)
        reference = self._build_reference(snapshot, tracking_scale=self._tracking_motion_scale())
        obs = self.obs_builder.build_observation(
            state={"position": snapshot.position, "velocity": snapshot.velocity},
            reference=reference,
            wall_metrics=wall_metrics,
            lidar_scan=snapshot.scan_ranges,
        )

        cost_params = np.zeros(7, dtype=np.float32)
        if status.mode == "offboard_hover" or (not obs_valid) or takeoff_hold_active:
            controller_output = self._hover_setpoint(snapshot)
            if takeoff_hold_active and obs_valid and status.mode != "offboard_hover":
                rl_info = {"ok": False, "reason": "takeoff_hold"}
            else:
                rl_info = {"ok": False, "reason": "hover_or_invalid_state"}
        else:
            rl_info = {"ok": True, "reason": "pure_mpc"}
            if status.mode == "mpc_rl":
                cost_params, rl_info = self.policy_runtime.infer(obs)
            controller_output = self.mpc.forward(
                root_state={"position": snapshot.position, "velocity": snapshot.velocity},
                target_pos=reference["ref_pos"],
                target_vel=reference["ref_vel"],
                target_yaw=reference["target_yaw"],
                cost_params=cost_params if status.mode == "mpc_rl" else None,
            )

        filtered, fallback_mode, fallback_reason = self.safety_filter.filter(
            control_output=controller_output,
            snapshot={"stamp": snapshot.stamp, "position": snapshot.position.tolist()},
            mode=status.mode,
            obs_valid=obs_valid,
            rl_valid=bool(rl_info.get("ok", False)) or status.mode != "mpc_rl",
        )
        if fallback_mode != status.mode:
            self.mode_manager.set_mode(fallback_mode, reason="safety_filter")
        setpoint = self.attitude_builder.build(filtered)
        self.offboard_sender.send(setpoint)
        self._publish_debug(
            snapshot,
            obs,
            reference,
            wall_metrics,
            setpoint,
            cost_params,
            fallback_reason or rl_info.get("reason", ""),
        )

        if self._step % self.log_every_n == 0:
            self.logger.info(
                "mode=%s safe_bias_y=%.3f speed_scale=%.3f risk=%.3f ref_pos=%s fallback=%s",
                self.mode_manager.get_status().mode,
                float(filtered.get("safe_bias_y", 0.0)),
                float(filtered.get("speed_scale", 1.0)),
                float(filtered.get("risk_score", 0.0)),
                np.round(np.asarray(filtered["preview_pos"], dtype=np.float32), 3).tolist(),
                fallback_reason or rl_info.get("reason", ""),
            )
        return filtered

    def _build_reference(self, snapshot: Any, tracking_scale: float = 1.0) -> Dict[str, np.ndarray]:
        position = np.asarray(snapshot.position, dtype=np.float32)
        nominal_ref_speed = float(self.deploy_cfg["reference"]["nominal_ref_speed"])
        preview_time = float(self.deploy_cfg["reference"]["preview_time"])
        target_altitude = self._hover_target_altitude()
        effective_ref_speed = nominal_ref_speed * max(0.0, min(tracking_scale, 1.0))

        if self._external_goal_pos is not None:
            return self._build_external_goal_reference(position, effective_ref_speed, preview_time, target_altitude, tracking_scale)

        goal_x_ahead = float(self.deploy_cfg["reference"].get("goal_x_ahead_m", 8.0))
        goal_y = float(self.deploy_cfg["reference"].get("goal_y", 0.0))
        path_y_curve_amp = float(self.deploy_cfg["reference"].get("path_y_curve_amp", 0.0))
        path_y_curve_cycles = float(self.deploy_cfg["reference"].get("path_y_curve_cycles", 1.0))

        origin_x = float(position[0] if self._mission_origin_x is None else self._mission_origin_x)
        origin_y = float(position[1] if self._mission_origin_y is None else self._mission_origin_y)
        goal_x = origin_x + goal_x_ahead
        lookahead_x = min(float(position[0]) + effective_ref_speed * preview_time, goal_x)
        progress = np.clip((lookahead_x - origin_x) / max(goal_x_ahead, 1e-6), 0.0, 1.0)
        ref_y = origin_y + (goal_y - origin_y) * progress + path_y_curve_amp * np.sin(np.pi * path_y_curve_cycles * progress)
        dref_dprogress = (goal_y - origin_y) + path_y_curve_amp * np.pi * path_y_curve_cycles * np.cos(np.pi * path_y_curve_cycles * progress)
        dprogress_dx = 1.0 / max(goal_x_ahead, 1e-6)
        ref_vy = dref_dprogress * dprogress_dx * effective_ref_speed

        ref_pos = np.array([lookahead_x, ref_y, target_altitude], dtype=np.float32)
        goal_pos = np.array([goal_x, goal_y, target_altitude], dtype=np.float32)
        ref_vel = np.array([effective_ref_speed, ref_vy, 0.0], dtype=np.float32)
        path_yaw = float(np.arctan2(ref_vel[1], max(ref_vel[0], 1e-6)))
        target_yaw = self._blend_tracking_yaw(path_yaw, tracking_scale)
        return {"ref_pos": ref_pos, "goal_pos": goal_pos, "ref_vel": ref_vel, "target_yaw": target_yaw}

    def _build_external_goal_reference(
        self,
        position: np.ndarray,
        nominal_ref_speed: float,
        preview_time: float,
        target_altitude: float,
        tracking_scale: float,
    ) -> Dict[str, np.ndarray]:
        goal_pos = np.asarray(self._external_goal_pos, dtype=np.float32).copy()
        if not np.isfinite(goal_pos).all():
            self.logger.warning("Received invalid external goal; falling back to configured reference.")
            self._external_goal_pos = None
            self._goal_origin_pos = None
            return self._build_reference(type("Snapshot", (), {"position": position})(), tracking_scale=tracking_scale)

        if self._goal_origin_pos is None:
            self._goal_origin_pos = np.array([position[0], position[1], target_altitude], dtype=np.float32)

        origin = self._goal_origin_pos.astype(np.float32)
        delta_xy = goal_pos[:2] - origin[:2]
        path_len = float(np.linalg.norm(delta_xy))
        if path_len < 1e-4:
            ref_pos = goal_pos
            ref_vel = np.zeros(3, dtype=np.float32)
            target_yaw = 0.0
            return {"ref_pos": ref_pos, "goal_pos": goal_pos, "ref_vel": ref_vel, "target_yaw": target_yaw}

        path_dir = delta_xy / path_len
        current_s = float(np.dot(position[:2] - origin[:2], path_dir))
        lookahead_s = float(np.clip(current_s + nominal_ref_speed * preview_time, 0.0, path_len))
        progress = lookahead_s / path_len

        ref_pos = np.array(
            [
                origin[0] + path_dir[0] * lookahead_s,
                origin[1] + path_dir[1] * lookahead_s,
                origin[2] + (goal_pos[2] - origin[2]) * progress,
            ],
            dtype=np.float32,
        )
        remaining = path_len - lookahead_s
        speed = 0.0 if remaining < 1e-3 else nominal_ref_speed
        ref_vel = np.array(
            [
                path_dir[0] * speed,
                path_dir[1] * speed,
                (goal_pos[2] - origin[2]) / max(path_len, 1e-6) * speed,
            ],
            dtype=np.float32,
        )
        path_yaw = float(np.arctan2(path_dir[1], path_dir[0]))
        target_yaw = self._blend_tracking_yaw(path_yaw, tracking_scale)
        return {"ref_pos": ref_pos, "goal_pos": goal_pos, "ref_vel": ref_vel, "target_yaw": target_yaw}

    def _hover_setpoint(self, snapshot: Optional[Any]) -> Dict[str, Any]:
        current_pos = np.asarray(getattr(snapshot, "position", np.zeros(3)), dtype=np.float32)
        current_rpy = np.asarray(getattr(snapshot, "rpy", np.zeros(3)), dtype=np.float32)
        snapshot_valid = bool(snapshot is not None and np.isfinite(current_pos).all())

        if snapshot_valid:
            self._ensure_hover_origin(snapshot)

        if self._hover_origin_pos is not None:
            base = self._hover_origin_pos.copy()
        elif snapshot_valid:
            base = current_pos.copy()
        else:
            base = np.zeros(3, dtype=np.float32)

        base[2] = self._hover_command_altitude(snapshot if snapshot_valid else None)
        preview_vel = np.zeros(3, dtype=np.float32)
        accel_cmd = np.zeros(3, dtype=np.float32)
        return {
            "adapted_target_pos": base.tolist(),
            "adapted_target_vel": preview_vel.tolist(),
            "accel_cmd": accel_cmd.tolist(),
            "preview_pos": base.tolist(),
            "preview_vel": preview_vel.tolist(),
            "safe_bias_y": 0.0,
            "speed_scale": 1.0,
            "risk_score": 0.0,
            "dynamic_max_speed_xy": 0.0,
            "dynamic_max_acc_xy": 0.0,
            "target_yaw": self._hover_origin_yaw if self._hover_origin_pos is not None else float(current_rpy[2] if snapshot_valid else 0.0),
        }

    def _wait_for_valid_state(self, timeout_sec: float) -> Optional[Any]:
        deadline = self._now() + max(timeout_sec, 0.0)
        last_warn_time = float("-inf")
        while True:
            snapshot = self.state_bridge.get_snapshot()
            obs_fresh = (self._now() - snapshot.stamp) <= self.safety_cfg["observation_stale_timeout_sec"]
            state_finite = np.isfinite(snapshot.position).all() and np.isfinite(snapshot.velocity).all()
            if obs_fresh and state_finite:
                return snapshot
            if rospy is None or rospy.is_shutdown():
                return None
            now = self._now()
            if timeout_sec <= 0.0 or now >= deadline:
                return None
            if now - last_warn_time >= 1.0:
                self.logger.info("Waiting for valid state before startup prestream...")
                last_warn_time = now
            rospy.sleep(0.05)

    def _ensure_hover_origin(self, snapshot: Any) -> None:
        if self._hover_origin_pos is not None:
            return
        position = np.asarray(snapshot.position, dtype=np.float32)
        if not np.isfinite(position).all():
            return
        rpy = np.asarray(getattr(snapshot, "rpy", np.zeros(3)), dtype=np.float32)
        self._hover_origin_pos = position.copy()
        self._hover_origin_yaw = float(rpy[2] if np.isfinite(rpy).all() else 0.0)
        self._hover_origin_stamp = self._now()
        self.logger.info(
            "Locked hover origin at pos=%s yaw=%.3f",
            np.round(self._hover_origin_pos, 3).tolist(),
            self._hover_origin_yaw,
        )

    def _hover_target_altitude(self) -> float:
        if self.hover_altitude_relative_to_takeoff and self._hover_origin_pos is not None:
            return float(self._hover_origin_pos[2] + self.hover_altitude_m)
        return self.hover_altitude_m

    def _hover_command_altitude(self, snapshot: Optional[Any]) -> float:
        target_altitude = self._hover_target_altitude()
        if self._hover_origin_pos is None:
            if snapshot is not None and np.isfinite(np.asarray(snapshot.position, dtype=np.float32)).all():
                return float(snapshot.position[2])
            return target_altitude

        start_altitude = float(self._hover_origin_pos[2])
        if self.hover_takeoff_ramp_sec <= 1e-3:
            return target_altitude
        elapsed = max(0.0, self._now() - self._hover_origin_stamp)
        alpha = min(elapsed / self.hover_takeoff_ramp_sec, 1.0)
        return float(start_altitude + (target_altitude - start_altitude) * alpha)

    def _should_hold_takeoff(self, snapshot: Any, obs_valid: bool, mode: str) -> bool:
        if mode == "offboard_hover" or not obs_valid:
            return False
        if self._hover_origin_pos is None:
            return True
        current_altitude = float(snapshot.position[2])
        if not np.isfinite(current_altitude):
            return True
        return current_altitude < (self._hover_target_altitude() - self.takeoff_hold_release_margin_m)

    def _update_tracking_transition(self, tracking_active: bool) -> None:
        if tracking_active and (not self._tracking_active_last):
            self._tracking_transition_start = self._now()
            self.logger.info(
                "Tracking transition started: ramp_sec=%.2f initial_speed_scale=%.2f",
                self.hover_to_tracking_ramp_sec,
                self.hover_to_tracking_initial_speed_scale,
            )
        elif (not tracking_active) and self._tracking_active_last:
            self._tracking_transition_start = None
        self._tracking_active_last = tracking_active

    def _tracking_motion_scale(self) -> float:
        initial_scale = float(np.clip(self.hover_to_tracking_initial_speed_scale, 0.0, 1.0))
        if self._tracking_transition_start is None:
            return 1.0
        if self.hover_to_tracking_ramp_sec <= 1e-3:
            return 1.0
        elapsed = max(0.0, self._now() - self._tracking_transition_start)
        alpha = min(elapsed / self.hover_to_tracking_ramp_sec, 1.0)
        return float(initial_scale + (1.0 - initial_scale) * alpha)

    def _blend_tracking_yaw(self, path_yaw: float, tracking_scale: float) -> float:
        if self._hover_origin_pos is None:
            return path_yaw
        alpha = float(np.clip(tracking_scale, 0.0, 1.0))
        yaw_error = normalize_angle(path_yaw - self._hover_origin_yaw)
        return normalize_angle(self._hover_origin_yaw + alpha * yaw_error)

    def _init_debug_publishers(self) -> None:
        if rospy is None or ObservationDebug is None:
            return
        self._obs_pub = rospy.Publisher(self.topics_cfg["observation_debug"], ObservationDebug, queue_size=10)
        self._ctrl_pub = rospy.Publisher(self.topics_cfg["controller_debug"], ControllerDebug, queue_size=10)
        self._wall_pub = rospy.Publisher(self.topics_cfg["wall_metrics"], WallMetrics, queue_size=10)

    def _init_goal_subscriber(self) -> None:
        if rospy is None or PoseStamped is None:
            return
        goal_topic = self.topics_cfg.get("goal", "/navrl/goal")
        self._goal_sub = rospy.Subscriber(goal_topic, PoseStamped, self._goal_callback, queue_size=1)
        self.logger.info("Listening for dynamic MPC goals on %s", goal_topic)

    def _goal_callback(self, msg: Any) -> None:
        goal = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float32,
        )
        if not np.isfinite(goal[:2]).all():
            self.logger.warning("Ignoring non-finite goal xy: %s", goal.tolist())
            return
        if (not np.isfinite(goal[2])) or goal[2] <= 0.0:
            goal[2] = self._hover_target_altitude()
        self._external_goal_pos = goal
        self._external_goal_stamp = self._now()
        self._goal_origin_pos = None
        self.logger.info("Received dynamic goal: %s", np.round(goal, 3).tolist())

    @staticmethod
    def _now() -> float:
        if rospy is not None:
            return rospy.Time.now().to_sec()
        return time.time()

    def _publish_debug(
        self,
        snapshot: Any,
        obs: Dict[str, Any],
        reference: Dict[str, Any],
        wall_metrics: Dict[str, float],
        filtered: Dict[str, Any],
        cost_params: np.ndarray,
        fallback_reason: str,
    ) -> None:
        if rospy is None or self._obs_pub is None:
            return
        stamp = rospy.Time.now()

        obs_msg = ObservationDebug()
        obs_msg.header.stamp = stamp
        obs_msg.state = obs["state"].astype(np.float32).tolist()
        obs_msg.lidar_flat = obs["lidar"].reshape(-1).astype(np.float32).tolist()
        obs_msg.dist_left = float(wall_metrics["dist_left"])
        obs_msg.dist_right = float(wall_metrics["dist_right"])
        obs_msg.min_wall_distance = float(wall_metrics["min_wall_distance"])
        obs_msg.e_center = float(wall_metrics.get("e_center", 0.0))
        obs_msg.risk_score = float(obs["debug"]["state_named"]["risk_score"])
        self._obs_pub.publish(obs_msg)

        wall_msg = WallMetrics()
        wall_msg.header.stamp = stamp
        wall_msg.dist_left = float(wall_metrics["dist_left"])
        wall_msg.dist_right = float(wall_metrics["dist_right"])
        wall_msg.min_wall_distance = float(wall_metrics["min_wall_distance"])
        wall_msg.e_center = float(wall_metrics.get("e_center", 0.0))
        self._wall_pub.publish(wall_msg)

        ctrl_msg = ControllerDebug()
        ctrl_msg.header.stamp = stamp
        ctrl_msg.mode = self.mode_manager.get_status().mode
        ctrl_msg.rl_enabled = bool(self.mode_manager.get_status().rl_enabled)
        ctrl_msg.cost_params = np.asarray(cost_params, dtype=np.float32).reshape(-1).tolist()
        ctrl_msg.safe_bias_y = float(filtered.get("safe_bias_y", 0.0))
        ctrl_msg.speed_scale = float(filtered.get("speed_scale", 1.0))
        ctrl_msg.risk_score = float(filtered.get("risk_score", 0.0))
        ctrl_msg.dynamic_max_speed_xy = float(filtered.get("dynamic_max_speed_xy", 0.0))
        ctrl_msg.dynamic_max_acc_xy = float(filtered.get("dynamic_max_acc_xy", 0.0))
        ctrl_msg.external_goal_active = self._external_goal_pos is not None
        ctrl_msg.goal_pos = Point(*np.asarray(reference["goal_pos"], dtype=np.float32).tolist())
        ctrl_msg.ref_pos = Point(*np.asarray(reference["ref_pos"], dtype=np.float32).tolist())
        ctrl_msg.ref_vel = Vector3(*np.asarray(reference["ref_vel"], dtype=np.float32).tolist())
        ctrl_msg.target_yaw = float(reference.get("target_yaw", 0.0))
        active_goal = (
            np.asarray(self._external_goal_pos, dtype=np.float32)
            if self._external_goal_pos is not None
            else np.asarray(filtered["preview_pos"], dtype=np.float32)
        )
        ctrl_msg.active_goal_pos = Point(*active_goal.tolist())
        ctrl_msg.preview_pos = Point(*np.asarray(filtered["preview_pos"], dtype=np.float32).tolist())
        ctrl_msg.preview_vel = Vector3(*np.asarray(filtered["preview_vel"], dtype=np.float32).tolist())
        ctrl_msg.accel_cmd = Vector3(*np.asarray(filtered["accel_cmd"], dtype=np.float32).tolist())
        ctrl_msg.desired_quat = GeoQuaternion(*np.asarray(filtered.get("desired_quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32).tolist())
        ctrl_msg.thrust_cmd = float(filtered.get("thrust_cmd", 0.0))
        ctrl_msg.command_tilt_rad = float(filtered.get("command_tilt_rad", 0.0))
        ctrl_msg.fallback_reason = fallback_reason
        self._ctrl_pub.publish(ctrl_msg)


def _load_yaml(path: str) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def _maybe_override(target: Dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        return
    target[key] = value


def _resolve_deployment_paths(deploy_cfg: Dict[str, Any], deploy_path: str) -> None:
    package_root = Path(deploy_path).resolve().parent.parent
    policy_cfg = deploy_cfg.get("policy", {})
    for key in ("model_path", "normalization_path"):
        raw_path = policy_cfg.get(key)
        if not raw_path:
            continue
        path = Path(str(raw_path))
        if not path.is_absolute():
            policy_cfg[key] = str(package_root / path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    if rospy is None:
        raise RuntimeError("rospy is required to run controller_node.py")

    rospy.init_node("navrl_controller")
    deploy_path = rospy.get_param("~deploy_config")
    topics_path = rospy.get_param("~topics_config")
    safety_path = rospy.get_param("~safety_config")

    deploy_cfg = _load_yaml(deploy_path)
    topics_cfg = _load_yaml(topics_path)
    safety_cfg = _load_yaml(safety_path)
    _resolve_deployment_paths(deploy_cfg, deploy_path)
    requested_mode = rospy.get_param("~mode", deploy_cfg.get("default_mode", "offboard_hover"))
    control_rate_hz = rospy.get_param("~control_rate_hz", deploy_cfg.get("control_rate_hz", 20.0))
    _maybe_override(deploy_cfg, "control_rate_hz", float(control_rate_hz))
    _maybe_override(deploy_cfg, "auto_request_offboard", rospy.get_param("~auto_request_offboard", deploy_cfg.get("auto_request_offboard", False)))
    _maybe_override(deploy_cfg, "auto_arm", rospy.get_param("~auto_arm", deploy_cfg.get("auto_arm", False)))
    _maybe_override(deploy_cfg, "offboard_prestream_count", rospy.get_param("~offboard_prestream_count", deploy_cfg.get("offboard_prestream_count", 40)))

    node = ControllerNode(deploy_cfg, topics_cfg, safety_cfg)
    node.mode_manager.set_mode(requested_mode, reason="launch_param")
    node.start()
    node.spin()
