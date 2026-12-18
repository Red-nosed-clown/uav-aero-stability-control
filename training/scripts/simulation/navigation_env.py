import random
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from tensordict.tensordict import TensorDict, TensorDictBase
from torchrl.data import CompositeSpec, DiscreteTensorSpec, UnboundedContinuousTensorSpec

from .isaac_env_compat import AgentSpec, IsaacEnv

_ORBIT_EXT_PATH = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "orbit"
    / "source"
    / "extensions"
    / "omni.isaac.orbit"
)
if str(_ORBIT_EXT_PATH) not in sys.path:
    sys.path.insert(0, str(_ORBIT_EXT_PATH))

import omni.isaac.orbit.sim as sim_utils
from control.batch_mpc import BatchIPC_MPC, compute_wall_risk
from omni_drones.controllers import AttitudeController
from omni_drones.robots.drone import MultirotorBase
from omni_drones.utils.torch import euler_to_quaternion, quat_axis, quaternion_to_euler
from .frames import vec_to_new_frame


class NavigationEnv(IsaacEnv):
    def __init__(self, cfg):
        print("[Navigation Environment]: Initializing Narrow Corridor Patrol Env...")

        if isinstance(cfg.env.num_envs, str):
            num_envs_str = cfg.env.num_envs.split("#", 1)[0].strip()
            cfg.env.num_envs = int(float(num_envs_str))
        if bool(getattr(cfg.env, "motor_test_enable", False)) and int(cfg.env.num_envs) != 1:
            print(f"[NavRL motor-test] forcing num_envs from {cfg.env.num_envs} to 1")
            cfg.env.num_envs = 1

        self.lidar_range = float(cfg.sensor.lidar_range)
        self.lidar_vfov = (
            max(-89.0, float(cfg.sensor.lidar_vfov[0])),
            min(89.0, float(cfg.sensor.lidar_vfov[1])),
        )
        self.lidar_vbeams = int(cfg.sensor.lidar_vbeams)
        self.lidar_hres = float(cfg.sensor.lidar_hres)
        self.lidar_hbeams = int(360 / self.lidar_hres)
        self.cost_action_dim = 7

        drone_cfg = getattr(cfg, "drone", None)
        default_axis_distance = float(getattr(drone_cfg, "axis_distance_m", 0.15)) if drone_cfg is not None else 0.15
        self.requested_rotor_radius_m = (
            float(getattr(drone_cfg, "rotor_radius_m", max(default_axis_distance * 0.30, 1e-3)))
            if drone_cfg is not None
            else max(default_axis_distance * 0.30, 1e-3)
        )

        self.shared_spawn_spacing_x = float(getattr(cfg.env, "shared_spawn_spacing_x", 4.0))
        self.shared_spawn_y = float(getattr(cfg.env, "shared_spawn_y", 0.0))
        self.spawn_y = float(getattr(cfg.env, "spawn_y", self.shared_spawn_y))
        self.goal_y = float(getattr(cfg.env, "goal_y", self.spawn_y))
        self.path_y_curve_amp = float(getattr(cfg.env, "path_y_curve_amp", 0.0))
        self.path_y_curve_cycles = float(getattr(cfg.env, "path_y_curve_cycles", 1.0))
        self.reset_pos_jitter_x = float(getattr(cfg.env, "reset_pos_jitter_x", 0.15))
        self.reset_pos_jitter_y = float(getattr(cfg.env, "reset_pos_jitter_y", 0.04))
        self.reset_yaw_jitter = float(getattr(cfg.env, "reset_yaw_jitter", 0.08))
        self.reset_vel_jitter_xy = float(getattr(cfg.env, "reset_vel_jitter_xy", 0.05))
        self.task_half_span_x = float(getattr(cfg.env, "task_half_span_x", 8.0))
        self.corridor_width_y = float(getattr(cfg.env, "corridor_half_width_y", 0.6))
        self.wall_collision_margin = float(getattr(cfg.env, "wall_collision_margin", 0.17))
        self.goal_tolerance = float(getattr(cfg.env, "goal_tolerance", 0.5))
        self.goal_bonus = float(getattr(cfg.env, "goal_bonus", 50.0))
        self.terminate_on_goal = bool(getattr(cfg.env, "terminate_on_goal", True))
        self.success_avg_tracking_error = float(getattr(cfg.env, "success_avg_tracking_error", 2.0))
        self.success_min_wall_distance = float(getattr(cfg.env, "success_min_wall_distance", 0.20))
        self.wall_thickness = 0.2
        self.wall_height = 5.0
        self.track_target_yaw = bool(getattr(cfg.env, "track_target_yaw", False))
        self.nominal_hold_position = bool(getattr(cfg.env, "nominal_hold_position", False))
        self.nominal_ref_speed = float(getattr(cfg.env, "nominal_ref_speed", 0.8))
        self.hold_altitude = float(getattr(cfg.env, "hold_altitude", 2.0))
        self.hold_kp_z = float(getattr(cfg.env, "hold_kp_z", 2.0))
        self.hold_kd_z = float(getattr(cfg.env, "hold_kd_z", 1.2))

        self.aero_crosswind_mean = float(getattr(cfg.env, "aero_crosswind_mean", 0.0))
        self.aero_crosswind_gust_amp = float(getattr(cfg.env, "aero_crosswind_gust_amp", 0.0))
        self.aero_crosswind_gust_freq = float(getattr(cfg.env, "aero_crosswind_gust_freq", 0.35))
        self.aero_env_phase_scale = float(getattr(cfg.env, "aero_env_phase_scale", 0.35))
        self.aero_xi_on = float(getattr(cfg.env, "aero_xi_on", 4.0))
        self.aero_xi_min = float(getattr(cfg.env, "aero_xi_min", 0.8))
        self.aero_phi_power = float(getattr(cfg.env, "aero_phi_power", 2.0))
        self.aero_force_envelope_gain = float(getattr(cfg.env, "aero_force_envelope_gain", 0.18))
        self.aero_moment_envelope_gain = float(getattr(cfg.env, "aero_moment_envelope_gain", 0.012))
        self.aero_crosswind_envelope_gain = float(getattr(cfg.env, "aero_crosswind_envelope_gain", 4.0))
        self.aero_crosswind_wall_coupling = float(getattr(cfg.env, "aero_crosswind_wall_coupling", 0.8))
        self.aero_wind_moment_gain = float(getattr(cfg.env, "aero_wind_moment_gain", 0.0))
        self.aero_z_force_gain = float(getattr(cfg.env, "aero_z_force_gain", 0.02))
        self.aero_noise_rho = float(getattr(cfg.env, "aero_noise_rho", 0.93))
        self.aero_noise_wall_power = float(getattr(cfg.env, "aero_noise_wall_power", 1.5))
        self.aero_force_noise_base = float(getattr(cfg.env, "aero_force_noise_base", 0.01))
        self.aero_force_noise_wall = float(getattr(cfg.env, "aero_force_noise_wall", 0.08))
        self.aero_force_noise_chi = float(getattr(cfg.env, "aero_force_noise_chi", 1.20))
        self.aero_moment_noise_base = float(getattr(cfg.env, "aero_moment_noise_base", 0.001))
        self.aero_moment_noise_wall = float(getattr(cfg.env, "aero_moment_noise_wall", 0.010))
        self.aero_moment_noise_chi = float(getattr(cfg.env, "aero_moment_noise_chi", 0.10))
        self.aero_z_noise_base = float(getattr(cfg.env, "aero_z_noise_base", 0.003))
        self.aero_z_noise_wall = float(getattr(cfg.env, "aero_z_noise_wall", 0.015))
        self.aero_z_noise_chi = float(getattr(cfg.env, "aero_z_noise_chi", 0.08))
        self.aero_force_clip = float(getattr(cfg.env, "aero_force_clip", 2.0))
        self.aero_torque_clip = float(getattr(cfg.env, "aero_torque_clip", 0.15))
        self.aero_tip_speed_floor = float(getattr(cfg.env, "aero_tip_speed_floor", 8.0))
        self.aero_chi_clip = float(getattr(cfg.env, "aero_chi_clip", 0.25))

        self.motor_test_enable = bool(getattr(cfg.env, "motor_test_enable", False))
        self.motor_test_base_cmd = float(getattr(cfg.env, "motor_test_base_cmd", -0.45))
        self.motor_test_pulse_delta = float(getattr(cfg.env, "motor_test_pulse_delta", 0.25))
        self.motor_test_pulse_steps = int(getattr(cfg.env, "motor_test_pulse_steps", 30))
        self.motor_test_rest_steps = int(getattr(cfg.env, "motor_test_rest_steps", 30))
        self.motor_test_log_interval = int(getattr(cfg.env, "motor_test_log_interval", 10))

        required_length = 2.0 * (self.task_half_span_x + 8.0)
        self.corridor_length_x = max(100.0, required_length)
        if abs(self.shared_spawn_spacing_x) > 1e-6:
            print(
                "[NavRL] shared_spawn_spacing_x is ignored in clone-safe local mode; "
                "env separation is provided by env_spacing/envs_positions."
            )

        super().__init__(cfg, cfg.headless)

        self.debug_env_idx = max(0, min(int(getattr(self.cfg.viewer, "debug_env_id", 0)), self.num_envs - 1))
        self._printed_reset_debug = False

        self.drone.initialize()
        self.init_vels = torch.zeros_like(self.drone.get_velocities())
        rotor_pos_w, _ = self.drone.rotors_view.get_world_poses()
        base_pos_w, _ = self.drone.base_link.get_world_poses()
        rotor_pos_rel = (rotor_pos_w - base_pos_w.unsqueeze(1))[0].detach().cpu().tolist()
        print(f"[NavRL rotors] rel positions env0: {rotor_pos_rel}")
        self.aero_arm_length_m = float(self.drone.params["rotor_configuration"]["arm_lengths"][0])
        self.rotor_radius_m = max(float(self.requested_rotor_radius_m), 1e-3)
        print(
            "[NavRL aero-envelope] "
            f"arm_length={self.aero_arm_length_m:.4f}m | rotor_radius={self.rotor_radius_m:.4f}m | "
            f"xi_on={self.aero_xi_on:.2f} | xi_min={self.aero_xi_min:.2f}"
        )
        print("[NavRL lidar] using analytic corridor lidar for clone-safe parallel training")

        self.lidar = None
        self.lidar_resolution = (self.lidar_vbeams, self.lidar_hbeams)
        self.lidar_h_angles = torch.deg2rad(
            torch.arange(self.lidar_hbeams, device=self.device, dtype=torch.float32) * self.lidar_hres
        )
        self.lidar_v_angles = torch.deg2rad(
            torch.linspace(self.lidar_vfov[0], self.lidar_vfov[1], self.lidar_vbeams, device=self.device)
        )

        with torch.device(self.device):
            self.target_pos = torch.zeros(self.num_envs, 1, 3)
            self.ctrl_target_pos = torch.zeros(self.num_envs, 1, 3)
            self.active_ref_pos = torch.zeros(self.num_envs, 1, 3)
            self.active_ref_vel = torch.zeros(self.num_envs, 1, 3)
            self.prev_drone_vel_w = torch.zeros(self.num_envs, 1, 3)
            self.prev_distance = torch.zeros(self.num_envs, 1)
            self.prev_goal_distance = torch.zeros(self.num_envs, 1)
            self.current_aero_force = torch.zeros(self.num_envs, 1, 3)
            self.current_aero_torque = torch.zeros(self.num_envs, 1, 3)
            self.aero_noise_state_y = torch.zeros(self.num_envs, 1)
            self.aero_noise_state_z = torch.zeros(self.num_envs, 1)
            self.aero_noise_state_roll = torch.zeros(self.num_envs, 1)
            self.last_aero_phi_left = torch.zeros(self.num_envs, 1)
            self.last_aero_phi_right = torch.zeros(self.num_envs, 1)
            self.last_aero_xi_left = torch.zeros(self.num_envs, 1)
            self.last_aero_xi_right = torch.zeros(self.num_envs, 1)
            self.last_aero_chi = torch.zeros(self.num_envs, 1)
            self.last_aero_crosswind_velocity = torch.zeros(self.num_envs, 1)
            self.last_aero_force_mean_y = torch.zeros(self.num_envs, 1)
            self.last_aero_force_noise_y = torch.zeros(self.num_envs, 1)
            self.last_aero_moment_mean_x = torch.zeros(self.num_envs, 1)
            self.last_aero_moment_noise_x = torch.zeros(self.num_envs, 1)
            self.last_aero_sigma_force_y = torch.zeros(self.num_envs, 1)
            self.last_aero_sigma_moment_x = torch.zeros(self.num_envs, 1)
            self.last_cost_params = torch.zeros(self.num_envs, self.cost_action_dim)
            self.prev_cost_params = torch.zeros(self.num_envs, self.cost_action_dim)
            self.last_safe_bias_y = torch.zeros(self.num_envs, 1)
            self.last_speed_scale = torch.ones(self.num_envs, 1)
            self.last_dynamic_max_acc_xy = torch.zeros(self.num_envs, 1)
            self.nominal_action_norm = torch.zeros(self.num_envs, 1)
            self.rl_action_norm = torch.zeros(self.num_envs, 1)
            self.final_action_norm = torch.zeros(self.num_envs, 1)
            self.episode_speed_sum = torch.zeros(self.num_envs, 1)
            self.episode_y_deviation_sum = torch.zeros(self.num_envs, 1)
            self.episode_tracking_error_sum = torch.zeros(self.num_envs, 1)
            self.episode_max_y_deviation = torch.zeros(self.num_envs, 1)
            self.episode_min_wall_distance = torch.full((self.num_envs, 1), float("inf"), device=self.device)
            self.episode_goal_step = torch.zeros(self.num_envs, 1)
            self.episode_control_effort_sum = torch.zeros(self.num_envs, 1)
            self.episode_success = torch.zeros(self.num_envs, 1)
            self.reward = torch.zeros(self.num_envs, 1)
            self.terminated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
            self.truncated = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)

        raw_mass = self.drone.params["mass"]
        self.drone_mass = raw_mass[0].item() if isinstance(raw_mass, torch.Tensor) else float(raw_mass)

        self.nominal_ctrl = BatchIPC_MPC(
            dt=self.cfg.sim.dt,
            horizon=15,
            mass=self.drone_mass,
            uav_params=self.drone.params,
            device=self.device,
            corridor_half_width=self.corridor_width_y,
            wall_margin=self.wall_collision_margin,
            mpc_cfg=getattr(self.cfg.env, "mpc", None),
        ).to(self.device)
        self.controller_max_lat_acc = float(self.nominal_ctrl.base_max_acc_xy)
        self.controller_max_lat_force = self.drone_mass * self.controller_max_lat_acc
        self.last_dynamic_max_acc_xy[:] = self.controller_max_lat_acc
        self.hold_attitude_ctrl = AttitudeController(g=9.81, uav_params=self.drone.params).to(self.device)

        self.use_aero = bool(getattr(self.cfg.env, "use_aero", False))
        self.use_rl = bool(getattr(self.cfg.env, "use_rl", False))
        self.use_noise = bool(getattr(self.cfg.env, "use_noise", False))
        self.noise_std = float(getattr(self.cfg.env, "noise_std", 0.05))

        self.cost_smooth_penalty_weight = float(getattr(self.cfg.env, "cost_smooth_penalty_weight", 0.01))
        self.near_wall_penalty_distance = float(
            getattr(self.cfg.env, "near_wall_penalty_distance", self.wall_collision_margin + 0.12)
        )
        self.near_wall_penalty_weight = float(getattr(self.cfg.env, "near_wall_penalty_weight", 8.0))
        self.risk_penalty_weight = float(getattr(self.cfg.env, "risk_penalty_weight", 2.0))
        self.risk_activation_margin = float(
            getattr(self.cfg.env.mpc, "risk_activation_margin", getattr(self.cfg.env, "risk_activate_margin", 0.20))
        )
        self.risk_speed_weight = float(
            getattr(self.cfg.env.mpc, "risk_speed_weight", getattr(self.cfg.env, "risk_speed_weight", 0.35))
        )
        self.nominal_ctrl.risk_activation_margin = self.risk_activation_margin
        self.nominal_ctrl.risk_speed_weight = self.risk_speed_weight

        self.progress_reward_scale = float(getattr(self.cfg.env, "progress_reward_scale", 2.0))
        self.goal_progress_reward_scale = float(getattr(self.cfg.env, "goal_progress_reward_scale", 10.0))
        self.velocity_alignment_reward_scale = float(
            getattr(self.cfg.env, "velocity_alignment_reward_scale", 1.2)
        )
        self.tracking_error_penalty_weight = float(getattr(self.cfg.env, "tracking_error_penalty_weight", 0.30))
        self.height_penalty_weight = float(getattr(self.cfg.env, "height_penalty_weight", 3.0))
        self.smooth_penalty_weight = float(getattr(self.cfg.env, "smooth_penalty_weight", 0.05))
        self.attitude_penalty_tilt_start = float(getattr(self.cfg.env, "attitude_penalty_tilt_start", 0.18))
        self.attitude_penalty_weight = float(getattr(self.cfg.env, "attitude_penalty_weight", 1.0))
        self.collision_penalty_weight = float(getattr(self.cfg.env, "collision_penalty_weight", 15.0))

    def _estimate_drone_inertia(self, base_params, mass_kg: float, axis_distance_m: float):
        base_mass = max(float(base_params["mass"]), 1e-6)
        base_span = max(float(base_params["l"]), 1e-6)
        scale = (float(mass_kg) / base_mass) * (float(axis_distance_m) / base_span) ** 2
        base_inertia = base_params["inertia"]
        return {
            "xx": float(base_inertia["xx"]) * scale,
            "xy": 0.0,
            "xz": 0.0,
            "yy": float(base_inertia["yy"]) * scale,
            "yz": 0.0,
            "zz": float(base_inertia["zz"]) * scale,
        }

    @staticmethod
    def _uniform_scale_tuple(scale_ratio: float):
        scale_ratio = float(scale_ratio)
        return (scale_ratio, scale_ratio, scale_ratio)

    def _apply_drone_param_overrides(self):
        drone_cfg = getattr(self.cfg, "drone", None)
        if drone_cfg is None:
            return

        mass_kg = getattr(drone_cfg, "mass_kg", None)
        axis_distance_m = getattr(drone_cfg, "axis_distance_m", None)
        inertia_override = list(getattr(drone_cfg, "inertia_override", []) or [])
        if inertia_override and len(inertia_override) != 3:
            raise ValueError("cfg.drone.inertia_override must be empty or [Ixx, Iyy, Izz].")
        if mass_kg is None and axis_distance_m is None and not inertia_override:
            return

        params = self.drone.params
        base_params = {
            "mass": float(params["mass"]),
            "l": float(params.get("l", 2.0 * float(params["rotor_configuration"]["arm_lengths"][0]))),
            "inertia": {k: float(v) for k, v in params["inertia"].items()},
            "arm_lengths": [float(v) for v in params["rotor_configuration"]["arm_lengths"]],
        }

        if mass_kg is not None:
            params["mass"] = float(mass_kg)

        scale_ratio = 1.0
        if axis_distance_m is not None:
            axis_distance_m = float(axis_distance_m)
            if axis_distance_m <= 0.0:
                raise ValueError("cfg.drone.axis_distance_m must be positive.")
            scale_ratio = axis_distance_m / max(base_params["l"], 1e-6)
            self.drone.spawn_scale = self._uniform_scale_tuple(scale_ratio)
            params["l"] = axis_distance_m
            params["rotor_configuration"]["arm_lengths"] = [
                arm_len * scale_ratio for arm_len in base_params["arm_lengths"]
            ]
        else:
            self.drone.spawn_scale = None

        inertia_source = "asset_default"
        if len(inertia_override) == 3:
            params["inertia"] = {
                "xx": float(inertia_override[0]),
                "xy": 0.0,
                "xz": 0.0,
                "yy": float(inertia_override[1]),
                "yz": 0.0,
                "zz": float(inertia_override[2]),
            }
            inertia_source = "explicit_override"
        elif (mass_kg is not None) and (axis_distance_m is not None):
            params["inertia"] = self._estimate_drone_inertia(base_params, float(mass_kg), float(axis_distance_m))
            inertia_source = "scaled_from_default_by_mass_and_axis"

        sim_axis = float(params.get("l", base_params["l"]))
        sim_arm = float(params["rotor_configuration"]["arm_lengths"][0])
        print(
            "[NavRL drone] param override | "
            f"asset_mass={base_params['mass']:.3f}kg -> sim_mass={float(params['mass']):.3f}kg | "
            f"asset_axis={base_params['l']:.3f}m -> sim_axis={sim_axis:.3f}m | "
            f"spawn_scale={scale_ratio:.4f} | "
            f"sim_arm={sim_arm:.4f}m | "
            f"inertia_source={inertia_source} | "
            f"sim_inertia={[round(float(params['inertia'][k]), 6) for k in ('xx', 'yy', 'zz')]}"
        )

    def _set_seed(self, seed: int = -1):
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _create_corridor_mesh(self, prim_path: str, visual_material):
        from omni.isaac.orbit.terrains.utils import create_prim_from_mesh

        left_wall = trimesh.creation.box(
            extents=(self.corridor_length_x, self.wall_thickness, self.wall_height)
        )
        left_wall.apply_translation(
            (0.0, self.corridor_width_y + 0.5 * self.wall_thickness, 0.5 * self.wall_height)
        )

        right_wall = trimesh.creation.box(
            extents=(self.corridor_length_x, self.wall_thickness, self.wall_height)
        )
        right_wall.apply_translation(
            (0.0, -(self.corridor_width_y + 0.5 * self.wall_thickness), 0.5 * self.wall_height)
        )

        corridor_mesh = trimesh.util.concatenate([left_wall, right_wall])
        create_prim_from_mesh(prim_path, corridor_mesh, visual_material=visual_material)

    def _design_scene(self):
        drone_model = MultirotorBase.REGISTRY[self.cfg.drone.model_name]
        cfg = drone_model.cfg_cls(force_sensor=False)
        self.drone = drone_model(cfg=cfg)
        self._apply_drone_param_overrides()
        self.drone.spawn(translations=[(0.0, 0.0, 2.0)])

        light_cfg = sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
        light_cfg.func("/World/Light", light_cfg)

        cfg_ground = sim_utils.GroundPlaneCfg(color=(0.1, 0.1, 0.1), size=(300.0, 300.0))
        cfg_ground.func("/World/defaultGroundPlane", cfg_ground, translation=(0, 0, 0.01))

        wall_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 0.8), opacity=0.9)
        self._create_corridor_mesh(f"{self.template_env_ns}/CorridorMesh", wall_mat)
        return ["/World/defaultGroundPlane"]

    def _set_specs(self):
        observation_dim = 14
        self.observation_spec = CompositeSpec(
            {
                "agents": CompositeSpec(
                    {
                        "observation": CompositeSpec(
                            {
                                "state": UnboundedContinuousTensorSpec((observation_dim,), device=self.device),
                                "lidar": UnboundedContinuousTensorSpec(
                                    (1, self.lidar_vbeams, self.lidar_hbeams), device=self.device
                                ),
                            }
                        )
                    }
                )
            }
        ).expand(self.num_envs).to(self.device)

        self.action_spec = CompositeSpec(
            {
                "agents": CompositeSpec(
                    {"action": UnboundedContinuousTensorSpec((self.cost_action_dim,), device=self.device)}
                )
            }
        ).expand(self.num_envs).to(self.device)

        self.reward_spec = CompositeSpec(
            {
                "agents": CompositeSpec(
                    {"reward": UnboundedContinuousTensorSpec((1,), device=self.device)}
                )
            }
        ).expand(self.num_envs).to(self.device)

        self.done_spec = CompositeSpec(
            {
                "done": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                "terminated": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                "truncated": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
            }
        ).expand(self.num_envs).to(self.device)

        stats_spec = CompositeSpec(
            {
                "return": UnboundedContinuousTensorSpec(1, device=self.device),
                "episode_len": UnboundedContinuousTensorSpec(1, device=self.device),
                "reach_goal": UnboundedContinuousTensorSpec(1, device=self.device),
                "goal_reached": UnboundedContinuousTensorSpec(1, device=self.device),
                "success": UnboundedContinuousTensorSpec(1, device=self.device),
                "is_success_reach": UnboundedContinuousTensorSpec(1, device=self.device),
                "is_success_track_ok": UnboundedContinuousTensorSpec(1, device=self.device),
                "is_success_safe_ok": UnboundedContinuousTensorSpec(1, device=self.device),
                "is_success_no_collision": UnboundedContinuousTensorSpec(1, device=self.device),
                "collision": UnboundedContinuousTensorSpec(1, device=self.device),
                "collision_lidar": UnboundedContinuousTensorSpec(1, device=self.device),
                "collision_wall": UnboundedContinuousTensorSpec(1, device=self.device),
                "truncated": UnboundedContinuousTensorSpec(1, device=self.device),
                "tracking_error": UnboundedContinuousTensorSpec(1, device=self.device),
                "goal_error": UnboundedContinuousTensorSpec(1, device=self.device),
                "tracking_error_x": UnboundedContinuousTensorSpec(1, device=self.device),
                "tracking_error_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "tracking_error_z": UnboundedContinuousTensorSpec(1, device=self.device),
                "avg_tracking_error": UnboundedContinuousTensorSpec(1, device=self.device),
                "y_deviation": UnboundedContinuousTensorSpec(1, device=self.device),
                "avg_y_deviation": UnboundedContinuousTensorSpec(1, device=self.device),
                "max_y_deviation": UnboundedContinuousTensorSpec(1, device=self.device),
                "dist_left": UnboundedContinuousTensorSpec(1, device=self.device),
                "dist_right": UnboundedContinuousTensorSpec(1, device=self.device),
                "min_wall_distance": UnboundedContinuousTensorSpec(1, device=self.device),
                "episode_min_wall_distance": UnboundedContinuousTensorSpec(1, device=self.device),
                "min_lidar_distance": UnboundedContinuousTensorSpec(1, device=self.device),
                "avg_speed": UnboundedContinuousTensorSpec(1, device=self.device),
                "reward_total": UnboundedContinuousTensorSpec(1, device=self.device),
                "reward_progress": UnboundedContinuousTensorSpec(1, device=self.device),
                "reward_goal_progress": UnboundedContinuousTensorSpec(1, device=self.device),
                "reward_vel": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_tracking": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_height": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_attitude": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_smooth": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_cost_smooth": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_near_wall": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_risk": UnboundedContinuousTensorSpec(1, device=self.device),
                "penalty_collision": UnboundedContinuousTensorSpec(1, device=self.device),
                "reward_bonus": UnboundedContinuousTensorSpec(1, device=self.device),
                "avg_reward": UnboundedContinuousTensorSpec(1, device=self.device),
                "goal_time": UnboundedContinuousTensorSpec(1, device=self.device),
                "effort_nominal": UnboundedContinuousTensorSpec(1, device=self.device),
                "effort_rl": UnboundedContinuousTensorSpec(1, device=self.device),
                "effort_final": UnboundedContinuousTensorSpec(1, device=self.device),
                "control_effort": UnboundedContinuousTensorSpec(1, device=self.device),
                "avg_control_effort": UnboundedContinuousTensorSpec(1, device=self.device),
                "e_center": UnboundedContinuousTensorSpec(1, device=self.device),
                "d_margin": UnboundedContinuousTensorSpec(1, device=self.device),
                "risk_score": UnboundedContinuousTensorSpec(1, device=self.device),
                "safe_bias_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "adaptive_speed_scale": UnboundedContinuousTensorSpec(1, device=self.device),
                "controller_max_lat_acc": UnboundedContinuousTensorSpec(1, device=self.device),
                "controller_max_lat_force": UnboundedContinuousTensorSpec(1, device=self.device),
                "disturbance_to_control_ratio": UnboundedContinuousTensorSpec(1, device=self.device),
                "control_margin_lat_acc": UnboundedContinuousTensorSpec(1, device=self.device),
                "disturbance_y_acc": UnboundedContinuousTensorSpec(1, device=self.device),
                "disturbance_norm_acc": UnboundedContinuousTensorSpec(1, device=self.device),
                "measured_lat_acc": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_force_x": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_force_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_force_z": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_force_norm": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_torque_x": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_torque_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_torque_z": UnboundedContinuousTensorSpec(1, device=self.device),
                "aerodynamic_torque_norm": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_xi_left": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_xi_right": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_phi_left": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_phi_right": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_phi_active_rate": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_crosswind_velocity": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_chi": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_force_mean_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_force_noise_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_moment_mean_x": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_moment_noise_x": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_sigma_force_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "aero_sigma_moment_x": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_delta_q_y": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_delta_q_v": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_delta_r_u": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_w_left": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_w_right": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_w_emergency": UnboundedContinuousTensorSpec(1, device=self.device),
                "cost_w_speed": UnboundedContinuousTensorSpec(1, device=self.device),
            }
        ).expand(self.num_envs).to(self.device)

        info_spec = CompositeSpec(
            {"drone_state": UnboundedContinuousTensorSpec((1, 13), device=self.device)}
        ).expand(self.num_envs).to(self.device)

        self.agent_spec["drone"] = AgentSpec(
            "drone",
            1,
            observation_key=("agents", "observation"),
            action_key=("agents", "action"),
            reward_key=("agents", "reward"),
            state_key=("info", "drone_state"),
        )

        self.observation_spec["stats"] = stats_spec
        self.observation_spec["info"] = info_spec
        self.stats = stats_spec.zero()
        self.info = info_spec.zero()

    def _lane_center_x(self, env_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((env_ids.shape[0], 1), device=self.device, dtype=torch.float32)

    def _leg_y_bounds(self, lane_center_x: torch.Tensor, goal_x: torch.Tensor):
        spawn_y = torch.full_like(goal_x, self.spawn_y)
        goal_y = torch.full_like(goal_x, self.goal_y)
        moving_positive = goal_x >= lane_center_x
        leg_start_y = torch.where(moving_positive, spawn_y, goal_y)
        leg_goal_y = torch.where(moving_positive, goal_y, spawn_y)
        return leg_start_y, leg_goal_y

    def _curve_y_offset(self, progress: torch.Tensor) -> torch.Tensor:
        if self.path_y_curve_amp == 0.0:
            return torch.zeros_like(progress)
        return self.path_y_curve_amp * torch.sin(np.pi * self.path_y_curve_cycles * progress)

    def _compute_reference_target(self, ref_pos: torch.Tensor, mission_target_pos: torch.Tensor, env_ids: torch.Tensor = None):
        if env_ids is None:
            env_ids = torch.arange(ref_pos.shape[0], device=self.device, dtype=torch.long)
        lane_center_x = self._lane_center_x(env_ids)
        goal_x = mission_target_pos[:, 0:1]
        start_x = 2.0 * lane_center_x - goal_x
        leg_start_y, leg_goal_y = self._leg_y_bounds(lane_center_x, goal_x)

        denom = goal_x - start_x
        denom = torch.where(denom.abs() < 1e-6, torch.ones_like(denom), denom)
        progress = ((ref_pos[:, 0:1] - start_x) / denom).clamp(0.0, 1.0)

        leg_length = torch.sqrt((goal_x - start_x) ** 2 + (leg_goal_y - leg_start_y) ** 2).clamp_min(1e-6)
        progress_step = (self.nominal_ref_speed * self.dt) / leg_length
        next_progress = (progress + progress_step).clamp(0.0, 1.0)

        next_x = start_x + (goal_x - start_x) * next_progress
        next_y = leg_start_y + (leg_goal_y - leg_start_y) * next_progress + self._curve_y_offset(next_progress)
        next_z = mission_target_pos[:, 2:3]
        target_pos = torch.cat([next_x, next_y, next_z], dim=-1)
        target_vel = (target_pos - ref_pos) / max(self.dt, 1e-6)
        return target_pos, target_vel

    def reset_target(self, env_ids: torch.Tensor):
        target_pos = torch.zeros(env_ids.size(0), 1, 3, device=self.device)
        lane_center_x = self._lane_center_x(env_ids)
        target_pos[:, 0, 0] = lane_center_x.squeeze(-1) + self.task_half_span_x
        target_pos[:, 0, 1] = self.goal_y
        target_pos[:, 0, 2] = 2.0
        self.target_pos[env_ids] = target_pos

    def _reset_idx(self, env_ids: torch.Tensor):
        self.drone._reset_idx(env_ids, self.training)
        self.reset_target(env_ids)

        pos = torch.zeros(len(env_ids), 1, 3, device=self.device)
        lane_center_x = self._lane_center_x(env_ids)
        pos[:, 0, 0] = lane_center_x.squeeze(-1) - self.task_half_span_x
        pos[:, 0, 1] = self.spawn_y
        pos[:, 0, 2] = 2.0

        if self.reset_pos_jitter_x > 0.0:
            pos[:, 0, 0] += (torch.rand(len(env_ids), device=self.device) * 2.0 - 1.0) * self.reset_pos_jitter_x
        if self.reset_pos_jitter_y > 0.0:
            pos[:, 0, 1] += (torch.rand(len(env_ids), device=self.device) * 2.0 - 1.0) * self.reset_pos_jitter_y
            safe_half_width = max(self.corridor_width_y - self.wall_collision_margin - 0.02, 0.0)
            pos[:, 0, 1] = pos[:, 0, 1].clamp(min=-safe_half_width, max=safe_half_width)

        self.ctrl_target_pos[env_ids] = pos.clone()
        initial_ref_pos, initial_ref_vel = self._compute_reference_target(
            pos.squeeze(1), self.target_pos[env_ids].squeeze(1), env_ids=env_ids
        )
        self.active_ref_pos[env_ids] = initial_ref_pos.unsqueeze(1)
        self.active_ref_vel[env_ids] = initial_ref_vel.unsqueeze(1)

        rpy = torch.zeros(len(env_ids), 1, 3, device=self.device)
        if self.reset_yaw_jitter > 0.0:
            rpy[..., 2] = (torch.rand(len(env_ids), 1, device=self.device) * 2.0 - 1.0) * self.reset_yaw_jitter
        rot = euler_to_quaternion(rpy)
        world_pos = pos + self.envs_positions[env_ids].unsqueeze(1)
        self.drone.set_world_poses(world_pos, rot, env_ids)

        reset_vels = self.init_vels[env_ids].clone()
        if self.reset_vel_jitter_xy > 0.0:
            reset_vels[..., 0:2] += (torch.rand_like(reset_vels[..., 0:2]) * 2.0 - 1.0) * self.reset_vel_jitter_xy
        self.drone.set_velocities(reset_vels, env_ids)

        if (not self._printed_reset_debug) and (env_ids == 0).any():
            show_count = min(4, self.num_envs)
            preview_ids = torch.arange(show_count, device=self.device, dtype=torch.long)
            preview_origins = self.envs_positions[preview_ids].detach().cpu().tolist()
            print(f"[NavRL reset] env origins (first {show_count} envs): {preview_origins}")
            self._printed_reset_debug = True

        rpos_init = self.active_ref_pos[env_ids] - pos
        goal_rpos_init = self.target_pos[env_ids] - pos
        self.prev_drone_vel_w[env_ids] = 0.0
        self.prev_distance[env_ids] = rpos_init.norm(dim=-1)
        self.prev_goal_distance[env_ids] = goal_rpos_init.norm(dim=-1)
        self.current_aero_force[env_ids] = 0.0
        self.current_aero_torque[env_ids] = 0.0
        self.aero_noise_state_y[env_ids] = 0.0
        self.aero_noise_state_z[env_ids] = 0.0
        self.aero_noise_state_roll[env_ids] = 0.0
        self.last_aero_phi_left[env_ids] = 0.0
        self.last_aero_phi_right[env_ids] = 0.0
        self.last_aero_xi_left[env_ids] = 0.0
        self.last_aero_xi_right[env_ids] = 0.0
        self.last_aero_chi[env_ids] = 0.0
        self.last_aero_crosswind_velocity[env_ids] = 0.0
        self.last_aero_force_mean_y[env_ids] = 0.0
        self.last_aero_force_noise_y[env_ids] = 0.0
        self.last_aero_moment_mean_x[env_ids] = 0.0
        self.last_aero_moment_noise_x[env_ids] = 0.0
        self.last_aero_sigma_force_y[env_ids] = 0.0
        self.last_aero_sigma_moment_x[env_ids] = 0.0
        self.last_cost_params[env_ids] = 0.0
        self.prev_cost_params[env_ids] = 0.0
        self.last_safe_bias_y[env_ids] = 0.0
        self.last_speed_scale[env_ids] = 1.0
        self.last_dynamic_max_acc_xy[env_ids] = self.controller_max_lat_acc
        self.nominal_action_norm[env_ids] = 0.0
        self.rl_action_norm[env_ids] = 0.0
        self.final_action_norm[env_ids] = 0.0
        self.episode_speed_sum[env_ids] = 0.0
        self.episode_y_deviation_sum[env_ids] = 0.0
        self.episode_tracking_error_sum[env_ids] = 0.0
        self.episode_max_y_deviation[env_ids] = 0.0
        self.episode_min_wall_distance[env_ids] = float("inf")
        self.episode_goal_step[env_ids] = 0.0
        self.episode_control_effort_sum[env_ids] = 0.0
        self.episode_success[env_ids] = 0.0
        self.reward[env_ids] = 0.0
        self.terminated[env_ids] = False
        self.truncated[env_ids] = False
        if hasattr(self.drone, "external_forces"):
            self.drone.external_forces[env_ids] = 0.0
        if hasattr(self.drone, "external_torques"):
            self.drone.external_torques[env_ids] = 0.0
        self.info["drone_state"][env_ids] = 0.0
        for key in self.stats.keys():
            self.stats[key][env_ids] = 0.0

    def _wall_envelope_activation(self, xi: torch.Tensor):
        xi_min = max(float(self.aero_xi_min), 1e-6)
        xi_on = max(float(self.aero_xi_on), xi_min + 1e-6)
        ramp = ((xi_on - xi) / (xi_on - xi_min)).clamp(0.0, 1.0)
        phi = ramp.pow(float(self.aero_phi_power))
        phi = torch.where(xi <= xi_min, torch.ones_like(phi), phi)
        phi = torch.where(xi >= xi_on, torch.zeros_like(phi), phi)
        return phi.clamp(0.0, 1.0)

    def _update_ar1_noise(self, state: torch.Tensor, sigma: torch.Tensor):
        rho = float(max(min(self.aero_noise_rho, 0.999), -0.999))
        sigma = sigma.clamp_min(0.0)
        innovation = sigma * (max(1.0 - rho**2, 0.0) ** 0.5) * torch.randn_like(state)
        return rho * state + innovation

    def _zero_aero_diagnostics(self, reference: torch.Tensor):
        zeros = torch.zeros_like(reference)
        return {
            "phi_left": zeros,
            "phi_right": zeros,
            "xi_left": zeros,
            "xi_right": zeros,
            "crosswind_velocity": zeros,
            "chi": zeros,
            "force_mean_y": zeros,
            "force_noise_y": zeros,
            "moment_mean_x": zeros,
            "moment_noise_x": zeros,
            "sigma_force_y": zeros,
            "sigma_moment_x": zeros,
        }

    def _compute_disturbance_envelope(self):
        forces = torch.zeros_like(self.root_state[..., :3])
        torques = torch.zeros_like(self.root_state[..., :3])
        reference = self.root_state[..., 0].reshape(self.num_envs, 1)
        diagnostics = self._zero_aero_diagnostics(reference)

        if not self.use_aero:
            self.aero_noise_state_y.zero_()
            self.aero_noise_state_z.zero_()
            self.aero_noise_state_roll.zero_()
            return forces, torques, diagnostics

        y_pos = self.root_state[..., 1].reshape(self.num_envs, 1)
        dist_left_center = torch.clamp(self.corridor_width_y - y_pos, min=0.0)
        dist_right_center = torch.clamp(y_pos + self.corridor_width_y, min=0.0)
        wall_gap_left = (dist_left_center - self.aero_arm_length_m - self.rotor_radius_m).clamp_min(0.0)
        wall_gap_right = (dist_right_center - self.aero_arm_length_m - self.rotor_radius_m).clamp_min(0.0)
        xi_left = wall_gap_left / max(self.rotor_radius_m, 1e-6)
        xi_right = wall_gap_right / max(self.rotor_radius_m, 1e-6)
        phi_left = self._wall_envelope_activation(xi_left)
        phi_right = self._wall_envelope_activation(xi_right)
        wall_intensity = torch.maximum(phi_left, phi_right)

        time = self.progress_buf.float().unsqueeze(-1) * self.dt
        env_phase = torch.arange(self.num_envs, device=self.device, dtype=forces.dtype).unsqueeze(-1) * self.aero_env_phase_scale
        gust_phase = 2.0 * np.pi * self.aero_crosswind_gust_freq * time + env_phase
        crosswind_velocity = self.aero_crosswind_mean + self.aero_crosswind_gust_amp * torch.sin(gust_phase)

        rotor_speed = self.drone.throttle.abs() * self.drone.MAX_ROT_VEL.view(1, 1, -1)
        mean_rotor_speed = rotor_speed.mean(dim=-1)
        tip_speed = (mean_rotor_speed * self.rotor_radius_m).clamp_min(self.aero_tip_speed_floor)
        chi_signed = (crosswind_velocity / tip_speed).clamp(-self.aero_chi_clip, self.aero_chi_clip)
        chi = chi_signed.abs()

        # Left wall is at +y and right wall is at -y; positive gain models wall suction toward the nearer wall.
        mu_wall_y = self.aero_force_envelope_gain * (phi_left - phi_right)
        mu_crosswind_y = self.aero_crosswind_envelope_gain * chi_signed * (
            1.0 + self.aero_crosswind_wall_coupling * wall_intensity
        )
        mu_force_y = mu_wall_y + mu_crosswind_y
        mu_force_z = self.aero_z_force_gain * wall_intensity
        mu_moment_x = self.aero_moment_envelope_gain * (phi_right - phi_left) + self.aero_wind_moment_gain * chi_signed

        wall_noise_gain = wall_intensity.pow(self.aero_noise_wall_power)
        sigma_force_y = self.aero_force_noise_base + self.aero_force_noise_wall * wall_noise_gain + self.aero_force_noise_chi * chi
        sigma_force_z = self.aero_z_noise_base + self.aero_z_noise_wall * wall_noise_gain + self.aero_z_noise_chi * chi
        sigma_moment_x = self.aero_moment_noise_base + self.aero_moment_noise_wall * wall_noise_gain + self.aero_moment_noise_chi * chi

        self.aero_noise_state_y = self._update_ar1_noise(self.aero_noise_state_y, sigma_force_y)
        self.aero_noise_state_z = self._update_ar1_noise(self.aero_noise_state_z, sigma_force_z)
        self.aero_noise_state_roll = self._update_ar1_noise(self.aero_noise_state_roll, sigma_moment_x)

        total_force_y = mu_force_y + self.aero_noise_state_y
        total_force_z = mu_force_z + self.aero_noise_state_z
        total_moment_x = mu_moment_x + self.aero_noise_state_roll

        body_x_world = quat_axis(self.root_state[..., 3:7], axis=0)
        forces[..., 1:2] = total_force_y.unsqueeze(-1)
        forces[..., 2:3] = total_force_z.unsqueeze(-1)
        torques[:] = body_x_world * total_moment_x.unsqueeze(-1)

        diagnostics = {
            "phi_left": phi_left,
            "phi_right": phi_right,
            "xi_left": xi_left,
            "xi_right": xi_right,
            "crosswind_velocity": crosswind_velocity,
            "chi": chi,
            "force_mean_y": mu_force_y,
            "force_noise_y": self.aero_noise_state_y.clone(),
            "moment_mean_x": mu_moment_x,
            "moment_noise_x": self.aero_noise_state_roll.clone(),
            "sigma_force_y": sigma_force_y,
            "sigma_moment_x": sigma_moment_x,
        }
        return forces, torques, diagnostics

    def _apply_corridor_aerodynamics(self):
        forces, torques, diagnostics = self._compute_disturbance_envelope()

        if self.use_noise:
            residual_force = torch.zeros_like(forces)
            residual_force[..., 1:3] = torch.randn_like(residual_force[..., 1:3]) * self.noise_std
            forces = forces + residual_force

        forces = torch.nan_to_num(
            forces, nan=0.0, posinf=self.aero_force_clip, neginf=-self.aero_force_clip
        ).clamp(min=-self.aero_force_clip, max=self.aero_force_clip)
        torques = torch.nan_to_num(
            torques, nan=0.0, posinf=self.aero_torque_clip, neginf=-self.aero_torque_clip
        ).clamp(min=-self.aero_torque_clip, max=self.aero_torque_clip)

        self.current_aero_force = forces.clone()
        self.current_aero_torque = torques.clone()
        self.last_aero_phi_left = diagnostics["phi_left"].clone()
        self.last_aero_phi_right = diagnostics["phi_right"].clone()
        self.last_aero_xi_left = diagnostics["xi_left"].clone()
        self.last_aero_xi_right = diagnostics["xi_right"].clone()
        self.last_aero_crosswind_velocity = diagnostics["crosswind_velocity"].clone()
        self.last_aero_chi = diagnostics["chi"].clone()
        self.last_aero_force_mean_y = diagnostics["force_mean_y"].clone()
        self.last_aero_force_noise_y = diagnostics["force_noise_y"].clone()
        self.last_aero_moment_mean_x = diagnostics["moment_mean_x"].clone()
        self.last_aero_moment_noise_x = diagnostics["moment_noise_x"].clone()
        self.last_aero_sigma_force_y = diagnostics["sigma_force_y"].clone()
        self.last_aero_sigma_moment_x = diagnostics["sigma_moment_x"].clone()

        if hasattr(self.drone, "external_forces"):
            self.drone.external_forces[:] = forces
        if hasattr(self.drone, "external_torques"):
            self.drone.external_torques[:] = torques

    def _compute_analytic_lidar_scan(self, local_pos: torch.Tensor, yaw: torch.Tensor):
        y0 = local_pos[..., 1].reshape(self.num_envs, 1, 1)
        yaw = yaw.reshape(self.num_envs, 1, 1)
        h = self.lidar_h_angles.view(1, 1, self.lidar_hbeams)
        v = self.lidar_v_angles.view(1, self.lidar_vbeams, 1)

        ray_y = torch.cos(v) * torch.sin(yaw + h)
        inf = torch.full_like(ray_y, float("inf"))
        eps = 1e-6

        t_left = torch.where(ray_y > eps, (self.corridor_width_y - y0) / ray_y, inf)
        t_right = torch.where(ray_y < -eps, (-self.corridor_width_y - y0) / ray_y, inf)
        ray_dist = torch.minimum(t_left, t_right)
        ray_dist = torch.where(ray_dist > 0.0, ray_dist, inf).clamp_max(self.lidar_range)

        lidar_scan = (self.lidar_range - ray_dist) / self.lidar_range
        min_lidar_distance = ray_dist.amin(dim=(1, 2)).unsqueeze(-1)
        return lidar_scan.unsqueeze(1), min_lidar_distance

    def _pre_sim_step(self, tensordict: TensorDictBase):
        self.root_state = self.drone.get_state(env_frame=True)
        self._apply_corridor_aerodynamics()

        raw_cost_action = tensordict["agents", "action"]
        if raw_cost_action.dim() == 3:
            raw_cost_action = raw_cost_action.squeeze(1)

        if not self.use_rl:
            raw_cost_action = torch.zeros_like(raw_cost_action)

        cost_params = raw_cost_action.clamp(
            min=-self.cfg.algo.actor.action_limit,
            max=self.cfg.algo.actor.action_limit,
        )
        self.last_cost_params = cost_params.clone()

        root_state_for_ctrl = self.root_state[..., :13].squeeze(1)
        current_pos = root_state_for_ctrl[..., :3]
        mission_target_pos = self.target_pos.squeeze(1)

        if self.motor_test_enable and (not self.use_rl):
            num_rotors = self.drone.num_rotors
            cycle_steps = max(1, self.motor_test_pulse_steps + self.motor_test_rest_steps)
            step_idx = self.progress_buf.long()
            rotor_idx = (step_idx // cycle_steps) % num_rotors
            phase = step_idx % cycle_steps
            in_pulse = phase < self.motor_test_pulse_steps

            test_actions = torch.full(
                (self.num_envs, 1, num_rotors),
                self.motor_test_base_cmd,
                device=self.device,
                dtype=root_state_for_ctrl.dtype,
            )
            for ridx in range(num_rotors):
                env_mask = (rotor_idx == ridx) & in_pulse
                if env_mask.any():
                    test_actions[env_mask, 0, ridx] = self.motor_test_base_cmd + self.motor_test_pulse_delta

            test_actions = torch.clamp(test_actions, -1.0, 1.0)
            self.nominal_action_norm = test_actions.norm(dim=-1)
            self.rl_action_norm = torch.zeros_like(self.nominal_action_norm)
            self.final_action_norm = test_actions.norm(dim=-1)
            self.last_safe_bias_y.zero_()
            self.last_speed_scale.fill_(1.0)
            self.last_dynamic_max_acc_xy.fill_(self.controller_max_lat_acc)
            self.drone.apply_action(test_actions)

            dbg = self.debug_env_idx
            if self.motor_test_log_interval > 0 and (int(step_idx[dbg].item()) % self.motor_test_log_interval == 0):
                dbg_rotor = int(rotor_idx[dbg].item())
                dbg_in_pulse = bool(in_pulse[dbg].item())
                dbg_cmd = test_actions[dbg, 0].detach().cpu().tolist()
                dbg_ang_vel = root_state_for_ctrl[dbg, 10:13].detach().cpu().tolist()
                print(
                    f"[MotorTest] step={int(step_idx[dbg].item())} env={dbg} "
                    f"rotor={dbg_rotor} pulse={dbg_in_pulse} cmd={dbg_cmd} "
                    f"ang_vel_xyz={[round(v, 4) for v in dbg_ang_vel]}"
                )
            return

        if self.nominal_hold_position and (not self.use_rl):
            z = current_pos[..., 2:3]
            vz = root_state_for_ctrl[..., 9:10]
            z_err = self.hold_altitude - z
            thrust = self.drone_mass * (9.81 + self.hold_kp_z * z_err - self.hold_kd_z * vz)
            thrust = torch.clamp(
                thrust,
                min=0.35 * self.drone_mass * 9.81,
                max=1.8 * self.drone_mass * 9.81,
            )
            final_motor_thrusts = self.hold_attitude_ctrl(
                root_state_for_ctrl,
                target_thrust=thrust,
                target_yaw_rate=torch.zeros_like(thrust),
                target_roll=torch.zeros_like(thrust),
                target_pitch=torch.zeros_like(thrust),
            )
            if final_motor_thrusts.dim() == 2:
                final_motor_thrusts = final_motor_thrusts.unsqueeze(1)
            final_motor_thrusts = torch.clamp(final_motor_thrusts, -1.0, 1.0)

            self.active_ref_pos[:] = current_pos.unsqueeze(1)
            self.active_ref_vel.zero_()
            self.nominal_action_norm = final_motor_thrusts.norm(dim=-1)
            self.rl_action_norm = torch.zeros_like(self.nominal_action_norm)
            self.final_action_norm = final_motor_thrusts.norm(dim=-1)
            self.last_safe_bias_y.zero_()
            self.last_speed_scale.fill_(1.0)
            self.last_dynamic_max_acc_xy.fill_(self.controller_max_lat_acc)
            self.drone.apply_action(final_motor_thrusts)
            return

        if self.nominal_hold_position:
            target_pos = current_pos
            target_vel = torch.zeros_like(target_pos)
            self.active_ref_pos[:] = target_pos.unsqueeze(1)
            self.active_ref_vel.zero_()
        else:
            ref_pos = self.ctrl_target_pos.squeeze(1)
            target_pos, target_vel = self._compute_reference_target(ref_pos, mission_target_pos)
            self.ctrl_target_pos[:] = target_pos.unsqueeze(1)
            self.active_ref_pos[:] = target_pos.unsqueeze(1)
            self.active_ref_vel[:] = target_vel.unsqueeze(1)

        diff = target_pos - current_pos
        if self.track_target_yaw:
            target_yaw = torch.atan2(diff[..., 1], diff[..., 0]).unsqueeze(-1)
        else:
            target_yaw = torch.zeros(diff.shape[0], 1, device=self.device)

        nominal_motor_thrusts = self.nominal_ctrl(
            root_state_for_ctrl,
            target_pos=target_pos,
            target_vel=target_vel,
            target_yaw=target_yaw,
            cost_params=None,
        )
        final_motor_thrusts = nominal_motor_thrusts
        if self.use_rl:
            final_motor_thrusts = self.nominal_ctrl(
                root_state_for_ctrl,
                target_pos=target_pos,
                target_vel=target_vel,
                target_yaw=target_yaw,
                cost_params=cost_params,
            )

        if nominal_motor_thrusts.dim() == 2:
            nominal_motor_thrusts = nominal_motor_thrusts.unsqueeze(1)
        if final_motor_thrusts.dim() == 2:
            final_motor_thrusts = final_motor_thrusts.unsqueeze(1)

        final_motor_thrusts = torch.clamp(final_motor_thrusts, -1.0, 1.0)
        self.nominal_action_norm = nominal_motor_thrusts.norm(dim=-1)
        self.rl_action_norm = cost_params.norm(dim=-1, keepdim=True)
        self.final_action_norm = final_motor_thrusts.norm(dim=-1)
        self.last_safe_bias_y = self.nominal_ctrl.last_safe_bias_y.clone()
        self.last_speed_scale = self.nominal_ctrl.last_speed_scale.clone()
        self.last_dynamic_max_acc_xy = self.nominal_ctrl.last_dynamic_max_acc_xy.clone()
        self.drone.apply_action(final_motor_thrusts)

    def _post_sim_step(self, tensordict: TensorDictBase):
        return

    def _collect_step_context(self):
        self.root_state = self.drone.get_state(env_frame=True)
        self.info["drone_state"][:] = self.root_state[..., :13]

        quat = self.root_state[..., 3:7].squeeze(1)
        rpy = quaternion_to_euler(quat).unsqueeze(1)
        lidar_scan, min_lidar_distance = self._compute_analytic_lidar_scan(self.root_state[..., :3], rpy[..., 2])

        ref_pos = self.active_ref_pos
        goal_pos = self.target_pos
        rpos = ref_pos - self.root_state[..., :3]
        goal_rpos = goal_pos - self.root_state[..., :3]
        distance = rpos.norm(dim=-1).reshape(self.num_envs, 1)
        goal_distance = goal_rpos.norm(dim=-1).reshape(self.num_envs, 1)
        distance_2d = rpos[..., :2].norm(dim=-1).reshape(self.num_envs, 1, 1)
        distance_z = rpos[..., 2:3]

        target_dir = self.active_ref_vel.clone()
        target_dir[..., 2] = 0.0
        fallback_dir = goal_rpos.clone()
        fallback_dir[..., 2] = 0.0
        use_fallback = target_dir.norm(dim=-1, keepdim=True) < 1e-6
        target_dir = torch.where(use_fallback, fallback_dir, target_dir)
        default_dir = torch.zeros_like(target_dir)
        default_dir[..., 0] = 1.0
        target_dir = torch.where(target_dir.norm(dim=-1, keepdim=True) < 1e-6, default_dir, target_dir)

        rpos_unit = rpos / distance.view(self.num_envs, 1, 1).clamp_min(1e-6)
        rpos_unit_g = vec_to_new_frame(rpos_unit, target_dir)
        rpos_g = vec_to_new_frame(rpos, target_dir)
        vel_w = self.root_state[..., 7:10]
        vel_g = vec_to_new_frame(vel_w, target_dir)

        tracking_error_x = rpos_g[..., 0:1].abs()
        tracking_error_y = rpos_g[..., 1:2].abs()
        tracking_error_z = rpos_g[..., 2:3].abs()
        y_deviation = tracking_error_y.clone()

        y_pos = self.root_state[..., 1].reshape(self.num_envs, 1)
        dist_left = torch.clamp(self.corridor_width_y - y_pos, min=0.0)
        dist_right = torch.clamp(y_pos + self.corridor_width_y, min=0.0)
        current_speed = vel_w[..., :2].norm(dim=-1).reshape(self.num_envs, 1)
        risk_score, min_wall_distance, wall_proximity, speed_ratio, d_margin = compute_wall_risk(
            dist_left=dist_left,
            dist_right=dist_right,
            speed_xy=current_speed,
            wall_margin=self.wall_collision_margin,
            activation_margin=self.risk_activation_margin,
            max_speed_xy=self.nominal_ctrl.base_max_speed_xy,
            speed_weight=self.risk_speed_weight,
        )
        e_center = (y_pos / max(self.corridor_width_y, 1e-6)).clamp(-1.5, 1.5)
        tilt_angle = torch.sqrt(rpy[..., 0:1] ** 2 + rpy[..., 1:2] ** 2).reshape(self.num_envs, 1)
        measured_lat_acc = (
            self.root_state[..., 8].reshape(self.num_envs, 1)
            - self.prev_drone_vel_w[..., 1].reshape(self.num_envs, 1)
        ) / max(self.dt, 1e-6)

        controller_max_lat_acc = self.last_dynamic_max_acc_xy.clone()
        controller_max_lat_force = controller_max_lat_acc * self.drone_mass
        disturbance_force = self.current_aero_force.clone()
        disturbance_torque = self.current_aero_torque.clone()
        disturbance_y_acc = disturbance_force[..., 1].reshape(self.num_envs, 1) / max(self.drone_mass, 1e-6)
        disturbance_norm_acc = disturbance_force.norm(dim=-1).reshape(self.num_envs, 1) / max(self.drone_mass, 1e-6)
        disturbance_to_control_ratio = disturbance_y_acc.abs() / controller_max_lat_acc.clamp_min(1e-6)
        control_margin_lat_acc = controller_max_lat_acc - disturbance_y_acc.abs()

        drone_state = torch.cat(
            [
                rpos_unit_g,
                distance_2d,
                distance_z,
                vel_g,
                dist_left.unsqueeze(-1),
                dist_right.unsqueeze(-1),
                e_center.unsqueeze(-1),
                d_margin.unsqueeze(-1),
                current_speed.unsqueeze(-1),
                risk_score.unsqueeze(-1),
            ],
            dim=-1,
        ).squeeze(1)

        collision_lidar = min_lidar_distance <= self.wall_collision_margin
        collision_wall = min_wall_distance <= self.wall_collision_margin
        collision = collision_lidar | collision_wall
        reach_goal = goal_distance <= self.goal_tolerance
        below_bound = self.root_state[..., 2].reshape(self.num_envs, 1) < 0.2
        above_bound = self.root_state[..., 2].reshape(self.num_envs, 1) > 4.0
        terminated = collision | below_bound | above_bound
        if self.terminate_on_goal:
            terminated = terminated | reach_goal
        truncated = (self.progress_buf >= self.max_episode_length).unsqueeze(-1)

        context = {
            "obs_state": drone_state,
            "lidar_scan": lidar_scan,
            "rpy": rpy,
            "rpos": rpos,
            "goal_rpos": goal_rpos,
            "target_dir": target_dir,
            "vel_w": vel_w,
            "distance": distance,
            "goal_distance": goal_distance,
            "tracking_error_x": tracking_error_x.reshape(self.num_envs, 1),
            "tracking_error_y": tracking_error_y.reshape(self.num_envs, 1),
            "tracking_error_z": tracking_error_z.reshape(self.num_envs, 1),
            "y_deviation": y_deviation.reshape(self.num_envs, 1),
            "dist_left": dist_left,
            "dist_right": dist_right,
            "min_wall_distance": min_wall_distance,
            "min_lidar_distance": min_lidar_distance,
            "e_center": e_center,
            "d_margin": d_margin,
            "current_speed": current_speed,
            "risk_score": risk_score,
            "wall_proximity": wall_proximity,
            "speed_ratio": speed_ratio,
            "tilt_angle": tilt_angle,
            "measured_lat_acc": measured_lat_acc,
            "controller_max_lat_acc": controller_max_lat_acc,
            "controller_max_lat_force": controller_max_lat_force,
            "disturbance_y_acc": disturbance_y_acc,
            "disturbance_norm_acc": disturbance_norm_acc,
            "disturbance_to_control_ratio": disturbance_to_control_ratio.reshape(self.num_envs, 1),
            "control_margin_lat_acc": control_margin_lat_acc.reshape(self.num_envs, 1),
            "reach_goal": reach_goal,
            "collision": collision,
            "collision_lidar": collision_lidar,
            "collision_wall": collision_wall,
            "terminated": terminated,
            "truncated": truncated,
        }
        return context

    def _compute_reward_terms(self, context):
        current_distance = context["distance"]
        current_goal_distance = context["goal_distance"]
        reward_progress = (self.prev_distance - current_distance) * self.progress_reward_scale
        reward_goal_progress = (self.prev_goal_distance - current_goal_distance) * self.goal_progress_reward_scale

        target_dir = context["target_dir"] / context["target_dir"].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        reward_vel = self.velocity_alignment_reward_scale * (context["vel_w"] * target_dir).sum(dim=-1).reshape(self.num_envs, 1)

        penalty_tracking = self.tracking_error_penalty_weight * current_distance
        penalty_height = self.height_penalty_weight * context["tracking_error_z"].pow(2)
        penalty_attitude = self.attitude_penalty_weight * torch.relu(
            context["tilt_angle"] - self.attitude_penalty_tilt_start
        ).pow(2)
        vel_delta = context["vel_w"] - self.prev_drone_vel_w
        penalty_smooth = self.smooth_penalty_weight * vel_delta.norm(dim=-1).reshape(self.num_envs, 1)
        cost_delta = (self.last_cost_params - self.prev_cost_params).norm(dim=-1, keepdim=True)
        penalty_cost_smooth = self.cost_smooth_penalty_weight * cost_delta
        near_wall_gap = torch.relu(self.near_wall_penalty_distance - context["min_wall_distance"])
        penalty_near_wall = self.near_wall_penalty_weight * near_wall_gap.pow(2)
        penalty_risk = self.risk_penalty_weight * context["risk_score"]
        penalty_collision = self.collision_penalty_weight * context["collision"].float()
        reward_bonus = self.goal_bonus * context["reach_goal"].float()

        reward_total = (
            reward_progress
            + reward_goal_progress
            + reward_vel
            + reward_bonus
            - penalty_tracking
            - penalty_height
            - penalty_attitude
            - penalty_smooth
            - penalty_cost_smooth
            - penalty_near_wall
            - penalty_risk
            - penalty_collision
        )

        step_count = self.progress_buf.unsqueeze(-1).float().clamp_min(1.0)
        episode_avg_tracking_error = (
            self.episode_tracking_error_sum + current_distance
        ) / step_count
        success_reach_only = context["reach_goal"]
        success_track_ok = episode_avg_tracking_error <= self.success_avg_tracking_error
        success_safe_ok = self.episode_min_wall_distance.minimum(context["min_wall_distance"]) >= self.success_min_wall_distance
        success_no_collision = ~context["collision"]
        success_mask = success_reach_only & success_track_ok & success_safe_ok & success_no_collision

        return {
            "reward_total": reward_total,
            "reward_progress": reward_progress,
            "reward_goal_progress": reward_goal_progress,
            "reward_vel": reward_vel,
            "penalty_tracking": penalty_tracking,
            "penalty_height": penalty_height,
            "penalty_attitude": penalty_attitude,
            "penalty_smooth": penalty_smooth,
            "penalty_cost_smooth": penalty_cost_smooth,
            "penalty_near_wall": penalty_near_wall,
            "penalty_risk": penalty_risk,
            "penalty_collision": penalty_collision,
            "reward_bonus": reward_bonus,
            "is_success_reach": success_reach_only,
            "is_success_track_ok": success_track_ok,
            "is_success_safe_ok": success_safe_ok,
            "is_success_no_collision": success_no_collision,
            "success": success_mask,
            "terminated": context["terminated"],
            "truncated": context["truncated"],
        }

    def _update_episode_buffers(self, context, reward_terms):
        step_count = self.progress_buf.unsqueeze(-1).float().clamp_min(1.0)
        self.episode_speed_sum += context["current_speed"]
        self.episode_y_deviation_sum += context["y_deviation"]
        self.episode_tracking_error_sum += context["distance"]
        self.episode_max_y_deviation = torch.maximum(self.episode_max_y_deviation, context["y_deviation"])
        self.episode_min_wall_distance = torch.minimum(self.episode_min_wall_distance, context["min_wall_distance"])
        self.episode_control_effort_sum += self.final_action_norm
        new_goal_step = (self.episode_goal_step <= 0.0) & reward_terms["is_success_reach"]
        self.episode_goal_step = torch.where(new_goal_step, step_count, self.episode_goal_step)
        self.episode_success = torch.maximum(self.episode_success, reward_terms["success"].float())

    def _write_step_stats(self, context, reward_terms):
        step_count = self.progress_buf.unsqueeze(-1).float().clamp_min(1.0)
        avg_tracking_error = self.episode_tracking_error_sum / step_count
        avg_y_deviation = self.episode_y_deviation_sum / step_count
        avg_speed = self.episode_speed_sum / step_count
        avg_reward = (self.stats["return"] + reward_terms["reward_total"]) / step_count
        avg_control_effort = self.episode_control_effort_sum / step_count

        self.stats["return"] += reward_terms["reward_total"]
        self.stats["episode_len"][:] = step_count
        self.stats["reach_goal"][:] = reward_terms["is_success_reach"].float()
        self.stats["goal_reached"][:] = reward_terms["is_success_reach"].float()
        self.stats["success"][:] = reward_terms["success"].float()
        self.stats["is_success_reach"][:] = reward_terms["is_success_reach"].float()
        self.stats["is_success_track_ok"][:] = reward_terms["is_success_track_ok"].float()
        self.stats["is_success_safe_ok"][:] = reward_terms["is_success_safe_ok"].float()
        self.stats["is_success_no_collision"][:] = reward_terms["is_success_no_collision"].float()
        self.stats["collision"][:] = context["collision"].float()
        self.stats["collision_lidar"][:] = context["collision_lidar"].float()
        self.stats["collision_wall"][:] = context["collision_wall"].float()
        self.stats["truncated"][:] = reward_terms["truncated"].float()
        self.stats["tracking_error"][:] = context["distance"]
        self.stats["goal_error"][:] = context["goal_distance"]
        self.stats["tracking_error_x"][:] = context["tracking_error_x"]
        self.stats["tracking_error_y"][:] = context["tracking_error_y"]
        self.stats["tracking_error_z"][:] = context["tracking_error_z"]
        self.stats["avg_tracking_error"][:] = avg_tracking_error
        self.stats["y_deviation"][:] = context["y_deviation"]
        self.stats["avg_y_deviation"][:] = avg_y_deviation
        self.stats["max_y_deviation"][:] = self.episode_max_y_deviation
        self.stats["dist_left"][:] = context["dist_left"]
        self.stats["dist_right"][:] = context["dist_right"]
        self.stats["min_wall_distance"][:] = context["min_wall_distance"]
        self.stats["episode_min_wall_distance"][:] = self.episode_min_wall_distance
        self.stats["min_lidar_distance"][:] = context["min_lidar_distance"]
        self.stats["avg_speed"][:] = avg_speed
        self.stats["reward_total"][:] = reward_terms["reward_total"]
        self.stats["reward_progress"][:] = reward_terms["reward_progress"]
        self.stats["reward_goal_progress"][:] = reward_terms["reward_goal_progress"]
        self.stats["reward_vel"][:] = reward_terms["reward_vel"]
        self.stats["penalty_tracking"][:] = reward_terms["penalty_tracking"]
        self.stats["penalty_height"][:] = reward_terms["penalty_height"]
        self.stats["penalty_attitude"][:] = reward_terms["penalty_attitude"]
        self.stats["penalty_smooth"][:] = reward_terms["penalty_smooth"]
        self.stats["penalty_cost_smooth"][:] = reward_terms["penalty_cost_smooth"]
        self.stats["penalty_near_wall"][:] = reward_terms["penalty_near_wall"]
        self.stats["penalty_risk"][:] = reward_terms["penalty_risk"]
        self.stats["penalty_collision"][:] = reward_terms["penalty_collision"]
        self.stats["reward_bonus"][:] = reward_terms["reward_bonus"]
        self.stats["avg_reward"][:] = avg_reward
        self.stats["goal_time"][:] = self.episode_goal_step
        self.stats["effort_nominal"][:] = self.nominal_action_norm
        self.stats["effort_rl"][:] = self.rl_action_norm
        self.stats["effort_final"][:] = self.final_action_norm
        self.stats["control_effort"][:] = self.final_action_norm
        self.stats["avg_control_effort"][:] = avg_control_effort
        self.stats["e_center"][:] = context["e_center"]
        self.stats["d_margin"][:] = context["d_margin"]
        self.stats["risk_score"][:] = context["risk_score"]
        self.stats["safe_bias_y"][:] = self.last_safe_bias_y
        self.stats["adaptive_speed_scale"][:] = self.last_speed_scale
        self.stats["controller_max_lat_acc"][:] = context["controller_max_lat_acc"]
        self.stats["controller_max_lat_force"][:] = context["controller_max_lat_force"]
        self.stats["disturbance_to_control_ratio"][:] = context["disturbance_to_control_ratio"]
        self.stats["control_margin_lat_acc"][:] = context["control_margin_lat_acc"]
        self.stats["disturbance_y_acc"][:] = context["disturbance_y_acc"]
        self.stats["disturbance_norm_acc"][:] = context["disturbance_norm_acc"]
        self.stats["measured_lat_acc"][:] = context["measured_lat_acc"]
        self.stats["aerodynamic_force_x"][:] = self.current_aero_force[..., 0].reshape(self.num_envs, 1)
        self.stats["aerodynamic_force_y"][:] = self.current_aero_force[..., 1].reshape(self.num_envs, 1)
        self.stats["aerodynamic_force_z"][:] = self.current_aero_force[..., 2].reshape(self.num_envs, 1)
        self.stats["aerodynamic_force_norm"][:] = self.current_aero_force.norm(dim=-1).reshape(self.num_envs, 1)
        self.stats["aerodynamic_torque_x"][:] = self.current_aero_torque[..., 0].reshape(self.num_envs, 1)
        self.stats["aerodynamic_torque_y"][:] = self.current_aero_torque[..., 1].reshape(self.num_envs, 1)
        self.stats["aerodynamic_torque_z"][:] = self.current_aero_torque[..., 2].reshape(self.num_envs, 1)
        self.stats["aerodynamic_torque_norm"][:] = self.current_aero_torque.norm(dim=-1).reshape(self.num_envs, 1)
        self.stats["aero_xi_left"][:] = self.last_aero_xi_left
        self.stats["aero_xi_right"][:] = self.last_aero_xi_right
        self.stats["aero_phi_left"][:] = self.last_aero_phi_left
        self.stats["aero_phi_right"][:] = self.last_aero_phi_right
        self.stats["aero_phi_active_rate"][:] = (
            (self.last_aero_phi_left > 0.0) | (self.last_aero_phi_right > 0.0)
        ).float()
        self.stats["aero_crosswind_velocity"][:] = self.last_aero_crosswind_velocity
        self.stats["aero_chi"][:] = self.last_aero_chi
        self.stats["aero_force_mean_y"][:] = self.last_aero_force_mean_y
        self.stats["aero_force_noise_y"][:] = self.last_aero_force_noise_y
        self.stats["aero_moment_mean_x"][:] = self.last_aero_moment_mean_x
        self.stats["aero_moment_noise_x"][:] = self.last_aero_moment_noise_x
        self.stats["aero_sigma_force_y"][:] = self.last_aero_sigma_force_y
        self.stats["aero_sigma_moment_x"][:] = self.last_aero_sigma_moment_x
        self.stats["cost_delta_q_y"][:] = self.last_cost_params[:, 0:1]
        self.stats["cost_delta_q_v"][:] = self.last_cost_params[:, 1:2]
        self.stats["cost_delta_r_u"][:] = self.last_cost_params[:, 2:3]
        self.stats["cost_w_left"][:] = self.last_cost_params[:, 3:4]
        self.stats["cost_w_right"][:] = self.last_cost_params[:, 4:5]
        self.stats["cost_w_emergency"][:] = self.last_cost_params[:, 5:6]
        self.stats["cost_w_speed"][:] = self.last_cost_params[:, 6:7]

    def _compute_state_and_obs(self):
        context = self._collect_step_context()
        reward_terms = self._compute_reward_terms(context)

        self._update_episode_buffers(context, reward_terms)
        self._write_step_stats(context, reward_terms)

        self.reward = reward_terms["reward_total"]
        self.terminated = reward_terms["terminated"]
        self.truncated = reward_terms["truncated"]

        self.prev_drone_vel_w = context["vel_w"].clone()
        self.prev_distance = context["distance"].clone()
        self.prev_goal_distance = context["goal_distance"].clone()
        self.prev_cost_params = self.last_cost_params.clone()

        obs = {
            "state": context["obs_state"],
            "lidar": context["lidar_scan"],
        }

        return TensorDict(
            {
                "agents": TensorDict({"observation": obs}, [self.num_envs]),
                "stats": self.stats.clone(),
                "info": self.info,
            },
            self.batch_size,
        )

    def _compute_reward_and_done(self):
        return TensorDict(
            {
                "agents": {"reward": self.reward},
                "done": self.terminated | self.truncated,
                "terminated": self.terminated,
                "truncated": self.truncated,
            },
            self.batch_size,
        )
