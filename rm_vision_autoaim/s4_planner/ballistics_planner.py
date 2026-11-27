"""S4 规划器: 双弹道解算对比 (近似重力公式 vs 迭代/RK4数值解) + 飞行时间不动点提前量 + 开火决策。

角度约定 (与 Daedalus src/systems/gimbal_pid.rs 及 src/ros2/prelude.rs 严格对齐):
  - yaw_deg   : 世界系 ROS +Z 逆时针方位角 (deg), atan2(dy, dx)
  - pitch_deg : 仰角 (deg), 水平=0, 向上为正
  - distance  : 目标距离 (m), 目标丢失时必须发布 -1.0
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from rm_vision_autoaim.common.geometry import wrap_angle_deg
from rm_vision_autoaim.common.types import AimCommand, TargetState
from rm_vision_autoaim.s3_estimator.ekf_tracker import ArmorEKFTracker


class BallisticsPlanner:
    def __init__(self, params: Optional[Dict] = None):
        p = params or {}
        self.v0 = float(p.get('bullet_speed_mps', 25.0))
        self.g = float(p.get('gravity_mps2', 9.81))
        self.enable_air_drag = bool(p.get('enable_air_drag', False))
        self.drag_k = float(p.get('drag_k', 0.0098))
        self.ballistic_method = str(p.get('ballistic_method', 'iterative_rk4'))
        self.tof_iters = int(p.get('tof_fixed_point_iters', 6))
        self.system_latency_s = float(p.get('system_latency_s', 0.028))

        self.fire_yaw_thresh_deg = float(p.get('fire_yaw_thresh_deg', 2.2))
        self.fire_pitch_thresh_deg = float(p.get('fire_pitch_thresh_deg', 2.0))
        self.fire_max_vyaw = float(p.get('fire_max_vyaw_rad_s', 9.5))
        self.fire_min_confidence = float(p.get('fire_min_confidence', 0.55))
        self.output_ema_alpha = float(p.get('output_ema_alpha', 1.0))
        self.prefer_next_armor_vyaw = float(p.get('prefer_next_armor_vyaw', 3.5))
        self.min_converged_frames = int(p.get('min_converged_frames', 8))

        self._ema_yaw: Optional[float] = None
        self._ema_pitch: Optional[float] = None

    def reset_smoothing(self):
        self._ema_yaw = None
        self._ema_pitch = None

    # -------------------- Method 1: Constant-Gravity Approximation --------------------
    def solve_approx_gravity(self, horiz_dist: float, dz: float) -> Tuple[float, float]:
        """Method 1: Simple parabolic drop approximation t = r / v0, z_aim = dz + 0.5*g*t^2."""
        r = max(horiz_dist, 1e-4)
        tof = r / max(self.v0, 1.0)
        z_aim = dz + 0.5 * self.g * tof * tof
        pitch_rad = math.atan2(z_aim, r)
        return pitch_rad, tof

    # -------------------- Method 2: Exact Analytical / RK4 Iterative Solver --------------------
    def _simulate_rk4_z_at_r(self, pitch_rad: float, target_r: float) -> Tuple[float, float]:
        """Integrate 2D projectile ODE with RK4 until horizontal coordinate reaches target_r."""
        vx = self.v0 * math.cos(pitch_rad)
        vz = self.v0 * math.sin(pitch_rad)
        x = 0.0
        z = 0.0
        t = 0.0
        dt = 0.002
        k = self.drag_k if self.enable_air_drag else 0.0

        for _ in range(2500):
            if vx <= 1e-4:
                break
            if x + vx * dt >= target_r:
                # Final exact fractional step
                dt_last = (target_r - x) / vx
                speed = math.hypot(vx, vz)
                ax = -k * speed * vx
                az = -self.g - k * speed * vz
                z += vz * dt_last + 0.5 * az * dt_last * dt_last
                t += dt_last
                return z, t

            # RK4 step
            def deriv(svx: float, svz: float):
                spd = math.hypot(svx, svz)
                return svx, svz, -k * spd * svx, -self.g - k * spd * svz

            k1_x, k1_z, k1_vx, k1_vz = deriv(vx, vz)
            k2_x, k2_z, k2_vx, k2_vz = deriv(vx + 0.5 * dt * k1_vx, vz + 0.5 * dt * k1_vz)
            k3_x, k3_z, k3_vx, k3_vz = deriv(vx + 0.5 * dt * k2_vx, vz + 0.5 * dt * k2_vz)
            k4_x, k4_z, k4_vx, k4_vz = deriv(vx + dt * k3_vx, vz + dt * k3_vz)

            x += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
            z += (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
            vx += (dt / 6.0) * (k1_vx + 2.0 * k2_vx + 2.0 * k3_vx + k4_vx)
            vz += (dt / 6.0) * (k1_vz + 2.0 * k2_vz + 2.0 * k3_vz + k4_vz)
            t += dt

        return z, t

    def solve_iterative_rk4(self, horiz_dist: float, dz: float) -> Tuple[float, float]:
        """Method 2: Exact quadratic (zero drag) or iterative RK4 shooting solver (with drag)."""
        r = max(horiz_dist, 1e-4)
        v2 = self.v0 * self.v0

        if not self.enable_air_drag:
            # Exact vacuum ballistic root: g*r^2/(2*v0^2) * u^2 - r * u + (dz + g*r^2/(2*v0^2)) = 0, u = tan(theta)
            a = 0.5 * self.g * r * r / v2
            disc = r * r - 4.0 * a * (dz + a)
            if disc >= 0.0 and a > 1e-12:
                u = (r - math.sqrt(disc)) / (2.0 * a)  # low-angle direct trajectory
                pitch_rad = math.atan(u)
                tof = r / max(self.v0 * math.cos(pitch_rad), 1e-4)
                return pitch_rad, tof
            return self.solve_approx_gravity(r, dz)

        # Iterative shooting with RK4 when air drag is active
        pitch, tof = self.solve_approx_gravity(r, dz)
        z_target = dz
        z_virt = dz
        for _ in range(12):
            z_sim, tof = self._simulate_rk4_z_at_r(pitch, r)
            err = z_target - z_sim
            if abs(err) < 1e-4:
                break
            z_virt += err
            pitch = math.atan2(z_virt, r)
        return pitch, tof

    def solve_ballistics(self, horiz_dist: float, dz: float) -> Tuple[float, float]:
        if self.ballistic_method == 'approx_gravity':
            return self.solve_approx_gravity(horiz_dist, dz)
        return self.solve_iterative_rk4(horiz_dist, dz)

    def compare_ballistic_methods(self, distances_m: List[float], dz: float = 0.0) -> List[Dict]:
        """Quantitative comparison between Method 1 (approx) and Method 2 (exact/RK4) across distances."""
        rows = []
        for r in distances_m:
            p1, t1 = self.solve_approx_gravity(r, dz)
            p2, t2 = self.solve_iterative_rk4(r, dz)
            # Evaluate true vacuum landing z error if firing at p1 vs p2
            t_true1 = r / max(self.v0 * math.cos(p1), 1e-6)
            z_hit1 = r * math.tan(p1) - 0.5 * self.g * t_true1 * t_true1
            t_true2 = r / max(self.v0 * math.cos(p2), 1e-6)
            z_hit2 = r * math.tan(p2) - 0.5 * self.g * t_true2 * t_true2
            rows.append({
                'distance_m': r,
                'approx_pitch_deg': round(math.degrees(p1), 4),
                'exact_pitch_deg': round(math.degrees(p2), 4),
                'pitch_diff_deg': round(math.degrees(p2 - p1), 4),
                'approx_drop_err_mm': round((dz - z_hit1) * 1000.0, 2),
                'exact_drop_err_mm': round((dz - z_hit2) * 1000.0, 2),
                'tof_approx_ms': round(t1 * 1000.0, 2),
                'tof_exact_ms': round(t2 * 1000.0, 2),
            })
        return rows

    def plan(self, state: TargetState, tracker: ArmorEKFTracker,
             muzzle_pos_odom: np.ndarray,
             current_gimbal_yaw_deg: float,
             current_gimbal_pitch_deg: float,
             own_vel_odom: Optional[np.ndarray] = None) -> AimCommand:
        """Compute lead-compensated gimbal command and fire_advice using fixed-point ToF iteration."""
        if not state.valid:
            self.reset_smoothing()
            return AimCommand(
                yaw_deg=current_gimbal_yaw_deg,
                pitch_deg=current_gimbal_pitch_deg,
                yaw_diff_deg=0.0,
                pitch_diff_deg=0.0,
                distance=-1.0,  # Daedalus protocol: -1.0 drops GimbalAimTracker
                fire_advice=False,
                tof_s=0.0,
                predicted_pos_odom=None,
            )

        own_v = own_vel_odom if own_vel_odom is not None else np.zeros(3, dtype=np.float64)

        # Fixed-point iteration: t_{k+1} = ToF(p_target(t_now + t_k + latency) - p_muzzle)
        # Since |v_target|/v0 <= 6/25 = 0.24 < 1, Banach fixed-point theorem guarantees fast convergence.
        rel0 = tracker.current_armor_pos(state) - muzzle_pos_odom
        tof = float(np.linalg.norm(rel0)) / max(self.v0, 1.0)
        pred_pos = tracker.current_armor_pos(state)
        pred_yaw = float(state.x[6])
        pitch_rad = 0.0

        for _ in range(self.tof_iters):
            lead_dt = tof + self.system_latency_s
            pred_pos, pred_yaw, _ = tracker.predict_best_armor_at(
                state, lead_dt, prefer_next_vyaw=self.prefer_next_armor_vyaw
            )
            # Compensate own-chassis velocity inherited by projectile in Daedalus (projectile.rs line 71)
            rel = (pred_pos - muzzle_pos_odom) - own_v * tof
            r_horiz = math.hypot(float(rel[0]), float(rel[1]))
            dz = float(rel[2])
            pitch_rad, new_tof = self.solve_ballistics(r_horiz, dz)
            if abs(new_tof - tof) < 1e-4:
                tof = new_tof
                break
            tof = new_tof

        rel_final = (pred_pos - muzzle_pos_odom) - own_v * tof
        dist = float(np.linalg.norm(rel_final))
        raw_yaw_deg = math.degrees(math.atan2(float(rel_final[1]), float(rel_final[0])))
        raw_pitch_deg = math.degrees(pitch_rad)

        # Optional EMA output smoothing with angle-wrap handling
        alpha = max(0.05, min(1.0, self.output_ema_alpha))
        if self._ema_yaw is None or alpha >= 0.999:
            cmd_yaw = raw_yaw_deg
            cmd_pitch = raw_pitch_deg
        else:
            dy = wrap_angle_deg(raw_yaw_deg - self._ema_yaw)
            cmd_yaw = wrap_angle_deg(self._ema_yaw + alpha * dy)
            cmd_pitch = self._ema_pitch + alpha * (raw_pitch_deg - self._ema_pitch)
        self._ema_yaw = cmd_yaw
        self._ema_pitch = cmd_pitch

        yaw_diff = wrap_angle_deg(cmd_yaw - current_gimbal_yaw_deg)
        pitch_diff = cmd_pitch - current_gimbal_pitch_deg

        # Fire decision criteria
        vyaw_abs = abs(float(state.x[7]))
        # Check armor facing angle relative to line of sight at impact time
        los_xy = -rel_final[:2]
        los_norm = max(float(np.linalg.norm(los_xy)), 1e-6)
        facing_cos = (los_xy[0] * math.cos(pred_yaw) + los_xy[1] * math.sin(pred_yaw)) / los_norm
        facing_ok = (vyaw_abs < 3.0) or (facing_cos > 0.55)  # < ~56 deg when spinning fast

        # Scale allowable yaw tolerance slightly by armor angular width at distance d
        armor_half_w = 0.115 if state.is_large else 0.068
        geom_yaw_deg = math.degrees(math.atan2(armor_half_w, max(dist, 0.5)))
        eff_yaw_thresh = min(self.fire_yaw_thresh_deg, max(0.9, geom_yaw_deg * 1.15))

        fire_advice = (
            state.frames_tracked >= self.min_converged_frames
            and state.confidence >= self.fire_min_confidence
            and abs(yaw_diff) <= eff_yaw_thresh
            and abs(pitch_diff) <= self.fire_pitch_thresh_deg
            and vyaw_abs <= self.fire_max_vyaw
            and facing_ok
        )

        return AimCommand(
            yaw_deg=cmd_yaw,
            pitch_deg=cmd_pitch,
            yaw_diff_deg=yaw_diff,
            pitch_diff_deg=pitch_diff,
            distance=dist,
            fire_advice=fire_advice,
            tof_s=tof,
            predicted_pos_odom=pred_pos,
        )
