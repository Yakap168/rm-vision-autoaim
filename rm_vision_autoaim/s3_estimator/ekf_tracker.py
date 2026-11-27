"""S3 估计器: 基于底盘中心的 8 维非线性扩展卡尔曼滤波器 (EKF) + 多装甲板关联 + 丢失/重捕状态机。

状态向量定义 (odom 世界坐标系):
  x = [xc, yc, zc, vxc, vyc, vzc, yaw, vyaw]^T
  - xc, yc, zc    : 敌方机器人底盘中心三维位置 (m)
  - vxc, vyc, vzc : 敌方机器人底盘三维线速度 (m/s)，与自转切向速度完全解耦
  - yaw           : 当前跟踪装甲板法线在 odom XY 平面中的朝向角 (rad)
  - vyaw          : 机器人底盘绕竖直轴的自转角速度 (rad/s)

非线性观测方程 h(x) (将底盘中心状态映射到当前可见装甲板位姿):
  z = h(x) = [ xc + r*cos(yaw), yc + r*sin(yaw), zc, yaw ]^T
雅可比矩阵 H = dh/dx:
  H[0, 0] = 1, H[0, 6] = -r*sin(yaw)
  H[1, 1] = 1, H[1, 6] = +r*cos(yaw)
  H[2, 2] = 1
  H[3, 6] = 1

核心优势:
  1) 多装甲板切换时，底盘中心 (xc, yc, zc) 连续无跳变，只需将 yaw 相位按 k*pi/2 切换，
     彻底消除切装甲板对线速度 (vxc, vyc) 的“拽偏”问题。
  2) 各向异性单目 PnP 观测协方差 R (径向深度方差大、横向方位方差小)，与物理误差模型匹配。
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from rm_vision_autoaim.common.geometry import wrap_angle
from rm_vision_autoaim.common.types import ArmorPose3D, TargetState


class ArmorEKFTracker:
    """8-state Chassis-Center Extended Kalman Filter with analytical Jacobian & anisotropic PnP R."""

    def __init__(self, params: Optional[Dict] = None):
        p = params or {}
        self.q_pos = float(p.get('q_pos', 0.002))
        self.q_vel = float(p.get('q_vel', 6.5))
        self.q_yaw = float(p.get('q_yaw', 0.02))
        self.q_vyaw = float(p.get('q_vyaw', 18.0))
        self.r_pos_base = float(p.get('r_pos_base', 0.0005))
        self.r_pos_dist_scale = float(p.get('r_pos_dist_scale', 0.00025))
        self.r_yaw = float(p.get('r_yaw', 0.025))

        self.assoc_max_dist = float(p.get('assoc_max_dist_m', 0.70))
        self.armor_switch_yaw_thresh = float(p.get('armor_switch_yaw_thresh_rad', 0.78))
        self.armor_radius = float(p.get('armor_radius_m', 0.26))
        self.lost_timeout_s = float(p.get('lost_timeout_s', 0.025))
        self.reacquire_keep_s = float(p.get('reacquire_keep_s', 0.65))
        self.min_converged_frames = int(p.get('min_converged_frames', 8))

        self._active = False
        self._target_id = 0
        self._x = np.zeros(8, dtype=np.float64)
        self._P = np.eye(8, dtype=np.float64)
        self._last_predict_t: Optional[float] = None
        self._last_seen_t: Optional[float] = None
        self._frames_tracked = 0
        self._label = '3'
        self._is_large = False
        self._last_score = 0.0
        self._last_innov_norm = 0.0
        self._nis_history: List[float] = []

    @property
    def nis_history(self) -> List[float]:
        return self._nis_history

    def reset(self):
        self._active = False
        self._last_predict_t = None
        self._last_seen_t = None
        self._frames_tracked = 0

    def _armor_from_state(self, x: np.ndarray, yaw_offset: float = 0.0) -> np.ndarray:
        yaw = wrap_angle(float(x[6]) + yaw_offset)
        r = self.armor_radius
        return np.array([
            x[0] + r * math.cos(yaw),
            x[1] + r * math.sin(yaw),
            x[2],
            yaw,
        ], dtype=np.float64)

    def _H_jacobian(self, x: np.ndarray) -> np.ndarray:
        yaw = float(x[6])
        r = self.armor_radius
        H = np.zeros((4, 8), dtype=np.float64)
        H[0, 0] = 1.0
        H[0, 6] = -r * math.sin(yaw)
        H[1, 1] = 1.0
        H[1, 6] = +r * math.cos(yaw)
        H[2, 2] = 1.0
        H[3, 6] = 1.0
        return H

    def _init_from_obs(self, obs: ArmorPose3D):
        self._target_id += 1
        self._active = True
        r = self.armor_radius
        yaw = obs.yaw_odom
        xc = obs.position_odom[0] - r * math.cos(yaw)
        yc = obs.position_odom[1] - r * math.sin(yaw)
        zc = obs.position_odom[2]
        self._x = np.array([xc, yc, zc, 0.0, 0.0, 0.0, yaw, 0.0], dtype=np.float64)
        # Generous initial velocity variance so vx/vy/vyaw converge within ~5-8 frames (0.15-0.25s)
        self._P = np.diag([0.04, 0.04, 0.03, 16.0, 16.0, 2.0, 0.15, 25.0]).astype(np.float64)
        self._last_predict_t = obs.timestamp_s
        self._last_seen_t = obs.timestamp_s
        self._frames_tracked = 1
        self._label = obs.obs.label
        self._is_large = obs.obs.is_large
        self._last_score = obs.obs.score
        self._last_innov_norm = 0.0

    @staticmethod
    def _F_matrix(dt: float) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[6, 7] = dt
        return F

    def _Q_matrix(self, dt: float, scale: float = 1.0) -> np.ndarray:
        """Continuous White Noise Acceleration (CWNA) process covariance Q(dt)."""
        dt = max(dt, 1e-4)
        dt2 = dt * dt
        dt3 = dt2 * dt
        qa = self.q_vel * scale
        qp = self.q_pos * scale
        qwa = self.q_vyaw * scale
        qy = self.q_yaw * scale

        Q = np.zeros((8, 8), dtype=np.float64)
        for i in range(3):
            vi = i + 3
            Q[i, i] = (dt3 / 3.0) * qa + dt * qp
            Q[i, vi] = 0.5 * dt2 * qa
            Q[vi, i] = 0.5 * dt2 * qa
            Q[vi, vi] = dt * qa
        Q[6, 6] = (dt3 / 3.0) * qwa + dt * qy
        Q[6, 7] = 0.5 * dt2 * qwa
        Q[7, 6] = 0.5 * dt2 * qwa
        Q[7, 7] = dt * qwa
        return Q

    def _R_matrix(self, pos_odom: np.ndarray) -> np.ndarray:
        """Anisotropic monocular PnP observation covariance: radial depth >> lateral bearing."""
        dist = max(float(np.linalg.norm(pos_odom)), 0.5)
        r_depth = self.r_pos_base + self.r_pos_dist_scale * (dist * dist)
        r_lat = max(2e-5, 0.000025 * (dist * dist))
        u_r = pos_odom / dist
        up = np.array([0.0, 0.0, 1.0]) if abs(u_r[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_lat = np.cross(up, u_r)
        u_lat /= max(float(np.linalg.norm(u_lat)), 1e-9)
        u_up = np.cross(u_r, u_lat)
        B = np.column_stack([u_r, u_lat, u_up])
        R_pos = B @ np.diag([r_depth, r_lat, r_lat]) @ B.T
        R = np.zeros((4, 4), dtype=np.float64)
        R[:3, :3] = R_pos
        R[3, 3] = self.r_yaw
        return R

    def _predict_internal(self, now_s: float, q_scale: float = 1.0):
        if self._last_predict_t is None:
            self._last_predict_t = now_s
            return
        dt = max(0.0, min(0.5, now_s - self._last_predict_t))
        if dt <= 1e-6:
            return
        F = self._F_matrix(dt)
        Q = self._Q_matrix(dt, scale=q_scale)
        self._x = F @ self._x
        self._x[6] = wrap_angle(float(self._x[6]))
        self._P = F @ self._P @ F.T + Q
        # Floor diagonal covariance to prevent filter saturation ("协方差坍缩")
        min_diag = np.array([5e-5, 5e-5, 5e-5, 1e-2, 1e-2, 5e-3, 1e-3, 3e-2])
        for i in range(8):
            if self._P[i, i] < min_diag[i]:
                self._P[i, i] = min_diag[i]
        self._last_predict_t = now_s

    def _select_observation(self, observations: List[ArmorPose3D]) -> Tuple[Optional[ArmorPose3D], int]:
        """Match observations against all 4 armor slots (k*pi/2) of the tracked chassis center.

        Returns: (matched_obs, slot_shift_k) where slot_shift_k in {0, 1, 2, 3}.
        """
        if not observations:
            return None, 0

        if not self._active:
            best = min(observations, key=lambda o: o.distance / max(o.obs.score, 0.2))
            return best, 0

        best_obs = None
        best_cost = float('inf')
        best_k = 0

        for o in observations:
            for k in range(4):
                z_pred = self._armor_from_state(self._x, yaw_offset=k * 0.5 * math.pi)
                d_pos = float(np.linalg.norm(o.position_odom - z_pred[:3]))
                d_yaw = abs(wrap_angle(o.yaw_odom - float(z_pred[3])))
                if d_pos <= self.assoc_max_dist and d_yaw <= 1.1:
                    # Prefer continuing current slot k=0 slightly unless another slot fits much better
                    switch_pen = 0.0 if k == 0 else 0.08
                    cost = d_pos + 0.12 * d_yaw + switch_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_obs = o
                        best_k = k

        return best_obs, best_k

    def update(self, observations: List[ArmorPose3D], timestamp_s: float) -> TargetState:
        """Run one EKF predict + multi-armor associate + nonlinear update step."""
        armor_switched = False

        if self._active and self._last_seen_t is not None:
            gap = timestamp_s - self._last_seen_t
            if gap > self.reacquire_keep_s:
                self.reset()

        if self._active:
            self._predict_internal(timestamp_s)

        matched, slot_k = self._select_observation(observations)

        if matched is None:
            if not self._active:
                return TargetState(
                    valid=False, target_id=self._target_id, timestamp_s=timestamp_s,
                    x=self._x.copy(), P=self._P.copy(), confidence=0.0,
                )
            lost_dt = max(0.0, timestamp_s - (self._last_seen_t or timestamp_s))
            is_valid = lost_dt <= self.lost_timeout_s
            return TargetState(
                valid=is_valid,
                target_id=self._target_id,
                timestamp_s=timestamp_s,
                x=self._x.copy(),
                P=self._P.copy(),
                label=self._label,
                is_large=self._is_large,
                confidence=max(0.0, self._last_score * (1.0 - lost_dt / max(self.reacquire_keep_s, 1e-3))),
                frames_tracked=self._frames_tracked,
                lost_duration_s=lost_dt,
                armor_switched=False,
                innovation_norm=self._last_innov_norm,
            )

        if not self._active:
            self._init_from_obs(matched)
        else:
            was_occluded = (timestamp_s - (self._last_seen_t or timestamp_s)) > self.lost_timeout_s
            if slot_k != 0:
                # Exact geometric phase shift to adjacent armor slot: chassis center & velocity stay untouched!
                self._x[6] = wrap_angle(float(self._x[6]) + slot_k * 0.5 * math.pi)
                armor_switched = True

            if was_occluded:
                # Fast re-acquisition after occlusion (<= 50ms): snap position prior variance open
                self._P[0:3, 0:3] += np.eye(3) * 0.8
                self._P[3:6, 3:6] += np.eye(3) * 4.0
                self._P[6, 6] += 0.5

            z = np.array([
                matched.position_odom[0],
                matched.position_odom[1],
                matched.position_odom[2],
                matched.yaw_odom,
            ], dtype=np.float64)
            z_pred = self._armor_from_state(self._x)
            y = z - z_pred
            y[3] = wrap_angle(float(y[3]))

            H = self._H_jacobian(self._x)
            R = self._R_matrix(matched.position_odom)
            S = H @ self._P @ H.T + R
            nis = float(y.T @ np.linalg.solve(S, y))
            self._nis_history.append(nis)
            self._last_innov_norm = float(np.linalg.norm(y[:3]))

            # Adaptive maneuver boost on sudden acceleration / direction reversal (chi^2_4 99% = 13.3)
            if nis > 13.3 and not was_occluded:
                self._P[3:6, 3:6] = np.maximum(self._P[3:6, 3:6] * 3.0, np.eye(3) * 2.5)
                self._P[7, 7] = max(self._P[7, 7] * 2.5, 4.0)
                S = H @ self._P @ H.T + R

            K = self._P @ H.T @ np.linalg.inv(S)
            self._x = self._x + K @ y
            self._x[6] = wrap_angle(float(self._x[6]))
            # Clamp extreme velocity spikes caused by single-frame PnP glitches
            self._x[3:6] = np.clip(self._x[3:6], -8.0, 8.0)
            self._x[7] = float(np.clip(self._x[7], -15.0, 15.0))

            I_KH = np.eye(8) - K @ H
            self._P = I_KH @ self._P @ I_KH.T + K @ R @ K.T

            self._last_seen_t = timestamp_s
            self._frames_tracked += 1
            self._label = matched.obs.label
            self._is_large = matched.obs.is_large
            self._last_score = matched.obs.score

        conv = min(1.0, self._frames_tracked / max(float(self.min_converged_frames), 1.0))
        conf = float(0.4 * self._last_score + 0.6 * conv)

        return TargetState(
            valid=True,
            target_id=self._target_id,
            timestamp_s=timestamp_s,
            x=self._x.copy(),
            P=self._P.copy(),
            label=self._label,
            is_large=self._is_large,
            confidence=conf,
            frames_tracked=self._frames_tracked,
            lost_duration_s=0.0,
            armor_switched=armor_switched,
            innovation_norm=self._last_innov_norm,
        )

    def current_armor_pos(self, state: TargetState) -> np.ndarray:
        return self._armor_from_state(state.x)[:3]

    def predict_at(self, state: TargetState, dt: float) -> Tuple[np.ndarray, float]:
        """Predict tracked armor position & yaw at t + dt using chassis-center kinematics."""
        xc, yc, zc, vxc, vyc, vzc, yaw, vyaw = state.x
        future_yaw = wrap_angle(float(yaw + vyaw * dt))
        xc_f = xc + vxc * dt
        yc_f = yc + vyc * dt
        zc_f = zc + vzc * dt
        px_f = xc_f + self.armor_radius * math.cos(future_yaw)
        py_f = yc_f + self.armor_radius * math.sin(future_yaw)
        return np.array([px_f, py_f, zc_f], dtype=np.float64), future_yaw

    def predict_best_armor_at(self, state: TargetState, dt: float,
                              prefer_next_vyaw: float = 3.5) -> Tuple[np.ndarray, float, bool]:
        """For spinning robots, select the armor among the 4 slots most squarely facing the muzzle at t + dt."""
        xc, yc, zc, vxc, vyc, vzc, yaw, vyaw = state.x
        p_curr, yaw_curr = self.predict_at(state, dt)
        if abs(vyaw) < prefer_next_vyaw:
            return p_curr, yaw_curr, False

        xc_f = xc + vxc * dt
        yc_f = yc + vyc * dt
        zc_f = zc + vzc * dt

        best_p = p_curr
        best_yaw = yaw_curr
        best_align = -2.0
        switched = False
        for k in range(4):
            cand_yaw = wrap_angle(yaw_curr + k * 0.5 * math.pi)
            cand_p = np.array([
                xc_f + self.armor_radius * math.cos(cand_yaw),
                yc_f + self.armor_radius * math.sin(cand_yaw),
                zc_f,
            ], dtype=np.float64)
            to_cam = -cand_p[:2]
            norm_tc = max(float(np.linalg.norm(to_cam)), 1e-6)
            align = (to_cam[0] * math.cos(cand_yaw) + to_cam[1] * math.sin(cand_yaw)) / norm_tc
            if align > best_align:
                best_align = align
                best_p = cand_p
                best_yaw = cand_yaw
                switched = (k != 0)
        return best_p, best_yaw, switched

    @staticmethod
    def calibrate_r_from_static_samples(positions: np.ndarray, yaws: np.ndarray) -> Dict[str, float]:
        """Empirically calibrate measurement noise R from stationary observations."""
        pos_var = np.var(positions, axis=0)
        yaw_diffs = np.array([wrap_angle(float(y - yaws[0])) for y in yaws])
        yaw_var = float(np.var(yaw_diffs))
        return {
            'r_x': float(pos_var[0]),
            'r_y': float(pos_var[1]),
            'r_z': float(pos_var[2]),
            'r_pos_mean': float(np.mean(pos_var)),
            'r_yaw': yaw_var,
        }
