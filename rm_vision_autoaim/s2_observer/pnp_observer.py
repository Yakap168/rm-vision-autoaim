"""S2 观测器: 时间同步 TF 坐标变换链路 + 多算法 PnP 解算 + 翻转抑制与误差自评。

坐标系链路 (与 Daedalus src/ros2/plugin.rs 严格对齐):
  像素 (u, v) --[PnP + K]--> camera_optical_frame
              --[TF]--> camera_link
              --[TF]--> gimbal_link
              --[TF]--> odom  (世界系, 原点随底盘位于云台, 姿态恒为世界轴向)
"""

from collections import deque
import math
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np

from rm_vision_autoaim.common.geometry import (
    make_transform_matrix,
    quat_to_rotmat,
    slerp_quat,
    wrap_angle,
)
from rm_vision_autoaim.common.types import ArmorObs, ArmorPose3D


class TimeSyncedTFBuffer:
    """Lightweight time-interpolating TF tree buffer for offline bag / benchmark / ROS2 use."""

    def __init__(self, max_history: int = 400):
        self._edges: Dict[Tuple[str, str], Deque[Tuple[float, np.ndarray, np.ndarray]]] = {}
        self._max_history = max_history

    def add_transform(self, parent: str, child: str, stamp_s: float,
                      t: Tuple[float, float, float], q: Tuple[float, float, float, float]):
        key = (parent, child)
        if key not in self._edges:
            self._edges[key] = deque(maxlen=self._max_history)
        buf = self._edges[key]
        t_arr = np.array(t, dtype=np.float64)
        q_arr = np.array(q, dtype=np.float64)
        if buf and stamp_s < buf[-1][0]:
            # Insert in sorted order if slightly out-of-order
            items = list(buf)
            items.append((stamp_s, t_arr, q_arr))
            items.sort(key=lambda x: x[0])
            buf.clear()
            buf.extend(items[-self._max_history:])
        else:
            buf.append((stamp_s, t_arr, q_arr))

    def lookup_edge(self, parent: str, child: str, stamp_s: float,
                    max_extrap_s: float = 0.05) -> Optional[np.ndarray]:
        """Interpolate T_parent_child at exact timestamp stamp_s (never blindly using latest)."""
        buf = self._edges.get((parent, child))
        if not buf:
            return None
        if len(buf) == 1:
            dt = abs(stamp_s - buf[0][0])
            if dt > max_extrap_s:
                return None
            return make_transform_matrix(tuple(buf[0][1]), tuple(buf[0][2]))

        if stamp_s <= buf[0][0]:
            if (buf[0][0] - stamp_s) > max_extrap_s:
                return None
            return make_transform_matrix(tuple(buf[0][1]), tuple(buf[0][2]))
        if stamp_s >= buf[-1][0]:
            if (stamp_s - buf[-1][0]) > max_extrap_s:
                return None
            return make_transform_matrix(tuple(buf[-1][1]), tuple(buf[-1][2]))

        # Binary-like scan from right (most queries are near latest)
        for i in range(len(buf) - 1, 0, -1):
            t0, p0, q0 = buf[i - 1]
            t1, p1, q1 = buf[i]
            if t0 <= stamp_s <= t1:
                denom = max(t1 - t0, 1e-9)
                alpha = (stamp_s - t0) / denom
                p = (1.0 - alpha) * p0 + alpha * p1
                q = slerp_quat(q0, q1, alpha)
                return make_transform_matrix(tuple(p), tuple(q))
        return None

    def lookup_chain(self, chain: List[str], stamp_s: float,
                     max_extrap_s: float = 0.05) -> Optional[np.ndarray]:
        """Compose T_{chain[0]}_{chain[-1]} = T_{0->1} @ T_{1->2} @ ..."""
        T = np.eye(4, dtype=np.float64)
        for i in range(len(chain) - 1):
            edge = self.lookup_edge(chain[i], chain[i + 1], stamp_s, max_extrap_s)
            if edge is None:
                return None
            T = T @ edge
        return T


class PnPObserver:
    """Monocular armor PnP solver with IPPE_SQUARE / SQPNP / ITERATIVE comparison & flip suppression."""

    def __init__(self, params: Optional[Dict] = None):
        p = params or {}
        self.pnp_method = str(p.get('pnp_method', 'IPPE_SQUARE')).upper()
        self.small_w = float(p.get('small_armor_width', 0.135))
        self.small_h = float(p.get('small_armor_height', 0.055))
        self.large_w = float(p.get('large_armor_width', 0.230))
        self.large_h = float(p.get('large_armor_height', 0.055))
        self.min_valid_dist = float(p.get('min_valid_dist_m', 0.35))
        self.max_valid_dist = float(p.get('max_valid_dist_m', 18.0))
        self.max_reproj_err = float(p.get('max_reproj_err_px', 12.0))
        self._last_yaw_odom: Optional[float] = None

    def armor_object_points(self, is_large: bool) -> np.ndarray:
        """3D object corners in armor local frame matching [TL, TR, BR, BL].

        Armor local frame:
          +X: armor right, +Y: armor down, +Z: into the armor plate (so outward normal is -Z).
        """
        w = self.large_w if is_large else self.small_w
        h = self.large_h if is_large else self.small_h
        hw, hh = 0.5 * w, 0.5 * h
        return np.array([
            [-hw, -hh, 0.0],  # TL
            [+hw, -hh, 0.0],  # TR
            [+hw, +hh, 0.0],  # BR
            [-hw, +hh, 0.0],  # BL
        ], dtype=np.float64)

    @staticmethod
    def _reprojection_rmse(obj_pts: np.ndarray, img_pts: np.ndarray,
                           rvec: np.ndarray, tvec: np.ndarray,
                           K: np.ndarray, D: np.ndarray) -> float:
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
        proj = proj.reshape(-1, 2)
        err = np.linalg.norm(proj - img_pts, axis=1)
        return float(np.sqrt(np.mean(err ** 2)))

    def _solve_raw_candidates(self, obj_pts: np.ndarray, img_pts: np.ndarray,
                              K: np.ndarray, D: np.ndarray,
                              method: str) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        method = method.upper()
        candidates: List[Tuple[np.ndarray, np.ndarray, float]] = []

        if method == 'IPPE_SQUARE':
            # Note: RM armor is rectangular (not square), so SOLVEPNP_IPPE handles arbitrary planar rectangles
            # while still returning BOTH coplanar analytical solutions for ambiguity disambiguation!
            try:
                retval, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
                    obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_IPPE
                )
                if retval > 0:
                    for rv, tv in zip(rvecs, tvecs):
                        err = self._reprojection_rmse(obj_pts, img_pts, rv, tv, K, D)
                        candidates.append((rv, tv, err))
            except cv2.error:
                pass
        elif method == 'SQPNP':
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                candidates.append((rvec, tvec, self._reprojection_rmse(obj_pts, img_pts, rvec, tvec, K, D)))
        elif method == 'ITERATIVE':
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                candidates.append((rvec, tvec, self._reprojection_rmse(obj_pts, img_pts, rvec, tvec, K, D)))

        # Fallback to SQPNP if chosen method failed
        if not candidates:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                candidates.append((rvec, tvec, self._reprojection_rmse(obj_pts, img_pts, rvec, tvec, K, D)))
        return candidates

    def solve(self, obs: ArmorObs, K: np.ndarray, D: np.ndarray,
              T_odom_cam: np.ndarray, timestamp_s: float,
              method_override: Optional[str] = None,
              prev_yaw_odom: Optional[float] = None) -> Optional[ArmorPose3D]:
        """Solve armor 3D pose in camera_optical_frame and transform to odom with flip/sanity guards."""
        method = (method_override or self.pnp_method).upper()
        obj_pts = self.armor_object_points(obs.is_large)
        img_pts = obs.corners.astype(np.float64)

        candidates = self._solve_raw_candidates(obj_pts, img_pts, K, D, method)
        if not candidates:
            return None

        R_odom_cam = T_odom_cam[:3, :3]
        t_odom_cam = T_odom_cam[:3, 3]
        ref_yaw = prev_yaw_odom if prev_yaw_odom is not None else self._last_yaw_odom

        best_pose: Optional[ArmorPose3D] = None
        best_cost = float('inf')

        for rvec, tvec, reproj_err in candidates:
            t_cam = tvec.reshape(3)
            z_cam = float(t_cam[2])
            dist = float(np.linalg.norm(t_cam))
            if z_cam <= 0.0 or not (self.min_valid_dist <= dist <= self.max_valid_dist):
                continue
            if reproj_err > self.max_reproj_err:
                continue

            R_cam_armor, _ = cv2.Rodrigues(rvec)
            # Outward normal in camera frame is -R_cam_armor[:, 2]; must point toward camera (-t_cam)
            normal_cam = -R_cam_armor[:, 2]
            view_dir = -t_cam / max(dist, 1e-6)
            facing_cos = float(np.dot(normal_cam, view_dir))
            if facing_cos < 0.05:
                continue

            # Transform to odom world frame
            p_odom = R_odom_cam @ t_cam + t_odom_cam
            R_odom_armor = R_odom_cam @ R_cam_armor
            normal_odom = -R_odom_armor[:, 2]
            yaw_odom = math.atan2(float(normal_odom[1]), float(normal_odom[0]))

            # Coplanar ambiguity cost: reprojection error + yaw continuity + gravity-up verticality penalty
            # Armor +Y axis should roughly point downward (-Z in ROS odom), i.e., R_odom_armor[2, 1] < 0
            up_align_pen = max(0.0, float(R_odom_armor[2, 1]) + 0.5) * 15.0
            yaw_pen = 0.0
            if ref_yaw is not None:
                yaw_pen = 2.5 * abs(wrap_angle(yaw_odom - ref_yaw))
            cost = reproj_err + yaw_pen + up_align_pen

            if cost < best_cost:
                best_cost = cost
                best_pose = ArmorPose3D(
                    obs=obs,
                    timestamp_s=timestamp_s,
                    position_cam=t_cam,
                    position_odom=p_odom,
                    rot_odom=R_odom_armor,
                    yaw_odom=yaw_odom,
                    distance=dist,
                    reproj_error_px=reproj_err,
                    pnp_method=method,
                )

        if best_pose is not None:
            self._last_yaw_odom = best_pose.yaw_odom
        return best_pose
