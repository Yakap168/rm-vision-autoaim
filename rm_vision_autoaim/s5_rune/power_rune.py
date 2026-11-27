"""S5 · 能量机关 (进阶加分模块): 符靶视觉检测 + 状态机 + 正弦周期运动在线拟合与提前量预测。

运动模型与 Daedalus `src/robomaster/power_rune/rotation.rs` 严格一致:
  - 小符 (Small): 恒定角速度 omega = sgn * pi / 3 (rad/s)
  - 大符 (Large): 周期变速 omega(t) = sgn * [ a * sin(w * t + phi) + (2.090 - a) ]
    其中 a in [0.780, 1.045], w in [1.884, 2.000], b = 2.090 - a
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.optimize import least_squares

from rm_vision_autoaim.common.geometry import wrap_angle


@dataclass
class RuneObservation:
    timestamp_s: float
    r_center_px: np.ndarray        # (u, v) R标中心
    target_center_px: np.ndarray   # (u, v) 待击打符靶中心
    angle_rad: float               # 当前符靶相对R标极角 (rad)
    activated_count: int           # 已激活扇叶数 (0~5)
    stage: str                     # 'INACTIVE' | 'ACTIVATING' | 'ACTIVATED' | 'COMPLETED'


@dataclass
class RuneFitResult:
    mode: str                      # 'small' | 'large'
    clockwise: bool
    a: float
    omega: float
    phi: float
    b: float
    rmse_rad_s: float
    converged: bool


class PowerRuneDetector:
    """Visual detector for unactivated/activated power rune blades & R-center."""

    def __init__(self, target_color: str = 'blue'):
        self.target_color = target_color.lower()

    def detect(self, bgr: np.ndarray, timestamp_s: float) -> Optional[RuneObservation]:
        b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
        diff = cv2.subtract(b, r) if self.target_color == 'blue' else cv2.subtract(r, b)
        _, mask = cv2.threshold(diff, 70, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            return None

        # Heuristic separation: small compact contour near center = R-logo;
        # elongated / hollow contour with child = unactivated target blade; filled bright blade = activated
        candidates = []
        for idx, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 30.0:
                continue
            M = cv2.moments(cnt)
            if M['m00'] < 1e-3:
                continue
            cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            aspect = max(rw, rh) / max(min(rw, rh), 1e-3)
            has_child = hierarchy[0][idx][2] != -1
            candidates.append((idx, area, np.array([cx, cy], dtype=np.float32), aspect, has_child))

        if len(candidates) < 2:
            return None

        # Pick compact small R-center candidate (aspect ~ 1.0, smaller area)
        r_cands = [c for c in candidates if c[3] < 1.6 and c[1] < 2500.0]
        r_center = min(r_cands, key=lambda c: abs(c[3] - 1.0))[2] if r_cands else candidates[0][2]

        # Pick target blade (farthest unactivated / hollow contour from R-center)
        blades = [c for c in candidates if np.linalg.norm(c[2] - r_center) > 25.0]
        if not blades:
            return None
        target = max(blades, key=lambda c: (1 if c[4] else 0, np.linalg.norm(c[2] - r_center)))
        activated_count = sum(1 for c in blades if not c[4])

        vec = target[2] - r_center
        angle = math.atan2(float(-vec[1]), float(vec[0]))  # math angle CCW
        if activated_count >= 5:
            stage = 'COMPLETED'
        elif activated_count > 0:
            stage = 'ACTIVATING'
        else:
            stage = 'ACTIVATING'

        return RuneObservation(
            timestamp_s=timestamp_s,
            r_center_px=r_center,
            target_center_px=target[2],
            angle_rad=angle,
            activated_count=activated_count,
            stage=stage,
        )


class SinusoidalRunePredictor:
    """Online sinusoidal velocity fitter & analytical integral phase predictor for S5 Power Rune."""

    SMALL_OMEGA = math.pi / 3.0

    def __init__(self, params: Optional[Dict] = None):
        p = params or {}
        self.fit_min_samples = int(p.get('fit_min_samples', 25))
        self.fit_window_s = float(p.get('fit_window_s', 3.5))
        self.max_fit_rmse = float(p.get('max_fit_rmse_rad_s', 0.18))

        self._samples: Deque[Tuple[float, float]] = deque(maxlen=400)  # (t, unwrapped_angle)
        self._vel_samples: Deque[Tuple[float, float]] = deque(maxlen=400)  # (t_mid, omega_obs)
        self._t0: Optional[float] = None
        self._last_fit: Optional[RuneFitResult] = None
        self.convergence_trace: List[Dict] = []

    def reset(self):
        self._samples.clear()
        self._vel_samples.clear()
        self._t0 = None
        self._last_fit = None
        self.convergence_trace.clear()

    def add_observation(self, timestamp_s: float, angle_rad: float) -> Optional[RuneFitResult]:
        if self._t0 is None:
            self._t0 = timestamp_s
        t_rel = timestamp_s - self._t0

        if self._samples:
            prev_t, prev_ang = self._samples[-1]
            dt = t_rel - prev_t
            if dt <= 1e-4:
                return self._last_fit
            d_ang = wrap_angle(angle_rad - wrap_angle(prev_ang))
            # Reject blade-switch jump (~72 deg = 2*pi/5 multiples)
            if abs(d_ang) > 0.6:
                # Re-anchor unwrapped angle modulo 2*pi/5
                sector = 2.0 * math.pi / 5.0
                d_ang = ((d_ang + 0.5 * sector) % sector) - 0.5 * sector
            unwrapped = prev_ang + d_ang
            self._samples.append((t_rel, unwrapped))
            # Use 3-step central difference when available to cut finite-difference angular velocity noise by ~3x
            if len(self._samples) >= 4:
                t_old, ang_old = self._samples[-4]
                dt_win = t_rel - t_old
                if dt_win > 1e-3:
                    omega_obs = (unwrapped - ang_old) / dt_win
                    if abs(omega_obs) < 5.0:
                        self._vel_samples.append((0.5 * (t_old + t_rel), omega_obs))
            else:
                omega_obs = d_ang / dt
                if abs(omega_obs) < 5.0:
                    self._vel_samples.append((0.5 * (prev_t + t_rel), omega_obs))
        else:
            self._samples.append((t_rel, angle_rad))

        # Prune outside sliding window
        while len(self._vel_samples) > self.fit_min_samples and (t_rel - self._vel_samples[0][0]) > self.fit_window_s:
            self._vel_samples.popleft()

        if len(self._vel_samples) >= self.fit_min_samples:
            self._last_fit = self._fit_online(t_rel)
        return self._last_fit

    def _fit_online(self, t_now: float) -> RuneFitResult:
        arr = np.array(self._vel_samples, dtype=np.float64)
        ts = arr[:, 0]
        ws = arr[:, 1]

        mean_w = float(np.mean(ws))
        clockwise = mean_w >= 0.0
        sgn = 1.0 if clockwise else -1.0
        ws_pos = sgn * ws

        # Compare Small (constant pi/3) vs Large (a*sin(w*t + phi) + (2.090 - a))
        small_rmse = float(np.sqrt(np.mean((ws_pos - self.SMALL_OMEGA) ** 2)))
        w_std = float(np.std(ws_pos))

        if w_std < 0.14 and small_rmse < 0.18:
            fit = RuneFitResult(
                mode='small', clockwise=clockwise,
                a=0.0, omega=0.0, phi=0.0, b=self.SMALL_OMEGA,
                rmse_rad_s=small_rmse, converged=True,
            )
        else:
            def residuals(theta):
                a, w, phi = theta
                b = 2.090 - a
                return (a * np.sin(w * ts + phi) + b) - ws_pos

            x0 = np.array([0.91, 1.94, 0.0], dtype=np.float64)
            if self._last_fit is not None and self._last_fit.mode == 'large':
                x0 = np.array([self._last_fit.a, self._last_fit.omega, self._last_fit.phi], dtype=np.float64)

            bounds = ([0.75, 1.85, -2.0 * math.pi], [1.08, 2.05, 2.0 * math.pi])
            res = least_squares(residuals, x0, bounds=bounds, max_nfev=80)
            a, w, phi = [float(v) for v in res.x]
            b = 2.090 - a
            rmse = float(np.sqrt(np.mean(res.fun ** 2)))
            fit = RuneFitResult(
                mode='large', clockwise=clockwise,
                a=a, omega=w, phi=wrap_angle(phi), b=b,
                rmse_rad_s=rmse, converged=(rmse <= self.max_fit_rmse),
            )

        self.convergence_trace.append({
            't_s': round(t_now, 4),
            'mode': fit.mode,
            'a': round(fit.a, 4),
            'omega': round(fit.omega, 4),
            'phi': round(fit.phi, 4),
            'rmse': round(fit.rmse_rad_s, 4),
            'converged': fit.converged,
        })
        return fit

    def predict_delta_angle(self, timestamp_s: float, lead_dt: float) -> float:
        """Analytically integrate angular velocity over [t, t + lead_dt]."""
        if self._last_fit is None or self._t0 is None:
            return 0.0
        f = self._last_fit
        sgn = 1.0 if f.clockwise else -1.0
        if f.mode == 'small' or abs(f.omega) < 1e-6:
            return sgn * f.b * lead_dt
        t1 = timestamp_s - self._t0
        t2 = t1 + lead_dt
        # Integral of a*sin(w*t + phi) + b from t1 to t2:
        #   -(a/w)*(cos(w*t2 + phi) - cos(w*t1 + phi)) + b*(t2 - t1)
        delta = -(f.a / f.omega) * (math.cos(f.omega * t2 + f.phi) - math.cos(f.omega * t1 + f.phi)) + f.b * lead_dt
        return sgn * delta


def main(args=None):
    """Real ROS 2 PowerRuneNode: subscribes to /image_raw, /camera_info, /tf and publishes /rm_gimbal/cmd."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage
    from rm_interfaces.msg import GimbalCmd

    from rm_vision_autoaim.common.geometry import gimbal_rot_to_yaw_pitch_deg, vector_to_yaw_pitch_deg, wrap_angle_deg
    from rm_vision_autoaim.s2_observer.pnp_observer import TimeSyncedTFBuffer
    from rm_vision_autoaim.s4_planner.ballistics_planner import BallisticsPlanner

    class PowerRuneNode(Node):
        def __init__(self):
            super().__init__('power_rune_node')
            self.declare_parameter('target_color', 'blue')
            self.declare_parameter('rune_distance_m', 7.0)
            self.declare_parameter('rune_radius_m', 0.70)
            self.declare_parameter('bullet_speed_mps', 25.0)
            self.declare_parameter('system_latency_s', 0.030)

            self.target_color = str(self.get_parameter('target_color').value)
            self.rune_distance_m = float(self.get_parameter('rune_distance_m').value)
            self.rune_radius_m = float(self.get_parameter('rune_radius_m').value)
            self.system_latency_s = float(self.get_parameter('system_latency_s').value)

            self.detector = PowerRuneDetector(target_color=self.target_color)
            self.predictor = SinusoidalRunePredictor()
            self.planner = BallisticsPlanner({'bullet_speed_mps': float(self.get_parameter('bullet_speed_mps').value)})
            self.tf_buf = TimeSyncedTFBuffer(max_history=400)
            self._K: Optional[np.ndarray] = None

            self._cmd_pub = self.create_publisher(GimbalCmd, '/rm_gimbal/cmd', qos_profile_sensor_data)
            self._dbg_pub = self.create_publisher(Image, '/power_rune/debug_image', 5)
            self.create_subscription(CameraInfo, '/camera_info', self._on_ci, 10)
            self.create_subscription(TFMessage, '/tf', self._on_tf, 100)
            self.create_subscription(Image, '/image_raw', self._on_img, 10)
            self.get_logger().info(f'PowerRuneNode started | target_color={self.target_color}')

        def _on_ci(self, msg: CameraInfo):
            self._K = np.array(msg.k, dtype=np.float64).reshape(3, 3)

        def _on_tf(self, msg: TFMessage):
            for tf in msg.transforms:
                s = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
                tr, q = tf.transform.translation, tf.transform.rotation
                self.tf_buf.add_transform(
                    tf.header.frame_id, tf.child_frame_id, s,
                    (tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w),
                )

        def _on_img(self, msg: Image):
            if self._K is None:
                return
            stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding.lower() == 'rgb8' else arr

            obs = self.detector.detect(bgr, stamp_s)
            cmd = GimbalCmd()
            cmd.header.stamp = msg.header.stamp
            cmd.header.frame_id = 'odom'
            cmd.distance = -1.0
            cmd.fire_advice = False

            if obs is None:
                self._cmd_pub.publish(cmd)
                return

            fit = self.predictor.add_observation(stamp_s, obs.angle_rad)
            T_odom_cam = self.tf_buf.lookup_chain(
                ['odom', 'gimbal_link', 'camera_link', 'camera_optical_frame'], stamp_s, max_extrap_s=0.06
            )
            T_odom_gimbal = self.tf_buf.lookup_edge('odom', 'gimbal_link', stamp_s, max_extrap_s=0.06)
            if T_odom_cam is None or T_odom_gimbal is None:
                self._cmd_pub.publish(cmd)
                return

            # Predict lead pixel along circular blade orbit centered at R-logo
            r_px = float(np.linalg.norm(obs.target_center_px - obs.r_center_px))
            tof_s = self.rune_distance_m / max(self.planner.v0, 1.0)
            delta_ang = self.predictor.predict_delta_angle(stamp_s, tof_s + self.system_latency_s) if fit else 0.0
            pred_ang = obs.angle_rad + delta_ang
            u_pred = float(obs.r_center_px[0] + r_px * math.cos(pred_ang))
            v_pred = float(obs.r_center_px[1] - r_px * math.sin(pred_ang))

            # Back-project predicted pixel to 3D ray in odom frame at nominal rune plane depth
            fx, fy, cx, cy = self._K[0, 0], self._K[1, 1], self._K[0, 2], self._K[1, 2]
            ray_cam = np.array([(u_pred - cx) / fx, (v_pred - cy) / fy, 1.0], dtype=np.float64)
            ray_cam /= max(np.linalg.norm(ray_cam), 1e-6)
            p_cam = ray_cam * self.rune_distance_m
            p_odom = T_odom_cam[:3, :3] @ p_cam + T_odom_cam[:3, 3]

            horiz = math.hypot(float(p_odom[0]), float(p_odom[1]))
            pitch_rad, _ = self.planner.solve_iterative_rk4(horiz, float(p_odom[2]))
            yaw_deg, _ = vector_to_yaw_pitch_deg(p_odom)
            pitch_deg = math.degrees(pitch_rad)
            cur_yaw, cur_pitch = gimbal_rot_to_yaw_pitch_deg(T_odom_gimbal[:3, :3])

            cmd.yaw = float(yaw_deg)
            cmd.pitch = float(pitch_deg)
            cmd.yaw_diff = float(wrap_angle_deg(yaw_deg - cur_yaw))
            cmd.pitch_diff = float(pitch_deg - cur_pitch)
            cmd.distance = float(np.linalg.norm(p_odom))
            cmd.fire_advice = bool(fit is not None and fit.converged and abs(cmd.yaw_diff) < 1.5 and abs(cmd.pitch_diff) < 1.5)
            self._cmd_pub.publish(cmd)

    rclpy.init(args=args)
    node = PowerRuneNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
