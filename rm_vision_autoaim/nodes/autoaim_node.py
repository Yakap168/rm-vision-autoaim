#!/usr/bin/env python3
"""完整自瞄 ROS 2 节点: S1(识别) -> S2(时间同步TF+PnP观测) -> S3(8维EKF估计) -> S4(弹道+提前量+开火决策)。

订阅:
  - /image_raw (sensor_msgs/Image)
  - /camera_info (sensor_msgs/CameraInfo)
  - /tf (tf2_msgs/TFMessage, 用于精确时间戳插值与离线 armor_<id> 真值对拍)
发布:
  - /rm_gimbal/cmd (rm_interfaces/msg/GimbalCmd, QoS=sensor_data)
  - /autoaim/debug_image (sensor_msgs/Image, 可选调试可视化)
输出:
  - 节点退出或定时自动导出指标 JSON 报告 (metrics_json_path)
"""

import json
import math
import os
import time
from typing import Dict, List, Optional
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from rm_interfaces.msg import GimbalCmd

from rm_vision_autoaim.common.geometry import gimbal_rot_to_yaw_pitch_deg, make_transform_matrix
from rm_vision_autoaim.common.types import ArmorPose3D
from rm_vision_autoaim.s1_detector.dl_detector import DeepLearningArmorDetector
from rm_vision_autoaim.s1_detector.traditional import TraditionalArmorDetector
from rm_vision_autoaim.s2_observer.pnp_observer import PnPObserver, TimeSyncedTFBuffer
from rm_vision_autoaim.s3_estimator.ekf_tracker import ArmorEKFTracker
from rm_vision_autoaim.s4_planner.ballistics_planner import BallisticsPlanner


class AutoAimNode(Node):
    def __init__(self):
        super().__init__('autoaim_node')
        self._declare_all_params()

        self.target_color = self.get_parameter('target_color').value
        self.backend = self.get_parameter('detector_backend').value
        self.enable_debug_viz = bool(self.get_parameter('enable_debug_viz').value)
        self.debug_output_dir = str(self.get_parameter('debug_output_dir').value)
        self.metrics_json_path = str(self.get_parameter('metrics_json_path').value)
        self.enable_gt_eval = bool(self.get_parameter('enable_gt_eval').value)

        det_params = {
            'coarse_scale': self.get_parameter('detector.coarse_scale').value,
            'adaptive_thresh_k': self.get_parameter('detector.adaptive_thresh_k').value,
            'min_diff_thresh': self.get_parameter('detector.min_diff_thresh').value,
            'min_brightness': self.get_parameter('detector.min_brightness').value,
            'light_min_area': self.get_parameter('detector.light_min_area').value,
            'light_min_aspect': self.get_parameter('detector.light_min_aspect').value,
            'light_max_aspect': self.get_parameter('detector.light_max_aspect').value,
            'light_max_tilt_deg': self.get_parameter('detector.light_max_tilt_deg').value,
            'pair_max_angle_diff_deg': self.get_parameter('detector.pair_max_angle_diff_deg').value,
            'pair_min_len_ratio': self.get_parameter('detector.pair_min_len_ratio').value,
            'pair_min_center_y_ratio': self.get_parameter('detector.pair_min_center_y_ratio').value,
            'pair_min_width_ratio': self.get_parameter('detector.pair_min_width_ratio').value,
            'pair_max_width_ratio': self.get_parameter('detector.pair_max_width_ratio').value,
            'large_armor_ratio_thresh': self.get_parameter('detector.large_armor_ratio_thresh').value,
            'max_center_angle_deg': self.get_parameter('detector.max_center_angle_deg').value,
            'min_score': self.get_parameter('detector.min_score').value,
            'dl_model_path': self.get_parameter('detector.dl_model_path').value,
        }
        obs_params = {
            'pnp_method': self.get_parameter('observer.pnp_method').value,
            'small_armor_width': self.get_parameter('observer.small_armor_width').value,
            'small_armor_height': self.get_parameter('observer.small_armor_height').value,
            'large_armor_width': self.get_parameter('observer.large_armor_width').value,
            'large_armor_height': self.get_parameter('observer.large_armor_height').value,
            'min_valid_dist_m': self.get_parameter('observer.min_valid_dist_m').value,
            'max_valid_dist_m': self.get_parameter('observer.max_valid_dist_m').value,
            'max_reproj_err_px': self.get_parameter('observer.max_reproj_err_px').value,
        }
        est_params = {
            'q_pos': self.get_parameter('estimator.q_pos').value,
            'q_vel': self.get_parameter('estimator.q_vel').value,
            'q_yaw': self.get_parameter('estimator.q_yaw').value,
            'q_vyaw': self.get_parameter('estimator.q_vyaw').value,
            'r_pos_base': self.get_parameter('estimator.r_pos_base').value,
            'r_pos_dist_scale': self.get_parameter('estimator.r_pos_dist_scale').value,
            'r_yaw': self.get_parameter('estimator.r_yaw').value,
            'assoc_max_dist_m': self.get_parameter('estimator.assoc_max_dist_m').value,
            'armor_switch_yaw_thresh_rad': self.get_parameter('estimator.armor_switch_yaw_thresh_rad').value,
            'armor_radius_m': self.get_parameter('estimator.armor_radius_m').value,
            'lost_timeout_s': self.get_parameter('estimator.lost_timeout_s').value,
            'reacquire_keep_s': self.get_parameter('estimator.reacquire_keep_s').value,
            'min_converged_frames': self.get_parameter('estimator.min_converged_frames').value,
        }
        plan_params = {
            'bullet_speed_mps': self.get_parameter('planner.bullet_speed_mps').value,
            'gravity_mps2': self.get_parameter('planner.gravity_mps2').value,
            'enable_air_drag': self.get_parameter('planner.enable_air_drag').value,
            'drag_k': self.get_parameter('planner.drag_k').value,
            'ballistic_method': self.get_parameter('planner.ballistic_method').value,
            'tof_fixed_point_iters': self.get_parameter('planner.tof_fixed_point_iters').value,
            'system_latency_s': self.get_parameter('planner.system_latency_s').value,
            'fire_yaw_thresh_deg': self.get_parameter('planner.fire_yaw_thresh_deg').value,
            'fire_pitch_thresh_deg': self.get_parameter('planner.fire_pitch_thresh_deg').value,
            'fire_max_vyaw_rad_s': self.get_parameter('planner.fire_max_vyaw_rad_s').value,
            'fire_min_confidence': self.get_parameter('planner.fire_min_confidence').value,
            'output_ema_alpha': self.get_parameter('planner.output_ema_alpha').value,
            'prefer_next_armor_vyaw': self.get_parameter('planner.prefer_next_armor_vyaw').value,
            'min_converged_frames': self.get_parameter('estimator.min_converged_frames').value,
        }

        if self.backend == 'dl':
            self.detector = DeepLearningArmorDetector(det_params, target_color=self.target_color)
        else:
            self.detector = TraditionalArmorDetector(det_params, target_color=self.target_color)
        self.observer = PnPObserver(obs_params)
        self.tracker = ArmorEKFTracker(est_params)
        self.planner = BallisticsPlanner(plan_params)
        self.tf_buf = TimeSyncedTFBuffer(max_history=600)

        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._gt_armors_map: Dict[str, np.ndarray] = {}
        self._last_odom_in_map: Optional[np.ndarray] = None
        self._last_odom_t: Optional[float] = None
        self._last_img_stamp_s: Optional[float] = None
        self._own_vel_odom = np.zeros(3, dtype=np.float64)

        # Runtime telemetry & metrics
        self._start_wall = time.monotonic()
        self._frame_count = 0
        self._detected_frames = 0
        self._lost_events = 0
        self._was_valid = False
        self._fire_cmds = 0
        self._det_ms_list: List[float] = []
        self._e2e_ms_list: List[float] = []
        self._reproj_list: List[float] = []
        self._gt_pos_err_list: List[float] = []
        self._gt_ekf_err_list: List[float] = []
        self._saved_debug_frames = 0

        self._cmd_pub = self.create_publisher(GimbalCmd, '/rm_gimbal/cmd', qos_profile_sensor_data)
        self._dbg_pub = self.create_publisher(Image, '/autoaim/debug_image', 5) if self.enable_debug_viz else None

        self.create_subscription(CameraInfo, '/camera_info', self._on_camera_info, 10)
        self.create_subscription(TFMessage, '/tf', self._on_tf, 100)
        self.create_subscription(Image, '/image_raw', self._on_image, 10)
        self.create_timer(2.0, self._log_status)

        self.get_logger().info(
            f'AutoAimNode initialized | backend={self.backend} target={self.target_color} '
            f'pnp={self.observer.pnp_method} ballistics={self.planner.ballistic_method}'
        )

    def _declare_all_params(self):
        defaults = {
            'target_color': 'blue',
            'detector_backend': 'traditional',
            'enable_debug_viz': True,
            'debug_output_dir': 'results/debug',
            'metrics_json_path': 'results/daedalus_live_metrics.json',
            'enable_gt_eval': True,
            'control_rate_hz': 60.0,
            'detector.coarse_scale': 0.5,
            'detector.adaptive_thresh_k': 2.2,
            'detector.min_diff_thresh': 55,
            'detector.min_brightness': 110,
            'detector.light_min_area': 3.5,
            'detector.light_min_aspect': 1.4,
            'detector.light_max_aspect': 28.0,
            'detector.light_max_tilt_deg': 42.0,
            'detector.pair_max_angle_diff_deg': 16.0,
            'detector.pair_min_len_ratio': 0.45,
            'detector.pair_min_center_y_ratio': 0.90,
            'detector.pair_min_width_ratio': 0.52,
            'detector.pair_max_width_ratio': 5.2,
            'detector.large_armor_ratio_thresh': 3.15,
            'detector.max_center_angle_deg': 28.0,
            'detector.min_score': 0.45,
            'detector.dl_model_path': 'models/armor_cnn_kp.npz',
            'observer.world_frame': 'odom',
            'observer.camera_frame': 'camera_optical_frame',
            'observer.muzzle_frame': 'muzzle_link',
            'observer.pnp_method': 'IPPE_SQUARE',
            'observer.small_armor_width': 0.135,
            'observer.small_armor_height': 0.055,
            'observer.large_armor_width': 0.230,
            'observer.large_armor_height': 0.055,
            'observer.min_valid_dist_m': 0.35,
            'observer.max_valid_dist_m': 18.0,
            'observer.max_reproj_err_px': 12.0,
            'observer.tf_sync_timeout_s': 0.03,
            'estimator.q_pos': 0.002,
            'estimator.q_vel': 6.5,
            'estimator.q_yaw': 0.02,
            'estimator.q_vyaw': 18.0,
            'estimator.r_pos_base': 0.0005,
            'estimator.r_pos_dist_scale': 0.00025,
            'estimator.r_yaw': 0.025,
            'estimator.assoc_max_dist_m': 0.70,
            'estimator.armor_switch_yaw_thresh_rad': 0.78,
            'estimator.armor_radius_m': 0.26,
            'estimator.lost_timeout_s': 0.025,
            'estimator.reacquire_keep_s': 0.65,
            'estimator.min_converged_frames': 8,
            'planner.bullet_speed_mps': 25.0,
            'planner.gravity_mps2': 9.81,
            'planner.enable_air_drag': False,
            'planner.drag_k': 0.0098,
            'planner.ballistic_method': 'iterative_rk4',
            'planner.tof_fixed_point_iters': 6,
            'planner.system_latency_s': 0.028,
            'planner.fire_yaw_thresh_deg': 2.2,
            'planner.fire_pitch_thresh_deg': 2.0,
            'planner.fire_max_vyaw_rad_s': 9.5,
            'planner.fire_min_confidence': 0.55,
            'planner.output_ema_alpha': 1.0,
            'planner.prefer_next_armor_vyaw': 3.5,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

    def _on_camera_info(self, msg: CameraInfo):
        self._K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self._D = np.array(msg.d, dtype=np.float64) if len(msg.d) >= 4 else np.zeros(5, dtype=np.float64)

    def _on_tf(self, msg: TFMessage):
        for tf in msg.transforms:
            stamp_s = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            tr = tf.transform.translation
            q = tf.transform.rotation
            self.tf_buf.add_transform(
                tf.header.frame_id, tf.child_frame_id, stamp_s,
                (tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w),
            )
            if tf.header.frame_id == 'map' and tf.child_frame_id == 'odom':
                pos = np.array([tr.x, tr.y, tr.z], dtype=np.float64)
                if self._last_odom_in_map is not None and self._last_odom_t is not None:
                    dt = stamp_s - self._last_odom_t
                    if 1e-4 < dt < 0.2:
                        self._own_vel_odom = 0.5 * self._own_vel_odom + 0.5 * ((pos - self._last_odom_in_map) / dt)
                self._last_odom_in_map = pos
                self._last_odom_t = stamp_s
            elif self.enable_gt_eval and tf.child_frame_id.startswith('armor_'):
                self._gt_armors_map[tf.child_frame_id] = np.array([tr.x, tr.y, tr.z], dtype=np.float64)

    def _on_image(self, msg: Image):
        t_start = time.perf_counter()
        self._frame_count += 1
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self._K is None:
            return

        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding.lower() == 'rgb8' else arr

        # S1: Detection
        t_det0 = time.perf_counter()
        need_dbg = self.enable_debug_viz and (self._frame_count % 10 == 1)
        armors, dbg = self.detector.detect(bgr, need_debug=need_dbg)
        det_ms = (time.perf_counter() - t_det0) * 1000.0
        self._det_ms_list.append(det_ms)
        if armors:
            self._detected_frames += 1

        # S2: Time-synced TF lookup: odom -> gimbal_link -> camera_link -> camera_optical_frame
        T_odom_cam = self.tf_buf.lookup_chain(
            ['odom', 'gimbal_link', 'camera_link', 'camera_optical_frame'],
            stamp_s, max_extrap_s=0.35,
        )
        T_odom_gimbal = self.tf_buf.lookup_edge('odom', 'gimbal_link', stamp_s, max_extrap_s=0.35)
        T_odom_muzzle = self.tf_buf.lookup_chain(
            ['odom', 'gimbal_link', 'muzzle', 'muzzle_link'],
            stamp_s, max_extrap_s=0.35,
        )

        if T_odom_cam is None or T_odom_gimbal is None:
            return
        muzzle_pos = T_odom_muzzle[:3, 3] if T_odom_muzzle is not None else np.zeros(3, dtype=np.float64)

        poses: List[ArmorPose3D] = []
        prev_yaw = float(self.tracker._x[6]) if self.tracker._active else None
        for a in armors:
            pose = self.observer.solve(a, self._K, self._D, T_odom_cam, stamp_s, prev_yaw_odom=prev_yaw)
            if pose is not None:
                poses.append(pose)
                self._reproj_list.append(pose.reproj_error_px)

        # S3: EKF Tracking & State Estimation
        state = self.tracker.update(poses, stamp_s)
        if self._was_valid and not state.valid:
            self._lost_events += 1
        self._was_valid = state.valid

        # Offline GT accuracy check using exact time-synced T_map_odom (does NOT feed into control!)
        if self.enable_gt_eval and self._gt_armors_map:
            T_map_odom = self.tf_buf.lookup_edge('map', 'odom', stamp_s, max_extrap_s=0.35)
            if T_map_odom is not None:
                R_mo, t_mo = T_map_odom[:3, :3], T_map_odom[:3, 3]
                if poses:
                    p_map_est = R_mo @ poses[0].position_odom + t_mo
                    min_err = min(float(np.linalg.norm(p_map_est - g)) for g in self._gt_armors_map.values())
                    if min_err < 1.5:
                        self._gt_pos_err_list.append(min_err)
                if state.valid:
                    ekf_armor_odom = self.tracker.current_armor_pos(state)
                    p_map_ekf = R_mo @ ekf_armor_odom + t_mo
                    min_ekf_err = min(float(np.linalg.norm(p_map_ekf - g)) for g in self._gt_armors_map.values())
                    if min_ekf_err < 1.5:
                        self._gt_ekf_err_list.append(min_ekf_err)

        # S4: Ballistics + Lead + Fire Decision
        cur_yaw, cur_pitch = gimbal_rot_to_yaw_pitch_deg(T_odom_gimbal[:3, :3])
        cmd = self.planner.plan(
            state=state,
            tracker=self.tracker,
            muzzle_pos_odom=muzzle_pos,
            current_gimbal_yaw_deg=cur_yaw,
            current_gimbal_pitch_deg=cur_pitch,
            own_vel_odom=self._own_vel_odom,
        )

        out = GimbalCmd()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'odom'
        out.yaw = float(cmd.yaw_deg)
        out.pitch = float(cmd.pitch_deg)
        out.yaw_diff = float(cmd.yaw_diff_deg)
        out.pitch_diff = float(cmd.pitch_diff_deg)
        out.distance = float(cmd.distance)
        out.fire_advice = bool(cmd.fire_advice)
        self._cmd_pub.publish(out)
        if cmd.fire_advice:
            self._fire_cmds += 1

        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        self._e2e_ms_list.append(e2e_ms)

        if need_dbg and dbg is not None and isinstance(self.detector, TraditionalArmorDetector):
            panel = self.detector.render_debug_panel(bgr, dbg)
            if self._saved_debug_frames < 5:
                os.makedirs(self.debug_output_dir, exist_ok=True)
                cv2.imwrite(os.path.join(self.debug_output_dir, f'live_debug_{self._saved_debug_frames}.png'), panel)
                self._saved_debug_frames += 1
            if self._dbg_pub is not None:
                dbg_rgb = cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)
                imsg = Image()
                imsg.header = msg.header
                imsg.height, imsg.width = dbg_rgb.shape[:2]
                imsg.encoding = 'rgb8'
                imsg.step = imsg.width * 3
                imsg.data = dbg_rgb.tobytes()
                self._dbg_pub.publish(imsg)

    def _log_status(self):
        elapsed = max(time.monotonic() - self._start_wall, 1e-3)
        fps = self._frame_count / elapsed
        mean_det = float(np.mean(self._det_ms_list[-60:])) if self._det_ms_list else 0.0
        mean_e2e = float(np.mean(self._e2e_ms_list[-60:])) if self._e2e_ms_list else 0.0
        self.get_logger().info(
            f'FPS={fps:.1f} | frames={self._frame_count} det_hit={self._detected_frames} '
            f'det_ms={mean_det:.2f} e2e_ms={mean_e2e:.2f} fire_cmds={self._fire_cmds} lost={self._lost_events}'
        )
        if self._frame_count > 0:
            self.export_metrics_json()

    def export_metrics_json(self):
        elapsed = max(time.monotonic() - self._start_wall, 1e-3)
        report = {
            'backend': self.backend,
            'pnp_method': self.observer.pnp_method,
            'ballistic_method': self.planner.ballistic_method,
            'total_frames': self._frame_count,
            'detected_frames': self._detected_frames,
            'avg_fps': round(self._frame_count / elapsed, 2),
            'detect_time_ms_mean': round(float(np.mean(self._det_ms_list)), 3) if self._det_ms_list else 0.0,
            'detect_time_ms_p95': round(float(np.percentile(self._det_ms_list, 95)), 3) if self._det_ms_list else 0.0,
            'e2e_time_ms_mean': round(float(np.mean(self._e2e_ms_list)), 3) if self._e2e_ms_list else 0.0,
            'reproj_error_px_mean': round(float(np.mean(self._reproj_list)), 3) if self._reproj_list else 0.0,
            'gt_pnp_pos_error_m_mean': round(float(np.mean(self._gt_pos_err_list)), 4) if self._gt_pos_err_list else None,
            'gt_ekf_pos_error_m_mean': round(float(np.mean(self._gt_ekf_err_list)), 4) if self._gt_ekf_err_list else None,
            'lost_events': self._lost_events,
            'fire_commands': self._fire_cmds,
        }
        os.makedirs(os.path.dirname(self.metrics_json_path) or '.', exist_ok=True)
        with open(self.metrics_json_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        self.get_logger().info(f'Exported runtime metrics JSON -> {self.metrics_json_path}')


def main(args=None):
    from rclpy.executors import ExternalShutdownException
    rclpy.init(args=args)
    node = AutoAimNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.export_metrics_json()
        # Drop target cleanly on exit when ROS 2 context is still active
        if rclpy.ok():
            try:
                stop_cmd = GimbalCmd()
                stop_cmd.distance = -1.0
                stop_cmd.fire_advice = False
                node._cmd_pub.publish(stop_cmd)
            except Exception:
                pass
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
