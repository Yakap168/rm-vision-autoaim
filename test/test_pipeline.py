"""Unit and integration tests for rm_vision_autoaim (S1-S5)."""

import math
import numpy as np
import cv2

from rm_vision_autoaim.common.geometry import vector_to_yaw_pitch_deg, wrap_angle
from rm_vision_autoaim.common.types import ArmorObs
from rm_vision_autoaim.s1_detector.traditional import TraditionalArmorDetector
from rm_vision_autoaim.s2_observer.pnp_observer import PnPObserver, TimeSyncedTFBuffer
from rm_vision_autoaim.s3_estimator.ekf_tracker import ArmorEKFTracker
from rm_vision_autoaim.s4_planner.ballistics_planner import BallisticsPlanner
from rm_vision_autoaim.s5_rune.power_rune import SinusoidalRunePredictor


def _synthetic_armor_frame(w=1440, h=1080, color='blue'):
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    # Draw two bright blue vertical lightbars spaced 135 px apart, height 55 px
    cx, cy = 720, 540
    bar_color = (255, 190, 20) if color == 'blue' else (20, 40, 255)
    cv2.rectangle(img, (cx - 72, cy - 28), (cx - 62, cy + 28), bar_color, -1)
    cv2.rectangle(img, (cx + 62, cy - 28), (cx + 72, cy + 28), bar_color, -1)
    cv2.putText(img, '3', (cx - 18, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (230, 230, 230), 3)
    return img


def test_s1_traditional_detector_speed_and_accuracy():
    det = TraditionalArmorDetector(target_color='blue')
    frame = _synthetic_armor_frame()
    det.detect(frame, need_debug=False)  # warm-up OpenCV threadpool
    armors, dbg = det.detect(frame, need_debug=True)
    assert len(armors) == 1
    assert armors[0].color == 'blue'
    assert armors[0].corners.shape == (4, 2)
    assert dbg.infer_ms < 12.0, f'Expected < 12ms, got {dbg.infer_ms:.2f}ms'


def test_s2_pnp_observer_and_tf_sync():
    K = np.array([[1303.6753, 0.0, 720.0], [0.0, 1303.6753, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    obs_solver = PnPObserver({'pnp_method': 'IPPE_SQUARE'})
    obj_pts = obs_solver.armor_object_points(is_large=False)

    # Place armor 4.0m straight ahead in camera optical frame
    rvec_gt = np.array([[0.0], [0.25], [0.0]], dtype=np.float64)
    tvec_gt = np.array([[0.2], [-0.1], [4.0]], dtype=np.float64)
    proj, _ = cv2.projectPoints(obj_pts, rvec_gt, tvec_gt, K, D)
    corners = proj.reshape(4, 2).astype(np.float32)

    obs = ArmorObs(corners=corners, label='3', color='blue', score=0.95, is_large=False)
    # Camera optical (+Z forward) -> odom (+X forward, +Y left, +Z up)
    T_odom_cam = np.array([
        [0.0,  0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0,  0.0, 0.0, 1.0],
    ], dtype=np.float64)
    pose = obs_solver.solve(obs, K, D, T_odom_cam, timestamp_s=1.0)
    assert pose is not None
    assert abs(pose.distance - float(np.linalg.norm(tvec_gt))) < 0.05
    assert pose.reproj_error_px < 1.0

    # Verify time-synced TF interpolation
    buf = TimeSyncedTFBuffer()
    buf.add_transform('map', 'odom', 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    buf.add_transform('map', 'odom', 2.0, (2.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    T_mid = buf.lookup_edge('map', 'odom', 1.5)
    assert T_mid is not None
    assert abs(T_mid[0, 3] - 1.0) < 1e-6


def test_s3_ekf_tracking_lost_and_reacquire():
    tracker = ArmorEKFTracker({'lost_timeout_s': 0.025, 'reacquire_keep_s': 0.65})
    obs_solver = PnPObserver()
    K = np.array([[1303.6753, 0.0, 720.0], [0.0, 1303.6753, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    T_odom_cam = np.array([
        [0.0,  0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0,  0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # Feed 40 frames of constant 2 m/s lateral motion
    dt = 0.02
    state = None
    for k in range(40):
        t = k * dt
        y_gt = -1.0 + 2.0 * t
        t_cam = np.array([[-y_gt], [0.0], [4.0]], dtype=np.float64)
        proj, _ = cv2.projectPoints(obs_solver.armor_object_points(False), np.zeros((3, 1)), t_cam, K, D)
        ao = ArmorObs(corners=proj.reshape(4, 2).astype(np.float32), label='3', color='blue', score=0.95)
        pose = obs_solver.solve(ao, K, D, T_odom_cam, timestamp_s=t)
        state = tracker.update([pose], t)

    assert state.valid
    assert abs(state.x[4] - 2.0) < 0.25

    # Verify lost detection <= 30ms
    st_lost = tracker.update([], 40 * dt + 0.026)
    assert not st_lost.valid


def test_s4_ballistics_and_angle_convention():
    yaw, pitch = vector_to_yaw_pitch_deg(np.array([1.0, 0.0, 0.0]))
    assert abs(yaw) < 1e-6 and abs(pitch) < 1e-6
    yaw2, pitch2 = vector_to_yaw_pitch_deg(np.array([1.0, 1.0, math.sqrt(2.0)]))
    assert abs(yaw2 - 45.0) < 1e-5 and abs(pitch2 - 45.0) < 1e-5

    planner = BallisticsPlanner({'bullet_speed_mps': 25.0, 'gravity_mps2': 9.81, 'enable_air_drag': False})
    p_exact, tof = planner.solve_iterative_rk4(horiz_dist=8.0, dz=0.0)
    # Verify exact ballistic equation: z = r*tan(p) - 0.5*g*(r/(v0*cos(p)))^2 == 0
    z_land = 8.0 * math.tan(p_exact) - 0.5 * 9.81 * (8.0 / (25.0 * math.cos(p_exact))) ** 2
    assert abs(z_land) < 1e-5


def test_s5_power_rune_sinusoidal_fit():
    pred = SinusoidalRunePredictor({'fit_min_samples': 25})
    a_gt, w_gt, phi_gt = 0.92, 1.94, 0.4
    b_gt = 2.090 - a_gt
    ang = 0.0
    dt = 0.03
    fit = None
    for k in range(100):
        t = k * dt
        omega = a_gt * math.sin(w_gt * t + phi_gt) + b_gt
        ang = wrap_angle(ang + omega * dt)
        fit = pred.add_observation(t, ang)
    assert fit is not None
    assert fit.mode == 'large'
    assert fit.clockwise is True
    assert fit.converged is True
    assert abs(fit.a - a_gt) < 0.08
    assert abs(fit.omega - w_gt) < 0.08
