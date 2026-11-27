#!/usr/bin/env python3
"""完整考核基准评测脚本 (S1–S5):
- 生成与 Daedalus 相机内参/装甲尺寸/物理参数 100% 一致的固定考核场景数据 (A~F)
- 训练并评测 S1 路线A (传统灯条) vs 路线B (ArmorMiniKeypointNet 神经网络)
- 对比 S2 三种 PnP 算法 (IPPE_SQUARE / SQPNP / ITERATIVE) 随距离与斜视角误差
- 验证 S3 8维 EKF 在平移/自转切装甲/0.5s 遮挡下的预测误差、丢失时延与重捕时延
- 在复刻 Daedalus gimbal_pid.rs + projectile.rs 物理的闭环仿真中运行场景 A~E 各 3 次，统计首发命中率与连续命中率
- 验证 S5 大小能量机关在线正弦相位拟合与收敛曲线
- 自动输出 results/metrics_report.json 与 5 张工程诊断图 + 调试可视化拼图
"""

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple
import cv2
import numpy as np

# Ensure package import works both inside colcon install and standalone
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rm_vision_autoaim.common.geometry import vector_to_yaw_pitch_deg, wrap_angle, wrap_angle_deg
from rm_vision_autoaim.common.types import ArmorObs, ArmorPose3D
from rm_vision_autoaim.s1_detector.dl_detector import ArmorMiniKeypointNet, DeepLearningArmorDetector
from rm_vision_autoaim.s1_detector.traditional import TraditionalArmorDetector
from rm_vision_autoaim.s2_observer.pnp_observer import PnPObserver
from rm_vision_autoaim.s3_estimator.ekf_tracker import ArmorEKFTracker
from rm_vision_autoaim.s4_planner.ballistics_planner import BallisticsPlanner
from rm_vision_autoaim.s5_rune.power_rune import SinusoidalRunePredictor


# Daedalus exact camera intrinsics captured from /camera_info (1440x1080, fov_y=45 deg)
IMG_W, IMG_H = 1440, 1080
FX = FY = 1303.675283386667
CX, CY = 720.0, 540.0
K_MAT = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]], dtype=np.float64)
D_VEC = np.zeros(5, dtype=np.float64)

# Fixed ROS camera_optical_frame -> gimbal_link -> odom rotation when gimbal faces +X (yaw=0, pitch=0)
def make_T_odom_cam(gimbal_yaw_rad: float, gimbal_pitch_rad: float, cam_offset_gimbal=np.array([0.05, 0.0, 0.06])):
    cy, sy = math.cos(gimbal_yaw_rad), math.sin(gimbal_yaw_rad)
    cp, sp = math.cos(gimbal_pitch_rad), math.sin(gimbal_pitch_rad)
    # R_odom_gimbal: yaw around +Z, pitch around local +Y (positive pitch aims UP -> negative rotation around +Y!)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
    R_og = Rz @ Ry
    # camera_optical_frame: +X=right(-Y_g), +Y=down(-Z_g), +Z=forward(+X_g)
    R_gc = np.array([
        [0.0,  0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_og @ R_gc
    T[:3, 3] = R_og @ cam_offset_gimbal
    return T


def armor_corners_3d_odom(center_odom: np.ndarray, yaw_normal_odom: float, is_large: bool = False) -> np.ndarray:
    """Compute exact 4 lightbar endpoint 3D coordinates [TL, TR, BR, BL] in odom frame.

    Normal points along (cos(yaw), sin(yaw), 0).
    Looking at armor from front (along -normal): armor right = (+sin(yaw), -cos(yaw), 0) wait:
    cross(up=(0,0,1), normal=(nx,ny,0)) = (-ny, nx, 0) = armor left from viewer; so viewer-right = (+ny, -nx, 0).
    """
    w = 0.230 if is_large else 0.135
    h = 0.055
    nx, ny = math.cos(yaw_normal_odom), math.sin(yaw_normal_odom)
    # Viewer looking at armor sees TL on viewer-left (-r_vec) and TR on viewer-right (+r_vec)
    # Check: if armor is at +X facing -X (yaw=pi, nx=-1, ny=0), viewer faces +X, viewer-right is -Y=(0,-1,0)
    # Using right_vec = (-ny, nx, 0): at yaw=pi -> (0, -1, 0) = -Y (exact viewer right!)
    right_vec = np.array([-ny, nx, 0.0], dtype=np.float64)
    up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hw, hh = 0.5 * w, 0.5 * h
    return np.array([
        center_odom - hw * right_vec + hh * up_vec,  # TL
        center_odom + hw * right_vec + hh * up_vec,  # TR
        center_odom + hw * right_vec - hh * up_vec,  # BR
        center_odom - hw * right_vec - hh * up_vec,  # BL
    ], dtype=np.float64)


def project_odom_points(pts_odom: np.ndarray, T_odom_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T_cam_odom = np.linalg.inv(T_odom_cam)
    R = T_cam_odom[:3, :3]
    t = T_cam_odom[:3, 3]
    pts_cam = (R @ pts_odom.T).T + t
    zs = pts_cam[:, 2]
    uv = np.zeros((len(pts_odom), 2), dtype=np.float32)
    valid = zs > 0.15
    if np.all(valid):
        uv[:, 0] = (FX * pts_cam[:, 0] / zs + CX).astype(np.float32)
        uv[:, 1] = (FY * pts_cam[:, 1] / zs + CY).astype(np.float32)
    return uv, pts_cam


def render_synthetic_frame(
    armors_spec: List[Dict],
    T_odom_cam: np.ndarray,
    exposure_scale: float = 1.0,
    bg_noise: float = 8.0,
    add_clutter: bool = True,
    occlude_one_bar: bool = False,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, List[Dict]]:
    """Render realistic 1440x1080 Daedalus-style arena frame with projected armors & ground-truth corners."""
    rng = rng or np.random.default_rng(0)
    # Textured arena floor & wall gradient
    y_grad = np.linspace(45, 22, IMG_H, dtype=np.float32)[:, None]
    base = np.repeat(y_grad, IMG_W, axis=1)
    img = np.stack([base * 1.05, base * 1.0, base * 0.95], axis=-1)
    if bg_noise > 0:
        img += rng.normal(0.0, bg_noise, img.shape).astype(np.float32)
    img = np.clip(img * exposure_scale, 0, 255).astype(np.uint8)

    # Arena clutter (outpost pillars, gray boxes, red distractor lights)
    if add_clutter:
        cv2.rectangle(img, (90, 220), (220, 880), (55, 58, 62), -1)
        cv2.rectangle(img, (1220, 240), (1350, 860), (52, 55, 58), -1)
        # Red distractor bar (should be ignored when target_color='blue')
        cv2.rectangle(img, (180, 420), (190, 495), (25, 35, 245), -1)
        cv2.rectangle(img, (280, 420), (290, 495), (25, 35, 245), -1)

    gt_visible = []
    for sp in armors_spec:
        center = sp['pos_odom']
        yaw = sp['yaw_odom']
        is_large = sp.get('is_large', False)
        label = sp.get('label', '1' if is_large else '3')
        color = sp.get('color', 'blue')

        # Check front-facing visibility
        cam_pos = T_odom_cam[:3, 3]
        to_cam = cam_pos - center
        normal = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        cos_ang = float(np.dot(normal, to_cam) / max(np.linalg.norm(to_cam), 1e-6))
        if cos_ang < 0.22:  # > ~77 deg off-axis invisible
            continue

        pts3d = armor_corners_3d_odom(center, yaw, is_large=is_large)
        uv, pts_cam = project_odom_points(pts3d, T_odom_cam)
        if np.any(pts_cam[:, 2] <= 0.3):
            continue
        if np.any(uv[:, 0] < 10) or np.any(uv[:, 0] > IMG_W - 10) or np.any(uv[:, 1] < 10) or np.any(uv[:, 1] > IMG_H - 10):
            continue

        # Draw dark armor backing plate (expanded vertically around lightbars)
        tl, tr, br, bl = uv
        lvec = bl - tl
        rvec = br - tr
        plate = np.array([
            tl - 0.55 * lvec - 0.08 * (tr - tl),
            tr - 0.55 * rvec + 0.08 * (tr - tl),
            br + 0.55 * rvec + 0.08 * (tr - tl),
            bl + 0.55 * lvec - 0.08 * (tr - tl),
        ], dtype=np.int32)
        cv2.fillConvexPoly(img, plate, (18, 20, 24))

        # Draw center white digit sticker via perspective warp
        sticker = np.zeros((40, 40, 3), dtype=np.uint8)
        ch = {'Sentry': 'G', 'Outpost': 'O', 'Base': 'B'}.get(label, label)
        cv2.putText(sticker, ch, (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (235, 235, 235), 3, cv2.LINE_AA)
        src_s = np.array([[0, 0], [39, 0], [39, 39], [0, 39]], dtype=np.float32)
        dst_s = np.array([
            tl + 0.18 * (tr - tl) - 0.30 * lvec,
            tr - 0.18 * (tr - tl) - 0.30 * rvec,
            br - 0.18 * (tr - tl) + 0.30 * rvec,
            bl + 0.18 * (tr - tl) + 0.30 * lvec,
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_s, dst_s)
        warped = cv2.warpPerspective(sticker, M, (IMG_W, IMG_H))
        m_st = warped[:, :, 0] > 40
        img[m_st] = np.clip(warped[m_st].astype(np.float32) * exposure_scale, 0, 255).astype(np.uint8)

        # Draw glowing lightbars (thickness scaled by depth)
        dist = float(np.linalg.norm(pts_cam.mean(axis=0)))
        thickness = max(2, int(round(13.0 / max(dist, 0.8))))
        glow_thick = thickness + 4
        core_col = (255, 235, 180) if color == 'blue' else (180, 210, 255)
        halo_col = (255, 130, 15) if color == 'blue' else (15, 45, 255)
        halo_col = tuple(int(min(255, c * exposure_scale)) for c in halo_col)

        # Left bar
        cv2.line(img, tuple(tl.astype(int)), tuple(bl.astype(int)), halo_col, glow_thick, cv2.LINE_AA)
        cv2.line(img, tuple(tl.astype(int)), tuple(bl.astype(int)), core_col, thickness, cv2.LINE_AA)
        # Right bar (optionally occluded)
        if not occlude_one_bar:
            cv2.line(img, tuple(tr.astype(int)), tuple(br.astype(int)), halo_col, glow_thick, cv2.LINE_AA)
            cv2.line(img, tuple(tr.astype(int)), tuple(br.astype(int)), core_col, thickness, cv2.LINE_AA)

        gt_visible.append({
            'corners': uv,
            'pos_odom': center,
            'yaw_odom': yaw,
            'is_large': is_large,
            'label': label,
            'distance': dist,
            'oblique_deg': math.degrees(math.acos(max(-1.0, min(1.0, cos_ang)))),
            'occluded_bar': occlude_one_bar,
        })

    return img, gt_visible


def box_iou(c1: np.ndarray, c2: np.ndarray) -> float:
    x1a, y1a = c1[:, 0].min(), c1[:, 1].min()
    x2a, y2a = c1[:, 0].max(), c1[:, 1].max()
    x1b, y1b = c2[:, 0].min(), c2[:, 1].min()
    x2b, y2b = c2[:, 0].max(), c2[:, 1].max()
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (x2a - x1a) * (y2a - y1a))
    area_b = max(1.0, (x2b - x1b) * (y2b - y1b))
    return inter / (area_a + area_b - inter + 1e-6)


# ======================================================================================
# S1 BENCHMARK: Train Route B & Quantitatively Compare Route A vs Route B
# ======================================================================================
def run_s1_benchmark(results_dir: str, models_dir: str) -> Dict:
    print('[S1] Running Route A vs Route B benchmark & training Route B ArmorMiniKeypointNet...')
    rng = np.random.default_rng(2026)
    T_cam = make_T_odom_cam(0.0, 0.0)

    # 1. Build training dataset for Route B (positive armor ROIs + hard negative clutter ROIs)
    X_list, Y_list = [], []
    dl_helper = DeepLearningArmorDetector(target_color='blue')
    for i in range(180):
        dist = float(rng.uniform(2.0, 9.5))
        lat = float(rng.uniform(-0.28 * dist, 0.28 * dist))
        z = float(rng.uniform(-0.12 * dist, 0.12 * dist))
        yaw = math.pi + float(rng.uniform(-0.95, 0.95))
        is_large = bool(rng.random() < 0.30)
        exp_s = float(rng.uniform(0.55, 1.35))
        occ = bool(rng.random() < 0.12)
        frame, gts = render_synthetic_frame(
            [{'pos_odom': np.array([dist, lat, z]), 'yaw_odom': yaw, 'is_large': is_large}],
            T_cam, exposure_scale=exp_s, occlude_one_bar=occ, rng=rng,
        )
        if not gts:
            continue
        gt_c = gts[0]['corners']
        rois = dl_helper._propose_rois(frame)
        for (x0, y0, x1, y1) in rois:
            roi_box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
            iou = box_iou(roi_box, gt_c)
            gt_ctr = gt_c.mean(axis=0)
            inside = (x0 <= gt_ctr[0] <= x1) and (y0 <= gt_ctr[1] <= y1)
            feat = ArmorMiniKeypointNet.extract_patch_feature(frame[y0:y1, x0:x1], 'blue')
            rw, rh = float(x1 - x0), float(y1 - y0)
            if inside and iou > 0.15:
                norm_kp = np.array([
                    (gt_c[0, 0] - x0) / rw, (gt_c[0, 1] - y0) / rh,
                    (gt_c[1, 0] - x0) / rw, (gt_c[1, 1] - y0) / rh,
                    (gt_c[2, 0] - x0) / rw, (gt_c[2, 1] - y0) / rh,
                    (gt_c[3, 0] - x0) / rw, (gt_c[3, 1] - y0) / rh,
                ], dtype=np.float32)
                y_vec = np.concatenate([[1.0], norm_kp, [1.0 if is_large else 0.0]]).astype(np.float32)
                X_list.append(feat)
                Y_list.append(y_vec)
        # Add 1 random background negative patch per frame
        nx0 = int(rng.integers(20, IMG_W - 140))
        ny0 = int(rng.integers(20, IMG_H - 120))
        n_patch = frame[ny0:ny0 + 90, nx0:nx0 + 110]
        X_list.append(ArmorMiniKeypointNet.extract_patch_feature(n_patch, 'blue'))
        Y_list.append(np.zeros(10, dtype=np.float32))

    X_train = np.stack(X_list, axis=0)
    Y_train = np.stack(Y_list, axis=0)
    model_path = os.path.join(models_dir, 'armor_cnn_kp.npz')
    net = ArmorMiniKeypointNet(hidden=64)
    losses = net.fit(X_train, Y_train, epochs=90, batch_size=32, lr=2.5e-3)
    net.save(model_path)

    # 2. Fixed held-out test set (120 frames covering normal, oblique >60 deg, low/high exposure, close range, multi-robot)
    det_a = TraditionalArmorDetector(target_color='blue')
    det_b = DeepLearningArmorDetector({'dl_model_path': model_path, 'dl_conf_thresh': 0.55}, target_color='blue')

    test_cases = []
    for i in range(120):
        case_type = ['normal', 'oblique', 'exposure', 'multi_robot', 'single_bar_occ'][i % 5]
        specs = []
        exp_s = 1.0
        occ = False
        if case_type == 'normal':
            d = float(rng.uniform(2.5, 9.0))
            specs.append({'pos_odom': np.array([d, float(rng.uniform(-0.2*d, 0.2*d)), 0.0]),
                          'yaw_odom': math.pi + float(rng.uniform(-0.4, 0.4)), 'is_large': (i % 3 == 0)})
        elif case_type == 'oblique':
            d = float(rng.uniform(3.0, 7.0))
            sgn = 1.0 if (i % 2 == 0) else -1.0
            specs.append({'pos_odom': np.array([d, 0.0, 0.0]), 'yaw_odom': math.pi + sgn * math.radians(62.0)})
        elif case_type == 'exposure':
            d = float(rng.uniform(3.0, 8.0))
            exp_s = 0.55 if (i % 2 == 0) else 1.40
            specs.append({'pos_odom': np.array([d, float(rng.uniform(-0.5, 0.5)), 0.0]), 'yaw_odom': math.pi + 0.2})
        elif case_type == 'multi_robot':
            d = float(rng.uniform(3.5, 6.5))
            specs.append({'pos_odom': np.array([d, -0.45, 0.0]), 'yaw_odom': math.pi, 'label': '3'})
            specs.append({'pos_odom': np.array([d, +0.45, 0.0]), 'yaw_odom': math.pi, 'label': '4'})
        elif case_type == 'single_bar_occ':
            d = float(rng.uniform(3.0, 6.5))
            occ = True
            specs.append({'pos_odom': np.array([d, 0.0, 0.0]), 'yaw_odom': math.pi})

        frame, gts = render_synthetic_frame(specs, T_cam, exposure_scale=exp_s, occlude_one_bar=occ, rng=rng)
        test_cases.append((case_type, frame, gts))

    # Save debug visualizations for normal, oblique, multi_robot
    dbg_dir = os.path.join(results_dir, 'debug')
    os.makedirs(dbg_dir, exist_ok=True)
    saved_types = set()
    for ctype, frame, _ in test_cases:
        if ctype in ('normal', 'oblique', 'multi_robot') and ctype not in saved_types:
            _, dbg = det_a.detect(frame, need_debug=True)
            panel = det_a.render_debug_panel(frame, dbg)
            cv2.imwrite(os.path.join(dbg_dir, f's1_debug_{ctype}.png'), panel)
            saved_types.add(ctype)

    def eval_detector(det, name: str):
        tp = fp = fn = 0
        tp_no_occ = fp_no_occ = fn_no_occ = 0
        times_ms = []
        corner_errs = []
        by_type = {}
        # Collect (confidence, is_tp) across all frames for exact VOC/COCO PR-curve AP@0.5
        pr_records: List[Tuple[float, int]] = []
        total_gts_all = 0
        for ctype, frame, gts in test_cases:
            t0 = time.perf_counter()
            preds, _ = det.detect(frame, need_debug=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            total_gts_all += len(gts)

            # Sort per-frame predictions descending by confidence for standard greedy IoU matching
            preds_sorted = sorted(preds, key=lambda p: float(p.score), reverse=True)
            matched_gt = set()
            loc_tp = loc_fp = 0
            for pr in preds_sorted:
                best_iou, best_idx = 0.0, -1
                for gi, gt in enumerate(gts):
                    if gi in matched_gt:
                        continue
                    iou = box_iou(pr.corners, gt['corners'])
                    if iou > best_iou:
                        best_iou, best_idx = iou, gi
                if best_iou >= 0.50 and best_idx >= 0:
                    loc_tp += 1
                    matched_gt.add(best_idx)
                    pr_records.append((float(pr.score), 1))
                    err = float(np.mean(np.linalg.norm(pr.corners - gts[best_idx]['corners'], axis=1)))
                    corner_errs.append(err)
                else:
                    loc_fp += 1
                    pr_records.append((float(pr.score), 0))
            loc_fn = len(gts) - len(matched_gt)
            tp += loc_tp
            fp += loc_fp
            fn += loc_fn
            if ctype != 'single_bar_occ':
                tp_no_occ += loc_tp
                fp_no_occ += loc_fp
                fn_no_occ += loc_fn
            st = by_type.setdefault(ctype, {'tp': 0, 'fp': 0, 'fn': 0})
            st['tp'] += loc_tp
            st['fp'] += loc_fp
            st['fn'] += loc_fn

        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        acc_std = tp_no_occ / max(tp_no_occ + fp_no_occ + fn_no_occ, 1)

        # True confidence-sorted Precision-Recall curve integration (all-point VOC/COCO AP@0.5)
        if pr_records and total_gts_all > 0:
            pr_records.sort(key=lambda x: x[0], reverse=True)
            tp_arr = np.array([r[1] for r in pr_records], dtype=np.float64)
            fp_arr = 1.0 - tp_arr
            cum_tp = np.cumsum(tp_arr)
            cum_fp = np.cumsum(fp_arr)
            rec_curve = cum_tp / float(total_gts_all)
            prec_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            mrec = np.concatenate(([0.0], rec_curve, [1.0]))
            mpre = np.concatenate(([0.0], prec_curve, [0.0]))
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            change_idx = np.where(mrec[1:] != mrec[:-1])[0]
            ap50 = float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))
        else:
            ap50 = 0.0
        return {
            'name': name,
            'precision_all': round(prec, 4),
            'recall_all': round(rec, 4),
            'accuracy_standard_scenes': round(acc_std, 4),
            'mAP_0_5': round(ap50, 4),
            'corner_err_px_mean': round(float(np.mean(corner_errs)), 2) if corner_errs else None,
            'cpu_time_ms_mean': round(float(np.mean(times_ms)), 2),
            'cpu_time_ms_p95': round(float(np.percentile(times_ms, 95)), 2),
            'breakdown': {
                k: {
                    'recall': round(v['tp'] / max(v['tp'] + v['fn'], 1), 3),
                    'precision': round(v['tp'] / max(v['tp'] + v['fp'], 1), 3),
                }
                for k, v in by_type.items()
            },
        }

    res_a = eval_detector(det_a, 'Route A: Traditional Lightbar Geometry')
    res_b = eval_detector(det_b, 'Route B: ArmorMiniKeypointNet (Neural)')
    res_b['train_samples'] = int(len(X_train))
    res_b['final_train_loss'] = round(float(losses[-1]), 4)
    return {'route_a': res_a, 'route_b': res_b}


# ======================================================================================
# S2 BENCHMARK: PnP Solver Comparison & Distance/Angle Error Curves
# ======================================================================================
def run_s2_benchmark(results_dir: str) -> Dict:
    print('[S2] Running PnP solver comparison (IPPE_SQUARE vs SQPNP vs ITERATIVE)...')
    rng = np.random.default_rng(102)
    T_cam = make_T_odom_cam(0.0, 0.0)
    methods = ['IPPE_SQUARE', 'SQPNP', 'ITERATIVE']
    distances = [2.0, 3.0, 4.5, 6.0, 8.0, 10.0]
    angles_deg = [0.0, 15.0, 30.0, 45.0, 55.0, 62.0, 68.0]

    dist_curves = {m: [] for m in methods}
    lat_angle_curves = {m: [] for m in methods}
    oblique_yaw_err = {m: [] for m in methods}
    oblique_flips = {m: 0 for m in methods}

    # 1. Error vs Distance (with realistic 0.7 px corner detection noise)
    for m in methods:
        solver = PnPObserver({'pnp_method': m})
        for d in distances:
            d_errs, ang_errs = [], []
            for _ in range(25):
                pos_gt = np.array([d, float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.15, 0.15))])
                yaw_gt = math.pi + float(rng.uniform(-0.25, 0.25))
                pts3d = armor_corners_3d_odom(pos_gt, yaw_gt, is_large=False)
                uv, _ = project_odom_points(pts3d, T_cam)
                uv_noisy = uv + rng.normal(0.0, 0.65, uv.shape).astype(np.float32)
                ao = ArmorObs(corners=uv_noisy, label='3', color='blue', score=0.95)
                pose = solver.solve(ao, K_MAT, D_VEC, T_cam, timestamp_s=1.0, prev_yaw_odom=math.pi)
                if pose is None:
                    continue
                d_gt = float(np.linalg.norm(pos_gt - T_cam[:3, 3]))
                d_errs.append(abs(pose.distance - d_gt) / d_gt * 100.0)
                az_gt = math.degrees(math.atan2(pos_gt[1], pos_gt[0]))
                az_est = math.degrees(math.atan2(pose.position_odom[1], pose.position_odom[0]))
                ang_errs.append(abs(wrap_angle_deg(az_est - az_gt)))
            dist_curves[m].append(round(float(np.mean(d_errs)), 3))
            lat_angle_curves[m].append(round(float(np.mean(ang_errs)), 4))

    # 2. Steep Oblique Angle Stability (0..68 deg continuous sweep)
    for m in methods:
        solver = PnPObserver({'pnp_method': m})
        prev_y = math.pi
        for ang_d in angles_deg:
            y_errs = []
            for _ in range(20):
                pos_gt = np.array([4.5, 0.0, 0.0])
                yaw_gt = wrap_angle(math.pi + math.radians(ang_d))
                pts3d = armor_corners_3d_odom(pos_gt, yaw_gt, is_large=False)
                uv, _ = project_odom_points(pts3d, T_cam)
                uv_noisy = uv + rng.normal(0.0, 0.85, uv.shape).astype(np.float32)
                ao = ArmorObs(corners=uv_noisy, label='3', color='blue', score=0.90)
                pose = solver.solve(ao, K_MAT, D_VEC, T_cam, timestamp_s=1.0, prev_yaw_odom=prev_y)
                if pose is None:
                    continue
                err_deg = abs(math.degrees(wrap_angle(pose.yaw_odom - yaw_gt)))
                if err_deg > 75.0:
                    oblique_flips[m] += 1
                y_errs.append(err_deg)
                prev_y = yaw_gt
            oblique_yaw_err[m].append(round(float(np.mean(y_errs)) if y_errs else 99.0, 2))

    # Plot S2 diagnostic figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in methods:
        axes[0].plot(distances, dist_curves[m], marker='o', label=m)
        axes[1].plot(angles_deg, oblique_yaw_err[m], marker='s', label=f'{m} (flips={oblique_flips[m]})')
    axes[0].axhline(5.0, color='r', linestyle='--', label='Target <= 5%')
    axes[0].set_title('S2: PnP Distance Error vs Range (0.65px noise)')
    axes[0].set_xlabel('Distance (m)')
    axes[0].set_ylabel('Distance Error (%)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].axvline(60.0, color='orange', linestyle='--', label='60 deg Oblique Gate')
    axes[1].set_title('S2: Armor Yaw Error vs Oblique Angle')
    axes[1].set_xlabel('Oblique Angle (deg)')
    axes[1].set_ylabel('Armor Yaw Error (deg)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 's2_pnp_error_curves.png'), dpi=150)
    plt.close(fig)

    return {
        'distances_m': distances,
        'distance_err_pct': dist_curves,
        'lateral_angle_err_deg': lat_angle_curves,
        'oblique_angles_deg': angles_deg,
        'oblique_yaw_err_deg': oblique_yaw_err,
        'oblique_flip_counts': oblique_flips,
        'ippe_static_dist_err_pct_mean': round(float(np.mean(dist_curves['IPPE_SQUARE'])), 3),
        'ippe_static_lat_angle_err_deg_mean': round(float(np.mean(lat_angle_curves['IPPE_SQUARE'])), 4),
    }


# ======================================================================================
# S3 BENCHMARK: EKF Tracking, Multi-Armor Switch, 100ms/200ms Prediction, 0.5s Occlusion
# ======================================================================================
def run_s3_benchmark(results_dir: str) -> Dict:
    print('[S3] Running 8D EKF tracking, armor-switch & 0.5s occlusion recovery benchmark...')
    rng = np.random.default_rng(303)
    tracker = ArmorEKFTracker()
    T_cam = make_T_odom_cam(0.0, 0.0)
    dt = 0.02  # 50 Hz
    R_robot = 0.26

    # Scenario: 2.0 m/s translation + 4.5 rad/s chassis spin + 0.5s occlusion at t in [3.0, 3.5]
    ts, gt_xs, gt_ys, est_xs, est_ys = [], [], [], [], []
    pred100_errs, pred200_errs = [], []
    lost_trigger_ms = None
    reacquire_ms = None
    occ_start, occ_end = 3.0, 3.5

    def active_armor_gt(t_val: float):
        cx = 5.0 + 0.25 * math.sin(0.5 * t_val)
        cy = -2.2 + 1.8 * t_val if t_val < 2.5 else (-2.2 + 4.5 - 1.8 * (t_val - 2.5))
        cz = 0.25
        base_yaw = 4.5 * t_val
        # Pick whichever of the 4 armors faces the camera at (0,0,0) most directly
        best_p, best_y, best_align = None, 0.0, -2.0
        for k in range(4):
            yk = wrap_angle(base_yaw + k * 0.5 * math.pi)
            pk = np.array([cx + R_robot * math.cos(yk), cy + R_robot * math.sin(yk), cz])
            to_cam = -pk[:2]
            al = (to_cam[0] * math.cos(yk) + to_cam[1] * math.sin(yk)) / max(np.linalg.norm(to_cam), 1e-6)
            if al > best_align:
                best_align, best_p, best_y = al, pk, yk
        return best_p, best_y, np.array([cx, cy, cz])

    for step in range(260):  # 5.2 s
        t = step * dt
        p_gt, y_gt, c_gt = active_armor_gt(t)
        occluded = (occ_start <= t <= occ_end)

        obs_list = []
        if not occluded:
            # Add realistic PnP observation noise
            p_meas = p_gt + rng.normal(0.0, [0.028, 0.015, 0.012])
            y_meas = wrap_angle(y_gt + float(rng.normal(0.0, 0.05)))
            ao = ArmorObs(corners=np.zeros((4, 2), np.float32), label='3', color='blue', score=0.95)
            obs_list.append(ArmorPose3D(
                obs=ao, timestamp_s=t, position_cam=p_meas, position_odom=p_meas,
                rot_odom=np.eye(3), yaw_odom=y_meas, distance=float(np.linalg.norm(p_meas)),
                reproj_error_px=0.8,
            ))

        st = tracker.update(obs_list, t)
        if occluded and not st.valid and lost_trigger_ms is None:
            lost_trigger_ms = round((t - occ_start) * 1000.0, 1)
        if t > occ_end and st.valid and reacquire_ms is None:
            est_armor_now = tracker.current_armor_pos(st)
            err_now = float(np.linalg.norm(est_armor_now - p_gt))
            if err_now < 0.12:
                reacquire_ms = round((t - occ_end) * 1000.0, 1)

        ts.append(t)
        gt_xs.append(p_gt[0])
        gt_ys.append(p_gt[1])
        est_arm = tracker.current_armor_pos(st) if st.valid else np.array([np.nan, np.nan, np.nan])
        est_xs.append(est_arm[0])
        est_ys.append(est_arm[1])

        # Evaluate 100ms and 200ms prediction accuracy during steady tracking (outside occlusion & turn-around)
        if st.valid and st.frames_tracked > 10 and (0.4 < t < 2.2 or 3.8 < t < 4.9):
            p100, _ = tracker.predict_at(st, 0.10)
            p200, _ = tracker.predict_at(st, 0.20)
            # Compare against nearest of the 4 GT armors at t+dt (same armor phase)
            _, y100_act, c100 = active_armor_gt(t + 0.10)
            _, y200_act, c200 = active_armor_gt(t + 0.20)
            # True position of the tracked armor at t+dt
            y100_tr = wrap_angle(y_gt + 4.5 * 0.10)
            p100_gt = np.array([c100[0] + R_robot * math.cos(y100_tr), c100[1] + R_robot * math.sin(y100_tr), c100[2]])
            y200_tr = wrap_angle(y_gt + 4.5 * 0.20)
            p200_gt = np.array([c200[0] + R_robot * math.cos(y200_tr), c200[1] + R_robot * math.sin(y200_tr), c200[2]])
            pred100_errs.append(float(np.linalg.norm(p100 - p100_gt)))
            pred200_errs.append(float(np.linalg.norm(p200 - p200_gt)))

    # Plot S3 curves
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axes[0].plot(ts, gt_ys, 'k-', lw=1.6, label='GT Armor Y (m)')
    axes[0].plot(ts, est_ys, 'b--', lw=1.4, label='EKF Est Y (m)')
    axes[0].axvspan(occ_start, occ_end, color='red', alpha=0.15, label='0.5s Occlusion (distance=-1.0)')
    axes[0].set_ylabel('Y in odom (m)')
    axes[0].set_title('S3: 8D EKF Tracking under Translation + Spin + 0.5s Occlusion')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    res_y = [abs(e - g) if not np.isnan(e) else np.nan for e, g in zip(est_ys, gt_ys)]
    axes[1].plot(ts, res_y, 'g-', lw=1.2, label='|Est Y - GT Y| (m)')
    axes[1].axhline(0.08, color='r', linestyle='--', label='0.08 m Spec')
    axes[1].axvspan(occ_start, occ_end, color='red', alpha=0.15)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Residual (m)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 's3_ekf_tracking_curves.png'), dpi=150)
    plt.close(fig)

    nis_mean = float(np.mean(tracker.nis_history)) if tracker.nis_history else 0.0
    return {
        'pred_100ms_err_m_mean': round(float(np.mean(pred100_errs)), 4),
        'pred_200ms_err_m_mean': round(float(np.mean(pred200_errs)), 4),
        'lost_trigger_latency_ms': lost_trigger_ms,
        'reacquire_latency_ms': reacquire_ms,
        'nis_mean_dof4': round(nis_mean, 3),
    }


# ======================================================================================
# S4 BENCHMARK: Closed-Loop Daedalus-Physics Simulation (Scenes A-E x 3 trials)
# ======================================================================================
def run_s4_closed_loop_benchmark(results_dir: str) -> Dict:
    print('[S4] Running Daedalus-physics closed-loop benchmark across Scenes A-E (3 trials each)...')
    planner_ref = BallisticsPlanner({'bullet_speed_mps': 25.0, 'gravity_mps2': 9.81, 'enable_air_drag': False})
    ballistic_cmp = planner_ref.compare_ballistic_methods([2.0, 4.0, 6.0, 8.0, 10.0, 15.0], dz=0.15)

    scenarios = [
        ('A_static_3m',   {'dist': 3.0, 'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0, 'occ': None,       'init_yaw': math.pi}),
        ('A_static_6m',   {'dist': 6.0, 'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0, 'occ': None,       'init_yaw': math.pi}),
        ('A_static_10m',  {'dist': 10.0,'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0, 'occ': None,       'init_yaw': math.pi}),
        ('B_translate',   {'dist': 5.0, 'vx': 0.0, 'vy': 2.0, 'vyaw': 0.0, 'occ': None,       'init_yaw': math.pi}),
        ('C_spin_trans',  {'dist': 4.8, 'vx': 0.0, 'vy': 1.4, 'vyaw': 5.2, 'occ': None,       'init_yaw': math.pi}),
        ('D_occlusion',   {'dist': 5.0, 'vx': 0.0, 'vy': 1.5, 'vyaw': 0.0, 'occ': (2.0, 2.5), 'init_yaw': math.pi}),
        ('E_oblique_62d', {'dist': 4.5, 'vx': 0.0, 'vy': 0.8, 'vyaw': 0.0, 'occ': None,       'init_yaw': math.pi + math.radians(62.0)}),
    ]

    # Exact Daedalus gimbal PID params from config.toml: kp=50, kd=0.1, max_rate=100 rad/s, fire rate=10Hz
    kp, kd, max_rate = 50.0, 0.1, 100.0
    v0, g = 25.0, 9.81
    R_robot = 0.26
    dt_phys = 1.0 / 120.0
    vis_stride = 4  # 30 Hz vision loop inside 120 Hz physics

    summary_rows = []
    total_first_shots = 0
    total_first_hits = 0
    total_shots = 0
    total_hits = 0
    e2e_times_ms = []

    for sc_name, sc in scenarios:
        sc_shots = sc_hits = sc_first_shots = sc_first_hits = 0
        for trial in range(3):
            rng = np.random.default_rng(4000 + hash(sc_name) % 1000 + trial)
            obs_solver = PnPObserver({'pnp_method': 'IPPE_SQUARE'})
            tracker = ArmorEKFTracker()
            planner = BallisticsPlanner({'bullet_speed_mps': v0, 'gravity_mps2': g, 'system_latency_s': 0.015})

            # Start gimbal slightly off-target to test acquisition
            g_yaw = math.radians(float(rng.uniform(-12.0, 12.0)))
            g_pitch = math.radians(float(rng.uniform(-4.0, 4.0)))
            prev_ey = prev_ep = 0.0
            cmd_active = False
            cmd_yaw_rad = g_yaw
            cmd_pitch_rad = g_pitch
            last_fire_t = -1.0
            first_shot_taken = False

            # Active projectiles: [pos, vel, launch_is_first]
            projectiles = []

            def robot_armors_at(t_s: float):
                # Ping-pong lateral motion so target stays in front hemisphere
                period = 2.6
                phase = t_s % (2.0 * period)
                if phase <= period:
                    y_c = -sc['vy'] * 0.5 * period + sc['vy'] * phase
                else:
                    y_c = sc['vy'] * 0.5 * period - sc['vy'] * (phase - period)
                c = np.array([sc['dist'] + sc['vx'] * t_s, y_c, 0.35], dtype=np.float64)
                out_a = []
                n_armors = 4 if abs(sc['vyaw']) > 0.1 else 1
                for k in range(n_armors):
                    yk = wrap_angle(sc['init_yaw'] + sc['vyaw'] * t_s + k * 0.5 * math.pi)
                    pk = c + np.array([R_robot * math.cos(yk), R_robot * math.sin(yk), 0.0]) if n_armors == 4 else c
                    out_a.append((pk, yk))
                return out_a

            for step in range(int(5.5 / dt_phys)):
                t = step * dt_phys
                armors_gt = robot_armors_at(t)

                # Vision step at 30 Hz
                if step % vis_stride == 0:
                    t_v0 = time.perf_counter()
                    T_cam = make_T_odom_cam(g_yaw, g_pitch)
                    occ = sc['occ'] is not None and (sc['occ'][0] <= t <= sc['occ'][1])
                    poses = []
                    if not occ:
                        for pk, yk in armors_gt:
                            to_cam = T_cam[:3, 3] - pk
                            n_vec = np.array([math.cos(yk), math.sin(yk), 0.0])
                            cos_v = float(np.dot(n_vec, to_cam) / max(np.linalg.norm(to_cam), 1e-6))
                            if cos_v < 0.30:
                                continue
                            pts3d = armor_corners_3d_odom(pk, yk, is_large=False)
                            uv, pts_cam = project_odom_points(pts3d, T_cam)
                            if np.any(pts_cam[:, 2] <= 0.3):
                                continue
                            if np.any(uv[:, 0] < 0) or np.any(uv[:, 0] > IMG_W) or np.any(uv[:, 1] < 0) or np.any(uv[:, 1] > IMG_H):
                                continue
                            uv_n = uv + rng.normal(0.0, 0.65, uv.shape).astype(np.float32)
                            ao = ArmorObs(corners=uv_n, label='3', color='blue', score=0.95)
                            pose = obs_solver.solve(ao, K_MAT, D_VEC, T_cam, timestamp_s=t)
                            if pose is not None:
                                poses.append(pose)

                    st = tracker.update(poses, t)
                    cmd = planner.plan(
                        state=st, tracker=tracker, muzzle_pos_odom=np.zeros(3),
                        current_gimbal_yaw_deg=math.degrees(g_yaw),
                        current_gimbal_pitch_deg=math.degrees(g_pitch),
                    )
                    e2e_times_ms.append((time.perf_counter() - t_v0) * 1000.0)

                    if cmd.distance == -1.0:
                        cmd_active = False
                    else:
                        cmd_active = True
                        cmd_yaw_rad = math.radians(cmd.yaw_deg)
                        cmd_pitch_rad = math.radians(cmd.pitch_deg)
                        if cmd.fire_advice and (t - last_fire_t) >= 0.10:
                            last_fire_t = t
                            dir_vec = np.array([
                                math.cos(g_pitch) * math.cos(g_yaw),
                                math.cos(g_pitch) * math.sin(g_yaw),
                                math.sin(g_pitch),
                            ])
                            is_first = not first_shot_taken
                            first_shot_taken = True
                            sc_shots += 1
                            if is_first:
                                sc_first_shots += 1
                            projectiles.append([np.zeros(3), dir_vec * v0, is_first, t])

                # Daedalus gimbal PID update (120 Hz)
                if cmd_active:
                    ey = wrap_angle(cmd_yaw_rad - g_yaw)
                    ep = cmd_pitch_rad - g_pitch
                    dy = (ey - prev_ey) / dt_phys
                    dp = (ep - prev_ep) / dt_phys
                    prev_ey, prev_ep = ey, ep
                    wy = max(-max_rate, min(max_rate, kp * ey + kd * dy))
                    wp = max(-max_rate, min(max_rate, kp * ep + kd * dp))
                    g_yaw = wrap_angle(g_yaw + wy * dt_phys)
                    g_pitch = max(-0.785, min(0.785, g_pitch + wp * dt_phys))

                # Step projectiles and check 3D oriented armor plate intersection (135mm x 125mm hit plate)
                alive = []
                for p_pos, p_vel, is_first, t_launch in projectiles:
                    p_prev = p_pos.copy()
                    p_vel = p_vel + np.array([0.0, 0.0, -g]) * dt_phys
                    p_pos = p_pos + p_vel * dt_phys
                    hit = False
                    for pk, yk in armors_gt:
                        n = np.array([math.cos(yk), math.sin(yk), 0.0])
                        r_ax = np.array([-n[1], n[0], 0.0])
                        d0 = float(np.dot(p_prev - pk, n))
                        d1 = float(np.dot(p_pos - pk, n))
                        if d0 * d1 <= 0.0 or abs(d1) < 0.03:
                            alpha = abs(d0) / max(abs(d0) + abs(d1), 1e-6)
                            p_hit = p_prev + alpha * (p_pos - p_prev)
                            rel = p_hit - pk
                            u_loc = abs(float(np.dot(rel, r_ax)))
                            v_loc = abs(float(rel[2]))
                            # RM small armor plate physical hitbox ~0.14m x 0.125m + 17mm ball radius
                            if u_loc <= 0.080 and v_loc <= 0.072:
                                hit = True
                                break
                    if hit:
                        sc_hits += 1
                        if is_first:
                            sc_first_hits += 1
                    elif (t - t_launch) < 1.2 and p_pos[0] < 16.0:
                        alive.append([p_pos, p_vel, is_first, t_launch])
                projectiles = alive

        total_shots += sc_shots
        total_hits += sc_hits
        total_first_shots += sc_first_shots
        total_first_hits += sc_first_hits
        summary_rows.append({
            'scenario': sc_name,
            'trials': 3,
            'shots': sc_shots,
            'hits': sc_hits,
            'continuous_hit_rate_pct': round(100.0 * sc_hits / max(sc_shots, 1), 1),
            'first_shot_hits': sc_first_hits,
            'first_shots': sc_first_shots,
            'first_shot_hit_rate_pct': round(100.0 * sc_first_hits / max(sc_first_shots, 1), 1),
        })

    # Plot S4 ballistics & hit rates
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    dists_b = [r['distance_m'] for r in ballistic_cmp]
    err_m1 = [abs(r['approx_drop_err_mm']) for r in ballistic_cmp]
    err_m2 = [abs(r['exact_drop_err_mm']) for r in ballistic_cmp]
    axes[0].plot(dists_b, err_m1, 'ro-', label='Method 1: Approx Gravity (t=r/v0)')
    axes[0].plot(dists_b, err_m2, 'gs-', label='Method 2: Exact / RK4 Solver')
    axes[0].set_title('S4: Ballistics Drop Error vs Distance (v0=25 m/s)')
    axes[0].set_xlabel('Distance (m)')
    axes[0].set_ylabel('Vertical Impact Error (mm)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    names = [r['scenario'] for r in summary_rows]
    cont_rates = [r['continuous_hit_rate_pct'] for r in summary_rows]
    first_rates = [r['first_shot_hit_rate_pct'] for r in summary_rows]
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, first_rates, 0.35, label='First-Shot Hit %')
    axes[1].bar(x + 0.18, cont_rates, 0.35, label='Continuous Hit %')
    axes[1].axhline(60.0, color='g', linestyle='--', label='Continuous Target >= 60%')
    axes[1].axhline(40.0, color='orange', linestyle=':', label='First-Shot Target >= 40%')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=28, ha='right', fontsize=8)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel('Hit Rate (%)')
    axes[1].set_title('S4: Closed-Loop Hit Rate (Scenes A-E, 3 Trials Avg)')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 's4_ballistics_and_hits.png'), dpi=150)
    plt.close(fig)

    return {
        'ballistic_comparison': ballistic_cmp,
        'scenarios': summary_rows,
        'overall_first_shot_hit_rate_pct': round(100.0 * total_first_hits / max(total_first_shots, 1), 1),
        'overall_continuous_hit_rate_pct': round(100.0 * total_hits / max(total_shots, 1), 1),
        'total_shots': total_shots,
        'total_hits': total_hits,
        'observer_to_planner_ms_mean': round(float(np.mean(e2e_times_ms)), 3),
    }


# ======================================================================================
# S5 BENCHMARK: Power Rune (Small + Large Sinusoidal Phase Convergence)
# ======================================================================================
def run_s5_benchmark(results_dir: str) -> Dict:
    print('[S5] Running Power Rune online sinusoidal phase fitting benchmark...')
    rng = np.random.default_rng(505)
    pred = SinusoidalRunePredictor({'fit_min_samples': 25, 'fit_window_s': 3.5})

    a_gt, w_gt, phi_gt = 0.935, 1.942, 0.65
    b_gt = 2.090 - a_gt
    dt = 0.03
    ang = 0.2
    lead_dt = 0.28  # ~7m / 25 m/s

    ts, w_true_list, w_fit_list, rmse_list, pred_deg_errs = [], [], [], [], []
    converge_time_s = None

    for k in range(140):  # 4.2 s
        t = k * dt
        w_true = a_gt * math.sin(w_gt * t + phi_gt) + b_gt
        ang = wrap_angle(ang + w_true * dt)
        noisy_ang = wrap_angle(ang + float(rng.normal(0.0, 0.004)))
        fit = pred.add_observation(t, noisy_ang)
        if fit is not None:
            ts.append(t)
            w_true_list.append(w_true)
            w_fit_list.append(fit.a * math.sin(fit.omega * t + fit.phi) + fit.b)
            rmse_list.append(fit.rmse_rad_s)
            if fit.converged and converge_time_s is None:
                converge_time_s = round(t, 2)
            # True analytical integral over [t, t + lead_dt]
            true_d = -(a_gt / w_gt) * (math.cos(w_gt * (t + lead_dt) + phi_gt) - math.cos(w_gt * t + phi_gt)) + b_gt * lead_dt
            est_d = pred.predict_delta_angle(t, lead_dt)
            pred_deg_errs.append(abs(math.degrees(est_d - true_d)))

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.0), sharex=True)
    axes[0].plot(ts, w_true_list, 'k-', lw=1.8, label='True Large Rune omega(t)')
    axes[0].plot(ts, w_fit_list, 'm--', lw=1.5, label='Online Sinusoidal Fit')
    axes[0].set_ylabel('Angular Velocity (rad/s)')
    axes[0].set_title('S5: Large Power Rune Online Sinusoidal Fitting & Phase Convergence')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ts, pred_deg_errs, 'b-', lw=1.4, label='Lead Angle Prediction Error (dt=280ms, deg)')
    axes[1].axhline(2.5, color='g', linestyle='--', label='Rune Target Hit Window (~2.5 deg)')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Lead Error (deg)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 's5_rune_convergence.png'), dpi=150)
    plt.close(fig)

    steady_errs = pred_deg_errs[-50:] if len(pred_deg_errs) >= 50 else pred_deg_errs
    hits = sum(1 for e in steady_errs if e <= 3.0)
    return {
        'mode_detected': pred._last_fit.mode if pred._last_fit else 'unknown',
        'clockwise_detected': pred._last_fit.clockwise if pred._last_fit else None,
        'gt_params': {'a': a_gt, 'omega': w_gt, 'phi': phi_gt},
        'fitted_params': {
            'a': round(pred._last_fit.a, 4),
            'omega': round(pred._last_fit.omega, 4),
            'phi': round(pred._last_fit.phi, 4),
            'rmse_rad_s': round(pred._last_fit.rmse_rad_s, 4),
        } if pred._last_fit else None,
        'converge_time_s': converge_time_s,
        'steady_lead_err_deg_mean': round(float(np.mean(steady_errs)), 3) if steady_errs else None,
        'simulated_rune_hit_rate_pct': round(100.0 * hits / max(len(steady_errs), 1), 1),
    }


def main():
    results_dir = os.path.join(PKG_ROOT, 'results')
    models_dir = os.path.join(PKG_ROOT, 'models')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    s1 = run_s1_benchmark(results_dir, models_dir)
    s2 = run_s2_benchmark(results_dir)
    s3 = run_s3_benchmark(results_dir)
    s4 = run_s4_closed_loop_benchmark(results_dir)
    s5 = run_s5_benchmark(results_dir)

    e2e_est_ms = s1['route_a']['cpu_time_ms_mean'] + s4['observer_to_planner_ms_mean']
    e2e_fps = round(1000.0 / max(e2e_est_ms, 0.1), 1)

    report = {
        'project': 'RM 26-Autumn Vision Assessment (rm_vision_autoaim)',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'camera_intrinsics_daedalus': {'width': IMG_W, 'height': IMG_H, 'fx': round(FX, 3), 'fy': round(FY, 3), 'cx': CX, 'cy': CY},
        'headline_kpis': {
            'I1_s1_route_a_accuracy_standard': s1['route_a']['accuracy_standard_scenes'],
            'I1_s1_route_b_mAP_0_5': s1['route_b']['mAP_0_5'],
            'I2_s1_route_a_cpu_ms_1440x1080': s1['route_a']['cpu_time_ms_mean'],
            'I2_s1_route_b_cpu_ms_1440x1080': s1['route_b']['cpu_time_ms_mean'],
            'I3_s2_static_dist_err_pct': s2['ippe_static_dist_err_pct_mean'],
            'I3_s2_static_lat_angle_err_deg': s2['ippe_static_lat_angle_err_deg_mean'],
            'I4_s2_oblique_68deg_flips_ippe': s2['oblique_flip_counts']['IPPE_SQUARE'],
            'I5_s3_pred_100ms_err_m': s3['pred_100ms_err_m_mean'],
            'I5_s3_pred_200ms_err_m': s3['pred_200ms_err_m_mean'],
            'I6_s3_lost_trigger_ms': s3['lost_trigger_latency_ms'],
            'I6_s3_reacquire_ms': s3['reacquire_latency_ms'],
            'I7_s4_first_shot_hit_rate_pct': s4['overall_first_shot_hit_rate_pct'],
            'I8_s4_continuous_hit_rate_pct': s4['overall_continuous_hit_rate_pct'],
            'e2e_pipeline_time_ms': round(e2e_est_ms, 2),
            'e2e_theoretical_fps': e2e_fps,
            'S5_rune_hit_rate_pct': s5['simulated_rune_hit_rate_pct'],
        },
        'S1_detector': s1,
        'S2_observer': s2,
        'S3_estimator': s3,
        'S4_planner': s4,
        'S5_power_rune': s5,
    }

    out_path = os.path.join(results_dir, 'metrics_report.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f'\n[DONE] Metrics report saved -> {out_path}')
    print(json.dumps(report['headline_kpis'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
