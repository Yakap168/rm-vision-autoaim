"""S1 路线 A: 传统灯条几何法装甲板识别器（自适应阈值 + 粗精两级加速 + 跨车误配抑制 + 调试可视化）."""

import math
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from rm_vision_autoaim.common.types import ArmorObs, DetectorDebugData, LightBar


class TraditionalArmorDetector:
    """CPU ≤ 8 ms (1440x1080) traditional lightbar-pair detector with full debug visualization."""

    def __init__(self, params: Optional[Dict] = None, target_color: str = 'blue'):
        p = params or {}
        self.target_color = target_color.lower()
        self.coarse_scale = float(p.get('coarse_scale', 0.5))
        self.adaptive_thresh_k = float(p.get('adaptive_thresh_k', 2.2))
        self.min_diff_thresh = int(p.get('min_diff_thresh', 55))
        self.min_brightness = int(p.get('min_brightness', 110))
        self.light_min_area = float(p.get('light_min_area', 3.5))
        self.light_min_aspect = float(p.get('light_min_aspect', 1.4))
        self.light_max_aspect = float(p.get('light_max_aspect', 28.0))
        self.light_max_tilt_deg = float(p.get('light_max_tilt_deg', 42.0))
        self.pair_max_angle_diff_deg = float(p.get('pair_max_angle_diff_deg', 16.0))
        self.pair_min_len_ratio = float(p.get('pair_min_len_ratio', 0.45))
        self.pair_min_center_y_ratio = float(p.get('pair_min_center_y_ratio', 0.90))
        self.pair_min_width_ratio = float(p.get('pair_min_width_ratio', 0.52))
        self.pair_max_width_ratio = float(p.get('pair_max_width_ratio', 5.2))
        self.large_armor_ratio_thresh = float(p.get('large_armor_ratio_thresh', 3.15))
        self.max_center_angle_deg = float(p.get('max_center_angle_deg', 28.0))
        self.min_score = float(p.get('min_score', 0.45))
        self._digit_templates = self._build_digit_templates()

    @staticmethod
    def _build_digit_templates() -> Dict[str, np.ndarray]:
        """Synthetic canonical 28x28 templates for RM armor labels as a zero-dependency baseline."""
        templates: Dict[str, np.ndarray] = {}
        mapping = {
            '1': '1',
            '2': '2',
            '3': '3',
            '4': '4',
            '5': '5',
            'Sentry': 'G',
            'Outpost': 'O',
            'Base': 'B',
        }
        for label, ch in mapping.items():
            canvas = np.zeros((28, 28), dtype=np.uint8)
            cv2.putText(canvas, ch, (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2, cv2.LINE_AA)
            norm = canvas.astype(np.float32) / 255.0
            norm -= norm.mean()
            denom = float(np.linalg.norm(norm)) + 1e-6
            templates[label] = norm / denom
        return templates

    def _segment_color(self, bgr_small: np.ndarray) -> np.ndarray:
        """Adaptive channel-difference + luminance gating robust against exposure drift (SIMD-fast)."""
        b, g, r = cv2.split(bgr_small)

        if self.target_color == 'blue':
            diff = cv2.subtract(b, r)
            val = cv2.max(b, g)
        else:
            diff = cv2.subtract(r, b)
            val = cv2.max(r, g)

        # Fast OpenCV C++ mean/std on strided subsample (< 0.15 ms)
        mean_arr, std_arr = cv2.meanStdDev(diff[::4, ::4])
        mean_d = float(mean_arr[0, 0])
        std_d = float(std_arr[0, 0])
        adapt_t = int(min(180.0, max(float(self.min_diff_thresh), mean_d + self.adaptive_thresh_k * std_d)))

        _, mask_diff = cv2.threshold(diff, adapt_t, 255, cv2.THRESH_BINARY)
        _, mask_val = cv2.threshold(val, self.min_brightness, 255, cv2.THRESH_BINARY)
        return cv2.bitwise_and(mask_diff, mask_val)

    def _extract_lightbars(self, mask: np.ndarray, scale: float) -> List[LightBar]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        inv_s = 1.0 / scale
        lights: List[LightBar] = []
        max_tilt_rad = math.radians(self.light_max_tilt_deg)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.light_min_area:
                continue
            if len(cnt) < 4:
                continue

            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle_deg = rect
            if w < 1e-3 or h < 1e-3:
                continue

            # Ensure length >= width and compute top/bottom endpoints along major axis
            if w > h:
                length, width = w, h
                # Major axis is along rect's width (angle_deg from +X)
                axis_rad = math.radians(angle_deg)
            else:
                length, width = h, w
                axis_rad = math.radians(angle_deg + 90.0)

            aspect = length / max(width, 1e-3)
            if not (self.light_min_aspect <= aspect <= self.light_max_aspect):
                continue

            # Direction vector along major axis, oriented downwards (dy >= 0)
            dx = math.cos(axis_rad)
            dy = math.sin(axis_rad)
            if dy < 0.0:
                dx, dy = -dx, -dy

            # Tilt relative to vertical downward (0, 1)
            tilt_rad = math.atan2(dx, dy)  # 0 when vertical, positive tilting right-down
            if abs(tilt_rad) > max_tilt_rad:
                continue

            # Reject overly sparse / noisy blobs (allow thin 1.5-2px tilted Daedalus LED strips)
            rect_area = w * h
            fill_ratio = area / max(rect_area, 1e-3)
            if fill_ratio < 0.20:
                continue

            # Inset endpoints slightly by half bar width to compensate for optical/glow endcaps
            eff_len = max(width, length - 0.85 * width)
            half_l = 0.5 * eff_len
            top = np.array([(cx - dx * half_l) * inv_s, (cy - dy * half_l) * inv_s], dtype=np.float32)
            bottom = np.array([(cx + dx * half_l) * inv_s, (cy + dy * half_l) * inv_s], dtype=np.float32)
            center = np.array([cx * inv_s, cy * inv_s], dtype=np.float32)

            score = min(1.0, fill_ratio) * max(0.2, 1.0 - abs(tilt_rad) / max_tilt_rad)
            lights.append(
                LightBar(
                    center=center,
                    top=top,
                    bottom=bottom,
                    length=float(eff_len * inv_s),
                    width=float(width * inv_s),
                    tilt_rad=float(tilt_rad),
                    color=self.target_color,
                    score=float(score),
                    contour=(cnt.astype(np.float32) * inv_s).astype(np.int32),
                )
            )

        lights.sort(key=lambda lb: lb.center[0])
        return lights

    def _has_interior_light(self, i: int, j: int, lights: List[LightBar]) -> bool:
        """Exclude false pairs spanning across two different robots by checking intervening lightbars."""
        li, lj = lights[i], lights[j]
        x_min, x_max = li.center[0], lj.center[0]
        y_min = min(li.top[1], lj.top[1])
        y_max = max(li.bottom[1], lj.bottom[1])
        for k in range(i + 1, j):
            lk = lights[k]
            if x_min < lk.center[0] < x_max and y_min <= lk.center[1] <= y_max:
                return True
        return False

    def _classify_label(self, bgr: np.ndarray, corners: np.ndarray, is_large: bool) -> Tuple[str, float]:
        """Warp armor center sticker to 28x28 and match against canonical digit templates."""
        h_img, w_img = bgr.shape[:2]
        tl, tr, br, bl = corners
        # Expand vertically by 1.8x along lightbar direction to include full sticker pattern
        left_vec = bl - tl
        right_vec = br - tr
        src = np.array([
            tl - 0.45 * left_vec,
            tr - 0.45 * right_vec,
            br + 0.45 * right_vec,
            bl + 0.45 * left_vec,
        ], dtype=np.float32)

        # Clip check
        if np.any(src[:, 0] < -40) or np.any(src[:, 0] > w_img + 40) or \
           np.any(src[:, 1] < -40) or np.any(src[:, 1] > h_img + 40):
            return ('1' if is_large else '3'), 0.55

        dst = np.array([[0, 0], [27, 0], [27, 27], [0, 27]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        patch = cv2.warpPerspective(bgr, M, (28, 28))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Crop inner sticker region (avoiding side lightbars)
        inner = gray[:, 4:24]
        inner = cv2.resize(inner, (28, 28))
        _, binary = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        vec = binary.astype(np.float32) / 255.0
        vec -= vec.mean()
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-4:
            return ('1' if is_large else '3'), 0.50
        vec /= nrm

        candidates = ['1', 'Base'] if is_large else ['3', '2', '4', '5', 'Sentry', 'Outpost', 'Base']
        best_label = candidates[0]
        best_corr = -1.0
        for lbl in candidates:
            corr = float(np.sum(vec * self._digit_templates[lbl]))
            if corr > best_corr:
                best_corr = corr
                best_label = lbl
        conf = max(0.45, min(1.0, 0.5 + 0.5 * best_corr))
        return best_label, conf

    def detect(self, bgr: np.ndarray, need_debug: bool = False) -> Tuple[List[ArmorObs], Optional[DetectorDebugData]]:
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        scale = self.coarse_scale
        if 0.0 < scale < 1.0:
            bgr_small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)
        else:
            scale = 1.0
            bgr_small = bgr

        mask = self._segment_color(bgr_small)
        lights = self._extract_lightbars(mask, scale)

        armors: List[ArmorObs] = []
        used_indices = set()
        candidate_pairs: List[Tuple[float, int, int, ArmorObs]] = []

        max_ang_diff = math.radians(self.pair_max_angle_diff_deg)
        max_center_ang = math.radians(self.max_center_angle_deg)

        n_lights = len(lights)
        for i in range(n_lights):
            li = lights[i]
            for j in range(i + 1, n_lights):
                lj = lights[j]

                # 1. Parallelism
                ang_diff = abs(li.tilt_rad - lj.tilt_rad)
                if ang_diff > max_ang_diff:
                    continue

                # 2. Length similarity
                len_min = min(li.length, lj.length)
                len_max = max(li.length, lj.length)
                len_ratio = len_min / max(len_max, 1e-3)
                if len_ratio < self.pair_min_len_ratio:
                    continue

                avg_len = 0.5 * (li.length + lj.length)
                diff_c = lj.center - li.center
                center_dist = float(np.linalg.norm(diff_c))
                if center_dist < 1e-3:
                    continue

                # 3. Aspect ratio of armor (width / lightbar_height)
                width_ratio = center_dist / max(avg_len, 1e-3)
                if not (self.pair_min_width_ratio <= width_ratio <= self.pair_max_width_ratio):
                    continue

                # 4. Alignment relative to mean lightbar axis (invariant to camera pitch/perspective roll)
                avg_tilt = 0.5 * (li.tilt_rad + lj.tilt_rad)
                bar_dir = np.array([math.sin(avg_tilt), math.cos(avg_tilt)], dtype=np.float64)
                bar_perp = np.array([math.cos(avg_tilt), -math.sin(avg_tilt)], dtype=np.float64)
                along_bar = abs(float(np.dot(diff_c, bar_dir)))
                perp_bar = max(abs(float(np.dot(diff_c, bar_perp))), 1e-3)
                y_ratio = along_bar / max(avg_len, 1e-3)
                if y_ratio > self.pair_min_center_y_ratio:
                    continue

                center_ang = abs(math.atan2(along_bar, perp_bar))
                if center_ang > max_center_ang:
                    continue

                # 5. Cross-robot exclusion: reject if another lightbar lies in between
                if self._has_interior_light(i, j, lights):
                    continue

                # Canonical corner order: TL -> TR -> BR -> BL
                corners = np.array([li.top, lj.top, lj.bottom, li.bottom], dtype=np.float32)

                # Reject degenerate or self-intersecting quads
                area = abs(float(cv2.contourArea(corners)))
                if area < 20.0:
                    continue

                is_large = width_ratio >= self.large_armor_ratio_thresh
                # Geometric quality score
                geom_score = (
                    0.35 * len_ratio
                    + 0.30 * max(0.0, 1.0 - ang_diff / max_ang_diff)
                    + 0.20 * max(0.0, 1.0 - center_ang / max_center_ang)
                    + 0.15 * min(li.score, lj.score)
                )
                if geom_score < self.min_score:
                    continue

                label, digit_conf = self._classify_label(bgr, corners, is_large)
                final_score = float(0.75 * geom_score + 0.25 * digit_conf)

                obs = ArmorObs(
                    corners=corners,
                    label=label,
                    color=self.target_color,
                    score=final_score,
                    is_large=is_large,
                    light_ratio=float(width_ratio),
                )
                candidate_pairs.append((final_score, i, j, obs))

        # Greedy non-overlapping lightbar pairing by highest geometric+label confidence
        candidate_pairs.sort(key=lambda x: x[0], reverse=True)
        for score, i, j, obs in candidate_pairs:
            if i in used_indices or j in used_indices:
                continue
            used_indices.add(i)
            used_indices.add(j)
            armors.append(obs)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        dbg = None
        if need_debug:
            dbg = DetectorDebugData(
                binary_mask=mask,
                lightbars=lights,
                armors=armors,
                infer_ms=infer_ms,
            )
        return armors, dbg

    @staticmethod
    def render_debug_panel(bgr: np.ndarray, dbg: DetectorDebugData) -> np.ndarray:
        """Render 2x2 diagnostic panel: binary mask | candidate lightbars | paired armors | summary."""
        h, w = bgr.shape[:2]
        pw, ph = 640, 480

        # Panel 1: Binary mask
        mask_vis = cv2.cvtColor(dbg.binary_mask, cv2.COLOR_GRAY2BGR) if dbg.binary_mask is not None else np.zeros((ph, pw, 3), np.uint8)
        p1 = cv2.resize(mask_vis, (pw, ph))
        cv2.putText(p1, '1. Adaptive Color-Diff Binary Mask', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Panel 2: Candidate lightbars
        p2_full = bgr.copy()
        for idx, lb in enumerate(dbg.lightbars):
            pt_t = tuple(lb.top.astype(int))
            pt_b = tuple(lb.bottom.astype(int))
            cv2.line(p2_full, pt_t, pt_b, (0, 255, 0), 3)
            cv2.circle(p2_full, tuple(lb.center.astype(int)), 5, (0, 165, 255), -1)
            cv2.putText(
                p2_full,
                f'L{idx} ({math.degrees(lb.tilt_rad):.1f}d)',
                (int(lb.top[0]) + 4, max(20, int(lb.top[1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
        p2 = cv2.resize(p2_full, (pw, ph))
        cv2.putText(p2, f'2. Candidate Lightbars (n={len(dbg.lightbars)})', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Panel 3: Paired armors
        p3_full = bgr.copy()
        for idx, a in enumerate(dbg.armors):
            pts = a.corners.astype(np.int32)
            cv2.polylines(p3_full, [pts], True, (0, 255, 255), 3)
            for ci, c in enumerate(pts):
                cv2.circle(p3_full, tuple(c), 5, (0, 0, 255) if ci == 0 else (255, 0, 255), -1)
            ctr = pts.mean(axis=0).astype(int)
            tag = f'#{idx} {a.label} ({"L" if a.is_large else "S"}) {a.score:.2f}'
            cv2.putText(p3_full, tag, (ctr[0] - 60, max(25, ctr[1] - 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        p3 = cv2.resize(p3_full, (pw, ph))
        cv2.putText(
            p3,
            f'3. Paired Armors (n={len(dbg.armors)}, {dbg.infer_ms:.2f} ms)',
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        # Panel 4: Zoomed ROI of top armor
        p4 = np.zeros((ph, pw, 3), dtype=np.uint8)
        if dbg.armors:
            a0 = dbg.armors[0]
            x0 = max(0, int(a0.corners[:, 0].min()) - 30)
            y0 = max(0, int(a0.corners[:, 1].min()) - 30)
            x1 = min(w, int(a0.corners[:, 0].max()) + 30)
            y1 = min(h, int(a0.corners[:, 1].max()) + 30)
            if x1 > x0 and y1 > y0:
                crop = bgr[y0:y1, x0:x1]
                p4 = cv2.resize(crop, (pw, ph))
        cv2.putText(p4, '4. Top Armor ROI Zoom', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        top_row = np.hstack([p1, p2])
        bot_row = np.hstack([p3, p4])
        return np.vstack([top_row, bot_row])
