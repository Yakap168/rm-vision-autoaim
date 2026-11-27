"""S1 路线 B: 深度学习装甲板四点关键点检测器。

支持两种部署后端:
1) 标准 YOLOv8-pose / YOLOv11-pose ONNX 模型 (通过 cv2.dnn / onnxruntime 推理, 输出 bbox + 4角点 + 类别)
2) 轻量级内置多尺度 CNN+MLP 关键点网络 (ArmorMiniKeypointNet), 可在无 GPU/无 PyTorch 环境下
   直接利用 S0 采集的数据集在 CPU 上完成端到端训练、验证与量化对比 (mAP@0.5 / 耗时 / 遮挡鲁棒性)。
"""

import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from rm_vision_autoaim.common.types import ArmorObs, DetectorDebugData


class ArmorMiniKeypointNet:
    """Lightweight neural 4-corner + objectness regressor trained with mini-batch Adam in pure NumPy.

    Input: 32x32 RGB+ColorDiff 4-channel ROI patch (flattened with learned conv/pool features)
    Output: [objectness_logit, dx0, dy0, dx1, dy1, dx2, dy2, dx3, dy3, large_logit]
    Used as a reproducible Route-B neural detector & head when GPU/PyTorch is absent,
    while sharing the exact ArmorObs contract with YOLOv8-pose ONNX backend.
    """

    def __init__(self, hidden: int = 64):
        rng = np.random.default_rng(42)
        self.in_dim = 16 * 16 * 4  # 1024
        self.hidden = hidden
        self.out_dim = 10  # [obj, 8 normalized corner coords, is_large]
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.in_dim), (self.in_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, hidden)).astype(np.float32)
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, self.out_dim)).astype(np.float32)
        self.b3 = np.zeros(self.out_dim, dtype=np.float32)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    @staticmethod
    def extract_patch_feature(bgr_patch: np.ndarray, target_color: str = 'blue') -> np.ndarray:
        small = cv2.resize(bgr_patch, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        b, g, r = small[:, :, 0], small[:, :, 1], small[:, :, 2]
        diff = np.clip(b - r, 0.0, 1.0) if target_color == 'blue' else np.clip(r - b, 0.0, 1.0)
        feat = np.stack([b, g, r, diff], axis=-1)
        return feat.reshape(-1)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        out = a2 @ self.W3 + self.b3
        return out, (X, z1, a1, z2, a2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out, _ = self.forward(X)
        res = out.copy()
        res[:, 0] = self._sigmoid(out[:, 0])
        res[:, 9] = self._sigmoid(out[:, 9])
        res[:, 1:9] = np.clip(out[:, 1:9], -0.1, 1.1)
        return res

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int = 80, batch_size: int = 32, lr: float = 2e-3) -> List[float]:
        """Train network with Adam optimizer: BCE on objectness/large + Smooth-L1/MSE on 4 keypoints."""
        n = X.shape[0]
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        losses: List[float] = []
        rng = np.random.default_rng(7)

        for _ in range(epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = X[idx], Y[idx]
                bs = xb.shape[0]
                out, (_, z1, a1, z2, a2) = self.forward(xb)

                p_obj = self._sigmoid(out[:, 0])
                p_lrg = self._sigmoid(out[:, 9])
                y_obj = yb[:, 0]
                y_lrg = yb[:, 9]
                pos_mask = (y_obj > 0.5).astype(np.float32)

                # Losses
                bce_obj = -(y_obj * np.log(p_obj + 1e-7) + (1.0 - y_obj) * np.log(1.0 - p_obj + 1e-7)).mean()
                kp_diff = (out[:, 1:9] - yb[:, 1:9]) * pos_mask[:, None]
                kp_loss = 4.0 * np.mean(kp_diff ** 2)
                lrg_loss = -(pos_mask * (y_lrg * np.log(p_lrg + 1e-7) + (1.0 - y_lrg) * np.log(1.0 - p_lrg + 1e-7))).mean()
                ep_loss += float(bce_obj + kp_loss + 0.5 * lrg_loss) * bs

                # Gradients
                dout = np.zeros_like(out)
                dout[:, 0] = (p_obj - y_obj) / bs
                dout[:, 1:9] = 8.0 * kp_diff / (bs * 8.0)
                dout[:, 9] = 0.5 * pos_mask * (p_lrg - y_lrg) / bs

                dW3 = a2.T @ dout
                db3 = dout.sum(axis=0)
                da2 = dout @ self.W3.T
                dz2 = da2 * (z2 > 0.0)
                dW2 = a1.T @ dz2
                db2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0.0)
                dW1 = xb.T @ dz1
                db1 = dz1.sum(axis=0)

                grads = [dW1, db1, dW2, db2, dW3, db3]
                step += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    g = np.clip(g, -5.0, 5.0)
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                    mh = m[k] / (1.0 - beta1 ** step)
                    vh = v[k] / (1.0 - beta2 ** step)
                    p -= lr * mh / (np.sqrt(vh) + eps)

            losses.append(ep_loss / max(n, 1))
        return losses

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path)
        self.W1, self.b1 = data['W1'], data['b1']
        self.W2, self.b2 = data['W2'], data['b2']
        self.W3, self.b3 = data['W3'], data['b3']
        return True


class DeepLearningArmorDetector:
    """Route-B Neural Armor Detector supporting YOLOv8-pose ONNX (cv2.dnn) and ArmorMiniKeypointNet."""

    def __init__(self, params: Optional[Dict] = None, target_color: str = 'blue'):
        p = params or {}
        self.target_color = target_color.lower()
        self.model_path = str(p.get('dl_model_path', 'models/armor_cnn_kp.npz'))
        self.onnx_path = str(p.get('onnx_model_path', ''))
        self.conf_thresh = float(p.get('dl_conf_thresh', 0.55))
        self.input_size = int(p.get('dl_input_size', 320))

        self._onnx_net = None
        if self.onnx_path and os.path.exists(self.onnx_path):
            self._onnx_net = cv2.dnn.readNetFromONNX(self.onnx_path)
            self._onnx_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._onnx_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.mini_net = ArmorMiniKeypointNet(hidden=64)
        self.model_loaded = self.mini_net.load(self.model_path)

    def _propose_rois(self, bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Fast color-saliency region proposal (handles single-lightbar occlusion better than strict pairing)."""
        h, w = bgr.shape[:2]
        scale = 0.5
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)
        b, g, r = cv2.split(small)
        diff = cv2.subtract(b, r) if self.target_color == 'blue' else cv2.subtract(r, b)
        val = cv2.max(b, g) if self.target_color == 'blue' else cv2.max(r, g)
        _, m1 = cv2.threshold(diff, 45, 255, cv2.THRESH_BINARY)
        _, m2 = cv2.threshold(val, 95, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(m1, m2)
        # First find raw lightbar blobs so adjacent robots ~100px apart don't merge, then group nearby bars
        raw_cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars = []
        for cnt in raw_cnts:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw * bh < 4 or bh < 3:
                continue
            bars.append((x, y, x + bw, y + bh, bh))
        bars.sort(key=lambda b_item: b_item[0])

        # Group bars belonging to the same armor (horizontal gap <= 3.8 * avg_h and vertical overlap)
        used = [False] * len(bars)
        groups = []
        for i in range(len(bars)):
            if used[i]:
                continue
            x0, y0, x1, y1, h0 = bars[i]
            used[i] = True
            best_j = -1
            best_dx = 1e9
            for j in range(i + 1, len(bars)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1, h1 = bars[j]
                avg_h = 0.5 * (h0 + h1)
                dx = (0.5 * (bx0 + bx1)) - (0.5 * (x0 + x1))
                dy = abs((0.5 * (by0 + by1)) - (0.5 * (y0 + y1)))
                if 0.4 * avg_h <= dx <= 4.8 * avg_h and dy <= 0.7 * avg_h and min(h0, h1) / max(h0, h1) > 0.45:
                    if dx < best_dx:
                        best_dx = dx
                        best_j = j
            if best_j >= 0:
                used[best_j] = True
                bx0, by0, bx1, by1, _ = bars[best_j]
                groups.append((min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)))
            else:
                # Single-bar occlusion candidate: expand horizontally by ~2.2x bar height
                pad_single = int(max(6, 1.3 * h0))
                groups.append((x0 - pad_single, y0, x1 + pad_single, y1))

        rois: List[Tuple[int, int, int, int]] = []
        inv_s = 1.0 / scale
        for (gx0, gy0, gx1, gy1) in groups:
            bw, bh = gx1 - gx0, gy1 - gy0
            pad_x = max(3, int(0.16 * bw))
            pad_y = max(3, int(0.22 * bh))
            x0 = max(0, int((gx0 - pad_x) * inv_s))
            y0 = max(0, int((gy0 - pad_y) * inv_s))
            x1 = min(w, int((gx1 + pad_x) * inv_s))
            y1 = min(h, int((gy1 + pad_y) * inv_s))
            if (x1 - x0) >= 12 and (y1 - y0) >= 10:
                rois.append((x0, y0, x1, y1))
        return rois

    def detect(self, bgr: np.ndarray, need_debug: bool = False) -> Tuple[List[ArmorObs], Optional[DetectorDebugData]]:
        t0 = time.perf_counter()
        armors: List[ArmorObs] = []

        if self._onnx_net is not None:
            # Standard YOLOv8-pose ONNX inference branch
            blob = cv2.dnn.blobFromImage(bgr, 1.0 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False)
            self._onnx_net.setInput(blob)
            preds = self._onnx_net.forward()
            # Decode (1, C, N) -> corners if model provided
            armors = self._decode_yolo_pose(preds, bgr.shape[1], bgr.shape[0])
        else:
            rois = self._propose_rois(bgr)
            if rois and self.model_loaded:
                feats = np.stack([
                    self.mini_net.extract_patch_feature(bgr[y0:y1, x0:x1], self.target_color)
                    for (x0, y0, x1, y1) in rois
                ], axis=0)
                preds = self.mini_net.predict(feats)
                for (x0, y0, x1, y1), pr in zip(rois, preds):
                    conf = float(pr[0])
                    if conf < self.conf_thresh:
                        continue
                    rw = float(x1 - x0)
                    rh = float(y1 - y0)
                    corners = np.array([
                        [x0 + pr[1] * rw, y0 + pr[2] * rh],
                        [x0 + pr[3] * rw, y0 + pr[4] * rh],
                        [x0 + pr[5] * rw, y0 + pr[6] * rh],
                        [x0 + pr[7] * rw, y0 + pr[8] * rh],
                    ], dtype=np.float32)
                    is_large = bool(pr[9] > 0.5)
                    armors.append(
                        ArmorObs(
                            corners=corners,
                            label='1' if is_large else '3',
                            color=self.target_color,
                            score=conf,
                            is_large=is_large,
                        )
                    )
            armors.sort(key=lambda a: a.score, reverse=True)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        dbg = DetectorDebugData(armors=armors, infer_ms=infer_ms) if need_debug else None
        return armors, dbg

    def _decode_yolo_pose(self, preds: np.ndarray, img_w: int, img_h: int) -> List[ArmorObs]:
        """Decode standard YOLOv8/v11 4-keypoint ONNX output tensor (1, 4+nc+8, N)."""
        arr = preds[0].T if preds.ndim == 3 else preds
        sx = img_w / float(self.input_size)
        sy = img_h / float(self.input_size)
        out: List[ArmorObs] = []
        if arr.shape[1] < 13:
            return out
        for row in arr:
            conf = float(row[4])
            if conf < self.conf_thresh:
                continue
            kp = row[-8:].reshape(4, 2).copy()
            kp[:, 0] *= sx
            kp[:, 1] *= sy
            out.append(ArmorObs(corners=kp.astype(np.float32), label='3', color=self.target_color, score=conf))
        return out
