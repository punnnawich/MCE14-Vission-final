import os

import cv2
import numpy as np
from ultralytics import YOLO

from constants import (
    BLOB_MIN_AREA, BLOB_MAX_AREA, BLOB_MIN_CIRCULARITY,
    BLOB_ASPECT_MIN, BLOB_ASPECT_MAX, CENTROID_PROX_WEIGHT, MAX_MISS_FRAMES_CENT,
    DEPTH_IQR_MULTIPLIER, DEPTH_MIN_VALID_PX,
)

__all__ = ["BallDetector"]


class BallDetector:
    _MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def __init__(self, config):
        hsv_cfg = config.get("hsv", {})
        self.lower1 = np.array(hsv_cfg.get("lower_red_1", [0,  100, 80]), dtype=np.uint8)
        self.upper1 = np.array(hsv_cfg.get("upper_red_1", [10, 255, 255]), dtype=np.uint8)
        self.lower2 = np.array(hsv_cfg.get("lower_red_2", [170, 100, 80]), dtype=np.uint8)
        self.upper2 = np.array(hsv_cfg.get("upper_red_2", [180, 255, 255]), dtype=np.uint8)

        blob_cfg = config.get("blob", {})
        self.min_area        = blob_cfg.get("min_area",          BLOB_MIN_AREA)
        self.max_area        = blob_cfg.get("max_area",       BLOB_MAX_AREA)
        self.min_circularity = blob_cfg.get("min_circularity",  BLOB_MIN_CIRCULARITY)

        _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _model_dir = os.path.join(_project_root, "models")
        os.makedirs(_model_dir, exist_ok=True)
        _model_path = os.path.join(_model_dir, "yolov8n.pt")
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(_model_path)
        self.model.to(self.device)
        self.model.fuse()
        print(f"[YOLO] Running on: {self.device.upper()}")

        self._red_ratio_min = 0.06
        self.motion_mask = None
        self.has_motion  = False
        self._last_centroid = None  # for tracking continuity
        self._miss_count = 0
        self._post_release = False

    def _hsv_red_mask(self, frame_bgr):
        """Full-frame HSV red segmentation with morphology cleanup."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv, self.lower1, self.upper1)
        red2 = cv2.inRange(hsv, self.lower2, self.upper2)
        mask = cv2.bitwise_or(red1, red2)
        mask = cv2.erode(mask, BallDetector._MORPH_KERNEL, iterations=1)
        mask = cv2.dilate(mask, BallDetector._MORPH_KERNEL, iterations=2)

        # Adaptive HSV fallback on low-pixel detection
        if cv2.countNonZero(mask) < 50:
            lower1_relaxed = self.lower1.copy()
            lower2_relaxed = self.lower2.copy()
            lower1_relaxed[1] = max(0, int(lower1_relaxed[1]) - 20)
            lower2_relaxed[1] = max(0, int(lower2_relaxed[1]) - 20)
            red1 = cv2.inRange(hsv, lower1_relaxed, self.upper1)
            red2 = cv2.inRange(hsv, lower2_relaxed, self.upper2)
            mask = cv2.bitwise_or(red1, red2)
            mask = cv2.erode(mask, BallDetector._MORPH_KERNEL, iterations=1)
            mask = cv2.dilate(mask, BallDetector._MORPH_KERNEL, iterations=2)

        return mask

    def detect_red_ball(self, frame_bgr, use_motion=True, depth_fg_mask=None):
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # 1. Get the red color mask (restricted by ROI if we have last known centroid)
        if self._last_centroid is not None:
            cx, cy = self._last_centroid
            r = 110
            rx1 = max(0, cx - r)
            ry1 = max(0, cy - r)
            rx2 = min(w, cx + r)
            ry2 = min(h, cy + r)

            hsv_mask = np.zeros((h, w), dtype=np.uint8)
            if rx2 > rx1 and ry2 > ry1:
                roi_frame = frame_bgr[ry1:ry2, rx1:rx2]
                hsv_mask[ry1:ry2, rx1:rx2] = self._hsv_red_mask(roi_frame)
        else:
            hsv_mask = self._hsv_red_mask(frame_bgr)

        # Apply depth foreground mask if available
        if depth_fg_mask is not None:
            hsv_mask = cv2.bitwise_and(hsv_mask, depth_fg_mask)

        # 2. Find contours (candidate blobs)
        contours, _ = cv2.findContours(hsv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 3. Filter and verify candidates using YOLO on crops or tracking continuity
        verified_any = False
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area < area < self.max_area):
                continue
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < self.min_circularity:
                continue

            # Calculate centroid of this candidate
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Check tracking continuity fallback (if close to last known ball location and circular enough)
            is_continuation = False
            if self._last_centroid is not None:
                dist = np.sqrt((cx - self._last_centroid[0])**2 + (cy - self._last_centroid[1])**2)
                if dist < 80.0 and circularity >= self.min_circularity:
                    is_continuation = True

            # If not a continuation, verify with YOLO
            # Post-release: skip YOLO to save ~40ms/frame, HSV sufficient for fast ball
            yolo_verified = False
            if not is_continuation and not self._post_release:
                # Crop the bounding box with padding
                x_bb, y_bb, w_bb, h_bb = cv2.boundingRect(cnt)
                pad = 20
                x1 = max(0, x_bb - pad)
                y1 = max(0, y_bb - pad)
                x2 = min(w, x_bb + w_bb + pad)
                y2 = min(h, y_bb + h_bb + pad)

                if x2 > x1 and y2 > y1:
                    crop = frame_bgr[y1:y2, x1:x2]
                    results = self.model(crop, classes=[32], conf=0.15, verbose=False, imgsz=160, device=self.device)
                    if results and len(results[0].boxes) > 0:
                        yolo_verified = True
            elif not is_continuation and self._post_release:
                yolo_verified = True

            if is_continuation or yolo_verified:
                # Draw only this contour on the output mask
                temp_mask = np.zeros_like(hsv_mask)
                cv2.drawContours(temp_mask, [cnt], -1, 255, -1)
                mask = cv2.bitwise_or(mask, cv2.bitwise_and(hsv_mask, temp_mask))
                verified_any = True

        return mask

    def find_ball_centroid(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = -1
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area < area < self.max_area):
                continue
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < self.min_circularity:
                continue
            x_bb, y_bb, w_bb, h_bb = cv2.boundingRect(cnt)
            aspect = float(w_bb) / max(h_bb, 1)
            if aspect < BLOB_ASPECT_MIN or aspect > BLOB_ASPECT_MAX:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Score: prefer larger area + proximity to last known position
            score = area
            if self._last_centroid is not None:
                dist = np.sqrt((cx - self._last_centroid[0])**2 + (cy - self._last_centroid[1])**2)
                # Extended centroid memory + expanded search on consecutive miss
                falloff = (CENTROID_PROX_WEIGHT / 2) if self._miss_count > 2 else CENTROID_PROX_WEIGHT
                proximity_bonus = max(0, 10000 - dist * falloff)
                score += proximity_bonus

            if score > best_score:
                best_score = score
                best = {
                    "cx": cx,
                    "cy": cy,
                    "area": area,
                    "contour": cnt,
                    "bbox": (x_bb, y_bb, w_bb, h_bb),
                }

        if best is not None:
            self._last_centroid = (best["cx"], best["cy"])
            self._miss_count = 0
        else:
            self._miss_count += 1
            # Extended centroid memory + expanded search on consecutive miss
            if self._miss_count > MAX_MISS_FRAMES_CENT:
                self._last_centroid = None
        return best

    # Smaller erode kernel preserves more center pixels for depth sampling → less y bias
    _ERODE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))

    @staticmethod
    def contour_depth_sample(depth_frame, contour, bbox):
        x_bb, y_bb, w_bb, h_bb = bbox
        if w_bb <= 0 or h_bb <= 0:
            return 0.0
        depth_roi = depth_frame[y_bb:y_bb + h_bb, x_bb:x_bb + w_bb]
        contour_local = (contour.reshape(-1, 2) - np.array([x_bb, y_bb])).reshape(-1, 1, 2).astype(np.int32)
        mask_full = np.zeros((h_bb, w_bb), dtype=np.uint8)
        cv2.drawContours(mask_full, [contour_local], -1, 255, cv2.FILLED)
        mask_inner = cv2.erode(mask_full, BallDetector._ERODE_KERNEL)
        valid = depth_roi[mask_inner > 0]
        valid = valid[valid > 0]
        if len(valid) < DEPTH_MIN_VALID_PX:
            valid = depth_roi[mask_full > 0]
            valid = valid[valid > 0]
        if len(valid) == 0:
            cy_l, cx_l = h_bb // 2, w_bb // 2
            patch = depth_roi[max(0, cy_l - 2): min(h_bb, cy_l + 3), max(0, cx_l - 2): min(w_bb, cx_l + 3)]
            valid = patch[patch > 0]
            if len(valid) == 0:
                return 0.0
        if len(valid) >= 6:
            q1, q3 = float(np.percentile(valid, 25)), float(np.percentile(valid, 75))
            iqr = q3 - q1
            if iqr > 0:
                lo, hi = q1 - DEPTH_IQR_MULTIPLIER * iqr, q3 + DEPTH_IQR_MULTIPLIER * iqr
                inliers = valid[(valid >= lo) & (valid <= hi)]
                if len(inliers) >= 3:
                    valid = inliers
        return float(np.median(valid))


if __name__ == "__main__":
    pass
