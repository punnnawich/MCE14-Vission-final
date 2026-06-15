from collections import deque
import numpy as np

from constants import (
    GRAVITY_COEFF_MIN, GRAVITY_COEFF_MAX, Z_RMS_GATE, WEIGHT_DECAY_TAU,
    MIN_TRAJ_DURATION, H_SPEED_MIN, H_SPEED_MAX, MAX_T_LAND_FUTURE,
    Y_BIAS_CORRECTION_M,
)

__all__ = ["ProjectilePredictor"]


class ProjectilePredictor:
    def __init__(self, config):
        pred_cfg = config.get("predictor", {})
        self.min_points = pred_cfg.get("min_points", 4)
        self.z_catch = pred_cfg.get("z_catch", 0.25)
        self.drag_correction = pred_cfg.get("drag_correction", 0.92)
        self.workspace_radius_m = pred_cfg.get("workspace_radius_m", 0.5)
        self.buffer = deque(maxlen=20)

    @staticmethod
    def _ransac_linear(ts, ys, inlier_thresh=0.05):
        n = len(ts)
        if n < 2:
            return np.polyfit(ts, ys, 1)
        slopes = []
        for i in range(n):
            for j in range(i + 1, n):
                dt = ts[j] - ts[i]
                if abs(dt) > 1e-9:
                    slopes.append((ys[j] - ys[i]) / dt)
        if not slopes:
            return np.polyfit(ts, ys, 1)
        slope = float(np.median(slopes))
        intercept = float(np.median(ys - slope * ts))
        residuals = np.abs(ys - (slope * ts + intercept))
        inliers = residuals < inlier_thresh
        if inliers.sum() >= 2:
            intercept = float(np.median(ys[inliers] - slope * ts[inliers]))
        return np.array([slope, intercept])

    def add_point(self, pos_3d, timestamp):
        if pos_3d is not None:
            self.buffer.append((*pos_3d, timestamp))

    def predict_landing(self):
        if len(self.buffer) < self.min_points:
            return None
        pts = np.array(self.buffer)
        xs, ys, zs, ts = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
        if (ts[-1] - ts[0]) < MIN_TRAJ_DURATION:
            return None
        t0 = ts[0]
        ts_norm = ts - t0
        t_latest = ts_norm[-1]
        weights = np.exp((ts_norm - t_latest) / WEIGHT_DECAY_TAU)

        try:
            coeff_z = np.polyfit(ts_norm, zs, 2, w=weights)
            a, b, c = coeff_z
        except np.linalg.LinAlgError:
            return None
        if not (GRAVITY_COEFF_MIN <= a <= GRAVITY_COEFF_MAX):
            return None
        z_rms = float(np.sqrt(np.mean((zs - np.polyval(coeff_z, ts_norm)) ** 2)))
        # Tighter z_rms gate reduces bad parabola fits that propagate to t_land and y error
        if z_rms > Z_RMS_GATE:
            return None
        vz_latest = 2 * a * t_latest + b

        try:
            coeff_x = np.polyfit(ts_norm, xs, 1, w=weights)
        except np.linalg.LinAlgError:
            return None
        vx_latest = float(coeff_x[0])

        coeff_y = self._ransac_linear(ts_norm, ys)
        vy = coeff_y[0]

        h_speed = np.sqrt(vx_latest ** 2 + vy ** 2)
        if not (H_SPEED_MIN <= h_speed <= H_SPEED_MAX):
            return None

        dx = xs[-1] - xs[0]
        dy = ys[-1] - ys[0]
        if abs(dx) > 0.015 and vx_latest * dx <= 0:
            return None
        if abs(dy) > 0.015 and vy * dy <= 0:
            return None

        discriminant = b ** 2 - 4 * a * (c - self.z_catch)
        if discriminant < 0:
            return None
        t1 = (-b + np.sqrt(discriminant)) / (2 * a)
        t2 = (-b - np.sqrt(discriminant)) / (2 * a)
        t_land = max(t1, t2)

        if t_land <= t_latest or t_land - t_latest > MAX_T_LAND_FUTURE:
            return None

        x_land = float(np.polyval(coeff_x, t_land))
        y_land = float(np.polyval(coeff_y, t_land))

        if abs(dx) > 0.015 and (x_land - xs[0]) * dx <= 0:
            return None
        if abs(dy) > 0.015 and (y_land - ys[0]) * dy <= 0:
            return None

        # Apply aerodynamic drag correction (config: drag_correction=0.92)
        x_land = x_land * self.drag_correction
        y_land = y_land * self.drag_correction

        # Y-bias correction: compensate measured -2.0cm systematic offset
        y_land = y_land + Y_BIAS_CORRECTION_M

        x_unclamped = x_land
        y_unclamped = y_land
        dist = np.sqrt(x_land ** 2 + y_land ** 2)
        is_clamped = False
        if dist > self.workspace_radius_m:
            x_land = (x_land / dist) * self.workspace_radius_m
            y_land = (y_land / dist) * self.workspace_radius_m
            is_clamped = True

        return {
            "x":               x_land,
            "y":               y_land,
            "z":               self.z_catch,
            "t_land_from_now": t_land - t_latest,
            "raw_x":           x_land,
            "raw_y":           y_land,
            "unclamped_x":     x_unclamped,
            "unclamped_y":     y_unclamped,
            "is_clamped":      is_clamped,
            "vx":              vx_latest,
            "vy":              vy,
            "vz":              vz_latest,
            "n_pts":           len(self.buffer),
            "coeff_x": coeff_x.tolist() if isinstance(coeff_x, np.ndarray) else coeff_x,
            "coeff_y": coeff_y.tolist() if isinstance(coeff_y, np.ndarray) else coeff_y,
            "coeff_z": coeff_z.tolist() if isinstance(coeff_z, np.ndarray) else coeff_z,
            "t_start":  float(ts_norm[0]),
            "t_land":   float(t_land),
            "t_latest": float(t_latest),
        }

    def reset(self):
        self.buffer.clear()


if __name__ == "__main__":
    # Quick smoke test
    cfg = {"predictor": {"min_points": 4, "z_catch": 0.25}}
    p = ProjectilePredictor(cfg)
    print("ProjectilePredictor import OK")
