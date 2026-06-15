import cv2
import numpy as np

from constants import VEL_THRESHOLD, DISP_THRESHOLD, SKIN_VEL_THRESHOLD, SKIN_RATIO_THRESHOLD

__all__ = ["ReleaseDetector"]


class ReleaseDetector:
    def __init__(self, vel_threshold=VEL_THRESHOLD, displacement_threshold=DISP_THRESHOLD, skin_cfg=None):
        self.prev_pos = None
        self.prev_time = None
        self.start_pos = None
        self.released = False
        self.vel_threshold = vel_threshold
        self.displacement_threshold = displacement_threshold

        if skin_cfg is None:
            skin_cfg = {}
        self.skin_lower = np.array(skin_cfg.get("skin_lower", [5, 40, 80]))
        self.skin_upper = np.array(skin_cfg.get("skin_upper", [25, 255, 255]))
        self.skin_ratio_threshold = skin_cfg.get("skin_ratio_threshold", SKIN_RATIO_THRESHOLD)
        self.skin_vel_threshold = skin_cfg.get("skin_vel_threshold", SKIN_VEL_THRESHOLD)

        self._current_velocity = 0.0
        self.release_method = None

    def _check_skin_near_ball(self, frame_bgr, cx, cy, ball_radius):
        h, w = frame_bgr.shape[:2]
        inner_r = max(int(ball_radius), 5)
        outer_r = max(int(ball_radius * 2.5), inner_r + 15)
        y1 = max(0, cy - outer_r)
        y2 = min(h, cy + outer_r)
        x1 = max(0, cx - outer_r)
        x2 = min(w, cx + outer_r)
        if (y2 - y1) < 10 or (x2 - x1) < 10:
            return 1.0
        roi = frame_bgr[y1:y2, x1:x2]
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        roi_h, roi_w = roi.shape[:2]
        center_x = cx - x1
        center_y = cy - y1
        Y, X = np.ogrid[:roi_h, :roi_w]
        dist_sq = (X - center_x) ** 2 + (Y - center_y) ** 2
        annular_mask = (dist_sq >= inner_r ** 2) & (dist_sq <= outer_r ** 2)
        total_annulus = np.sum(annular_mask)
        if total_annulus == 0:
            return 1.0
        skin_mask = cv2.inRange(roi_hsv, self.skin_lower, self.skin_upper)
        skin_in_annulus = np.sum((skin_mask > 0) & annular_mask)
        return skin_in_annulus / total_annulus

    def _check_depth_near_ball(self, depth_fg_mask, cx, cy, ball_radius):
        h, w = depth_fg_mask.shape[:2]
        inner_r = max(int(ball_radius), 5)
        outer_r = max(int(ball_radius * 2.5), inner_r + 15)
        y1 = max(0, cy - outer_r)
        y2 = min(h, cy + outer_r)
        x1 = max(0, cx - outer_r)
        x2 = min(w, cx + outer_r)
        if (y2 - y1) < 10 or (x2 - x1) < 10:
            return 1.0
        roi = depth_fg_mask[y1:y2, x1:x2]
        roi_h, roi_w = roi.shape[:2]
        center_x = cx - x1
        center_y = cy - y1
        Y, X = np.ogrid[:roi_h, :roi_w]
        dist_sq = (X - center_x) ** 2 + (Y - center_y) ** 2
        annular_mask = (dist_sq >= inner_r ** 2) & (dist_sq <= outer_r ** 2)
        total_annulus = np.sum(annular_mask)
        if total_annulus == 0:
            return 1.0
        fg_in_annulus = np.sum((roi > 0) & annular_mask)
        return fg_in_annulus / total_annulus

    def update(self, pos_3d, timestamp, frame_bgr=None, ball_info=None, depth_fg_mask=None):
        if self.released:
            return True
        if self.start_pos is None:
            self.start_pos = pos_3d.copy()
        if self.prev_pos is None:
            self.prev_pos = pos_3d.copy()
            self.prev_time = timestamp
            return False
        dt = timestamp - self.prev_time
        if dt <= 0:
            return self.released

        velocity = np.linalg.norm(pos_3d - self.prev_pos) / dt
        displacement = np.linalg.norm(pos_3d - self.start_pos)
        self._current_velocity = velocity
        self.prev_pos = pos_3d.copy()
        self.prev_time = timestamp

        # Release check by depth foreground mask (preferred)
        if depth_fg_mask is not None and ball_info is not None and velocity > self.skin_vel_threshold:
            cx, cy = ball_info["cx"], ball_info["cy"]
            ball_radius = np.sqrt(ball_info["area"] / np.pi)
            fg_ratio = self._check_depth_near_ball(depth_fg_mask, cx, cy, ball_radius)
            if fg_ratio < self.skin_ratio_threshold:
                self.released = True
                self.release_method = "depth_mask"
                return True

        # Fallback release check by skin color in BGR/HSV frame
        elif frame_bgr is not None and ball_info is not None and velocity > self.skin_vel_threshold:
            cx, cy = ball_info["cx"], ball_info["cy"]
            ball_radius = np.sqrt(ball_info["area"] / np.pi)
            skin_ratio = self._check_skin_near_ball(frame_bgr, cx, cy, ball_radius)
            if skin_ratio < self.skin_ratio_threshold:
                self.released = True
                self.release_method = "skin"
                return True

        if velocity > self.vel_threshold and displacement > self.displacement_threshold:
            self.released = True
            self.release_method = "velocity"
        return self.released

    def reset(self):
        self.released = False
        self.prev_pos = None
        self.prev_time = None
        self.start_pos = None
        self._current_velocity = 0.0
        self.release_method = None


if __name__ == "__main__":
    pass
