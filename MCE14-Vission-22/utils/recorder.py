import os
from collections import deque
from datetime import datetime

import cv2
import numpy as np

__all__ = ["ClipRecorder"]


class ClipRecorder:
    COL_PANEL_BG  = (20,  20,  20)
    COL_CYAN      = (255, 220,  50)
    COL_GREEN     = (80,  255,  80)
    COL_ORANGE    = (30,  165, 255)
    COL_RED       = (50,   50, 240)
    COL_WHITE     = (220, 220, 220)
    COL_DIM       = (120, 120, 120)
    COL_YELLOW    = (0,   230, 255)
    COL_REC       = (0,    0,  255)

    def __init__(self, config, output_dir=None):
        cam_cfg = config.get("camera", {})
        self.W   = cam_cfg.get("resolution_w", 640)
        self.H   = cam_cfg.get("resolution_h", 360)
        self.FPS = float(cam_cfg.get("fps", 30))
        if output_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            output_dir = os.path.join(project_root, 'logs', 'clips')
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self._pre_buf = deque(maxlen=int(self.FPS * 2))
        self._recording    = False
        self._writer       = None
        self._clip_idx     = 0
        self._clip_path    = ""
        self._first_pred_ms = None
        self._stable_ms = None
        self._final_pred = None
        self._missing_frames = 0
        self.MAX_RECORD_S    = 4.5
        self.STOP_MISSING    = 25

    def feed_frame(self, frame_bgr, ball_detected, prediction, released, elapsed_since_release, first_pred_ms, stable_pred_ms=None):
        frame_out = self._draw_stats_panel(
            frame_bgr.copy(), prediction, released, elapsed_since_release, first_pred_ms, stable_pred_ms
        )
        self._pre_buf.append(frame_out)
        if released and not self._recording:
            self._start_clip()
        if self._recording:
            if self._writer is not None:
                self._writer.write(frame_out)
            if not ball_detected:
                self._missing_frames += 1
            else:
                self._missing_frames = 0
            if prediction is not None:
                self._final_pred = prediction
            if first_pred_ms is not None and self._first_pred_ms is None:
                self._first_pred_ms = first_pred_ms
            if stable_pred_ms is not None and self._stable_ms is None:
                self._stable_ms = stable_pred_ms
            timeout = elapsed_since_release > self.MAX_RECORD_S
            lost    = (self._missing_frames > self.STOP_MISSING and elapsed_since_release > 0.5)
            if timeout or lost:
                self._stop_clip()

    def _start_clip(self):
        self._recording      = True
        self._missing_frames = 0
        self._first_pred_ms  = None
        self._stable_ms      = None
        self._final_pred     = None
        self._clip_idx      += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._clip_path = os.path.join(self.output_dir, f"throw_{ts}_{self._clip_idx:03d}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._writer = cv2.VideoWriter(self._clip_path, fourcc, self.FPS, (self.W, self.H))
        for f in self._pre_buf:
            self._writer.write(f)
        print(f"[ClipRecorder] ▶ recording -> {os.path.basename(self._clip_path)}")

    def _stop_clip(self):
        self._recording = False
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        fp = self._first_pred_ms
        sp = self._stable_ms
        pred = self._final_pred
        parts = [f"[ClipRecorder] ■ saved: {os.path.basename(self._clip_path)}"]
        if fp is not None: parts.append(f" 1st_pred={fp:.0f}ms")
        if sp is not None: parts.append(f" stable={sp:.0f}ms")
        if pred is not None: parts.append(f" final -> X={pred['x']*100:+.1f}cm Y={pred['y']*100:+.1f}cm")
        print("".join(parts))

    def _draw_stats_panel(self, frame, prediction, released, elapsed_s, first_pred_ms, stable_pred_ms):
        PW, PH = 242, 102
        px0 = self.W - PW - 4
        py0 = self.H - PH - 4
        roi = frame[py0:py0 + PH, px0:px0 + PW]
        bg  = np.full_like(roi, 25)
        cv2.addWeighted(bg, 0.62, roi, 0.38, 0, roi)
        frame[py0:py0 + PH, px0:px0 + PW] = roi
        def txt(text, row, col=None):
            col = col or self.COL_WHITE
            cv2.putText(frame, text, (px0 + 6, py0 + 16 + row * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        txt("── PRED TIMING ──", 0, self.COL_CYAN)
        if released:
            txt(f"Release: {elapsed_s*1000:>6.0f} ms", 1, self.COL_GREEN)
        else:
            txt("Release: waiting", 1, self.COL_DIM)
        if first_pred_ms is not None:
            col = self.COL_GREEN if first_pred_ms < 200 else self.COL_ORANGE
            txt(f"1st pred: {first_pred_ms:>5.0f} ms", 2, col)
        else:
            txt("1st pred: ---", 2, self.COL_DIM)
        if stable_pred_ms is not None:
            col = self.COL_GREEN if stable_pred_ms < 300 else self.COL_ORANGE
            txt(f"Sent at:  {stable_pred_ms:>5.0f} ms", 3, col)
        else:
            txt("Sent at:  ---", 3, self.COL_DIM)
        if prediction is not None:
            px_cm = prediction["x"] * 100.0
            py_cm = prediction["y"] * 100.0
            t_rem = prediction["t_land_from_now"]
            txt(f"X={px_cm:+.1f} cm  Y={py_cm:+.1f} cm", 4, self.COL_YELLOW)
            txt(f"t_land = {t_rem:.3f} s", 5, (150, 200, 255))
        else:
            txt("Pred: --", 4, self.COL_DIM)
        if self._recording:
            cv2.circle(frame, (14, 14), 8, self.COL_REC, -1, cv2.LINE_AA)
            cv2.putText(frame, "REC", (28, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, self.COL_REC, 1, cv2.LINE_AA)
        return frame

    def stop(self):
        if self._recording:
            self._stop_clip()


if __name__ == "__main__":
    pass
