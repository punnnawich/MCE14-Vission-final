# ── Must be set BEFORE numpy/cv2/BLAS load ──────────────────────────────────
import os as _os
_os.environ["DEPTHAI_DISABLE_CRASHDUMP_COLLECTION"] = "1"
_os.environ["DEPTHAI_CRASHDUMP"] = "0"
_N = str(_os.cpu_count() or 12)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, _N)
del _v, _N
# ─────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
import yaml
import time
import os
import socket as stdlib_socket
import socket
import gc
from collections import deque
import depthai as dai
import struct
import threading
from datetime import datetime
import msvcrt
import csv
from ultralytics import YOLO
import sys

from constants import BLOB_MAX_AREA, MEDIAN_FILTER_WINDOW
from core.median_filter import MedianFilter3D
from core.ball_detector import BallDetector
from core.release_detector import ReleaseDetector
from core.predictor import ProjectilePredictor
from comms.robot_comms import RobotComms
# =============================================================================
# 1. PERFORMANCE & SYSTEM OPTIMIZATIONS (from performance.py)
# =============================================================================

_GPU_AVAILABLE = False
_GPU_DEVICE_NAME = "None"
_timer_active = False
_mmcss_handle = None

def set_high_priority():
    try:
        import ctypes; from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype  = wintypes.BOOL
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)
    except Exception:
        pass

def set_cpu_affinity(cores=None):
    try:
        import ctypes; from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype       = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype  = wintypes.BOOL
        total = os.cpu_count() or 12
        if cores is None:
            cores = list(range(total))
        mask = sum(1 << c for c in cores)
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask)
    except Exception:
        pass

def optimize_threading():
    total = os.cpu_count() or 12
    cv2.setNumThreads(total)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(total)

def disable_process_power_throttling():
    try:
        import ctypes; from ctypes import wintypes
        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [
                ("Version",     wintypes.DWORD),
                ("ControlMask", wintypes.DWORD),
                ("StateMask",   wintypes.DWORD),
            ]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessInformation.restype  = wintypes.BOOL
        k32.SetProcessInformation.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, wintypes.DWORD
        ]
        state = PROCESS_POWER_THROTTLING_STATE()
        state.Version     = 1
        state.ControlMask = 1
        state.StateMask   = 0
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
    except Exception:
        pass

def register_mmcss():
    global _mmcss_handle
    try:
        import ctypes
        avrt = ctypes.WinDLL("avrt")
        avrt.AvSetMmThreadCharacteristicsW.restype  = ctypes.c_void_p
        avrt.AvSetMmThreadCharacteristicsW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
        avrt.AvSetMmThreadPriority.restype  = ctypes.c_bool
        avrt.AvSetMmThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        task_index = ctypes.c_ulong(0)
        handle = avrt.AvSetMmThreadCharacteristicsW("Capture", ctypes.byref(task_index))
        if handle:
            avrt.AvSetMmThreadPriority(handle, 2)
            _mmcss_handle = handle
    except Exception:
        pass

def disable_power_throttling():
    try:
        import subprocess
        r = subprocess.run(
            ["powercfg", "/duplicatescheme", "e9a42b02-d5df-448d-aa00-03f14749eb61"],
            capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0:
            guid = r.stdout.strip().split()[-1]
            subprocess.run(["powercfg", "/setactive", guid], capture_output=True, timeout=5)
        else:
            subprocess.run(["powercfg", "/setactive", "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"], capture_output=True, timeout=5)
    except Exception:
        pass

def set_io_priority():
    try:
        import ctypes
        ntdll = ctypes.WinDLL("ntdll")
        k32   = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = k32.GetCurrentProcess()
        io_priority = ctypes.c_ulong(3)
        ntdll.NtSetInformationProcess(handle, 33, ctypes.byref(io_priority), ctypes.sizeof(io_priority))
    except Exception:
        pass

def set_timer_resolution():
    global _timer_active
    try:
        import ctypes
        winmm = ctypes.WinDLL('winmm')
        winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
        winmm.timeBeginPeriod.restype  = ctypes.c_uint
        if winmm.timeBeginPeriod(1) == 0:
            _timer_active = True
    except Exception:
        pass

def restore_timer_resolution():
    global _timer_active
    if not _timer_active:
        return
    try:
        import ctypes
        winmm = ctypes.WinDLL('winmm')
        winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
        winmm.timeEndPeriod.restype  = ctypes.c_uint
        winmm.timeEndPeriod(1)
        _timer_active = False
    except Exception:
        pass

def disable_quickedit():
    if sys.platform != "win32":
        return
    try:
        import ctypes; from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetStdHandle.restype  = wintypes.HANDLE
        k32.GetStdHandle.argtypes = [wintypes.DWORD]
        handle = k32.GetStdHandle(ctypes.c_ulong(0xFFFFFFF6))
        mode = wintypes.DWORD()
        k32.GetConsoleMode(handle, ctypes.byref(mode))
        k32.SetConsoleMode(handle, (mode.value & ~0x0040) | 0x0080)
    except Exception:
        pass

def disable_gc():
    gc.collect()
    gc.disable()

def enable_gc():
    gc.enable()
    gc.collect()

def optimize_socket(sock, recv_buf=1024*1024, send_buf=1024*1024):
    import socket
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, recv_buf)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, send_buf)
    except Exception:
        pass

def init_gpu():
    global _GPU_AVAILABLE, _GPU_DEVICE_NAME
    if not cv2.ocl.haveOpenCL():
        return False
    cv2.ocl.setUseOpenCL(True)
    if cv2.ocl.useOpenCL():
        try:
            device = cv2.ocl.Device.getDefault()
            _GPU_DEVICE_NAME = device.name()
        except Exception:
            pass
        _GPU_AVAILABLE = True
        return True
    return False

def is_gpu_available():
    return _GPU_AVAILABLE

def gpu_device_name():
    return _GPU_DEVICE_NAME

def to_gpu(mat):
    if _GPU_AVAILABLE and mat is not None:
        return cv2.UMat(mat)
    return mat

def to_cpu(umat):
    if isinstance(umat, cv2.UMat):
        return umat.get()
    return umat

def gpu_cvt_color(frame, code):
    if _GPU_AVAILABLE:
        return cv2.cvtColor(cv2.UMat(frame), code)
    return cv2.cvtColor(frame, code)

def gpu_in_range(frame_hsv, lower, upper):
    if _GPU_AVAILABLE:
        if not isinstance(frame_hsv, cv2.UMat):
            frame_hsv = cv2.UMat(frame_hsv)
        return cv2.inRange(frame_hsv, lower, upper)
    return cv2.inRange(frame_hsv, lower, upper)

def gpu_morphology(mask, kernel, erode_iter=1, dilate_iter=2):
    if _GPU_AVAILABLE:
        if not isinstance(mask, cv2.UMat):
            mask = cv2.UMat(mask)
        mask = cv2.erode(mask, kernel, iterations=erode_iter)
        mask = cv2.dilate(mask, kernel, iterations=dilate_iter)
        return mask
    mask = cv2.erode(mask, kernel, iterations=erode_iter)
    mask = cv2.dilate(mask, kernel, iterations=dilate_iter)
    return mask

def gpu_bitwise_or(mask1, mask2):
    if _GPU_AVAILABLE:
        if not isinstance(mask1, cv2.UMat):
            mask1 = cv2.UMat(mask1)
        if not isinstance(mask2, cv2.UMat):
            mask2 = cv2.UMat(mask2)
        return cv2.bitwise_or(mask1, mask2)
    return cv2.bitwise_or(mask1, mask2)

def gpu_bitwise_and(mask1, mask2):
    if _GPU_AVAILABLE:
        if not isinstance(mask1, cv2.UMat):
            mask1 = cv2.UMat(mask1)
        if not isinstance(mask2, cv2.UMat):
            mask2 = cv2.UMat(mask2)
        return cv2.bitwise_and(mask1, mask2)
    return cv2.bitwise_and(mask1, mask2)

def init_performance():
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    disable_quickedit()
    set_high_priority()
    set_cpu_affinity()
    optimize_threading()
    disable_process_power_throttling()
    disable_power_throttling()
    set_timer_resolution()
    register_mmcss()
    set_io_priority()
    return init_gpu()

def cleanup_performance():
    restore_timer_resolution()
    enable_gc()

def competition_mode():
    import subprocess
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    kill_list = [
        "OneDrive.exe", "FileSyncHelper.exe",
        "Teams.exe", "ms-teams.exe", "Skype.exe", "SkypeApp.exe",
        "Slack.exe", "Discord.exe", "Zoom.exe",
        "msedge.exe", "chrome.exe", "firefox.exe", "brave.exe",
        "PhoneExperienceHost.exe", "Widgets.exe", "WidgetService.exe",
        "GameBar.exe", "GameBarPresenceWriter.exe",
        "XboxPcAppFT.exe", "XboxGameBarWidget.exe",
        "HxTsr.exe", "HxOutlook.exe", "YourPhone.exe",
        "AdobeIPCBroker.exe", "Adobe Desktop Service.exe",
        "CCXProcess.exe", "Creative Cloud.exe",
        "PerfWatson2.exe",
        "HPAudioSwitch.exe", "HPCommRecovery.exe",
    ]
    for proc in kill_list:
        try:
            subprocess.run(["taskkill", "/F", "/IM", proc], capture_output=True, timeout=3)
        except Exception:
            pass
    for svc in ("WSearch", "SysMain", "DiagTrack",
                "WMPNetworkSvc", "MapsBroker", "lfsvc",
                "TabletInputService", "WerSvc"):
        try:
            subprocess.run(["net", "stop", svc], capture_output=True, timeout=10)
        except Exception:
            pass
    try:
        subprocess.run([
            "reg", "add",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            "/v", "EnableTransparency", "/t", "REG_DWORD", "/d", "0", "/f"
        ], capture_output=True, timeout=5)
    except Exception:
        pass
    try:
        project_dir = os.path.dirname(os.path.abspath(__file__))
        subprocess.run(
            ["powershell", "-Command", f"Add-MpPreference -ExclusionPath '{project_dir}'"],
            capture_output=True, timeout=10
        )
    except Exception:
        pass
    try:
        import ctypes; from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype  = wintypes.HANDLE
        k32.SetPriorityClass.argtypes  = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype   = wintypes.BOOL
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000100)
    except Exception:
        pass

# =============================================================================
# 2. FILTER & DECTECTORS (from median_filter.py, ball_detector.py, release_detector.py)
# =============================================================================

class RobotTracker:
    def __init__(self, config):
        tracker_cfg = config.get("robot_tracker", {})
        self.lower_green = np.array(tracker_cfg.get("lower_green", [35, 60, 60]))
        self.upper_green = np.array(tracker_cfg.get("upper_green", [85, 255, 255]))
        self.min_area = tracker_cfg.get("min_area", 100)
        self.max_area = tracker_cfg.get("max_area", BLOB_MAX_AREA)
        self.kernel = np.ones((5, 5), np.uint8)

    def track(self, frame_bgr, depth_frame=None, camera_matrix=None, dist_coeffs=None, debug_window=False):
        frame_hsv = gpu_cvt_color(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = gpu_in_range(frame_hsv, self.lower_green, self.upper_green)
        mask = gpu_morphology(mask, self.kernel, erode_iter=1, dilate_iter=2)
        mask = to_cpu(mask)

        if debug_window:
            h, w = frame_bgr.shape[:2]
            panel_mask = np.zeros((h, w, 3), dtype=np.uint8)
            panel_mask[mask > 0] = (0, 255, 80)
            overlay = frame_bgr.copy()
            overlay[mask > 0] = (overlay[mask > 0] * 0.4 + np.array([0, 180, 0]) * 0.6).astype(np.uint8)
            cv2.putText(panel_mask, f"green px={cv2.countNonZero(mask)}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            cv2.imshow("Robot Green Mask", np.hstack([frame_bgr, panel_mask, overlay]))
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_cnt = None
        best_area = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                if area > best_area:
                    best_area = area
                    best_cnt = cnt
        if best_cnt is None:
            return None, None

        M = cv2.moments(best_cnt)
        if M["m00"] == 0:
            return None, None
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        x_bb, y_bb, w_bb, h_bb = cv2.boundingRect(best_cnt)
        marker_corners = np.array([[x_bb, y_bb], [x_bb + w_bb, y_bb], [x_bb + w_bb, y_bb + h_bb], [x_bb, y_bb + h_bb]], dtype=np.float32)

        z_m = 0.0
        if depth_frame is not None:
            h, w = depth_frame.shape
            half = 2
            y_start = max(0, cy - half)
            y_end = min(h, cy + half + 1)
            x_start = max(0, cx - half)
            x_end = min(w, cx + half + 1)
            depth_roi = depth_frame[y_start:y_end, x_start:x_end]
            valid = depth_roi[depth_roi > 0]
            if len(valid) > 0:
                z_mm = np.median(valid)
            else:
                z_mm = depth_frame[cy, cx]
            if z_mm > 0:
                z_m = z_mm / 1000.0

        if z_m > 0.0 and camera_matrix is not None:
            fx = camera_matrix[0, 0]
            fy = camera_matrix[1, 1]
            cx0 = camera_matrix[0, 2]
            cy0 = camera_matrix[1, 2]
            if dist_coeffs is not None:
                pts_px = np.array([[[cx, cy]]], dtype=np.float32)
                undistorted_pts = cv2.undistortPoints(pts_px, camera_matrix, dist_coeffs, P=camera_matrix)
                ucx, ucy = undistorted_pts[0][0][0], undistorted_pts[0][0][1]
            else:
                ucx, ucy = cx, cy
            x = (ucx - cx0) * z_m / fx
            y = (ucy - cy0) * z_m / fy
            return np.array([x, y, z_m]), marker_corners
        return None, None

# =============================================================================
# 4. COMMUNICATIONS & PROFILING (from robot_comms.py, latency_profiler.py, data_logger.py)
# =============================================================================

_STRUCT_FORMAT = "<IffI"
_PACKET_SIZE = struct.calcsize(_STRUCT_FORMAT)

class LatencyProfiler:
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.stages = {}
        self.history = {}
        self.frame_start = None

    def start_frame(self):
        self.frame_start = time.perf_counter()
        self.stages.clear()

    def start_stage(self, stage_name):
        self.stages[stage_name] = time.perf_counter()

    def end_stage(self, stage_name):
        if stage_name in self.stages:
            duration_ms = (time.perf_counter() - self.stages[stage_name]) * 1000.0
            if stage_name not in self.history:
                self.history[stage_name] = deque(maxlen=self.window_size)
            self.history[stage_name].append(duration_ms)

    def end_frame(self):
        if self.frame_start is not None:
            duration_ms = (time.perf_counter() - self.frame_start) * 1000.0
            stage_name = "Total Pipeline"
            if stage_name not in self.history:
                self.history[stage_name] = deque(maxlen=self.window_size)
            self.history[stage_name].append(duration_ms)

    def get_latest(self):
        latest = {}
        for name, deq in self.history.items():
            if len(deq) > 0:
                latest[name] = deq[-1]
        return latest

class DataLogger:
    def __init__(self, output_dir="logs"):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_dir = os.path.join(script_dir, output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.output_dir, f"trajectory_log_{timestamp_str}.csv")
        self.file = None
        self.writer = None
        self.is_active = False
        self.headers = [
            "timestamp_seconds", "is_calibrated", "raw_world_x", "raw_world_y", "raw_world_z",
            "filtered_world_x", "filtered_world_y", "filtered_world_z", "is_released",
            "elapsed_since_release_seconds", "predicted_landing_x", "predicted_landing_y", "predicted_landing_z",
            "unclamped_landing_x", "unclamped_landing_y", "is_clamped", "time_to_impact_seconds", "vertical_velocity_vz"
        ]

    def start(self):
        try:
            self.file = open(self.filename, mode="w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=self.headers)
            self.writer.writeheader()
            self.is_active = True
            print(f"[Logger] Logging to: {self.filename}")
        except Exception as e:
            print(f"[Logger] Failed to start: {e}")

    def log(self, timestamp, is_calibrated, raw_pos, filt_pos, is_released, prediction):
        if not self.is_active or self.writer is None:
            return
        row = {
            "timestamp_seconds": f"{timestamp:.6f}",
            "is_calibrated": int(is_calibrated),
            "raw_world_x": f"{raw_pos[0]:.4f}" if raw_pos is not None else "",
            "raw_world_y": f"{raw_pos[1]:.4f}" if raw_pos is not None else "",
            "raw_world_z": f"{raw_pos[2]:.4f}" if raw_pos is not None else "",
            "filtered_world_x": f"{filt_pos[0]:.4f}" if filt_pos is not None else "",
            "filtered_world_y": f"{filt_pos[1]:.4f}" if filt_pos is not None else "",
            "filtered_world_z": f"{filt_pos[2]:.4f}" if filt_pos is not None else "",
            "is_released": int(is_released),
            "elapsed_since_release_seconds": f"{prediction['elapsed_since_release']:.4f}" if (prediction is not None and 'elapsed_since_release' in prediction) else "",
            "predicted_landing_x": f"{prediction['x']:.4f}" if prediction is not None else "",
            "predicted_landing_y": f"{prediction['y']:.4f}" if prediction is not None else "",
            "predicted_landing_z": f"{prediction['z']:.4f}" if prediction is not None else "",
            "unclamped_landing_x": f"{prediction['unclamped_x']:.4f}" if (prediction is not None and 'unclamped_x' in prediction) else "",
            "unclamped_landing_y": f"{prediction['unclamped_y']:.4f}" if (prediction is not None and 'unclamped_y' in prediction) else "",
            "is_clamped": int(prediction['is_clamped']) if (prediction is not None and 'is_clamped' in prediction) else "",
            "time_to_impact_seconds": f"{prediction['t_land_from_now']:.4f}" if prediction is not None else "",
            "vertical_velocity_vz": f"{prediction['vz']:.4f}" if (prediction is not None and 'vz' in prediction) else ""
        }
        try:
            self.writer.writerow(row)
        except Exception:
            pass

    def flush(self):
        if self.file is not None and self.is_active:
            try: self.file.flush()
            except Exception: pass

    def stop(self):
        if self.file is not None:
            try:
                self.file.flush()
                self.file.close()
                print(f"[Logger] Saved {self.filename}")
            except Exception:
                pass
            finally:
                self.file = None
                self.writer = None
                self.is_active = False

# =============================================================================
# 5. RECORDER & BACKGROUND (from clip_recorder.py, depth_background.py, hsv_calibrator.py)
# =============================================================================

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
            output_dir = os.path.join(os.path.dirname(__file__), 'logs', 'clips')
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

class DepthBackground:
    STATE_IDLE      = "IDLE"
    STATE_CAPTURING = "CAPTURING"
    STATE_READY     = "READY"

    def __init__(self, config):
        bg_cfg = config.get("background_depth", {})
        self.n_frames    = int(bg_cfg.get("n_frames",      20))
        self.fg_thresh   = int(bg_cfg.get("fg_thresh_mm", 150))
        self._dilate_px  = int(bg_cfg.get("dilate_px",    12))
        self.state       = self.STATE_IDLE
        self._buffer     = []
        self.bg_frame    = None
        self._kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self._dilate_px * 2 + 1,) * 2)

    def start_capture(self):
        self._buffer.clear()
        self.bg_frame = None
        self.state    = self.STATE_CAPTURING
        print(f"[BG] Capturing background depth ({self.n_frames} frames)…")

    def feed(self, depth_frame):
        if self.state != self.STATE_CAPTURING or depth_frame is None:
            return
        self._buffer.append(depth_frame.astype(np.float32))
        if len(self._buffer) >= self.n_frames:
            stack = np.stack(self._buffer, axis=0)
            self.bg_frame = np.median(stack, axis=0).astype(np.uint16)
            self._buffer.clear()
            self.state = self.STATE_READY
            valid = int(np.sum(self.bg_frame > 0))
            total = self.bg_frame.size
            print(f"[BG] Background captured valid={valid}/{total} ({100*valid/total:.1f}%) thresh={self.fg_thresh}mm")

    def foreground_mask(self, depth_frame, out_shape_hw=None):
        if self.state != self.STATE_READY or self.bg_frame is None or depth_frame is None:
            return None
        bg   = self.bg_frame.astype(np.int32)
        curr = depth_frame.astype(np.int32)
        diff = bg - curr
        fg = np.zeros(curr.shape, dtype=np.uint8)
        fg[(diff > self.fg_thresh) & (curr > 0)] = 255
        fg[bg <= 0] = 255
        if self._dilate_px > 0:
            fg = cv2.dilate(fg, self._kernel, iterations=1)
        if out_shape_hw is not None:
            fh, fw = out_shape_hw
            if fg.shape != (fh, fw):
                fg = cv2.resize(fg, (fw, fh), interpolation=cv2.INTER_NEAREST)
        return fg

    @property
    def is_capturing(self): return self.state == self.STATE_CAPTURING
    @property
    def is_ready(self): return self.state == self.STATE_READY
    @property
    def progress(self):
        return len(self._buffer) / self.n_frames if self.state == self.STATE_CAPTURING else (1.0 if self.state == self.STATE_READY else 0.0)

class HSVCalibrator:
    STATE_IDLE     = "IDLE"
    STATE_SAMPLING = "SAMPLING"
    STATE_DONE     = "DONE"
    _COL_ROI    = (0, 255, 120)
    _COL_ACTIVE = (0, 200, 255)
    _COL_DONE   = (80, 255, 80)
    _COL_TXT    = (220, 220, 220)

    def __init__(self, config, n_frames=30, roi_radius=60):
        cam_cfg = config.get("camera", {})
        self.W = cam_cfg.get("resolution_w", 640)
        self.H = cam_cfg.get("resolution_h", 360)
        self.n_frames  = n_frames
        self.roi_r     = roi_radius
        self.roi_cx    = self.W // 2
        self.roi_cy    = self.H // 2
        self.h_margin_min = 12
        self.sv_lower_min = 40
        self.state    = self.STATE_IDLE
        self._buffer  = []
        self._result  = None
        self._prev_result = None
        self._roi_mask = self._build_roi_mask()

    def start(self):
        self._buffer.clear()
        self._result = None
        self.state   = self.STATE_SAMPLING
        print(f"[HSVCal] Sampling started ROI centre=({self.roi_cx},{self.roi_cy}) r={self.roi_r}px")

    def feed(self, frame_bgr):
        if self.state != self.STATE_SAMPLING:
            return False
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        roi_pixels = hsv[self._roi_mask > 0]
        if len(roi_pixels) > 0:
            sv_ok = (roi_pixels[:, 1] > 50) & (roi_pixels[:, 2] > 50)
            valid = roi_pixels[sv_ok]
            if len(valid) >= 10:
                self._buffer.append(valid)
        if len(self._buffer) >= self.n_frames:
            self._compute_result()
            self.state = self.STATE_DONE
            return True
        return False

    def apply_to_detector(self, ball_detector):
        r = self._result
        if r is None: return False
        l1, u1, l2, u2 = r
        ball_detector.lower1 = np.array(l1, dtype=np.uint8)
        ball_detector.upper1 = np.array(u1, dtype=np.uint8)
        ball_detector.lower2 = np.array(l2, dtype=np.uint8)
        ball_detector.upper2 = np.array(u2, dtype=np.uint8)
        self._prev_result = r
        return True

    def save_to_config(self, config_path):
        r = self._result
        if r is None: return False
        l1, u1, l2, u2 = r
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            data.setdefault("hsv", {})
            data["hsv"]["lower_red_1"] = [int(v) for v in l1]
            data["hsv"]["upper_red_1"] = [int(v) for v in u1]
            data["hsv"]["lower_red_2"] = [int(v) for v in l2]
            data["hsv"]["upper_red_2"] = [int(v) for v in u2]
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, default_flow_style=False)
            print(f"[HSVCal] Saved to {os.path.basename(config_path)}")
            return True
        except Exception as e:
            print(f"[HSVCal] Save failed: {e}")
            return False

    def draw_overlay(self, frame):
        if self.state == self.STATE_IDLE:
            cv2.circle(frame, (self.roi_cx, self.roi_cy), self.roi_r, (80, 80, 80), 1, cv2.LINE_AA)
            cv2.putText(frame, "Press [c] to calibrate HSV", (self.roi_cx - 115, self.roi_cy + self.roi_r + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 100, 100), 1, cv2.LINE_AA)
        elif self.state == self.STATE_SAMPLING:
            progress = len(self._buffer) / self.n_frames
            pct = int(progress * 100)
            cv2.circle(frame, (self.roi_cx, self.roi_cy), self.roi_r, self._COL_ACTIVE, 2, cv2.LINE_AA)
            cv2.putText(frame, "Place ball in circle hold still", (self.roi_cx - 140, self.roi_cy + self.roi_r + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, self._COL_ACTIVE, 1, cv2.LINE_AA)
            bx, by = self.roi_cx - 80, self.roi_cy + self.roi_r + 28
            cv2.rectangle(frame, (bx, by), (bx + 160, by + 10), (50, 50, 50), -1)
            cv2.rectangle(frame, (bx, by), (bx + int(160 * progress), by + 10), self._COL_ACTIVE, -1)
            cv2.putText(frame, f"{pct}%", (bx + 68, by + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._COL_TXT, 1, cv2.LINE_AA)
        elif self.state == self.STATE_DONE and self._prev_result is not None:
            l1, u1, l2, u2 = self._prev_result
            overlay = frame.copy()
            cv2.circle(overlay, (self.roi_cx, self.roi_cy), self.roi_r, self._COL_DONE, 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cv2.putText(frame, "HSV calibrated!", (self.roi_cx - 75, self.roi_cy + self.roi_r + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, self._COL_DONE, 1, cv2.LINE_AA)
            cv2.putText(frame, f"H1:{l1[0]}-{u1[0]} H2:{l2[0]}-{u2[0]} S>{l1[1]} V>{l1[2]}", (self.roi_cx - 150, self.roi_cy + self.roi_r + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, self._COL_DONE, 1, cv2.LINE_AA)
        return frame

    @property
    def is_sampling(self): return self.state == self.STATE_SAMPLING
    @property
    def is_done(self): return self.state == self.STATE_DONE
    @property
    def progress(self): return len(self._buffer) / self.n_frames if self.is_sampling else 0.0

    def _build_roi_mask(self):
        mask = np.zeros((self.H, self.W), dtype=np.uint8)
        cv2.circle(mask, (self.roi_cx, self.roi_cy), self.roi_r, 255, -1)
        return mask

    def _compute_result(self):
        all_pixels = np.vstack(self._buffer)
        H, S, V = all_pixels[:, 0].astype(np.float32), all_pixels[:, 1].astype(np.float32), all_pixels[:, 2].astype(np.float32)
        H_unwrapped = np.where(H > 90, H - 180.0, H)
        h_mean = float(np.mean(H_unwrapped))
        h_std  = float(np.std(H_unwrapped))
        h_margin = max(self.h_margin_min, int(np.ceil(2.0 * h_std)))
        s_mean, s_std = float(np.mean(S)), float(np.std(S))
        v_mean, v_std = float(np.mean(V)), float(np.std(V))
        s_lo = max(self.sv_lower_min, int(s_mean - 2.0 * s_std))
        v_lo = max(self.sv_lower_min, int(v_mean - 2.0 * v_std))
        h_lo_raw = h_mean - h_margin
        h_hi_raw = h_mean + h_margin
        h1_lo = max(0,   int(h_lo_raw) if h_lo_raw >= 0 else 0)
        h1_hi = min(179, int(h_hi_raw) if h_hi_raw <= 10 else 10)
        h2_lo = max(0,   int(h_lo_raw + 180))
        h2_hi = min(179, int(h_hi_raw + 180))
        h1_lo, h1_hi = max(0, h1_lo), min(15, h1_hi)
        h2_lo, h2_hi = max(160, h2_lo), min(179, h2_hi)
        lower1 = [h1_lo, s_lo, v_lo]
        upper1 = [h1_hi, 255, 255]
        lower2 = [h2_lo, s_lo, v_lo]
        upper2 = [h2_hi, 255, 255]
        self._result = (lower1, upper1, lower2, upper2)
        print(f"[HSVCal] ✓ h_mean={h_mean:.1f}° ±{h_margin}° S≥{s_lo} V≥{v_lo}")

# =============================================================================
# 6. VISUALIZATION (from debug_visualizer.py)
# =============================================================================

class DebugVisualizer:
    # ── Dashboard layout constants ──
    DASH_W, DASH_H = 1280, 420
    QUAD_W, QUAD_H = 640, 360          # each panel
    TITLE_H = 32                        # title bar height
    STATUS_H = 28                       # status bar height
    # ── Color palette (BGR) ──
    C_BG       = (18, 18, 28)
    C_TITLE_L  = (30, 22, 14)
    C_TITLE_R  = (42, 32, 18)
    C_WHITE    = (240, 240, 240)
    C_DIM      = (120, 120, 120)
    C_CYAN     = (255, 220, 50)
    C_GREEN    = (80, 255, 80)
    C_ORANGE   = (30, 165, 255)
    C_RED      = (60, 60, 240)
    C_BLUE     = (255, 180, 60)
    C_YELLOW   = (0, 230, 255)
    C_PURPLE   = (200, 80, 200)
    C_ACCENT   = (255, 200, 0)
    # state colors
    _STATE_COLORS = {
        "CALIBRATING": (0, 220, 255),
        "WAITING":     (120, 120, 120),
        "TRACKING":    (255, 180, 60),
        "RELEASED":    (80, 255, 80),
        "PREDICTING":  (200, 100, 255),
        "SENT":        (0, 255, 0),
    }

    def __init__(self, config):
        camera_cfg = config.get("camera", {})
        self.cam_w = camera_cfg.get("resolution_w", 640)
        self.cam_h = camera_cfg.get("resolution_h", 360)
        self.w = self.cam_w   # kept for backward compat
        self.h = self.cam_h
        self.pixel_trail = deque(maxlen=50)
        self.coast_trail = deque(maxlen=10)  # extrapolated positions during tracking gaps (display only)
        self.plot_w = 700
        self.plot_h = 400
        self._dashboard = np.zeros((self.DASH_H, self.DASH_W, 3), dtype=np.uint8)
        # pre-compute quadrant y-offsets
        self._q_y0 = self.TITLE_H

    # ──────────────────────────────────────────────────────
    # PUBLIC — main entry: compose and show the dashboard
    # ──────────────────────────────────────────────────────
    def render_dashboard(self, frame_rgb, frame_depth, ball_info, trajectory,
                         prediction, fps, profiler_data, comms_error,
                         release_detected, is_calibrated, warmup_ok,
                         has_sent_this_cycle, bg_depth, hsv_cal,
                         projected_curve=None, projected_workspace=None,
                         latest_mask=None, freeze_x=False, freeze_y=False,
                         depth_fg_mask=None):
        """Render the unified dashboard and show it."""
        dash = self._dashboard
        dash[:] = self.C_BG

        # ── Title bar ──
        self._draw_title_bar(dash, fps, profiler_data, comms_error)

        # ── Left Panel: Detection view ──
        det_vis = self._draw_detection_panel(frame_rgb, latest_mask, ball_info)
        q1 = cv2.resize(det_vis, (self.QUAD_W, self.QUAD_H))
        dash[self._q_y0:self._q_y0 + self.QUAD_H, 0:self.QUAD_W] = q1

        # ── Right Panel: Trajectory fit plot ──
        traj_vis = self._draw_trajectory_panel(trajectory, prediction)
        q2 = cv2.resize(traj_vis, (self.QUAD_W, self.QUAD_H))
        dash[self._q_y0:self._q_y0 + self.QUAD_H, self.QUAD_W:self.DASH_W] = q2

        # ── Panel labels ──
        self._label(dash, "Ball Detection View", 8, self._q_y0 + 18, 0.45, self.C_WHITE)
        self._label(dash, "Trajectory Fit (2D Projections)", self.QUAD_W + 8, self._q_y0 + 18, 0.45, self.C_WHITE)

        # ── Divider line ──
        cv2.line(dash, (self.QUAD_W, self._q_y0), (self.QUAD_W, self._q_y0 + self.QUAD_H), (50, 50, 60), 1)

        # ── Status bar (bottom) ──
        self._draw_status_bar(dash, ball_info, prediction, release_detected,
                              is_calibrated, warmup_ok, has_sent_this_cycle,
                              bg_depth, freeze_x, freeze_y)

        # ── Calibration / HSV cal overlays ──
        if not is_calibrated:
            self._draw_calibration_overlay(dash)
        if bg_depth is not None:
            self._draw_bg_depth_indicator(dash, bg_depth)
        if hsv_cal is not None and hsv_cal.is_sampling:
            pct = int(hsv_cal.progress() * 100) if callable(hsv_cal.progress) else int(hsv_cal.progress * 100)
            self._label(dash, f"HSV Calibrating... {pct}%", self.QUAD_W // 2 - 60, self._q_y0 + self.QUAD_H - 12, 0.45, self.C_YELLOW)

        cv2.imshow("MCE14 Vision System v22", dash)
        return det_vis  # still return for clip recorder

    # ──────────────────────────────────────────────────────
    # TITLE BAR
    # ──────────────────────────────────────────────────────
    def _draw_title_bar(self, dash, fps, profiler_data, comms_error):
        # gradient-ish dark bar
        bar = dash[0:self.TITLE_H, :]
        bar[:] = (24, 20, 16)
        cv2.line(dash, (0, self.TITLE_H - 1), (self.DASH_W, self.TITLE_H - 1), (50, 50, 60), 1)

        # Project title
        cv2.putText(dash, "MCE14 Vision System v22", (12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.C_ACCENT, 2, cv2.LINE_AA)

        # FPS
        fps_col = self.C_GREEN if fps >= 20 else (self.C_ORANGE if fps >= 10 else self.C_RED)
        cv2.putText(dash, f"FPS: {fps:.0f}", (self.DASH_W - 370, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_col, 1, cv2.LINE_AA)

        # Latency
        lat = profiler_data.get("Total Pipeline", 0.0)
        lat_col = self.C_GREEN if lat < 40 else (self.C_ORANGE if lat < 80 else self.C_RED)
        cv2.putText(dash, f"Latency: {lat:.0f}ms", (self.DASH_W - 270, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, lat_col, 1, cv2.LINE_AA)

        # Network
        if comms_error is None:
            cv2.putText(dash, "NET: OK", (self.DASH_W - 130, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.C_GREEN, 1, cv2.LINE_AA)
        else:
            cv2.putText(dash, f"NET: ERR", (self.DASH_W - 130, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.C_RED, 1, cv2.LINE_AA)

    # ──────────────────────────────────────────────────────
    # Q1: ANNOTATED RGB
    # ──────────────────────────────────────────────────────
    def _draw_annotated_rgb(self, frame_bgr, ball_info, trajectory, prediction,
                            release_detected, projected_curve, projected_workspace):
        annotated = frame_bgr.copy()
        h, w = annotated.shape[:2]

        # Workspace boundary
        if projected_workspace is not None:
            ws_color = (0, 255, 0)
            if prediction is not None and prediction.get("is_clamped", False):
                ws_color = (0, 0, 255)
            base_pts = projected_workspace.get("base", [])
            catch_pts = projected_workspace.get("catch", [])
            pillars = projected_workspace.get("pillars", [])
            if len(base_pts) > 1:
                pts_base = np.array(base_pts, dtype=np.int32)
                cv2.polylines(annotated, [pts_base], True, (150, 150, 150), 1, cv2.LINE_AA)
            if len(catch_pts) > 1:
                pts_catch = np.array(catch_pts, dtype=np.int32)
                cv2.polylines(annotated, [pts_catch], True, ws_color, 2, cv2.LINE_AA)
            for pt_b, pt_c in pillars:
                cv2.line(annotated, pt_b, pt_c, (120, 120, 120), 1, cv2.LINE_AA)

        # Ball marker
        if ball_info is not None:
            cx, cy = ball_info["cx"], ball_info["cy"]
            cv2.drawMarker(annotated, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)
            if "bbox" in ball_info:
                xb, yb, wb, hb = ball_info["bbox"]
                cv2.rectangle(annotated, (xb, yb), (xb + wb, yb + hb), (0, 200, 255), 2)
            if "contour" in ball_info:
                cv2.drawContours(annotated, [ball_info["contour"]], -1, (0, 255, 0), 1)
            self.pixel_trail.append((cx, cy))
            # depth label near ball
            depth_m = ball_info.get("depth_m", 0.0)
            if depth_m > 0:
                cv2.putText(annotated, f"{depth_m:.2f}m", (cx + 12, cy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

        # Trail
        if len(self.pixel_trail) > 1:
            trail_pts = list(self.pixel_trail)
            n = len(trail_pts)
            for i in range(1, n):
                alpha = int(255 * (i / n))
                color = (alpha, 255 - alpha, 0)
                thickness = max(1, int(3 * (i / n)))
                cv2.line(annotated, trail_pts[i - 1], trail_pts[i], color, thickness)
            cv2.circle(annotated, trail_pts[-1], 5, (0, 255, 255), -1)

        # Projected parabolic curve
        if prediction is not None and projected_curve is not None and len(projected_curve) > 1:
            is_clamped = prediction.get("is_clamped", False)
            pts = np.array(projected_curve, dtype=np.int32)
            cv2.polylines(annotated, [pts], False, (40, 120, 255), 5, cv2.LINE_AA)
            cv2.polylines(annotated, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)
            impact = tuple(pts[-1])
            lnd_col = (0, 60, 255) if is_clamped else (0, 255, 100)
            cv2.circle(annotated, impact, 14, lnd_col, 2, cv2.LINE_AA)
            cv2.circle(annotated, impact, 4, lnd_col, -1, cv2.LINE_AA)
            cv2.drawMarker(annotated, impact, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 20, 2, cv2.LINE_AA)
            px_cm, py_cm = prediction["x"] * 100, prediction["y"] * 100
            lbl = f"({px_cm:+.0f},{py_cm:+.0f})cm"
            lx = min(impact[0] + 10, w - 140)
            ly = max(impact[1] - 10, 14)
            cv2.putText(annotated, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(annotated, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, lnd_col, 1, cv2.LINE_AA)

        # Prediction text overlay on RGB
        if prediction is not None:
            px, py = prediction["x"], prediction["y"]
            t_impact = prediction["t_land_from_now"]
            is_clamped = prediction.get("is_clamped", False)
            color = (0, 0, 255) if is_clamped else (255, 255, 0)
            cv2.putText(annotated, f"LANDING: X={px*100:.1f}cm Y={py*100:.1f}cm  t={t_impact:.2f}s",
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        return annotated

    # ──────────────────────────────────────────────────────
    # Q2: DEPTH MAP
    # ──────────────────────────────────────────────────────
    def _draw_depth_panel(self, depth_frame, depth_fg_mask=None):
        if depth_frame is None:
            panel = np.full((self.cam_h, self.cam_w, 3), self.C_BG, dtype=np.uint8)
            cv2.putText(panel, "No Depth Data", (self.cam_w // 2 - 80, self.cam_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.C_DIM, 1, cv2.LINE_AA)
            return panel
        depth_vis = np.clip(depth_frame, 400, 4000)
        depth_vis = ((depth_vis - 400) / (4000 - 400) * 255).astype(np.uint8)
        depth_vis = 255 - depth_vis
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

        # foreground mask tint
        if depth_fg_mask is not None:
            fg = depth_fg_mask
            if fg.shape[:2] != depth_color.shape[:2]:
                fg = cv2.resize(fg, (depth_color.shape[1], depth_color.shape[0]), interpolation=cv2.INTER_NEAREST)
            tint = np.zeros_like(depth_color)
            tint[fg > 0] = (0, 80, 0)
            cv2.addWeighted(depth_color, 1.0, tint, 0.3, 0, depth_color)

        # Depth scale bar
        bar_x = self.cam_w - 30
        bar_y0, bar_y1 = 30, self.cam_h - 30
        bar_h = bar_y1 - bar_y0
        for i in range(bar_h):
            v = int(255 * (1.0 - i / bar_h))
            c = cv2.applyColorMap(np.array([[v]], dtype=np.uint8), cv2.COLORMAP_JET)[0][0]
            cv2.line(depth_color, (bar_x, bar_y0 + i), (bar_x + 16, bar_y0 + i), c.tolist(), 1)
        cv2.putText(depth_color, "0.4m", (bar_x - 8, bar_y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(depth_color, "4.0m", (bar_x - 8, bar_y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.C_WHITE, 1, cv2.LINE_AA)

        return depth_color

    # ──────────────────────────────────────────────────────
    # Q3: BALL DETECTION VIEW
    # ──────────────────────────────────────────────────────
    def _draw_detection_panel(self, frame_bgr, hsv_mask, ball_info):
        h, w = frame_bgr.shape[:2]
        panel = (frame_bgr * 0.5).astype(np.uint8)

        if hsv_mask is not None and hsv_mask.shape[:2] == (h, w) and np.any(hsv_mask > 0):
            # Tint red regions
            tint = np.zeros_like(panel)
            tint[hsv_mask > 0] = (0, 60, 220)
            cv2.addWeighted(panel, 1.0, tint, 0.5, 0, panel)
            # Show original color in detected regions
            panel[hsv_mask > 0] = cv2.addWeighted(
                frame_bgr[hsv_mask > 0].reshape(-1, 1, 3), 0.7,
                panel[hsv_mask > 0].reshape(-1, 1, 3), 0.3, 0
            ).reshape(-1, 3)

        if ball_info is not None:
            cx, cy = ball_info["cx"], ball_info["cy"]
            if "contour" in ball_info:
                cv2.drawContours(panel, [ball_info["contour"]], -1, (0, 255, 80), 2, cv2.LINE_AA)
            if "bbox" in ball_info:
                xb, yb, wb, hb = ball_info["bbox"]
                cv2.rectangle(panel, (xb, yb), (xb + wb, yb + hb), (255, 200, 0), 2)
            cv2.drawMarker(panel, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
            # Info label
            area = ball_info.get("area", 0)
            depth = ball_info.get("depth_m", 0.0)
            info = f"Area:{area} Depth:{depth:.2f}m"
            cv2.putText(panel, info, (cx + 14, cy + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, "No ball detected", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.C_DIM, 1, cv2.LINE_AA)

        return panel

    # ──────────────────────────────────────────────────────
    # Q4: TRAJECTORY FIT PLOT
    # ──────────────────────────────────────────────────────
    _FP_BG   = (18, 18, 32)
    _FP_GRID = (40, 40, 55)

    def _draw_trajectory_panel(self, trajectory, prediction):
        W, H = self.cam_w, self.cam_h  # 640, 360
        canvas = np.full((H, W, 3), self._FP_BG, dtype=np.uint8)

        # Plot margins and coordinates
        # Subplot 1 (Top View X-Y)
        x_l1, x_r1 = 70, 250
        y_t, y_b = 45, 315

        # Subplot 2 (Side View X-Z)
        x_l2, x_r2 = 390, 570
        y_t2, y_b2 = 78, 281

        def to_px_xy(x, y):
            px = x_l1 + int((x - (-0.8)) / 1.6 * (x_r1 - x_l1))
            py = y_b - int((y - (-0.2)) / 2.4 * (y_b - y_t))
            return np.clip(px, x_l1 - 5, x_r1 + 5), np.clip(py, y_t - 5, y_b + 5)

        def to_px_xz(x, z):
            px = x_l2 + int((x - (-0.8)) / 1.6 * (x_r2 - x_l2))
            py = y_b2 - int((z - (-0.2)) / 1.8 * (y_b2 - y_t2))
            return np.clip(px, x_l2 - 5, x_r2 + 5), np.clip(py, y_t2 - 5, y_b2 + 5)

        # Draw grid and background for Subplot 1 (X-Y)
        cv2.rectangle(canvas, (x_l1, y_t), (x_r1, y_b), self._FP_GRID, 1)
        for gx in [-0.5, 0.0, 0.5]:
            px, _ = to_px_xy(gx, 0)
            cv2.line(canvas, (px, y_t), (px, y_b), self._FP_GRID, 1)
            cv2.putText(canvas, f"{gx:+.1f}", (px - 15, y_b + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (130, 130, 130), 1)
        for gy in [0.0, 0.5, 1.0, 1.5, 2.0]:
            _, py = to_px_xy(0, gy)
            cv2.line(canvas, (x_l1, py), (x_r1, py), self._FP_GRID, 1)
            cv2.putText(canvas, f"{gy:.1f}", (x_l1 - 25, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (130, 130, 130), 1)

        # Draw workspace circle in Subplot 1 (X-Y)
        ws_r = 0.5
        if prediction is not None:
            ws_r = prediction.get("workspace_radius_m", 0.5)
        theta = np.linspace(0, 2 * np.pi, 50)
        ws_pts = [to_px_xy(ws_r * np.cos(t), ws_r * np.sin(t)) for t in theta]
        cv2.polylines(canvas, [np.array(ws_pts, dtype=np.int32)], True, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Workspace", (to_px_xy(0, ws_r)[0] - 25, to_px_xy(0, ws_r)[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (80, 80, 80), 1, cv2.LINE_AA)

        # Draw grid and background for Subplot 2 (X-Z)
        cv2.rectangle(canvas, (x_l2, y_t2), (x_r2, y_b2), self._FP_GRID, 1)
        for gx in [-0.5, 0.0, 0.5]:
            px, _ = to_px_xz(gx, 0)
            cv2.line(canvas, (px, y_t2), (px, y_b2), self._FP_GRID, 1)
            cv2.putText(canvas, f"{gx:+.1f}", (px - 15, y_b2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (130, 130, 130), 1)
        for gz in [0.0, 0.5, 1.0, 1.5]:
            _, py = to_px_xz(0, gz)
            cv2.line(canvas, (x_l2, py), (x_r2, py), self._FP_GRID, 1)
            cv2.putText(canvas, f"{gz:.1f}", (x_l2 - 25, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (130, 130, 130), 1)

        # Draw floor line Z=0 in Subplot 2
        _, py_floor = to_px_xz(0, 0)
        cv2.line(canvas, (x_l2, py_floor), (x_r2, py_floor), (100, 100, 100), 1)

        # Draw catch plane line
        z_catch = 0.25
        if prediction is not None:
            z_catch = prediction.get("z_catch", 0.25)
        _, py_catch = to_px_xz(0, z_catch)
        cv2.line(canvas, (x_l2, py_catch), (x_r2, py_catch), (200, 80, 200), 1)
        cv2.putText(canvas, f"Catch Z={z_catch:.2f}m", (x_l2 + 4, py_catch - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 80, 200), 1, cv2.LINE_AA)

        # Axis and Title Labels
        cv2.putText(canvas, "Top View (X-Y)", (x_l1, y_t - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Side View (X-Z)", (x_l2, y_t2 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Y (m)", (x_l1 - 40, y_t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)
        cv2.putText(canvas, "Z (m)", (x_l2 - 40, y_t2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)
        cv2.putText(canvas, "X (m)", (x_r1 + 5, y_b + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)
        cv2.putText(canvas, "X (m)", (x_r2 + 5, y_b2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)

        # Plot trajectory points
        if trajectory is not None and len(trajectory) > 0:
            pts = np.array(trajectory)
            xs_m, ys_m, zs_m = pts[:, 0], pts[:, 1], pts[:, 2]
            for x, y, z in zip(xs_m, ys_m, zs_m):
                # Subplot 1 (X-Y)
                px, py = to_px_xy(x, y)
                cv2.circle(canvas, (px, py), 3, (160, 160, 160), -1, cv2.LINE_AA)
                # Subplot 2 (X-Z)
                px2, py2 = to_px_xz(x, z)
                cv2.circle(canvas, (px2, py2), 3, (160, 160, 160), -1, cv2.LINE_AA)

            # Draw latest point highlight
            px, py = to_px_xy(xs_m[-1], ys_m[-1])
            cv2.circle(canvas, (px, py), 5, (255, 80, 80), -1, cv2.LINE_AA)
            px2, py2 = to_px_xz(xs_m[-1], zs_m[-1])
            cv2.circle(canvas, (px2, py2), 5, (255, 80, 80), -1, cv2.LINE_AA)

        # Plot prediction curves and landing targets
        if prediction is not None:
            coeff_x = np.array(prediction.get("coeff_x"))
            coeff_y = np.array(prediction.get("coeff_y"))
            coeff_z = np.array(prediction.get("coeff_z"))
            t_latest = prediction.get("t_latest", 0.0)
            t_land = prediction.get("t_land", t_latest + 0.5)

            if t_land > t_latest:
                t_dense = np.linspace(t_latest, t_land, 50)
                fit_xs = np.polyval(coeff_x, t_dense)
                fit_ys = np.polyval(coeff_y, t_dense)
                fit_zs = np.polyval(coeff_z, t_dense)

                # Convert to pixel lists
                pts_xy = [to_px_xy(x, y) for x, y in zip(fit_xs, fit_ys)]
                pts_xz = [to_px_xz(x, z) for x, z in zip(fit_xs, fit_zs)]

                # Draw curves
                for k in range(1, len(pts_xy)):
                    cv2.line(canvas, pts_xy[k - 1], pts_xy[k], (0, 220, 255), 2, cv2.LINE_AA)
                    cv2.line(canvas, pts_xz[k - 1], pts_xz[k], (200, 80, 230), 2, cv2.LINE_AA)

                # Draw landing points
                lnd_x, lnd_y, lnd_z = fit_xs[-1], fit_ys[-1], fit_zs[-1]
                px_xy, py_xy = to_px_xy(lnd_x, lnd_y)
                px_xz, py_xz = to_px_xz(lnd_x, lnd_z)

                is_clamped = prediction.get("is_clamped", False)
                lnd_col = (0, 0, 255) if is_clamped else (0, 255, 80)

                cv2.drawMarker(canvas, (px_xy, py_xy), lnd_col, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
                cv2.drawMarker(canvas, (px_xz, py_xz), lnd_col, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)

                lbl = f"Target: ({lnd_x*100:+.0f},{lnd_y*100:+.0f})cm"
                cv2.putText(canvas, lbl, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, lnd_col, 1, cv2.LINE_AA)

        return canvas

    # ──────────────────────────────────────────────────────
    # STATUS BAR (bottom)
    # ──────────────────────────────────────────────────────
    def _draw_status_bar(self, dash, ball_info, prediction, release_detected,
                         is_calibrated, warmup_ok, has_sent_this_cycle,
                         bg_depth, freeze_x, freeze_y):
        y0 = self.DASH_H - self.STATUS_H
        bar = dash[y0:self.DASH_H, :]
        bar[:] = (22, 20, 16)
        cv2.line(dash, (0, y0), (self.DASH_W, y0), (50, 50, 60), 1)

        # Determine current state
        if not is_calibrated:
            state = "CALIBRATING"
        elif has_sent_this_cycle:
            state = "SENT"
        elif prediction is not None:
            state = "PREDICTING"
        elif release_detected:
            state = "RELEASED"
        elif ball_info is not None:
            state = "TRACKING"
        else:
            state = "WAITING"

        state_col = self._STATE_COLORS.get(state, self.C_DIM)
        # State indicator dot + text
        cv2.circle(dash, (16, y0 + self.STATUS_H // 2), 6, state_col, -1, cv2.LINE_AA)
        cv2.putText(dash, state, (28, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, state_col, 1, cv2.LINE_AA)

        # Ball info
        x_offset = 180
        if ball_info is not None:
            cx, cy = ball_info["cx"], ball_info["cy"]
            depth = ball_info.get("depth_m", 0.0)
            cv2.putText(dash, f"Ball: ({cx},{cy}) {depth:.2f}m", (x_offset, y0 + 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.C_WHITE, 1, cv2.LINE_AA)
            x_offset += 230

        # Prediction info
        if prediction is not None:
            px_cm = prediction["x"] * 100.0
            py_cm = prediction["y"] * 100.0
            t_rem = prediction["t_land_from_now"]
            is_clamped = prediction.get("is_clamped", False)
            pred_col = self.C_RED if is_clamped else self.C_GREEN
            cv2.putText(dash, f"Pred: X={px_cm:+.1f}cm Y={py_cm:+.1f}cm t={t_rem:.2f}s",
                        (x_offset, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.4, pred_col, 1, cv2.LINE_AA)
            x_offset += 340
            if is_clamped:
                cv2.putText(dash, "CLAMPED", (x_offset, y0 + 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.C_RED, 1, cv2.LINE_AA)
                x_offset += 90

        # Freeze indicators
        if freeze_x or freeze_y:
            lock_parts = (["X=0"] if freeze_x else []) + (["Y=0"] if freeze_y else [])
            cv2.putText(dash, "LOCK: " + " ".join(lock_parts), (x_offset, y0 + 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.C_ORANGE, 1, cv2.LINE_AA)

        # Keyboard hints on the right
        cv2.putText(dash, "[z]cal [b]bg [c]hsv [x/y]lock [q]quit",
                    (self.DASH_W - 320, y0 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (80, 80, 90), 1, cv2.LINE_AA)

    # ──────────────────────────────────────────────────────
    # OVERLAYS
    # ──────────────────────────────────────────────────────
    def _draw_calibration_overlay(self, dash):
        """Draw calibration mode banner on the dashboard."""
        y_center = self.DASH_H // 2
        # Semi-transparent overlay band
        oy0 = max(0, y_center - 50)
        oy1 = min(self.DASH_H, y_center + 50)
        overlay = dash[oy0:oy1, :].copy()
        cv2.rectangle(overlay, (0, 0), (self.DASH_W, oy1 - oy0), (0, 0, 40), -1)
        cv2.addWeighted(overlay, 0.6, dash[oy0:oy1, :], 0.4, 0, dash[oy0:oy1, :])
        cv2.putText(dash, "CALIBRATION MODE", (self.DASH_W // 2 - 180, y_center - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(dash, "Place ball at Robot Center (0,0) and press [z] to SET ZERO",
                    (self.DASH_W // 2 - 270, y_center + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    def _draw_bg_depth_indicator(self, dash, bg_depth):
        """Draw BG depth capture progress/status on the dashboard."""
        x0, y0 = 8, self._q_y0 + self.QUAD_H - 22
        if bg_depth.is_capturing:
            pct = int(bg_depth.progress * 100)
            cv2.rectangle(dash, (x0, y0), (x0 + 160, y0 + 10), (60, 60, 60), -1)
            cv2.rectangle(dash, (x0, y0), (x0 + int(160 * bg_depth.progress), y0 + 10), (0, 220, 255), -1)
            cv2.putText(dash, f"BG capture {pct}%", (x0, y0 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA)
        elif bg_depth.is_ready:
            cv2.putText(dash, "BG: READY", (x0, y0 + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, self.C_GREEN, 1, cv2.LINE_AA)

    # ──────────────────────────────────────────────────────
    # HELPER
    # ──────────────────────────────────────────────────────
    @staticmethod
    def _label(img, text, x, y, scale, color):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    # ── Backward-compatible methods (kept for ClipRecorder) ──

    def draw_all(self, frame_bgr, ball_info, trajectory, prediction, robot_pos, robot_corners, fps, profiler_data, comms_error, release_detected, projected_curve=None, projected_workspace=None):
        """Legacy method — still used by ClipRecorder. Draws annotated RGB only."""
        return self._draw_annotated_rgb(frame_bgr, ball_info, trajectory, prediction,
                                        release_detected, projected_curve, projected_workspace)

    def colorize_depth(self, depth_frame, motion_mask=None):
        return self._draw_depth_panel(depth_frame, motion_mask)

    def show_frames(self, rgb_annotated, depth_colorized):
        pass  # no-op — dashboard handles display

    def show_hsv_mask_window(self, frame_bgr, hsv_mask, motion_mask=None, ball_info=None):
        pass  # no-op — detection panel is in dashboard

    def show_fit_plot_window(self, trajectory, prediction):
        pass  # no-op — trajectory panel is in dashboard

    def draw_fit_plot(self, trajectory, prediction):
        return self._draw_trajectory_panel(trajectory, prediction)

    def reset_trail(self): self.pixel_trail.clear()

# =============================================================================
# 7. MAIN PIPELINE LOGIC (from vision_pipeline.py)
# =============================================================================

def load_config(config_path="config.yaml"):
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def create_camera_pipeline(config):
    pipeline = dai.Pipeline()
    camera_cfg = config.get("camera", {})
    width, height = camera_cfg.get("resolution_w", 640), camera_cfg.get("resolution_h", 360)
    fps, preset_str = camera_cfg.get("fps", 30), camera_cfg.get("preset_mode", "DEFAULT")

    _PM = dai.node.StereoDepth.PresetMode
    preset_mode = getattr(_PM, preset_str.upper(), _PM.DEFAULT)

    cam_rgb = pipeline.create(dai.node.Camera)
    cam_rgb.build(dai.CameraBoardSocket.CAM_A)
    rgb_out = cam_rgb.requestOutput((width, height), type=dai.ImgFrame.Type.BGR888i, fps=fps)

    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.build(autoCreateCameras=True, presetMode=preset_mode)
    stereo.setExtendedDisparity(camera_cfg.get("extended_disparity", False))
    stereo.setLeftRightCheck(camera_cfg.get("left_right_check", True))
    use_subpixel = camera_cfg.get("subpixel", False)
    stereo.setSubpixel(use_subpixel)

    median_kernel = camera_cfg.get("median_filter", 7)
    if use_subpixel and median_kernel != 0: median_kernel = 0
    median_map = {0: dai.MedianFilter.MEDIAN_OFF, 3: dai.MedianFilter.KERNEL_3x3, 5: dai.MedianFilter.KERNEL_5x5, 7: dai.MedianFilter.KERNEL_7x7}
    stereo.initialConfig.setMedianFilter(median_map.get(median_kernel, dai.MedianFilter.KERNEL_7x7))
    
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(width - (width % 16), height)

    try:
        stereo_config = stereo.initialConfig.get()
        stereo_config.postProcessing.spatialFilter.enable = camera_cfg.get("vpu_spatial_filter", True)
        stereo_config.postProcessing.spatialFilter.holeFillingRadius = 2
        stereo_config.postProcessing.spatialFilter.numIterations = 1
        stereo_config.postProcessing.temporalFilter.enable = camera_cfg.get("vpu_temporal_filter", True)
        stereo_config.postProcessing.thresholdFilter.minRange = camera_cfg.get("depth_min_mm", 200)
        stereo_config.postProcessing.thresholdFilter.maxRange = camera_cfg.get("depth_max_mm", 6000)
        stereo.initialConfig.set(stereo_config)
    except Exception: pass

    q_rgb = rgb_out.createOutputQueue(maxSize=4, blocking=False)
    q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)
    return pipeline, q_rgb, q_depth

def wait_for_device(timeout_s=30):
    """Wait for an OAK-D device to become available."""
    print(f"[Camera] Waiting for OAK-D device (timeout {timeout_s}s)...")
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        devices = dai.Device.getAllAvailableDevices()
        if len(devices) > 0:
            print(f"[Camera] Found device: {devices[0].name} ({devices[0].state.name})")
            time.sleep(1.0)  # give USB time to stabilize
            return True
        time.sleep(0.5)
    return False

def connect_camera(config, max_retries=5, retry_delay=2.0):
    """Connect to OAK-D camera with retries. Returns (pipeline, device, q_rgb, q_depth) or raises."""
    for attempt in range(max_retries):
        pipeline, device = None, None
        try:
            if not wait_for_device(timeout_s=15):
                print(f"[Camera] No device found (attempt {attempt+1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                continue
            pipeline, q_rgb, q_depth = create_camera_pipeline(config)
            pipeline.start()
            device = pipeline.getDefaultDevice()
            usb_speed = device.getUsbSpeed()
            print(f"[Camera] ✅ Connected successfully. USB Speed: {usb_speed.name}")
            if usb_speed in (dai.UsbSpeed.HIGH, dai.UsbSpeed.FULL, dai.UsbSpeed.LOW):
                print(f"[Camera] ⚠️ WARNING: Device is connected via USB 2.0 ({usb_speed.name}). "
                      "Streaming raw uncompressed BGR and depth maps over USB 2.0 will exceed bandwidth limits and cause disconnections/crashes. "
                      "Please use a USB 3.0 cable and a blue USB 3.0 port.")
            return pipeline, device, q_rgb, q_depth
        except Exception as e:
            print(f"[Camera] Connection attempt {attempt+1}/{max_retries} failed: {e}")
            if device is not None:
                try: device.close()
                except Exception: pass
            if pipeline is not None:
                try: pipeline.stop()
                except Exception: pass
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
    raise RuntimeError("Camera connection failed after all retries")

def get_synced_frames(q_rgb, q_depth):
    last_rgb = None
    while True:
        f = q_rgb.tryGet()
        if f is None: break
        last_rgb = f
    last_depth = None
    while True:
        f = q_depth.tryGet()
        if f is None: break
        last_depth = f

    if last_rgb is None:
        deadline = time.perf_counter() + 0.5
        while last_rgb is None and time.perf_counter() < deadline:
            last_rgb = q_rgb.tryGet()
            if last_rgb is None: time.sleep(0.002)
        if last_rgb is None: return None, None

    if last_depth is None:
        deadline = time.perf_counter() + 0.5
        while last_depth is None and time.perf_counter() < deadline:
            last_depth = q_depth.tryGet()
            if last_depth is None: time.sleep(0.002)
        if last_depth is None: return None, None

    for _ in range(10):
        seq_rgb, seq_depth = last_rgb.getSequenceNum(), last_depth.getSequenceNum()
        if seq_rgb == seq_depth: return last_rgb, last_depth
        elif seq_rgb < seq_depth:
            next_rgb = q_rgb.tryGet()
            if next_rgb is None: return last_rgb, last_depth
            last_rgb = next_rgb
        else:
            next_depth = q_depth.tryGet()
            if next_depth is None: return last_rgb, last_depth
            last_depth = next_depth
    return last_rgb, last_depth

def project_parabolic_curve(prediction, pos_zero, R_ext, T_ext, camera_matrix):
    if prediction is None: return None
    coeff_x = np.array(prediction.get("coeff_x"))
    coeff_y = np.array(prediction.get("coeff_y"))
    coeff_z = np.array(prediction.get("coeff_z"))
    t_latest, t_land = prediction.get("t_latest", 0.0), prediction.get("t_land", 0.0)
    if t_land <= t_latest: return None
    t_steps = np.linspace(t_latest, t_land, 50)
    fx, fy, cx0, cy0 = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
    R_inv = R_ext.T
    cal_x, cal_y = float(prediction.get("cal_x_scale", 1.0)), float(prediction.get("cal_y_scale", 1.0))
    curve_pixels = []
    for t in t_steps:
        x_rel = float(np.polyval(coeff_x, t)) * cal_x
        y_rel = float(np.polyval(coeff_y, t)) * cal_y
        z_rel = float(np.polyval(coeff_z, t))
        pos_w = np.array([x_rel + pos_zero[0], y_rel + pos_zero[1], z_rel + pos_zero[2]])
        pos_c = R_inv @ (pos_w.reshape(3, 1) - T_ext)
        xc, yc, zc = pos_c.flatten()
        if zc > 0.05:
            u = int(xc * fx / zc + cx0)
            v = int(yc * fy / zc + cy0)
            if -200 <= u <= 1500 and -200 <= v <= 1200:
                curve_pixels.append((u, v))
    return curve_pixels

def project_workspace_boundary(pos_zero, z_catch, workspace_radius, R_ext, T_ext, camera_matrix):
    theta = np.linspace(0, 2 * np.pi, 60)
    R_inv = R_ext.T
    fx, fy, cx0, cy0 = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
    def project_point(x_norm, y_norm, z_norm):
        x_world, y_world, z_world = x_norm + pos_zero[0], y_norm + pos_zero[1], z_norm + pos_zero[2]
        pos_w = np.array([x_world, y_world, z_world])
        pos_c = R_inv @ (pos_w.reshape(3, 1) - T_ext)
        xc, yc, zc = pos_c.flatten()
        if zc > 0.1:
            u, v = int(xc * fx / zc + cx0), int(yc * fy / zc + cy0)
            if -500 <= u <= 2000 and -500 <= v <= 2000: return (u, v)
        return None
    base_pixels = [project_point(workspace_radius * np.cos(t), workspace_radius * np.sin(t), 0.0) for t in theta if project_point(workspace_radius * np.cos(t), workspace_radius * np.sin(t), 0.0) is not None]
    catch_pixels = [project_point(workspace_radius * np.cos(t), workspace_radius * np.sin(t), z_catch) for t in theta if project_point(workspace_radius * np.cos(t), workspace_radius * np.sin(t), z_catch) is not None]
    pillars = []
    for angle in [0.0, np.pi/2, np.pi, 3*np.pi/2]:
        pt_base = project_point(workspace_radius * np.cos(angle), workspace_radius * np.sin(angle), 0.0)
        pt_catch = project_point(workspace_radius * np.cos(angle), workspace_radius * np.sin(angle), z_catch)
        if pt_base is not None and pt_catch is not None: pillars.append((pt_base, pt_catch))
    return {"base": base_pixels, "catch": catch_pixels, "pillars": pillars}

def init_components(config):
    """Instantiate all pipeline components. Returns a dict of components."""
    ball_detector = BallDetector(config)
    median_filter = MedianFilter3D(window_size=config.get("filter", {}).get("window_size", MEDIAN_FILTER_WINDOW))
    rel_cfg = config.get("release", {})
    vel_t = rel_cfg.get("vel_threshold", 1.2)
    disp_t = rel_cfg.get("displacement_threshold_m", 0.10)
    release_detector = ReleaseDetector(vel_threshold=vel_t, displacement_threshold=disp_t, skin_cfg=rel_cfg)
    predictor = ProjectilePredictor(config)
    robot_tracker = RobotTracker(config)

    comms = RobotComms(config)
    comms.start()

    profiler = LatencyProfiler()
    visualizer = DebugVisualizer(config)

    logger = DataLogger()
    logger.start()

    recorder = ClipRecorder(config)
    bg_depth = DepthBackground(config)
    hsv_cal = HSVCalibrator(config)

    return {
        "ball_detector": ball_detector,
        "median_filter": median_filter,
        "release_detector": release_detector,
        "predictor": predictor,
        "robot_tracker": robot_tracker,
        "comms": comms,
        "profiler": profiler,
        "visualizer": visualizer,
        "logger": logger,
        "recorder": recorder,
        "bg_depth": bg_depth,
        "hsv_cal": hsv_cal,
    }


def init_state(config):
    """Build the mutable loop-state dict carried across frames."""
    ext_cfg = config.get("extrinsics", {})
    R_ext = np.array(ext_cfg.get("R", [[1,0,0],[0,1,0],[0,0,1]]), dtype=np.float32)
    T_ext = np.array(ext_cfg.get("T", [0,0,0]), dtype=np.float32).reshape(3, 1)

    plot_cfg = config.get("communication", {})
    plot_udp_port = plot_cfg.get("plot_udp_port", 5006)
    plot_sock = stdlib_socket.socket(stdlib_socket.AF_INET, stdlib_socket.SOCK_DGRAM)

    tracker_cfg = config.get("robot_tracker", {})
    robot_offset_x_cm = float(tracker_cfg.get("offset_x_cm", 0.0))
    robot_offset_y_cm = float(tracker_cfg.get("offset_y_cm", 0.0))

    cal_cfg = config.get("calibration", {})
    cal_x_scale = float(cal_cfg.get("x_scale", 1.0))
    cal_y_off = float(cal_cfg.get("y_offset_m", 0.0))
    cal_y_scale = float(cal_cfg.get("y_scale", 1.0))
    cal_y_z_coup = float(cal_cfg.get("y_z_coupling", 0.0))
    cal_z_off = float(cal_cfg.get("z_offset_m", 0.0))
    cal_z_scale = float(cal_cfg.get("z_scale", 1.0))

    sys_cfg = config.get("system", {})

    return {
        "R_ext": R_ext, "T_ext": T_ext,
        "plot_sock": plot_sock, "plot_udp_port": plot_udp_port,
        "robot_offset_x_cm": robot_offset_x_cm, "robot_offset_y_cm": robot_offset_y_cm,
        "cal_x_scale": cal_x_scale, "cal_y_off": cal_y_off, "cal_y_scale": cal_y_scale,
        "cal_y_z_coup": cal_y_z_coup, "cal_z_off": cal_z_off, "cal_z_scale": cal_z_scale,
        "fps_last_time": time.perf_counter(),
        "fps_counter": 0, "fps": 0.0, "missing_frames": 0,
        "max_missing_frames": sys_cfg.get("max_missing_frames", 15),
        "is_calibrated": False, "calibration_time": 0, "warmup_notified": False,
        "pos_zero": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "robot_pos_zero": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "latest_raw_pos": None, "latest_pos_camera": None, "pos_camera_filtered": None,
        "last_seen_time": None,
        "release_time": None, "has_sent_this_cycle": False,
        "prediction_history": [],
        "consecutive_missing": 0,
        "first_pred_ms": None, "stable_pred_ms": None,
        "freeze_x": False, "freeze_y": False,
        "depth_fg_mask": None,
        "last_valid_depth_mm": 0, "depth_fallback_count": 0, "frame_counter": 0,
        "latest_mask": None, "latest_color_depth": None, "cached_workspace": None,
        "latest_robot_pos": None, "robot_pos": None,
        "headless_config": config.get("system", {}).get("headless", False),
        "headless": False,
    }


def build_pipeline(config, max_retries, camera_retry_delay):
    """Connect to the OAK-D camera. Returns (pipeline, device, q_rgb, q_depth)."""
    return connect_camera(config, max_retries, camera_retry_delay)


def process_frame(frame_rgb, frame_depth, current_time, components, state, config, camera_matrix, dist_coeffs, cfg_path):
    """
    Process one synced RGB+depth frame end-to-end: detection, depth lookup,
    release/prediction, transmission, logging, and visualization.

    Mutates `state` in place. Returns the key code pressed (255 if none).
    """
    ball_detector     = components["ball_detector"]
    median_filter     = components["median_filter"]
    release_detector  = components["release_detector"]
    predictor         = components["predictor"]
    comms             = components["comms"]
    profiler          = components["profiler"]
    visualizer        = components["visualizer"]
    logger            = components["logger"]
    recorder          = components["recorder"]
    bg_depth          = components["bg_depth"]
    hsv_cal           = components["hsv_cal"]

    PRED_STABLE_N, PRED_STABLE_CM, PRED_DEADLINE_S = 3, 3.0, 0.30
    LOSS_SEND_TRIGGER = 3

    R_ext, T_ext = state["R_ext"], state["T_ext"]
    plot_sock, plot_udp_port = state["plot_sock"], state["plot_udp_port"]
    cal_x_scale = state["cal_x_scale"]
    cal_y_off, cal_y_scale, cal_y_z_coup = state["cal_y_off"], state["cal_y_scale"], state["cal_y_z_coup"]
    cal_z_off, cal_z_scale = state["cal_z_off"], state["cal_z_scale"]

    profiler.start_frame()
    profiler.start_stage("Frame Capture")
    profiler.end_stage("Frame Capture")

    warmup_ok = False
    if state["is_calibrated"]:
        warmup_ok = (time.time() - state["calibration_time"]) >= 10.0
        if warmup_ok and not state["warmup_notified"]:
            state["warmup_notified"] = True
            comms.send_camera_ready()
            comms.pending_request_pos = False

    if bg_depth.is_capturing: bg_depth.feed(frame_depth)
    if bg_depth.is_ready and frame_depth is not None:
        h_rgb, w_rgb = frame_rgb.shape[0], frame_rgb.shape[1]
        state["depth_fg_mask"] = bg_depth.foreground_mask(frame_depth, (h_rgb, w_rgb))
    else:
        state["depth_fg_mask"] = None
    depth_fg_mask = state["depth_fg_mask"]

    if hsv_cal.is_sampling:
        if hsv_cal.feed(frame_rgb):
            hsv_cal.apply_to_detector(ball_detector)
            hsv_cal.save_to_config(cfg_path)

    profiler.start_stage("HSV Segmentation & Blob")
    ball_detector._post_release = release_detector.released
    if (not state["is_calibrated"]) or (state["is_calibrated"] and warmup_ok):
        mask = ball_detector.detect_red_ball(frame_rgb, use_motion=state["is_calibrated"], depth_fg_mask=depth_fg_mask)
        ball_info = ball_detector.find_ball_centroid(mask)
        state["latest_mask"] = mask
    else:
        ball_info = None
    profiler.end_stage("HSV Segmentation & Blob")

    prediction = pos_world = raw_pos_world = None
    x_cm = y_cm = z_cm = None
    pos_camera_filtered = state["pos_camera_filtered"]

    if ball_info is not None:
        state["missing_frames"] = 0
        state["consecutive_missing"] = 0
        cx, cy = ball_info["cx"], ball_info["cy"]
        profiler.start_stage("Depth Lookup & 3D Proj")
        z_mm = BallDetector.contour_depth_sample(frame_depth, ball_info["contour"], ball_info["bbox"])

        if z_mm > 0:
            fx = camera_matrix[0, 0]
            r_px = float(np.sqrt(ball_info["area"] / np.pi))
            z_mm += min(r_px * z_mm / fx, 80.0)
            if state["last_valid_depth_mm"] > 0:
                max_depth_jump = 400.0 if release_detector.released else 150.0
                if abs(z_mm - state["last_valid_depth_mm"]) > max_depth_jump:
                    z_mm = state["last_valid_depth_mm"]
            state["last_valid_depth_mm"] = z_mm
            state["depth_fallback_count"] = 0
        elif release_detector.released and state["last_valid_depth_mm"] > 0 and state["depth_fallback_count"] < 3:
            z_mm = state["last_valid_depth_mm"]
            state["depth_fallback_count"] += 1

        ball_info["depth_m"] = z_mm / 1000.0
        if z_mm > 0:
            pts_px = np.array([[[cx, cy]]], dtype=np.float32)
            undistorted_pts = cv2.undistortPoints(pts_px, camera_matrix, dist_coeffs, P=camera_matrix)
            ucx, ucy = undistorted_pts[0][0][0], undistorted_pts[0][0][1]
            z_m = z_mm / 1000.0
            fx, fy, cx0, cy0 = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
            x_c, y_c = (ucx - cx0) * z_m / fx, (ucy - cy0) * z_m / fy
            pos_camera = np.array([x_c, y_c, z_m])
            profiler.end_stage("Depth Lookup & 3D Proj")

            pos_zero = state["pos_zero"]
            raw_pos_world = (R_ext @ pos_camera.reshape(3, 1) + T_ext).flatten() - pos_zero
            profiler.start_stage("Median Filtering")
            pos_camera_filtered = median_filter.update(pos_camera)
            profiler.end_stage("Median Filtering")

            pos_world = (R_ext @ pos_camera_filtered.reshape(3, 1) + T_ext).flatten()
            state["latest_raw_pos"], state["latest_pos_camera"] = pos_world.copy(), pos_camera.copy()
            state["last_seen_time"] = current_time
            pos_world = pos_world - pos_zero

            pos_world[0] = pos_world[0] / cal_x_scale
            pos_world[1] = (pos_world[1] - cal_y_off - cal_y_z_coup * pos_world[2]) / cal_y_scale
            pos_world[2] = (pos_world[2] - cal_z_off) / cal_z_scale
            x_cm, y_cm, z_cm = pos_world[0] * 100.0, pos_world[1] * 100.0, pos_world[2] * 100.0

            profiler.start_stage("Release Detection")
            released = release_detector.update(pos_world, current_time, frame_bgr=frame_rgb, ball_info=ball_info, depth_fg_mask=depth_fg_mask)
            profiler.end_stage("Release Detection")

            if not state["is_calibrated"]: released = False
            if released:
                if state["release_time"] is None:
                    state["release_time"] = current_time
                    state["first_pred_ms"] = state["stable_pred_ms"] = None
                elapsed_since_release = current_time - state["release_time"]
                profiler.start_stage("Curve Fitting & Pred")
                predictor.add_point(pos_world, current_time)
                prediction = predictor.predict_landing()
                profiler.end_stage("Curve Fitting & Pred")

                if prediction is not None:
                    prediction["elapsed_since_release"] = elapsed_since_release
                    state["prediction_history"].append(prediction)
                    if state["first_pred_ms"] is None: state["first_pred_ms"] = elapsed_since_release * 1000.0

                    if not comms.robot_ready and comms.last_target_time > 0:
                        if (time.time() - comms.last_target_time) > 10.0: comms.robot_ready = True

                    if (state["is_calibrated"] and warmup_ok and not state["has_sent_this_cycle"] and comms.robot_ready):
                        px_cm, py_cm = prediction["x"] * 100.0, prediction["y"] * 100.0
                        should_send = False
                        prediction_history = state["prediction_history"]
                        if len(prediction_history) >= PRED_STABLE_N:
                            recent = prediction_history[-PRED_STABLE_N:]
                            std_x = float(np.std([p["x"] for p in recent])) * 100.0
                            std_y = float(np.std([p["y"] for p in recent])) * 100.0
                            if std_x <= PRED_STABLE_CM and std_y <= PRED_STABLE_CM:
                                px_cm = float(np.mean([p["x"] for p in recent])) * 100.0
                                py_cm = float(np.mean([p["y"] for p in recent])) * 100.0
                                should_send = True
                        if prediction["t_land_from_now"] <= PRED_DEADLINE_S: should_send = True
                        if should_send:
                            profiler.start_stage("Transmission")
                            tx_x = 0.0 if state["freeze_x"] else px_cm
                            tx_y = 0.0 if state["freeze_y"] else py_cm
                            comms.send_target(tx_x, tx_y)
                            state["has_sent_this_cycle"] = True
                            if state["stable_pred_ms"] is None: state["stable_pred_ms"] = elapsed_since_release * 1000.0
                            profiler.end_stage("Transmission")

            try:
                if prediction is not None:
                    pred_x_cm = prediction["x"] * 100.0
                    pred_y_cm = prediction["y"] * 100.0
                    pred_z_cm = prediction["z"] * 100.0
                    plot_msg = f"{x_cm:.1f},{y_cm:.1f},{z_cm:.1f},{pred_x_cm:.1f},{pred_y_cm:.1f},{pred_z_cm:.1f}"
                else:
                    plot_msg = f"{x_cm:.1f},{y_cm:.1f},{z_cm:.1f},None,None,None"
                plot_msg += ",None,None"
                plot_sock.sendto(plot_msg.encode(), ("127.0.0.1", plot_udp_port))
            except Exception: pass
        else:
            profiler.end_stage("Depth Lookup & 3D Proj")
    else:
        state["consecutive_missing"] += 1
        try:
            plot_sock.sendto(b"None,None,None,None,None,None,None,None", ("127.0.0.1", plot_udp_port))
        except Exception: pass

        # Coast on last prediction during short tracking gaps
        if (state["consecutive_missing"] >= 2 and len(state["prediction_history"]) > 0
                and state["latest_raw_pos"] is not None and state["last_seen_time"] is not None):
            dt = current_time - state["last_seen_time"]
            last_pred = state["prediction_history"][-1]
            last_vel = np.array([last_pred["vx"], last_pred["vy"], last_pred["vz"]])
            coast_pos = state["latest_raw_pos"] + last_vel * dt
            visualizer.coast_trail.append((float(coast_pos[0]), float(coast_pos[1]), float(coast_pos[2]), current_time))

    if (state["consecutive_missing"] >= LOSS_SEND_TRIGGER and state["release_time"] is not None and not state["has_sent_this_cycle"]
            and comms.robot_ready and state["is_calibrated"] and warmup_ok and len(state["prediction_history"]) > 0):
        recent = state["prediction_history"][-min(len(state["prediction_history"]), PRED_STABLE_N):]
        px_cm = float(np.mean([p["x"] for p in recent])) * 100.0
        py_cm = float(np.mean([p["y"] for p in recent])) * 100.0
        tx_x = 0.0 if state["freeze_x"] else px_cm
        tx_y = 0.0 if state["freeze_y"] else py_cm
        comms.send_target(tx_x, tx_y)
        state["has_sent_this_cycle"] = True
        print(f"[TX] ✅ BALL_POS sent (loss) -> X={px_cm:.1f} Y={py_cm:.1f}")

    if state["has_sent_this_cycle"] and comms.robot_ready:
        release_detector.reset()
        predictor.reset()
        median_filter.reset()
        visualizer.reset_trail()
        state["release_time"], state["has_sent_this_cycle"] = None, False
        state["prediction_history"].clear()
        state["missing_frames"] = state["consecutive_missing"] = 0
        prediction = state["first_pred_ms"] = state["stable_pred_ms"] = None
    else:
        state["missing_frames"] += 1

    if state["missing_frames"] > state["max_missing_frames"]:
        release_detector.reset()
        predictor.reset()
        median_filter.reset()
        visualizer.reset_trail()
        state["release_time"], state["has_sent_this_cycle"] = None, False
        state["prediction_history"].clear()
        state["consecutive_missing"] = 0
        state["last_valid_depth_mm"] = 0

    if comms.pending_request_pos and state["is_calibrated"] and warmup_ok:
        print(f"[RobotPos] → rx=+0.0cm ry=+0.0cm (forced)")
        comms.send_robot_pos(0.0, 0.0)

    if comms.pending_wait_camera:
        if state["is_calibrated"] and warmup_ok: comms.send_camera_ready()
        comms.pending_wait_camera = False

    state["fps_counter"] += 1
    if current_time - state["fps_last_time"] >= 1.0:
        state["fps"] = state["fps_counter"] / (current_time - state["fps_last_time"])
        state["fps_counter"] = 0
        state["fps_last_time"] = current_time

    profiler.end_frame()
    profiler.start_stage("GUI Visualizer")

    if not state["headless"]:
        projected_curve = None
        if prediction is not None and state["is_calibrated"]:
            projected_curve = project_parabolic_curve(prediction, state["pos_zero"], R_ext, T_ext, camera_matrix)
        projected_workspace = state["cached_workspace"]

        annotated_rgb = visualizer.render_dashboard(
            frame_rgb, frame_depth, ball_info, predictor.buffer,
            prediction, state["fps"], profiler.get_latest(), comms.last_error,
            release_detector.released, state["is_calibrated"], warmup_ok,
            state["has_sent_this_cycle"], bg_depth, hsv_cal,
            projected_curve=projected_curve,
            projected_workspace=projected_workspace,
            latest_mask=state["latest_mask"],
            freeze_x=state["freeze_x"], freeze_y=state["freeze_y"],
            depth_fg_mask=depth_fg_mask
        )

        if state["is_calibrated"]:
            recorder.feed_frame(
                annotated_rgb, (ball_info is not None), prediction, release_detector.released,
                (current_time - state["release_time"]) if state["release_time"] else 0.0,
                state["first_pred_ms"], state["stable_pred_ms"]
            )

    logger.log(current_time, state["is_calibrated"], raw_pos_world, pos_world, release_detector.released, prediction)
    if state["frame_counter"] % 90 == 0: logger.flush()
    profiler.end_stage("GUI Visualizer")

    if not state["headless"]:
        key = cv2.waitKey(1) & 0xFF
    else:
        if msvcrt.kbhit():
            key = ord(msvcrt.getch().lower())
        else:
            key = 255

    if key == ord('b'): bg_depth.start_capture()
    if key == ord('c'): hsv_cal.start()
    if key == ord('x'):
        state["freeze_x"] = not state["freeze_x"]
        print(f"[TestMode] X axis -> {'LOCKED' if state['freeze_x'] else 'FREE'} (Y={'LOCKED' if state['freeze_y'] else 'FREE'})")
    if key == ord('y'):
        state["freeze_y"] = not state["freeze_y"]
        print(f"[TestMode] Y axis -> {'LOCKED' if state['freeze_y'] else 'FREE'} (X={'LOCKED' if state['freeze_x'] else 'FREE'})")

    if key == ord('z'):
        if state["latest_raw_pos"] is not None:
            if pos_camera_filtered is not None:
                measured_height = float(pos_camera_filtered[1])
                T_ext[2, 0] = measured_height
                pos_world_calibrated = (R_ext @ pos_camera_filtered.reshape(3, 1) + T_ext).flatten()
                pos_zero = pos_world_calibrated.copy()
                try:
                    config_path = cfg_path
                    if not os.path.exists(config_path): config_path = "config.yaml"
                    with open(config_path, "r", encoding="utf-8") as f:
                        config_data = yaml.safe_load(f)
                    config_data["extrinsics"]["T"][2] = float(measured_height)
                    with open(config_path, "w", encoding="utf-8") as f:
                        yaml.safe_dump(config_data, f, default_flow_style=False)
                except Exception: pass
            else:
                if state["latest_pos_camera"] is not None:
                    measured_height = float(state["latest_pos_camera"][1])
                    T_ext[2, 0] = measured_height
                    pos_world_calibrated = (R_ext @ state["latest_pos_camera"].reshape(3, 1) + T_ext).flatten()
                    pos_zero = pos_world_calibrated.copy()
                else:
                    pos_zero = state["latest_raw_pos"].copy()

            state["pos_zero"] = pos_zero
            state["is_calibrated"], state["calibration_time"], state["warmup_notified"] = True, time.time(), False
            release_detector.reset()
            predictor.reset()
            median_filter.reset()
            visualizer.reset_trail()
            state["release_time"], state["has_sent_this_cycle"] = None, False
            state["prediction_history"].clear()
            state["consecutive_missing"] = 0
            state["cached_workspace"] = project_workspace_boundary(pos_zero, predictor.z_catch, predictor.workspace_radius_m, R_ext, T_ext, camera_matrix)

            if state["headless_config"] and not state["headless"]:
                state["headless"] = True
                cv2.destroyAllWindows()
                competition_mode()

    state["pos_camera_filtered"] = pos_camera_filtered
    return key


def run_loop(config, components, state, cam_ctx):
    """
    Main capture loop. Captures synced RGB+depth frames (with auto-reconnect)
    and calls process_frame() for each one. `cam_ctx` is a dict holding
    {"pipeline", "device", "q_rgb", "q_depth"} and is mutated in place so the
    caller can see the latest handles even if this loop exits via exception.
    """
    sys_cfg = config.get("system", {})
    max_retries = sys_cfg.get("camera_max_retries", 5)
    camera_retry_delay = sys_cfg.get("camera_retry_delay_s", 2.0)

    device = cam_ctx["device"]
    calib = device.readCalibration()
    w = config.get("camera", {}).get("resolution_w", 640)
    h = config.get("camera", {}).get("resolution_h", 360)
    camera_matrix = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, w, h))
    dist_coeffs = np.array(calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_A))

    cfg_path = os.path.join(os.path.dirname(__file__), "config.yaml")

    disable_gc()
    _consecutive_frame_errors = 0
    _MAX_FRAME_ERRORS = 10  # trigger reconnect after this many consecutive failures

    while True:
        state["frame_counter"] += 1
        if state["frame_counter"] % 300 == 0: gc.collect()

        # === Robust frame capture with auto-reconnect ===
        try:
            q_rgb, q_depth = cam_ctx["q_rgb"], cam_ctx["q_depth"]
            if q_rgb is None or q_depth is None:
                raise RuntimeError("Queues are not initialized")
            in_rgb, in_depth = get_synced_frames(q_rgb, q_depth)
            if in_rgb is None or in_depth is None:
                raise RuntimeError("No frames received / sync timeout")
            frame_rgb, frame_depth = in_rgb.getCvFrame(), in_depth.getCvFrame()
            current_time = in_rgb.getTimestampDevice().total_seconds()
        except Exception as cam_err:
            _consecutive_frame_errors += 1
            print(f"[Camera] ⚠️ Frame error ({_consecutive_frame_errors}/{_MAX_FRAME_ERRORS}): {cam_err}")
            if _consecutive_frame_errors >= _MAX_FRAME_ERRORS:
                print("[Camera] 🔄 Too many errors — attempting reconnect...")
                try:
                    if cam_ctx["device"] is not None:
                        cam_ctx["device"].close()
                except Exception:
                    pass
                try:
                    if cam_ctx["pipeline"] is not None:
                        cam_ctx["pipeline"].stop()
                except Exception:
                    pass
                cam_ctx["device"] = None
                cam_ctx["pipeline"] = None
                cam_ctx["q_rgb"] = None
                cam_ctx["q_depth"] = None

                while True:
                    time.sleep(2.0)
                    try:
                        print("[Camera] 🔄 Attempting to connect...")
                        pipeline, device, q_rgb, q_depth = connect_camera(config, max_retries, camera_retry_delay)
                        cam_ctx["pipeline"], cam_ctx["device"], cam_ctx["q_rgb"], cam_ctx["q_depth"] = pipeline, device, q_rgb, q_depth
                        calib = device.readCalibration()
                        camera_matrix = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, w, h))
                        dist_coeffs = np.array(calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_A))
                        _consecutive_frame_errors = 0
                        print("[Camera] ✅ Reconnected successfully!")
                        break
                    except Exception as rec_err:
                        print(f"[Camera] ❌ Reconnect failed: {rec_err} — retrying in 5s...")
                        try:
                            if cam_ctx["device"] is not None:
                                cam_ctx["device"].close()
                        except Exception:
                            pass
                        try:
                            if cam_ctx["pipeline"] is not None:
                                cam_ctx["pipeline"].stop()
                        except Exception:
                            pass
                        cam_ctx["device"] = None
                        cam_ctx["pipeline"] = None
                        cam_ctx["q_rgb"] = None
                        cam_ctx["q_depth"] = None
                        time.sleep(5.0)
                continue
            time.sleep(0.1)
            continue

        _consecutive_frame_errors = 0  # reset on success

        key = process_frame(frame_rgb, frame_depth, current_time, components, state, config, camera_matrix, dist_coeffs, cfg_path)

        if key == ord('q'):
            break


def main():
    init_performance()
    try:
        config = load_config()
    except Exception as e:
        print(f"[Main] Error loading config: {e}")
        return

    components = init_components(config)
    state = init_state(config)

    sys_cfg = config.get("system", {})
    max_retries = sys_cfg.get("camera_max_retries", 5)
    camera_retry_delay = sys_cfg.get("camera_retry_delay_s", 2.0)

    cam_ctx = {"pipeline": None, "device": None, "q_rgb": None, "q_depth": None}
    try:
        pipeline, device, q_rgb, q_depth = build_pipeline(config, max_retries, camera_retry_delay)
        cam_ctx["pipeline"], cam_ctx["device"], cam_ctx["q_rgb"], cam_ctx["q_depth"] = pipeline, device, q_rgb, q_depth
    except RuntimeError as e:
        print(f"[FATAL] {e}")
        components["comms"].stop()
        return

    try:
        run_loop(config, components, state, cam_ctx)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        import traceback
        print("[FATAL] Exception in main loop:")
        traceback.print_exc()
    finally:
        cleanup_performance()
        components["recorder"].stop()
        components["logger"].stop()
        components["comms"].stop()
        cv2.destroyAllWindows()

        # Start a watchdog thread to force exit if cleanup hangs
        def force_exit():
            time.sleep(1.5)
            os._exit(0)

        exit_thread = threading.Thread(target=force_exit, daemon=True)
        exit_thread.start()

        try:
            if cam_ctx["device"] is not None:
                cam_ctx["device"].close()
        except Exception:
            pass
        try:
            if cam_ctx["pipeline"] is not None:
                cam_ctx["pipeline"].stop()
        except Exception:
            pass
        os._exit(0)

if __name__ == "__main__":
    main()
