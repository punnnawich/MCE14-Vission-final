import sys
import types

import numpy as np
import pytest

# --- Stub out heavy optional deps (ultralytics/torch) so core.ball_detector
# can be imported in CI/dev environments without GPU ML stacks installed. ---
if "torch" not in sys.modules:
    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.cuda = fake_cuda
    sys.modules["torch"] = fake_torch

if "ultralytics" not in sys.modules:
    fake_ultralytics = types.ModuleType("ultralytics")

    class _FakeYOLO:
        def __init__(self, *args, **kwargs):
            pass

        def to(self, *args, **kwargs):
            return self

        def fuse(self):
            pass

        def __call__(self, *args, **kwargs):
            return []

    fake_ultralytics.YOLO = _FakeYOLO
    sys.modules["ultralytics"] = fake_ultralytics


@pytest.fixture
def base_config():
    """Minimal config dict covering the keys used by core/* components."""
    return {
        "hsv": {
            "lower_red_1": [0, 100, 80],
            "upper_red_1": [10, 255, 255],
            "lower_red_2": [170, 100, 80],
            "upper_red_2": [180, 255, 255],
        },
        "blob": {
            "min_area": 80,
            "max_area": 50000,
            "min_circularity": 0.45,
        },
        "predictor": {
            "min_points": 4,
            "z_catch": 0.25,
            "drag_correction": 0.92,
            "workspace_radius_m": 0.5,
        },
        "release": {
            "vel_threshold": 1.2,
            "displacement_threshold_m": 0.10,
            "skin_vel_threshold": 0.5,
            "skin_ratio_threshold": 0.08,
        },
    }


@pytest.fixture
def simple_throw_points():
    """
    A simple, physically-plausible parabolic throw trajectory landing
    within the default workspace radius (no clamping):
    x increases linearly, y increases linearly, z follows a downward parabola.
    Each entry is (x, y, z, t).
    """
    g = 9.8
    vx, vy, vz0, z0 = 0.3, 0.1, 1.5, 0.5
    ts = np.linspace(0.0, 0.15, 6)
    points = []
    for t in ts:
        x = vx * t
        y = vy * t
        z = z0 + vz0 * t - 0.5 * g * t ** 2
        points.append((x, y, z, float(t)))
    return points
