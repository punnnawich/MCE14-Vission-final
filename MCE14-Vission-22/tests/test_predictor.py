import numpy as np

from constants import Y_BIAS_CORRECTION_M
from core.predictor import ProjectilePredictor


def test_insufficient_points_returns_none(base_config):
    p = ProjectilePredictor(base_config)
    g = 9.8
    for t in np.linspace(0.0, 0.15, 2):
        p.add_point((0.3 * t, 0.1 * t, 0.5 + 1.5 * t - 0.5 * g * t ** 2), float(t))
    assert p.predict_landing() is None


def test_too_short_duration_returns_none(base_config):
    p = ProjectilePredictor(base_config)
    g = 9.8
    for t in np.linspace(0.0, 0.05, 4):
        p.add_point((0.3 * t, 0.1 * t, 0.5 + 1.5 * t - 0.5 * g * t ** 2), float(t))
    assert p.predict_landing() is None


def test_valid_parabola_returns_prediction(base_config, simple_throw_points):
    p = ProjectilePredictor(base_config)
    for x, y, z, t in simple_throw_points:
        p.add_point((x, y, z), t)
    prediction = p.predict_landing()
    assert prediction is not None
    assert prediction["n_pts"] == len(simple_throw_points)
    assert prediction["t_land_from_now"] > 0
    assert prediction["z"] == base_config["predictor"]["z_catch"]


def test_rejects_non_parabolic_z(base_config):
    p = ProjectilePredictor(base_config)
    for t in np.linspace(0.0, 0.15, 6):
        # z drifts linearly rather than following a downward parabola
        p.add_point((0.3 * t, 0.1 * t, 0.5 - 0.1 * t), float(t))
    assert p.predict_landing() is None


def test_rejects_wrong_direction(base_config):
    p = ProjectilePredictor(base_config)
    g = 9.8
    ts = np.linspace(0.0, 0.15, 6)
    # y rises steadily then drops sharply at the last sample -> overall
    # displacement direction disagrees with the fitted velocity direction
    ys = [0.10, 0.12, 0.14, 0.16, 0.18, 0.02]
    for i, t in enumerate(ts):
        z = 0.5 + 1.5 * t - 0.5 * g * t ** 2
        p.add_point((0.3 * t, ys[i], z), float(t))
    assert p.predict_landing() is None


def test_reset_clears_buffer(base_config, simple_throw_points):
    p = ProjectilePredictor(base_config)
    for x, y, z, t in simple_throw_points:
        p.add_point((x, y, z), t)
    assert len(p.buffer) > 0
    p.reset()
    assert len(p.buffer) == 0
    assert p.predict_landing() is None


def test_y_bias_correction_applied(base_config, simple_throw_points):
    p = ProjectilePredictor(base_config)
    for x, y, z, t in simple_throw_points:
        p.add_point((x, y, z), t)
    prediction = p.predict_landing()
    assert prediction is not None

    y_before_bias = prediction["vy"] * prediction["t_land"] * p.drag_correction
    assert abs(prediction["unclamped_y"] - y_before_bias - Y_BIAS_CORRECTION_M) < 1e-9
