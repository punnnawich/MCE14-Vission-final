import numpy as np

from core.release_detector import ReleaseDetector


def test_not_released_on_first_call():
    rd = ReleaseDetector(vel_threshold=1.2, displacement_threshold=0.10)
    released = rd.update(np.array([0.0, 0.0, 0.0]), 0.0)
    assert released is False
    assert rd.released is False


def test_release_by_velocity():
    rd = ReleaseDetector(vel_threshold=1.2, displacement_threshold=0.10)
    rd.update(np.array([0.0, 0.0, 0.0]), 0.0)
    # velocity = 0.15 / 0.05 = 3.0 m/s, displacement = 0.15 m -> both thresholds exceeded
    released = rd.update(np.array([0.15, 0.0, 0.0]), 0.05)
    assert released is True
    assert rd.released is True
    assert rd.release_method == "velocity"


def test_no_release_on_slow_movement():
    rd = ReleaseDetector(vel_threshold=1.2, displacement_threshold=0.10)
    rd.update(np.array([0.0, 0.0, 0.0]), 0.0)
    released = rd.update(np.array([0.02, 0.0, 0.0]), 0.05)
    assert released is False
    released = rd.update(np.array([0.04, 0.0, 0.0]), 0.10)
    assert released is False
    assert rd.released is False


def test_reset_clears_state():
    rd = ReleaseDetector(vel_threshold=1.2, displacement_threshold=0.10)
    rd.update(np.array([0.0, 0.0, 0.0]), 0.0)
    rd.update(np.array([0.15, 0.0, 0.0]), 0.05)
    assert rd.released is True

    rd.reset()
    assert rd.released is False
    assert rd.prev_pos is None
    assert rd.prev_time is None
    assert rd.start_pos is None
    assert rd._current_velocity == 0.0
    assert rd.release_method is None


def test_stays_released_after_release():
    rd = ReleaseDetector(vel_threshold=1.2, displacement_threshold=0.10)
    rd.update(np.array([0.0, 0.0, 0.0]), 0.0)
    rd.update(np.array([0.15, 0.0, 0.0]), 0.05)
    assert rd.released is True

    # Even with no further motion, once released it stays released
    released = rd.update(np.array([0.15, 0.0, 0.0]), 0.10)
    assert released is True
    assert rd.released is True
