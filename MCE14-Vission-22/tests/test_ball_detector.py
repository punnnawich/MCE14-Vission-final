import cv2
import numpy as np

from core.ball_detector import BallDetector


def test_empty_mask_returns_none(base_config):
    detector = BallDetector(base_config)
    mask = np.zeros((200, 200), dtype=np.uint8)
    assert detector.find_ball_centroid(mask) is None


def test_rejects_blob_smaller_than_min_area(base_config):
    detector = BallDetector(base_config)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 3, 255, -1)  # area ~28px^2 < min_area (80)
    assert detector.find_ball_centroid(mask) is None


def test_returns_centroid_of_valid_blob(base_config):
    detector = BallDetector(base_config)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 80), 12, 255, -1)
    result = detector.find_ball_centroid(mask)
    assert result is not None
    assert abs(result["cx"] - 100) <= 1
    assert abs(result["cy"] - 80) <= 1
    assert result["area"] > base_config["blob"]["min_area"]


def test_proximity_bonus_prefers_blob_near_last_centroid(base_config):
    detector = BallDetector(base_config)
    mask = np.zeros((200, 200), dtype=np.uint8)
    # Larger blob far away from last centroid
    cv2.circle(mask, (180, 180), 14, 255, -1)
    # Smaller blob right next to the last known centroid
    cv2.circle(mask, (50, 50), 10, 255, -1)

    detector._last_centroid = (52, 52)
    result = detector.find_ball_centroid(mask)
    assert result is not None
    assert abs(result["cx"] - 50) <= 2
    assert abs(result["cy"] - 50) <= 2


def test_miss_count_tracks_consecutive_misses(base_config):
    detector = BallDetector(base_config)
    empty_mask = np.zeros((200, 200), dtype=np.uint8)
    valid_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(valid_mask, (100, 100), 12, 255, -1)

    assert detector.find_ball_centroid(empty_mask) is None
    assert detector._miss_count == 1
    assert detector.find_ball_centroid(empty_mask) is None
    assert detector._miss_count == 2

    result = detector.find_ball_centroid(valid_mask)
    assert result is not None
    assert detector._miss_count == 0
