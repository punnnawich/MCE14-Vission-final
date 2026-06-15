"""Single source of truth for tuning constants used across the vision pipeline."""

__all__ = [
    "GRAVITY_COEFF_MIN", "GRAVITY_COEFF_MAX", "Z_RMS_GATE", "WEIGHT_DECAY_TAU",
    "MIN_TRAJ_DURATION", "H_SPEED_MIN", "H_SPEED_MAX", "MAX_T_LAND_FUTURE",
    "Y_BIAS_CORRECTION_M",
    "BLOB_MIN_AREA", "BLOB_MAX_AREA", "BLOB_MIN_CIRCULARITY",
    "BLOB_ASPECT_MIN", "BLOB_ASPECT_MAX", "CENTROID_PROX_WEIGHT", "MAX_MISS_FRAMES_CENT",
    "MEDIAN_FILTER_WINDOW",
    "VEL_THRESHOLD", "DISP_THRESHOLD", "SKIN_VEL_THRESHOLD", "SKIN_RATIO_THRESHOLD",
    "DEPTH_IQR_MULTIPLIER", "DEPTH_MIN_VALID_PX",
    "UDP_RETRY_SLEEP",
]

# --- Predictor ---
GRAVITY_COEFF_MIN     = -12.0   # m/s^2  lower bound for realistic throw parabola (z-fit coeff 'a')
GRAVITY_COEFF_MAX     = -1.5    # m/s^2  upper bound for realistic throw parabola (z-fit coeff 'a')
Z_RMS_GATE            = 0.04    # m     max RMS error on Z parabola fit; tighter = fewer bad fits
WEIGHT_DECAY_TAU      = 0.15    # s     exponential decay for recency weighting (smaller = recent-heavy)
MIN_TRAJ_DURATION     = 0.066   # s     minimum time span before prediction is attempted
H_SPEED_MIN           = 0.3     # m/s   minimum horizontal speed to accept prediction
H_SPEED_MAX           = 8.0     # m/s   maximum horizontal speed to accept prediction
MAX_T_LAND_FUTURE     = 3.0     # s     reject predictions too far in the future
Y_BIAS_CORRECTION_M   = 0.020   # m     systematic Y-axis bias correction (measured N=83 trials)

# --- Ball Detector ---
BLOB_MIN_AREA         = 80      # px^2  minimum contour area to consider as ball
BLOB_MAX_AREA         = 50000   # px^2  maximum contour area
BLOB_MIN_CIRCULARITY  = 0.45    # 0-1   minimum circularity score
BLOB_ASPECT_MIN       = 0.2     # ratio minimum bounding-box aspect ratio
BLOB_ASPECT_MAX       = 5.0     # ratio maximum bounding-box aspect ratio
CENTROID_PROX_WEIGHT  = 30      # px/score  distance penalty per pixel from last centroid
MAX_MISS_FRAMES_CENT  = 8       # frames  frames before centroid memory is cleared (was 4)

# --- Median Filter ---
MEDIAN_FILTER_WINDOW  = 5       # frames  default smoothing window size

# --- Release Detector ---
VEL_THRESHOLD         = 1.2     # m/s   velocity threshold for release detection
DISP_THRESHOLD        = 0.10    # m     displacement threshold for release detection
SKIN_VEL_THRESHOLD    = 0.5     # m/s   minimum velocity before skin/depth check is run
SKIN_RATIO_THRESHOLD  = 0.08    # 0-1   max skin/fg ratio in annulus = released

# --- Depth Sampling ---
DEPTH_IQR_MULTIPLIER  = 1.5     # IQR   outlier fence multiplier for depth filtering
DEPTH_MIN_VALID_PX    = 5       # px    minimum valid pixels before fallback

# --- Comms ---
UDP_RETRY_SLEEP       = 0.0005  # s     sleep between UDP retry sends (was 0.001)

if __name__ == "__main__":
    pass
