from __future__ import annotations
import math
from typing import List, Tuple, Optional
import numpy as np
from scipy.optimize import least_squares


class GroundScaleModel:
    """
    Fits and estimates the standing person height H(y) = a * y + b as a function
    of ground row y to account for perspective scaling without metric 3D calibration.
    """

    def __init__(self, min_samples: int = 30, vertical_stretch: float = 1.0, default_h: float = 200.0):
        self.min_samples = min_samples
        self.vertical_stretch = vertical_stretch
        self.default_h = default_h

        # History of accepted (ground_y, height) samples
        self.samples: List[Tuple[float, float]] = []
        self.a: Optional[float] = None
        self.b: Optional[float] = None
        self.fitted = False

    def is_valid_standing_sample(
        self,
        box_height: float,
        box_width: float,
        truncated: bool,
        kp: Optional[np.ndarray],
        kp_conf_min: float = 0.3,
    ) -> bool:
        """
        Validates if a person observation is an untruncated standing adult.
        Uses skeleton extension per Appendix C.3 to reject sitting or crouching people.
        """
        if truncated:
            return False

        if box_height < 40.0 or box_width < 10.0:
            return False

        # Basic aspect ratio check
        aspect_ratio = box_height / max(1.0, box_width)
        if aspect_ratio < 1.4:
            return False

        if kp is not None and len(kp) >= 17:
            # Check ankles (15, 16)
            left_ankle_conf = kp[15, 2] if not np.isnan(kp[15, 2]) else 0.0
            right_ankle_conf = kp[16, 2] if not np.isnan(kp[16, 2]) else 0.0
            if max(left_ankle_conf, right_ankle_conf) < 0.5:
                return False

            # Appendix C.3: verify vertical skeleton posture
            # Shoulders (5, 6), Hips (11, 12), Ankles (15, 16)
            s_conf = max(kp[5, 2], kp[6, 2])
            h_conf = max(kp[11, 2], kp[12, 2])
            a_conf = max(kp[15, 2], kp[16, 2])

            if s_conf >= kp_conf_min and h_conf >= kp_conf_min and a_conf >= kp_conf_min:
                sy = min(kp[5, 1], kp[6, 1]) if min(kp[5, 1], kp[6, 1]) > 0 else max(kp[5, 1], kp[6, 1])
                ay = max(kp[15, 1], kp[16, 1])
                torso_to_ankle_span = ay - sy
                # If person is sitting, torso-to-ankle vertical span is very compressed
                if torso_to_ankle_span < 0.65 * box_height:
                    return False

        return True

    def add_sample(
        self,
        ground_y: float,
        box_height: float,
        box_width: float,
        truncated: bool,
        kp: Optional[np.ndarray] = None,
    ):
        if not self.is_valid_standing_sample(box_height, box_width, truncated, kp):
            return

        self.samples.append((ground_y, box_height))
        # Keep recent samples bounded to avoid unbounded growth
        if len(self.samples) > 500:
            self.samples.pop(0)

        # Refit periodically
        if len(self.samples) >= self.min_samples and len(self.samples) % 10 == 0:
            self._fit()

    def _fit(self):
        ys = np.array([s[0] for s in self.samples])
        hs = np.array([s[1] for s in self.samples])

        # Require samples to span at least 25% of observed y range
        y_span = ys.max() - ys.min()
        if y_span < 100.0:
            return

        def huber_residuals(params, y_data, h_data):
            a_val, b_val = params
            return (a_val * y_data + b_val) - h_data

        # Initial guess via standard least squares
        poly = np.polyfit(ys, hs, 1)
        res = least_squares(huber_residuals, poly, args=(ys, hs), loss="huber", f_scale=15.0)

        a_fit, b_fit = res.x
        # Sanity: standing height generally increases with ground row y (camera looking down)
        # or stays flat. It should never have a steep negative slope.
        if a_fit < -0.05:
            self.fitted = False
            return

        self.a = float(a_fit)
        self.b = float(b_fit)
        self.fitted = True

    def get_h(self, ground_y: float) -> float:
        """Returns estimated standing person height H at image row ground_y."""
        if self.fitted and self.a is not None and self.b is not None:
            est = self.a * ground_y + self.b
            return float(np.clip(est, 40.0, 1000.0))

        if len(self.samples) > 0:
            recent_hs = [s[1] for s in self.samples[-30:]]
            return float(np.median(recent_hs))

        return self.default_h
