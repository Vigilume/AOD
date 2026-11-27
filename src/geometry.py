from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple, Optional, Sequence
import numpy as np


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def ground_point(self) -> Tuple[float, float]:
        """Bottom-center of the bounding box."""
        return ((self.x1 + self.x2) * 0.5, self.y2)

    @property
    def diagonal(self) -> float:
        w, h = self.width, self.height
        return math.sqrt(w * w + h * h)

    @property
    def area(self) -> float:
        return self.width * self.height

    def expand(self, factor: float = 0.25) -> Box:
        """Expands box by factor in all directions (e.g., 0.25 = 25% margin)."""
        w, h = self.width, self.height
        dw = w * factor
        dh = h * factor
        return Box(self.x1 - dw, self.y1 - dh, self.x2 + dw, self.y2 + dh)

    def contains_point(self, point: Tuple[float, float]) -> bool:
        px, py = point
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_xyxy(cls, xyxy: Sequence[float]) -> Box:
        return cls(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))


def iou(b1: Box, b2: Box) -> float:
    """Intersection over Union between two boxes."""
    ix1 = max(b1.x1, b2.x1)
    iy1 = max(b1.y1, b2.y1)
    ix2 = min(b1.x2, b2.x2)
    iy2 = min(b1.y2, b2.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = b1.area + b2.area - inter
    return inter / union if union > 0.0 else 0.0


def ioa(b1: Box, b2: Box) -> float:
    """
    Intersection over Area of b1.
    Measures the fraction of b1 contained within b2 (containment).
    """
    ix1 = max(b1.x1, b2.x1)
    iy1 = max(b1.y1, b2.y1)
    ix2 = min(b1.x2, b2.x2)
    iy2 = min(b1.y2, b2.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0 or b1.area <= 0.0:
        return 0.0
    return inter / b1.area


def point_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.sqrt(dx * dx + dy * dy)


def compute_normalized_distance(
    person_foot: Tuple[float, float],
    object_ground: Tuple[float, float],
    h_local: float,
    support_box: Optional[Box] = None,
    vertical_stretch: float = 1.0,
) -> float:
    """
    Computes normalized distance in standing person-heights H.
    Includes Appendix C.2 compensation for elevated furniture (benches, chairs, tables):
    If the object is on elevated furniture, pure vertical distance in 2D perspective
    suffers from vertical parallax. We relax vertical distance if the person stands/sits
    beside the elevated support.
    """
    if h_local <= 1e-4:
        h_local = 200.0  # Safe fallback height

    px, py = person_foot
    ox, oy = object_ground

    dx = px - ox
    dy = py - oy

    if support_box is not None:
        # Bag is resting on an elevated support (bench, table, chair)
        # If person is adjacent to the support, clamp the vertical ground offset to ground level
        sup_bottom = support_box.y2
        if py >= support_box.y1:
            # Person is at ground level below or near the bench height
            effective_oy = min(sup_bottom, py)
            dy = py - effective_oy

    # Apply vertical stretch factor for foreshortening if camera is angled steeply
    dy_scaled = dy * vertical_stretch
    dist_px = math.sqrt(dx * dx + dy_scaled * dy_scaled)
    return dist_px / h_local


def get_torso_box(keypoints: np.ndarray, kp_conf_min: float = 0.3) -> Optional[Box]:
    """
    Computes bounding box of torso from shoulders (5, 6) and hips (11, 12).
    Requires at least 3 confident keypoints.
    """
    indices = [5, 6, 11, 12]
    pts = []
    for idx in indices:
        if idx < len(keypoints):
            x, y, conf = keypoints[idx]
            if conf >= kp_conf_min and not (np.isnan(x) or np.isnan(y)):
                pts.append((x, y))

    if len(pts) < 3:
        return None

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return Box(min(xs), min(ys), max(xs), max(ys))


def wrist_proximity(wrist: Tuple[float, float], bag_box: Box, expand_factor: float = 0.25) -> float:
    """
    Computes wrist-to-bag link score in [0, 1].
    Returns 1.0 if inside expanded box, decaying with distance outside.
    """
    exp_box = bag_box.expand(expand_factor)
    if exp_box.contains_point(wrist):
        return 1.0

    # Distance to the perimeter of exp_box
    wx, wy = wrist
    dx = max(exp_box.x1 - wx, 0.0, wx - exp_box.x2)
    dy = max(exp_box.y1 - wy, 0.0, wy - exp_box.y2)
    dist = math.sqrt(dx * dx + dy * dy)
    scale = max(bag_box.diagonal * 0.5, 20.0)
    return float(max(0.0, 1.0 - (dist / scale)))
