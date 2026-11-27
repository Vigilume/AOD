from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from .geometry import Box


@dataclass
class PersonObs:
    raw_id: int
    box: Box
    conf: float
    kp: Optional[np.ndarray]  # (17, 3) [x, y, conf], low-conf/clamped masked to NaN
    foot: Tuple[float, float]
    foot_quality: str  # "ankles" | "bbox" | "truncated"
    truncated: bool


@dataclass
class ObjectObs:
    raw_id: Optional[int]
    cls: str
    cls_id: int
    box: Box
    conf: float


@dataclass
class Frame:
    t: float
    frame_id: int
    camera_id: str
    size: Tuple[int, int]  # (w, h)
    persons: List[PersonObs]
    objects: List[ObjectObs]
    support_boxes: List[Box]
    frame_gap_before: bool
    skipped_frames_before: int


class Timebase:
    """Manages stream timing and rate limiting to the configured process_hz."""

    def __init__(self, process_hz: float = 10.0, fallback_fps: float = 30.0):
        self.interval = 1.0 / process_hz if process_hz > 0 else 0.0
        self.fallback_fps = fallback_fps
        self.last_accepted_t: Optional[float] = None
        self.last_frame_id: Optional[int] = None

    def accept(self, frame: Frame) -> bool:
        if self.interval <= 0:
            return True

        if self.last_accepted_t is None:
            self.last_accepted_t = frame.t
            self.last_frame_id = frame.frame_id
            return True

        dt = frame.t - self.last_accepted_t
        # Accept if time elapsed meets target interval (with slight epsilon)
        if dt >= self.interval - 1e-4:
            self.last_accepted_t = frame.t
            self.last_frame_id = frame.frame_id
            return True

        return False


class StreamAdapter:
    """
    Parses and normalizes perception JSON stream into typed Frame representations.
    Isolates external JSON schema changes from internal logic.
    """

    FURNITURE_CLASSES = {
        13: "bench",
        56: "chair",
        57: "couch",
        60: "dining table",
    }

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.camera_id = config.get("camera_id", "cam01")
        self.bag_classes = config.get("bag_classes", {24: "backpack", 26: "handbag", 28: "suitcase"})
        # Allow both int and str keys for bag_classes from yaml
        self.bag_class_ids = {int(k) for k in self.bag_classes.keys()}
        self.kp_conf_min = float(config.get("kp_conf_min", 0.3))
        self.border_margin = float(config.get("border_margin", 4.0))
        self.fallback_fps = float(config.get("fallback_fps", 30.0))

    def parse(self, raw: Dict[str, Any]) -> Frame:
        frame_id = int(raw.get("frame_id", 0))
        camera_id = str(raw.get("camera_id", self.camera_id))

        # Determine frame size
        frame_size_raw = raw.get("frame_size", [1920, 1080])
        w = int(frame_size_raw[0])
        h = int(frame_size_raw[1])
        size = (w, h)

        # Determine timestamp (epoch seconds)
        if "timestamp" in raw and raw["timestamp"] is not None:
            t = float(raw["timestamp"])
        else:
            t = float(frame_id) / self.fallback_fps

        frame_gap_before = bool(raw.get("frame_gap_before", False))
        skipped_before = int(raw.get("skipped_frames_before", 0))

        # Parse poses by detection_index and track_id
        poses_by_det_idx = {}
        poses_by_track_id = {}
        for p_item in raw.get("poses", []):
            det_idx = p_item.get("detection_index")
            tr_id = p_item.get("track_id")
            kps_raw = p_item.get("keypoints", [])
            if det_idx is not None:
                poses_by_det_idx[det_idx] = kps_raw
            if tr_id is not None:
                poses_by_track_id[tr_id] = kps_raw

        # Parse persons
        persons: List[PersonObs] = []
        for p_item in raw.get("people", []):
            det_idx = p_item.get("index")
            tr_id = int(p_item.get("track_id", -1))
            conf = float(p_item.get("confidence", 0.0))
            xyxy = p_item.get("xyxy", [0, 0, 0, 0])
            box = Box.from_xyxy(xyxy)

            # Check border truncation
            truncated = (
                box.x1 <= self.border_margin
                or box.y1 <= self.border_margin
                or box.x2 >= (w - self.border_margin)
                or box.y2 >= (h - self.border_margin)
            )

            # Retrieve keypoints
            kp_raw = poses_by_det_idx.get(det_idx) or poses_by_track_id.get(tr_id)
            kp_array: Optional[np.ndarray] = None
            foot_pt = box.ground_point
            foot_quality = "bbox"

            if kp_raw and len(kp_raw) == 17:
                kp_np = np.array(kp_raw, dtype=np.float32)
                # Mask keypoints below confidence or clamped to image borders
                for i in range(17):
                    kx, ky, kc = kp_np[i]
                    if (
                        kc < self.kp_conf_min
                        or kx <= 0.5
                        or ky <= 0.5
                        or kx >= (w - 0.5)
                        or ky >= (h - 0.5)
                    ):
                        kp_np[i] = [np.nan, np.nan, kc]
                kp_array = kp_np

                # Foot point logic: ankles midpoint if confident
                left_ankle = kp_np[15]
                right_ankle = kp_np[16]
                left_valid = not np.isnan(left_ankle[0]) and left_ankle[2] >= 0.5
                right_valid = not np.isnan(right_ankle[0]) and right_ankle[2] >= 0.5

                if left_valid and right_valid:
                    foot_pt = ((left_ankle[0] + right_ankle[0]) * 0.5, (left_ankle[1] + right_ankle[1]) * 0.5)
                    foot_quality = "ankles"
                elif left_valid:
                    foot_pt = (float(left_ankle[0]), float(left_ankle[1]))
                    foot_quality = "ankles"
                elif right_valid:
                    foot_pt = (float(right_ankle[0]), float(right_ankle[1]))
                    foot_quality = "ankles"

            if truncated and foot_quality == "bbox":
                foot_quality = "truncated"

            persons.append(
                PersonObs(
                    raw_id=tr_id,
                    box=box,
                    conf=conf,
                    kp=kp_array,
                    foot=foot_pt,
                    foot_quality=foot_quality,
                    truncated=truncated,
                )
            )

        # Parse detections (bags & support furniture)
        objects: List[ObjectObs] = []
        support_boxes: List[Box] = []

        for d_item in raw.get("detections", []):
            cls_id = int(d_item.get("class_id", -1))
            cls_name = str(d_item.get("class_name", ""))
            conf = float(d_item.get("confidence", 0.0))
            xyxy = d_item.get("xyxy", [0, 0, 0, 0])
            tr_id = d_item.get("track_id")
            raw_id = int(tr_id) if tr_id is not None else None
            box = Box.from_xyxy(xyxy)

            if cls_id in self.bag_class_ids or cls_name in {"backpack", "handbag", "suitcase"}:
                objects.append(
                    ObjectObs(
                        raw_id=raw_id,
                        cls=cls_name,
                        cls_id=cls_id,
                        box=box,
                        conf=conf,
                    )
                )
            elif cls_id in self.FURNITURE_CLASSES or cls_name in {"bench", "chair", "couch", "dining table"}:
                support_boxes.append(box)

        return Frame(
            t=t,
            frame_id=frame_id,
            camera_id=camera_id,
            size=size,
            persons=persons,
            objects=objects,
            support_boxes=support_boxes,
            frame_gap_before=frame_gap_before,
            skipped_frames_before=skipped_before,
        )
