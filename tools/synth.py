from __future__ import annotations
import json
from typing import Dict, List, Optional, Any


def make_keypoints(center_x: float, head_y: float, foot_y: float) -> list:
    """Generates synthetic COCO-17 keypoints for a standing person."""
    height = foot_y - head_y
    y_nose = head_y + 0.1 * height
    y_sh = head_y + 0.25 * height
    y_el = head_y + 0.45 * height
    y_wr = head_y + 0.65 * height
    y_hip = head_y + 0.55 * height
    y_knee = head_y + 0.75 * height
    y_ankle = foot_y - 0.05 * height

    kps = [
        [center_x, y_nose, 0.9],         # 0: nose
        [center_x - 5, y_nose - 3, 0.9], # 1: left eye
        [center_x + 5, y_nose - 3, 0.9], # 2: right eye
        [center_x - 12, y_nose, 0.8],    # 3: left ear
        [center_x + 12, y_nose, 0.8],    # 4: right ear
        [center_x - 30, y_sh, 0.95],     # 5: left shoulder
        [center_x + 30, y_sh, 0.95],     # 6: right shoulder
        [center_x - 40, y_el, 0.9],      # 7: left elbow
        [center_x + 40, y_el, 0.9],      # 8: right elbow
        [center_x - 45, y_wr, 0.9],      # 9: left wrist
        [center_x + 45, y_wr, 0.9],      # 10: right wrist
        [center_x - 20, y_hip, 0.95],    # 11: left hip
        [center_x + 20, y_hip, 0.95],    # 12: right hip
        [center_x - 20, y_knee, 0.95],   # 13: left knee
        [center_x + 20, y_knee, 0.95],   # 14: right knee
        [center_x - 20, y_ankle, 0.95],  # 15: left ankle
        [center_x + 20, y_ankle, 0.95],  # 16: right ankle
    ]
    return kps


def generate_scenario(scenario_id: str, fps: float = 10.0) -> List[Dict[str, Any]]:
    """
    Generates synthetic perception JSON frames for test scenarios defined in Section 15.1.
    """
    frames: List[Dict[str, Any]] = []

    if scenario_id == "S1":
        # S1: Owner drops bag at t=2s, walks away at t=5s, alarm at t=5 + t_alarm
        duration_s = 20.0
        n_frames = int(duration_s * fps)
        for i in range(n_frames):
            t = i / fps
            # Person movement: starts at x=500, drops bag at x=500, then walks to x=1500
            if t < 5.0:
                px = 500.0
            else:
                px = 500.0 + (t - 5.0) * 80.0  # walks away

            p_box = [px - 40, 400.0, px + 40, 750.0]
            kps = make_keypoints(px, 400.0, 750.0)

            # Bag: carried before t=2, static at (500, 700) after t=2
            bx = 500.0 if t >= 2.0 else px + 25.0
            b_box = [bx - 20, 680.0, bx + 20, 740.0]

            frame = {
                "schema_version": "1.0",
                "camera_id": "synth_cam",
                "frame_id": i,
                "timestamp": t,
                "frame_size": [1920, 1080],
                "people": [{"index": 0, "class_id": 0, "class_name": "person", "confidence": 0.9, "xyxy": p_box, "track_id": 1}],
                "poses": [{"detection_index": 0, "track_id": 1, "keypoints": kps}],
                "detections": [{"index": 0, "class_id": 24, "class_name": "backpack", "confidence": 0.85, "xyxy": b_box, "track_id": 10}],
            }
            frames.append(frame)

    elif scenario_id == "S2":
        # S2: Owner drops bag at t=2s, walks away at t=4s, returns to bag at t=7s (before alarm)
        duration_s = 15.0
        n_frames = int(duration_s * fps)
        for i in range(n_frames):
            t = i / fps
            if t < 4.0:
                px = 500.0
            elif t < 7.0:
                px = 500.0 + (t - 4.0) * 150.0  # walks to 950
            else:
                px = max(500.0, 950.0 - (t - 7.0) * 200.0)  # walks back to 500

            p_box = [px - 40, 400.0, px + 40, 750.0]
            kps = make_keypoints(px, 400.0, 750.0)
            bx = 500.0
            b_box = [bx - 20, 680.0, bx + 20, 740.0]

            frame = {
                "schema_version": "1.0",
                "camera_id": "synth_cam",
                "frame_id": i,
                "timestamp": t,
                "frame_size": [1920, 1080],
                "people": [{"index": 0, "class_id": 0, "class_name": "person", "confidence": 0.9, "xyxy": p_box, "track_id": 1}],
                "poses": [{"detection_index": 0, "track_id": 1, "keypoints": kps}],
                "detections": [{"index": 0, "class_id": 24, "class_name": "backpack", "confidence": 0.85, "xyxy": b_box, "track_id": 10}],
            }
            frames.append(frame)

    elif scenario_id == "S4":
        # S4: Stranger sits next to bag, owner leaves -> Alarm fires (stranger has no effect)
        duration_s = 20.0
        n_frames = int(duration_s * fps)
        for i in range(n_frames):
            t = i / fps
            # Owner P1: drops at t=2, leaves at t=4
            px_owner = 500.0 if t < 4.0 else 500.0 + (t - 4.0) * 100.0
            # Stranger P2: sits right beside bag at x=530 the entire time!
            px_stranger = 540.0

            people = [
                {"index": 0, "class_id": 0, "class_name": "person", "confidence": 0.9, "xyxy": [px_owner - 40, 400.0, px_owner + 40, 750.0], "track_id": 1},
                {"index": 1, "class_id": 0, "class_name": "person", "confidence": 0.9, "xyxy": [px_stranger - 40, 400.0, px_stranger + 40, 750.0], "track_id": 2},
            ]
            poses = [
                {"detection_index": 0, "track_id": 1, "keypoints": make_keypoints(px_owner, 400.0, 750.0)},
                {"detection_index": 1, "track_id": 2, "keypoints": make_keypoints(px_stranger, 400.0, 750.0)},
            ]
            bx = 500.0
            b_box = [bx - 20, 680.0, bx + 20, 740.0]

            frame = {
                "schema_version": "1.0",
                "camera_id": "synth_cam",
                "frame_id": i,
                "timestamp": t,
                "frame_size": [1920, 1080],
                "people": people,
                "poses": poses,
                "detections": [{"index": 0, "class_id": 24, "class_name": "backpack", "confidence": 0.85, "xyxy": b_box, "track_id": 10}],
            }
            frames.append(frame)

    elif scenario_id == "S12":
        # S12: Person stands still wearing a backpack -> No alarm
        duration_s = 15.0
        n_frames = int(duration_s * fps)
        for i in range(n_frames):
            t = i / fps
            px = 600.0
            p_box = [px - 40, 400.0, px + 40, 750.0]
            # Backpack on person's torso
            b_box = [px - 25, 480.0, px + 25, 580.0]

            frame = {
                "schema_version": "1.0",
                "camera_id": "synth_cam",
                "frame_id": i,
                "timestamp": t,
                "frame_size": [1920, 1080],
                "people": [{"index": 0, "class_id": 0, "class_name": "person", "confidence": 0.9, "xyxy": p_box, "track_id": 1}],
                "poses": [{"detection_index": 0, "track_id": 1, "keypoints": make_keypoints(px, 400.0, 750.0)}],
                "detections": [{"index": 0, "class_id": 24, "class_name": "backpack", "confidence": 0.85, "xyxy": b_box, "track_id": 10}],
            }
            frames.append(frame)

    return frames
