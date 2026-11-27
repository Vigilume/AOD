from __future__ import annotations
import argparse
import json
import os
import sys
import cv2
import numpy as np

# Ensure abandoned_object is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from abandoned_object.src.module import AbandonedObjectModule
from abandoned_object.src.incidents import IncidentState

# Skeleton edges for COCO-17
EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]


def render_overlay(
    jsonl_path: str,
    video_path: Optional[str] = None,
    output_path: str = "output_overlay.mp4",
    config_path: str = "abandoned_object/config/cam01.yaml",
):
    module = AbandonedObjectModule(config_path)

    # Read predictions
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        print("Empty records file.")
        return

    cap = cv2.VideoCapture(video_path) if video_path and os.path.exists(video_path) else None
    w, h = records[0].get("frame_size", [1920, 1080])

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (w, h))

    print(f"Rendering visualization to {output_path} ({len(records)} frames)...")

    for idx, r in enumerate(records):
        t = float(r.get("timestamp", 0.0))
        emitted_events = module.update(r)

        # Get frame
        if cap and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(frame, f"Synthetic/Simulated View | t={t:.2f}s", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)

        # Draw persons & poses
        for p in r.get("people", []):
            bx = [int(v) for v in p.get("xyxy", [0, 0, 0, 0])]
            cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), (220, 180, 50), 2)
            cv2.putText(frame, f"Person {p.get('track_id')}", (bx[0], max(bx[1] - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 180, 50), 2)

        for p_item in r.get("poses", []):
            kps = p_item.get("keypoints", [])
            for e1, e2 in EDGES:
                if e1 < len(kps) and e2 < len(kps):
                    p1, p2 = kps[e1], kps[e2]
                    if p1[2] > 0.3 and p2[2] > 0.3:
                        cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 255), 2)
            for kp in kps:
                if kp[2] > 0.3:
                    cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, (0, 180, 255), -1)

        # Draw incidents and bags
        for inc in module.incidents.incidents.values():
            # Get primary obj
            obj_ent = next((o for o in module.objects.active_entities.values() if o.entity_id in inc.object_entity_ids), None)
            if not obj_ent:
                continue

            bx = [int(v) for v in obj_ent.last_box.to_list()]
            state_color = (0, 255, 0)
            if inc.state == IncidentState.UNATTENDED:
                state_color = (0, 200, 255)
            elif inc.state == IncidentState.WARNING:
                state_color = (0, 140, 255)
            elif inc.state == IncidentState.ABANDONED:
                state_color = (0, 0, 255)

            cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), state_color, 3)

            # Draw owner link line
            owner_ent = module.people.entities.get(inc.owner_entity_id) if inc.owner_entity_id else None
            if owner_ent:
                ox, oy = int(obj_ent.last_center[0]), int(obj_ent.last_center[1])
                px, py = int(owner_ent.last_foot[0]), int(owner_ent.last_foot[1])
                cv2.line(frame, (ox, oy), (px, py), (255, 100, 255), 2, cv2.LINE_AA)

            badge = f"INC: {inc.incident_id} | {inc.state.value} | Clock: {inc.clock:.1f}s"
            cv2.putText(frame, badge, (bx[0], max(bx[1] - 12, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

        # Draw emitted alerts banner
        for ev in emitted_events:
            if ev.event_stage in {"alarm", "warning"}:
                banner_color = (0, 0, 200) if ev.event_stage == "alarm" else (0, 140, 255)
                cv2.rectangle(frame, (50, h - 100), (w - 50, h - 30), banner_color, -1)
                cv2.putText(frame, f"EVENT ALERT: {ev.description}", (70, h - 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        out.write(frame)

    out.release()
    if cap:
        cap.release()
    print("Overlay rendering complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render video overlay with abandoned object tracking metrics.")
    parser.add_argument("jsonl", help="Path to _predictions.jsonl")
    parser.add_argument("--video", default=None, help="Optional path to source .mp4 video")
    parser.add_argument("--out", default="overlay_demo.mp4", help="Output video path")
    parser.add_argument("--config", default="abandoned_object/config/cam01.yaml", help="Path to config yaml")
    args = parser.parse_args()

    render_overlay(args.jsonl, args.video, args.out, args.config)
