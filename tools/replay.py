from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import Optional

# Ensure abandoned_object is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from abandoned_object.src.module import AbandonedObjectModule


def replay(
    jsonl_path: str,
    config_path: str,
    speed: float = 0.0,
    verbose: bool = True,
    output_path: Optional[str] = None,
) -> list:
    """
    Replays a JSONL prediction stream through the AbandonedObjectModule.
    speed: 0.0 for maximum processing speed, 1.0 for real-time, 2.0 for 2x, etc.
    output_path: Optional path to save detected events as a formatted JSON file.
    """
    module = AbandonedObjectModule(config_path, output_events_path=output_path)
    all_events = []

    last_t: Optional[float] = None
    wall_start = time.time()
    frame_count = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_record = json.loads(line)
            frame_count += 1

            current_t = raw_record.get("timestamp")
            if speed > 0.0 and last_t is not None and current_t is not None:
                dt = (current_t - last_t) / speed
                if dt > 0:
                    time.sleep(dt)
            last_t = current_t

            events = module.update(raw_record)
            for ev in events:
                all_events.append(ev)
                if verbose:
                    print(f"[{ev.camera_id}] @ t={raw_record.get('timestamp', 0):.2f}s | "
                          f"STAGE: {ev.event_stage.upper()} | ID: {ev.event_id} | {ev.description}")

    wall_duration = time.time() - wall_start

    if output_path:
        module.export_events_json(output_path)
        if verbose:
            print(f"Saved {len(all_events)} events to {output_path}")

    if verbose:
        print(f"\nReplay finished: {frame_count} frames in {wall_duration:.2f}s "
              f"({frame_count / max(wall_duration, 1e-4):.1f} FPS). Total events: {len(all_events)}")

    return all_events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay JSONL perception stream through AbandonedObjectModule.")
    parser.add_argument("jsonl", help="Path to .jsonl file")
    parser.add_argument("--config", default="abandoned_object/config/cam01.yaml", help="Path to config yaml")
    parser.add_argument("--speed", type=float, default=0.0, help="Playback speed (0 for max speed, 1.0 for real-time)")
    parser.add_argument("--output", "-o", default=None, help="Optional output JSON file path for detected events")
    args = parser.parse_args()

    replay(args.jsonl, args.config, speed=args.speed, output_path=args.output)
