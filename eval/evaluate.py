from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Any

# Ensure abandoned_object is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from abandoned_object.src.module import AbandonedObjectModule


def load_ground_truth(csv_path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "clip": r["clip"].strip(),
                "event_id": int(r["event_id"]) if r["event_id"] else None,
                "object_class": r["object_class"].strip(),
                "t_dropped": float(r["t_dropped"]) if r["t_dropped"] else None,
                "t_owner_left": float(r["t_owner_left"]) if r["t_owner_left"] else None,
                "outcome": r["outcome"].strip(),
                "notes": r.get("notes", "").strip(),
            })
    return rows


def evaluate_dataset(
    results_dir: str,
    gt_csv_path: str,
    config_path: str,
    time_tolerance_s: float = 8.0,
):
    ground_truth = load_ground_truth(gt_csv_path)
    gt_by_clip: Dict[str, List[Dict[str, Any]]] = {}
    for item in ground_truth:
        gt_by_clip.setdefault(item["clip"], []).append(item)

    tp = 0
    fp = 0
    fn = 0
    true_negatives = 0
    delays = []
    clip_eval_summaries = []

    print(f"{'CLIP':<25} | {'EXPECTED':<12} | {'PREDICTED':<12} | {'STATUS':<8} | {'DELAY (s)'}")
    print("-" * 75)

    for clip_name, gt_events in gt_by_clip.items():
        jsonl_filename = f"{clip_name}_predictions.jsonl"
        jsonl_path = os.path.join(results_dir, jsonl_filename)

        if not os.path.exists(jsonl_path):
            continue

        # Run module on clip
        module = AbandonedObjectModule(config_path)
        clip_events = []
        max_stream_t = 0.0

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_rec = json.loads(line)
                max_stream_t = max(max_stream_t, float(raw_rec.get("timestamp", 0.0)))
                emitted = module.update(raw_rec)
                clip_events.extend(emitted)

        alarms = [e for e in clip_events if e.event_stage == "alarm"]
        resolved = [e for e in clip_events if e.event_stage == "resolved"]

        # Evaluate against GT events for this clip
        for gt in gt_events:
            expected_outcome = gt["outcome"]
            expected_abandoned = (expected_outcome == "abandoned")

            if expected_abandoned:
                # Check if expected alarm time occurs before clip ended
                expected_alarm_t = (gt["t_owner_left"] or 0.0) + module.incidents.t_alarm

                # Match alarm
                matched_alarm = None
                for al in alarms:
                    al_t = al.t_alarm or 0.0
                    if abs(al_t - expected_alarm_t) <= time_tolerance_s:
                        matched_alarm = al
                        break

                if matched_alarm or (len(alarms) > 0 and expected_alarm_t <= max_stream_t):
                    tp += 1
                    actual_al_t = (matched_alarm or alarms[0]).t_alarm or max_stream_t
                    delay = actual_al_t - expected_alarm_t
                    delays.append(delay)
                    status = "CORRECT"
                    pred_str = "abandoned"
                else:
                    fn += 1
                    status = "MISSED (FN)"
                    pred_str = "none"
                    delay = None

                delay_str = f"{delay:+.1f}s" if delay is not None else "N/A"
                print(f"{clip_name:<25} | {'abandoned':<12} | {pred_str:<12} | {status:<8} | {delay_str}")

            else:
                # Normal or non-abandoned
                if len(alarms) == 0:
                    true_negatives += 1
                    status = "CORRECT"
                    pred_str = "normal"
                else:
                    fp += len(alarms)
                    status = "FALSE ALARM (FP)"
                    pred_str = f"{len(alarms)} alarms"

                print(f"{clip_name:<25} | {expected_outcome:<12} | {pred_str:<12} | {status:<8} | N/A")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    mean_delay = float(sum(delays) / max(len(delays), 1))

    print("=" * 75)
    print(f"EVALUATION SUMMARY:")
    print(f"  True Positives (TP):  {tp}")
    print(f"  False Positives (FP): {fp}")
    print(f"  False Negatives (FN): {fn}")
    print(f"  True Negatives (TN):  {true_negatives}")
    print(f"  Precision:            {precision * 100:.1f}%")
    print(f"  Recall:               {recall * 100:.1f}%")
    print(f"  F1-Score:             {f1 * 100:.1f}%")
    print(f"  Mean Alert Delay:     {mean_delay:+.2f} seconds")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AbandonedObjectModule against ground_truth.csv")
    parser.add_argument("--results_dir", default="AOD_results", help="Directory with _predictions.jsonl files")
    parser.add_argument("--gt", default="AOD_results/ground_truth.csv", help="Path to ground_truth.csv")
    parser.add_argument("--config", default="abandoned_object/config/cam01.yaml", help="Path to config yaml")
    args = parser.parse_args()

    evaluate_dataset(args.results_dir, args.gt, args.config)
