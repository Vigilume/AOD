# Abandoned Object Detection (`abandoned_object`)

An entity-decoupled, hysteresis-driven surveillance event recognition pipeline that detects abandoned bags from an upstream perception stream (person detections, pose keypoints, and object detections).

---

## Table of Contents

- [Requirements](#requirements)
- [Required Inputs](#required-inputs)
  - [1. Configuration YAML](#1-configuration-yaml)
  - [2. Perception JSON / JSONL Stream](#2-perception-json--jsonl-stream)
  - [3. Optional Inputs (Visualization & Evaluation)](#3-optional-inputs-visualization--evaluation)
- [How to Use](#how-to-use)
  - [Python API](#python-api)
  - [CLI Tools](#cli-tools)
  - [Running Tests](#running-tests)
- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)

---

## Requirements

- **Python** 3.10+ (tested on Python 3.12)
- **Core dependencies** (`src/`):
  - `numpy`
  - `scipy`
  - `pyyaml`
- **Optional dependency** (for `tools/visualize.py`):
  - `opencv-python` (`cv2`)

```bash
pip install numpy scipy pyyaml opencv-python
```

---

## Required Inputs

The module does **not** run raw video object detection or pose estimation itself—it consumes structured per-frame perception predictions together with a camera configuration file.

### 1. Configuration YAML

Passed as a file path or Python `dict` to `AbandonedObjectModule`. See [`config/cam01.yaml`](config/cam01.yaml) for the default configuration, which includes:

- **`camera_id` & `process_hz`**: Camera identifier and target processing rate (frames are sub-sampled via `Timebase` to `process_hz`, default `10` Hz).
- **`bag_classes`**: Mapping of detector class IDs to bag names (defaults to COCO IDs `24: backpack`, `26: handbag`, `28: suitcase`).
- **`detection` & `entity`**: Confidence gates (`conf_enter`, `conf_keep`), duplicate box suppression (`dedupe_iou`, `dedupe_contain`), confirmation hits, TTLs, and hysteresis thresholds for `MOVING` / `STATIC` transitions.
- **`person` & `ground_scale`**: Ghost/exit TTLs and parameters for fitting standing person height $H(y)$ across image rows.
- **`interaction` & `ownership`**: Link-score thresholds for carry/pickup detection, `warmup_s` (to ignore static scenery present at stream start), provenance search window, and `orphan_policy` (`ignore` | `long_clock` | `alert_only_if_new`).
- **`presence` & `clock`**: Owner distance zones normalized by person height $H$ (`d_near_h`, `d_far_h`), confirmation delays, and unattended timers (`t_warn`, `t_alarm`, `vanish_grace`).
- **`events`**: Cooldowns, `repeat_alarm_min_interval`, `max_alarms_per_minute`, and optional `output_path`.
- **`use_pose`**: Feature flags for pose-assisted cues (`held`, `pickup`, `foot`, `height_ref`, `appearance`).

### 2. Perception JSON / JSONL Stream

Each frame passed to `AbandonedObjectModule.update(raw_frame_json)`—or each line in a `.jsonl` file passed to the CLI tools—must be a JSON object with the following structure (parsed by `StreamAdapter.parse` in [`src/adapter.py`](src/adapter.py)):

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `frame_id` | `int` | Yes | Sequential frame index. |
| `timestamp` | `float` | Recommended | Timestamp in seconds (falls back to `frame_id / fallback_fps` if omitted). |
| `frame_size` | `[int, int]` | Recommended | Frame `[width, height]` in pixels (defaults to `[1920, 1080]`). |
| `camera_id` | `str` | Optional | Overrides the configured `camera_id` if provided. |
| `people` | `list[dict]` | Yes | Person detections: `{index, track_id, confidence, xyxy: [x1, y1, x2, y2]}`. |
| `poses` | `list[dict]` | Optional | COCO-17 pose keypoints linked via `detection_index` or `track_id`: `{detection_index, track_id, keypoints: [[x, y, conf], ...]}` (17 entries). Used for ankle foot-points, standing posture validation, wrist proximity, and torso overlap; falls back to bounding boxes when absent. |
| `detections` | `list[dict]` | Yes | Object detections: `{class_id, class_name, confidence, xyxy: [x1, y1, x2, y2], track_id (optional)}`. Recognizes configured `bag_classes` (or `backpack`, `handbag`, `suitcase`) as target objects, and furniture (`bench` / `13`, `chair` / `56`, `couch` / `57`, `dining table` / `60`) as elevated support surfaces for parallax compensation. |

<details>
<summary>Example frame JSON record</summary>

```json
{
  "schema_version": "1.0",
  "camera_id": "cam01",
  "frame_id": 20,
  "timestamp": 2.0,
  "frame_size": [1920, 1080],
  "people": [
    {
      "index": 0,
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.9,
      "xyxy": [460.0, 400.0, 540.0, 750.0],
      "track_id": 1
    }
  ],
  "poses": [
    {
      "detection_index": 0,
      "track_id": 1,
      "keypoints": [[500.0, 435.0, 0.9], "... (17 COCO keypoints) ..."]
    }
  ],
  "detections": [
    {
      "index": 0,
      "class_id": 24,
      "class_name": "backpack",
      "confidence": 0.85,
      "xyxy": [480.0, 680.0, 520.0, 740.0],
      "track_id": 10
    }
  ]
}
```

</details>

### 3. Optional Inputs (Visualization & Evaluation)

- **Source video (`.mp4`)**: Optional argument (`--video`) for [`tools/visualize.py`](tools/visualize.py) to draw detections, skeletons, incident state badges, and alarm banners over the original footage (renders a synthetic black canvas if omitted).
- **Ground-truth CSV**: Required by [`eval/evaluate.py`](eval/evaluate.py) (`--gt`) alongside a directory of `<clip>_predictions.jsonl` files (`--results_dir`). Expected CSV columns: `clip,event_id,object_class,t_dropped,t_owner_left,outcome,notes` (where `outcome` is `"abandoned"` for positive clips).

---

## How to Use

> **Note on working directory:** The scripts in `tools/`, `eval/`, and `tests/` import `abandoned_object.src.*` and default `--config` to `abandoned_object/config/cam01.yaml`. Run CLI commands from the **parent directory** of `abandoned_object/` (or add its parent directory to `PYTHONPATH`).

### Python API

Feed perception frame dicts sequentially into `AbandonedObjectModule.update()`:

```python
import json
from abandoned_object.src.module import AbandonedObjectModule

module = AbandonedObjectModule(
    config_or_path="abandoned_object/config/cam01.yaml",
    output_events_path="outputs/events.json",  # optional (.json or .jsonl)
)

with open("path/to/stream_predictions.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        frame_json = json.loads(line)
        events = module.update(frame_json)

        for ev in events:
            # ev.event_stage is "warning", "alarm", or "resolved" (or "alert" for camera_anomaly)
            print(f"[{ev.event_stage.upper()}] {ev.incident_id}: {ev.description}")

# Export all accumulated events at the end of a stream
module.export_events_json("outputs/final_events.json")
```

Each emitted `Event` (defined in [`src/evidence.py`](src/evidence.py)) includes `event_type`, `event_stage`, `incident_id`, timestamps (`t_dropped`, `t_owner_left`, `t_warning`, `t_alarm`), `objects`, `owner`, `confidence`, `evidence` clip bounds, human-readable `description`, and `retrieval` keywords.

### CLI Tools

- **Replay a JSONL stream** ([`tools/replay.py`](tools/replay.py)):

  ```bash
  python abandoned_object/tools/replay.py path/to/predictions.jsonl \
      --config abandoned_object/config/cam01.yaml \
      --speed 0.0 \
      --output detected_events.json
  ```
  Use `--speed 1.0` for real-time playback or `0.0` for maximum speed.

- **Render a debug video overlay** ([`tools/visualize.py`](tools/visualize.py)):

  ```bash
  python abandoned_object/tools/visualize.py path/to/predictions.jsonl \
      --video path/to/source.mp4 \
      --out overlay_demo.mp4 \
      --config abandoned_object/config/cam01.yaml
  ```

- **Evaluate against ground truth** ([`eval/evaluate.py`](eval/evaluate.py)):

  ```bash
  python abandoned_object/eval/evaluate.py \
      --results_dir AOD_results \
      --gt AOD_results/ground_truth.csv \
      --config abandoned_object/config/cam01.yaml
  ```
  Prints per-clip results along with TP, FP, FN, TN, Precision, Recall, F1-score, and Mean Alert Delay.

### Running Tests

[`tests/test_pipeline.py`](tests/test_pipeline.py) uses [`tools/synth.py`](tools/synth.py) to verify core geometry helpers and synthetic scenarios (abandonment alarm, owner returning before alarm, bystander immunity, and worn backpacks):

```bash
python -m unittest abandoned_object/tests/test_pipeline.py
```

---

## Architecture Overview

`AbandonedObjectModule.update()` ([`src/module.py`](src/module.py)) processes each incoming frame through an 8-stage pipeline:

```text
Raw Frame JSON
   │
   ▼
1. StreamAdapter & Timebase (src/adapter.py)
   │  Normalizes detections/poses/furniture; sub-samples to process_hz
   ▼
2. GroundScaleModel (src/ground_scale.py)
   │  Fits linear perspective height H(y) = a*y + b from standing people
   ▼
3. PersonEntityManager & ObjectEntityManager (src/person_entities.py, src/object_entities.py)
   │  Decouples persistent entities from raw tracker IDs; suppresses duplicate
   │  boxes; classifies bag motion (MOVING <-> STATIC) with hysteresis
   ▼
4. InteractionAnalyzer (src/interaction.py)
   │  Scores person–bag links (wrists, torso overlap, co-motion); tracks HELD state
   ▼
5. OwnershipManager (src/ownership.py)
   │  Locks owner at static onset via carry history or spatial provenance;
   │  marks stream-start static bags as baseline scenery
   ▼
6. PresenceClassifier (src/presence.py)
   │  Measures locked owner distance in units of H with hysteresis
   │  (NEAR, MID, FAR, GONE, OCCLUDED, UNKNOWN, AMBIGUOUS)
   ▼
7. IncidentManager (src/incidents.py)
   │  Drives incident state machine & unattended clock:
   │  ATTENDED -> UNATTENDED -> WARNING -> ABANDONED -> RESOLVED
   ▼
8. EventManager (src/event_manager.py)
      Latches one-time alarms, suppresses bursts/repeats, guards against
      global camera motion anomalies, and emits Event records
```

Key design principles:
- **Tracker-ID decoupling:** Upstream tracker ID switches do not reset ownership or timers; `PersonEntityManager` and `ObjectEntityManager` maintain stable entity IDs (`E#`, `OB#`) across occlusions (`GHOST` / `LOST_OCCLUDED`) and re-entry.
- **Scale-invariant geometry:** `GroundScaleModel` estimates local standing person height $H(y)$ using Huber regression, eliminating manual 3D camera calibration while normalizing distances across foreground and background.
- **Bystander immunity:** Once `OwnershipManager` locks an owner when a bag becomes `STATIC`, strangers standing near the bag do not reset the unattended clock (unless `ownership.third_party_counts: true` is explicitly set).
- **Hysteresis & anti-spam:** Debounced transitions for static onset, `HELD` state, owner presence zones, and latched alarms prevent flickering alerts from bounding-box jitter or brief occlusions.

---

## Project Structure

```text
abandoned_object/
├── config/
│   └── cam01.yaml           # Camera pipeline parameters & thresholds
├── eval/
│   └── evaluate.py          # Dataset evaluation against ground_truth.csv
├── src/
│   ├── __init__.py
│   ├── adapter.py           # JSON stream parsing (Frame, PersonObs, ObjectObs) & Timebase
│   ├── event_manager.py     # Alarm latching, cooldowns, rate limits, camera anomaly guard
│   ├── evidence.py          # Structured Event dataclass & text/retrieval generation
│   ├── geometry.py          # Box helpers, IoU/IoA, normalized ground distance, pose helpers
│   ├── ground_scale.py      # Perspective standing-height model H(y)
│   ├── incidents.py         # Incident lifecycle state machine & unattended clock
│   ├── interaction.py       # Person–bag link scoring, HELD state, drop/pickup checks
│   ├── module.py            # Main AbandonedObjectModule orchestrator
│   ├── object_entities.py   # Object tracking, deduplication, static/moving hysteresis
│   ├── ownership.py         # Owner locking at drop, provenance fallback, baseline/orphan logic
│   ├── persistence.py       # Disk checkpointing (StatePersistence)
│   ├── person_entities.py   # Person entity tracking across ID switches & ghosts
│   └── presence.py          # Owner distance zoning & debounced hysteresis
├── tests/
│   └── test_pipeline.py     # Geometry & synthetic scenario unit tests
└── tools/
    ├── replay.py            # CLI stream replayer for .jsonl files
    ├── synth.py             # Synthetic COCO-17 scenario generator (S1, S2, S4, S12)
    └── visualize.py         # OpenCV overlay video renderer
```
