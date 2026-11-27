from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from .geometry import Box, point_distance
from .adapter import Frame
from .object_entities import ObjectEntity
from .person_entities import PersonEntity, PersonEntityManager
from .ownership import OwnershipRecord
from .incidents import Incident, IncidentState
from .evidence import Event, generate_description, generate_retrieval_keywords
from .ground_scale import GroundScaleModel


class EventManager:
    """
    Suppresses event spam, enforces latched one-time alarms, incident fingerprinting,
    spatial grouping of multiple bags, rate limiting, and camera anomaly guarding.
    """

    def __init__(self, config: Dict[str, Any], ground_scale: GroundScaleModel):
        self.config = config
        self.ground_scale = ground_scale

        evt_cfg = config.get("events", {})
        self.cooldown = float(evt_cfg.get("cooldown", 120.0))
        self.repeat_alarm_min_interval = float(evt_cfg.get("repeat_alarm_min_interval", 300.0))
        self.group_radius_h = float(evt_cfg.get("group_radius_h", 1.5))
        self.max_alarms_per_minute = int(evt_cfg.get("max_alarms_per_minute", 3))

        # Recent alarms history for rate limiting: [(timestamp, incident_id)]
        self.alarm_history: List[Tuple[float, str]] = []

        # Location-based alarm suppression: location_key -> last_alarm_t
        self.location_alarms: Dict[str, float] = {}

        # Closed incidents memory for reopening: fingerprint -> Incident
        self.recent_fingerprints: Dict[str, Tuple[float, Incident]] = {}

        # Pending events buffer to return on flush
        self.pending_events: List[Event] = []

    def _get_location_key(self, anchor: Tuple[float, float], h_local: float) -> str:
        # Quantize anchor coordinates into ground-scale grid cells
        cell_size = max(h_local * 1.0, 50.0)
        gx = int(anchor[0] / cell_size)
        gy = int(anchor[1] / cell_size)
        return f"{gx}_{gy}"

    def check_camera_anomaly(self, objects: List[ObjectEntity], t: float) -> bool:
        """Checks for camera shake/shift where all static objects suddenly move."""
        static_objs = [o for o in objects if o.motion_state.value == "STATIC" and o.anchor_center]
        if len(static_objs) >= 3:
            # Check if all anchors shifted simultaneously
            shifts = [
                point_distance(o.last_center, o.anchor_center) / max(o.last_box.width, 10.0)
                for o in static_objs
            ]
            if all(s > 0.5 for s in shifts):
                return True
        return False

    def process_transitions(
        self,
        frame: Frame,
        transitions: List[Tuple[Incident, str]],
        objects_by_id: Dict[str, ObjectEntity],
        ownership_by_id: Dict[str, OwnershipRecord],
        person_manager: PersonEntityManager,
    ) -> List[Event]:
        t = frame.t
        events_emitted: List[Event] = []

        # Check camera anomaly guard
        if self.check_camera_anomaly(list(objects_by_id.values()), t):
            anomaly_event = Event(
                schema_version="1.0",
                event_type="camera_anomaly",
                event_stage="alert",
                event_id=f"{frame.camera_id}-anomaly-{int(t)}",
                incident_id=f"{frame.camera_id}-anomaly",
                camera_id=frame.camera_id,
                t_dropped=None,
                t_owner_left=None,
                t_warning=None,
                t_alarm=t,
                objects=[],
                owner={},
                confidence={"overall": 1.0},
                flags=["global_motion_detected"],
                evidence={},
                description="Camera anomaly detected: global motion across all static objects.",
                retrieval={"text": "camera anomaly global motion", "keywords": ["camera_anomaly"]},
            )
            return [anomaly_event]

        # Rate-limiting cleanup (last 60 seconds)
        self.alarm_history = [item for item in self.alarm_history if (t - item[0]) <= 60.0]

        for inc, stage in transitions:
            # 1. Latched Alarm: Emit alarm exactly once
            if stage == "alarm":
                if inc.alarm_emitted:
                    continue

                # Rate limiting check
                if len(self.alarm_history) >= self.max_alarms_per_minute:
                    continue  # Suppress burst

                # Repeat alarm suppression at same location
                loc_key = "default"
                if inc.anchor_center:
                    h_local = self.ground_scale.get_h(inc.anchor_center[1])
                    loc_key = self._get_location_key(inc.anchor_center, h_local)
                    last_loc_alarm = self.location_alarms.get(loc_key)
                    if last_loc_alarm is not None and (t - last_loc_alarm) < self.repeat_alarm_min_interval:
                        continue  # Repeat alarm interval suppression

                inc.alarm_emitted = True
                self.alarm_history.append((t, inc.incident_id))
                if loc_key:
                    self.location_alarms[loc_key] = t

            elif stage == "warning":
                if inc.warning_emitted:
                    continue
                inc.warning_emitted = True

            elif stage == "resolved":
                if inc.resolved_emitted:
                    continue
                inc.resolved_emitted = True

            # Construct structured Event
            event_obj = self._build_event(inc, stage, t, objects_by_id, ownership_by_id, person_manager)
            if event_obj:
                events_emitted.append(event_obj)

        return events_emitted

    def _build_event(
        self,
        inc: Incident,
        stage: str,
        t: float,
        objects_by_id: Dict[str, ObjectEntity],
        ownership_by_id: Dict[str, OwnershipRecord],
        person_manager: PersonEntityManager,
    ) -> Optional[Event]:
        obj_entities = [objects_by_id[oid] for oid in inc.object_entity_ids if oid in objects_by_id]
        if not obj_entities:
            return None

        primary_obj = obj_entities[0]
        own_rec = ownership_by_id.get(primary_obj.entity_id) or OwnershipRecord()

        # Build objects description list
        objs_payload = []
        for o in obj_entities:
            objs_payload.append({
                "entity_id": o.entity_id,
                "class_group": o.class_group,
                "primary_class": o.primary_class,
                "class_votes": o.class_votes,
                "bbox": o.last_box.to_list(),
            })

        # Owner payload
        owner_payload = {
            "person_entity": own_rec.owner_entity or "unknown",
            "raw_track_ids": own_rec.raw_ids_seen,
            "method": own_rec.method,
            "confidence": own_rec.confidence,
        }

        # Confidence breakdown
        conf_detection = float(np.mean([o.hits / max(o.hits + 1, 1) for o in obj_entities]))
        conf_payload = {
            "overall": round(conf_detection * max(own_rec.confidence, 0.5), 2),
            "detection": round(conf_detection, 2),
            "ownership": round(own_rec.confidence, 2),
            "presence": 0.90 if stage == "alarm" else 0.70,
        }

        event_id = f"{inc.camera_id}-{inc.incident_id}-{stage}"
        desc = generate_description(
            stage=stage,
            obj_class=primary_obj.primary_class,
            location_desc=f"at ({int(primary_obj.last_center[0])}, {int(primary_obj.last_center[1])})",
            t_dropped=inc.t_dropped,
            t_left=inc.t_owner_left,
            t_current=t,
            resolution=inc.resolution_reason,
        )

        keywords = generate_retrieval_keywords(
            camera_id=inc.camera_id,
            obj_class=primary_obj.primary_class,
            stage=stage,
            resolution=inc.resolution_reason,
        )

        return Event(
            schema_version="1.0",
            event_type="abandoned_object",
            event_stage=stage,
            event_id=event_id,
            incident_id=inc.incident_id,
            camera_id=inc.camera_id,
            t_dropped=inc.t_dropped,
            t_owner_left=inc.t_owner_left,
            t_warning=inc.t_warning,
            t_alarm=inc.t_alarm,
            objects=objs_payload,
            owner=owner_payload,
            confidence=conf_payload,
            flags=[],
            evidence={
                "clip": {
                    "camera_id": inc.camera_id,
                    "t_start": (inc.t_dropped or t) - 10.0,
                    "t_end": t + 5.0,
                }
            },
            description=desc,
            retrieval={"text": desc, "keywords": keywords},
        )
