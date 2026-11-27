from __future__ import annotations
import json
import os
import yaml
from typing import Dict, List, Optional, Any, Union

from .adapter import StreamAdapter, Timebase, Frame
from .ground_scale import GroundScaleModel
from .person_entities import PersonEntityManager, PersonEntity
from .object_entities import ObjectEntityManager, ObjectEntity
from .interaction import InteractionAnalyzer
from .ownership import OwnershipManager
from .presence import PresenceClassifier
from .incidents import IncidentManager
from .event_manager import EventManager
from .evidence import Event
from .persistence import StatePersistence


class AbandonedObjectModule:
    """
    Main entry point for the Abandoned Object Detection event recognition system.
    Processes a continuous stream of perception JSON records and outputs structured incident events.
    """

    def __init__(
        self,
        config_or_path: Union[Dict[str, Any], str],
        output_events_path: Optional[str] = None,
    ):
        if isinstance(config_or_path, str):
            with open(config_or_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = config_or_path

        # Output events path
        self.output_events_path = output_events_path or self.config.get("events", {}).get("output_path")
        self.detected_events: List[Event] = []

        # Subsystems
        self.adapter = StreamAdapter(self.config)
        proc_hz = float(self.config.get("process_hz", 10.0))
        self.timebase = Timebase(process_hz=proc_hz)

        gs_cfg = self.config.get("person", {}).get("ground_scale", {})
        self.ground_scale = GroundScaleModel(
            min_samples=int(gs_cfg.get("min_samples", 30)),
            vertical_stretch=float(gs_cfg.get("vertical_stretch", 1.0)),
        )

        self.people = PersonEntityManager(self.config, self.ground_scale)
        self.objects = ObjectEntityManager(self.config)
        self.interaction = InteractionAnalyzer(self.config, self.ground_scale)
        self.ownership = OwnershipManager(self.config, self.ground_scale, self.interaction)
        self.presence = PresenceClassifier(self.config, self.ground_scale)
        self.incidents = IncidentManager(self.config, self.presence, self.interaction)
        self.events = EventManager(self.config, self.ground_scale)
        self.persistence = StatePersistence(self.config.get("checkpoint_path"))

    def update(self, raw_frame_json: Dict[str, Any]) -> List[Event]:
        """
        Processes one perception frame record.
        Returns a list of Events emitted on state transitions during this frame.
        """
        # 1. Parse and validate input JSON
        frame = self.adapter.parse(raw_frame_json)

        # 2. Downsampling / rate check
        if not self.timebase.accept(frame):
            return []

        # 3. Update Person Entities (decoupled from raw tracker IDs)
        active_persons = self.people.update(frame)

        # 4. Update Object Entities (duplicate suppression, position matching, static/moving)
        active_objects = self.objects.update(frame, frame.persons)

        # 5. Interaction Analysis (wrist/torso linking, HELD state)
        links = self.interaction.update(frame, active_persons, active_objects)

        # 6. Ownership Management (locking owner at drop, provenance search)
        self.ownership.update(frame, active_objects, links, active_persons, self.people)

        # 7. Incident State Machine & Unattended Clocks
        transitions = self.incidents.update(
            frame,
            active_objects,
            active_persons,
            self.ownership.records,
            self.people,
        )

        # 8. Event Management (latched alarms, cooldowns, grouping, rate limits)
        objs_by_id = {o.entity_id: o for o in active_objects}
        events = self.events.process_transitions(
            frame,
            transitions,
            objs_by_id,
            self.ownership.records,
            self.people,
        )

        if events:
            for ev in events:
                self.detected_events.append(ev)
                self._record_event_to_disk(ev)

        return events

    def _record_event_to_disk(self, ev: Event):
        if not self.output_events_path:
            return

        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.output_events_path)), exist_ok=True)
            if self.output_events_path.endswith(".jsonl"):
                with open(self.output_events_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev.to_dict()) + "\n")
            else:
                # Update entire JSON list
                all_dicts = [e.to_dict() for e in self.detected_events]
                with open(self.output_events_path, "w", encoding="utf-8") as f:
                    json.dump(all_dicts, f, indent=2)
        except Exception:
            pass

    def export_events_json(self, output_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Exports all detected events to a formatted JSON file.
        """
        target_path = output_path or self.output_events_path or "detected_events.json"
        all_dicts = [e.to_dict() for e in self.detected_events]
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(all_dicts, f, indent=2)
        return all_dicts

    def clear_events(self):
        """Clears the accumulated event log."""
        self.detected_events.clear()
