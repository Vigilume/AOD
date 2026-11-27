from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any

from .adapter import Frame
from .geometry import Box, point_distance
from .object_entities import ObjectEntity, ObjectMotionState, ObjectLifecycle
from .person_entities import PersonEntity, PersonEntityManager
from .ownership import OwnershipRecord
from .presence import PresenceClassifier, PresenceZone
from .evidence import Event, generate_description, generate_retrieval_keywords


class IncidentState(str, Enum):
    CANDIDATE = "CANDIDATE"
    ATTENDED = "ATTENDED"
    UNATTENDED = "UNATTENDED"
    WARNING = "WARNING"
    ABANDONED = "ABANDONED"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


@dataclass
class Incident:
    incident_id: str
    camera_id: str
    object_entity_ids: List[str]
    owner_entity_id: Optional[str]

    state: IncidentState = IncidentState.CANDIDATE
    t_dropped: Optional[float] = None
    t_owner_left: Optional[float] = None
    t_warning: Optional[float] = None
    t_alarm: Optional[float] = None
    t_resolved: Optional[float] = None
    resolution_reason: Optional[str] = None

    clock: float = 0.0  # Accumulated unattended seconds
    last_clock_tick_t: Optional[float] = None
    alarm_emitted: bool = False
    warning_emitted: bool = False
    resolved_emitted: bool = False
    anchor_center: Optional[Tuple[float, float]] = None


class IncidentManager:
    """
    Manages the lifecycle state machine and unattended clock for all active incidents.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        presence_classifier: PresenceClassifier,
        interaction: Optional[Any] = None,
    ):
        self.config = config
        self.presence = presence_classifier
        self.interaction = interaction

        clk_cfg = config.get("clock", {})
        self.t_warn = float(clk_cfg.get("t_warn", 15.0))
        self.t_alarm = float(clk_cfg.get("t_alarm", 30.0))
        self.t_orphan = float(clk_cfg.get("t_orphan", 120.0))
        self.vanish_grace = float(clk_cfg.get("vanish_grace", 60.0))

        self.next_incident_idx = 1
        self.incidents: Dict[str, Incident] = {}

    def _next_incident_id(self, camera_id: str) -> str:
        iid = f"{camera_id}-inc-{self.next_incident_idx:06d}"
        self.next_incident_idx += 1
        return iid

    def update(
        self,
        frame: Frame,
        objects: List[ObjectEntity],
        persons: List[PersonEntity],
        ownership_map: Dict[str, OwnershipRecord],
        person_manager: PersonEntityManager,
    ) -> List[Tuple[Incident, str]]:
        """
        Updates incident state machines.
        Returns transitions as a list of (Incident, transition_event_stage).
        """
        t = frame.t
        transitions: List[Tuple[Incident, str]] = []

        # 1. Spawn or link incidents for static objects
        for obj in objects:
            if obj.is_baseline:
                continue

            own_rec = ownership_map.get(obj.entity_id)
            if not own_rec:
                continue

            # Check orphan policy
            if own_rec.is_orphan and self.config.get("ownership", {}).get("orphan_policy") == "ignore":
                continue

            if obj.motion_state == ObjectMotionState.STATIC and obj.incident_id is None:
                # Check if an existing open incident is already at this anchor location
                existing_inc = None
                for ex_inc in self.incidents.values():
                    if ex_inc.state not in {IncidentState.CLOSED, IncidentState.RESOLVED} and ex_inc.anchor_center:
                        h_local = self.presence.ground_scale.get_h(ex_inc.anchor_center[1])
                        if point_distance(obj.last_center, ex_inc.anchor_center) <= 0.8 * h_local:
                            existing_inc = ex_inc
                            break

                if existing_inc:
                    obj.incident_id = existing_inc.incident_id
                    if obj.entity_id not in existing_inc.object_entity_ids:
                        existing_inc.object_entity_ids.append(obj.entity_id)
                else:
                    inc_id = self._next_incident_id(frame.camera_id)
                    obj.incident_id = inc_id
                    inc = Incident(
                        incident_id=inc_id,
                        camera_id=frame.camera_id,
                        object_entity_ids=[obj.entity_id],
                        owner_entity_id=own_rec.owner_entity,
                        state=IncidentState.ATTENDED,
                        t_dropped=obj.static_onset_t or t,
                        anchor_center=obj.anchor_center or obj.last_center,
                    )
                    self.incidents[inc_id] = inc

        # 2. Update existing incidents
        for inc in list(self.incidents.values()):
            if inc.state in {IncidentState.RESOLVED, IncidentState.CLOSED}:
                continue

            # Retrieve associated object entity
            primary_obj = next(
                (o for o in objects if o.entity_id in inc.object_entity_ids and o.lifecycle != ObjectLifecycle.VANISHED), None
            )

            # Check if object vanished permanently beyond grace
            if primary_obj is None:
                if inc.t_dropped and (t - inc.t_dropped) > self.vanish_grace:
                    inc.state = IncidentState.RESOLVED
                    inc.resolution_reason = "object_vanished"
                    inc.t_resolved = t
                    transitions.append((inc, "resolved"))
                    continue
                # If temporarily missed by detector, synthesize anchor box so presence tracking continues
                if inc.anchor_center:
                    ax, ay = inc.anchor_center
                    dummy_box = Box(ax - 25, ay - 25, ax + 25, ay + 25)
                    primary_obj = ObjectEntity(
                        entity_id=inc.object_entity_ids[0],
                        last_box=dummy_box,
                        last_center=inc.anchor_center,
                        anchor_center=inc.anchor_center,
                        motion_state=ObjectMotionState.STATIC,
                    )
                else:
                    continue

            # Check if object moved / was picked up
            if primary_obj.motion_state == ObjectMotionState.MOVING:
                is_picked_up = False
                picker_id = None
                if self.interaction:
                    is_picked_up, picker_id = self.interaction.check_pickup(
                        primary_obj.entity_id, t, persons
                    )

                if is_picked_up and picker_id:
                    if picker_id == inc.owner_entity_id:
                        inc.resolution_reason = "picked_up_by_owner"
                    else:
                        inc.resolution_reason = "picked_up_by_other"

                    inc.state = IncidentState.RESOLVED
                    inc.t_resolved = t
                    transitions.append((inc, "resolved"))
                    continue
                else:
                    # Bounding box jitter or temporary detector displacement
                    # Revert object back to static anchor if still in proximity
                    if inc.anchor_center:
                        anchor_disp = point_distance(primary_obj.last_center, inc.anchor_center)
                        if anchor_disp <= primary_obj.last_box.width * 1.5:
                            primary_obj.motion_state = ObjectMotionState.STATIC
                            primary_obj.last_center = inc.anchor_center

            own_rec = ownership_map.get(primary_obj.entity_id)
            if not own_rec:
                continue

            # Presence evaluation
            zone, dist_h, first_far_t = self.presence.update(
                frame, primary_obj, own_rec, person_manager
            )

            # State machine & clock accumulation
            dt = max(0.0, t - (inc.last_clock_tick_t or t))
            inc.last_clock_tick_t = t

            if zone in {PresenceZone.FAR, PresenceZone.GONE}:
                if inc.state == IncidentState.ATTENDED:
                    inc.state = IncidentState.UNATTENDED
                    inc.t_owner_left = first_far_t or t
                    # Retroactive clock start
                    inc.clock = max(0.0, t - (first_far_t or t))
                else:
                    inc.clock += dt

                # Check transitions
                if inc.clock >= self.t_warn and inc.state == IncidentState.UNATTENDED:
                    inc.state = IncidentState.WARNING
                    inc.t_warning = t
                    transitions.append((inc, "warning"))

                if inc.clock >= self.t_alarm and inc.state in {IncidentState.UNATTENDED, IncidentState.WARNING}:
                    inc.state = IncidentState.ABANDONED
                    inc.t_alarm = t
                    transitions.append((inc, "alarm"))

            elif zone == PresenceZone.NEAR:
                # Reset clock on confirmed owner return
                if inc.state in {IncidentState.WARNING, IncidentState.ABANDONED}:
                    inc.state = IncidentState.RESOLVED
                    inc.resolution_reason = "owner_returned"
                    inc.t_resolved = t
                    transitions.append((inc, "resolved"))
                elif inc.state == IncidentState.UNATTENDED:
                    inc.state = IncidentState.ATTENDED
                    inc.clock = 0.0
                    inc.t_owner_left = None

            elif zone == PresenceZone.MID:
                # Section 9.2: A running clock keeps running through MID (hysteresis band)
                if inc.state in {IncidentState.UNATTENDED, IncidentState.WARNING, IncidentState.ABANDONED}:
                    inc.clock += dt

                    if inc.clock >= self.t_warn and inc.state == IncidentState.UNATTENDED:
                        inc.state = IncidentState.WARNING
                        inc.t_warning = t
                        transitions.append((inc, "warning"))

                    if inc.clock >= self.t_alarm and inc.state in {IncidentState.UNATTENDED, IncidentState.WARNING}:
                        inc.state = IncidentState.ABANDONED
                        inc.t_alarm = t
                        transitions.append((inc, "alarm"))

            elif zone in {PresenceZone.OCCLUDED, PresenceZone.UNKNOWN, PresenceZone.AMBIGUOUS}:
                # HOLD current mode; pause clock accumulation
                pass

        return transitions
