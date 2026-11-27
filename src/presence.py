from __future__ import annotations
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from .geometry import Box, compute_normalized_distance, point_distance
from .adapter import Frame
from .object_entities import ObjectEntity
from .person_entities import PersonEntity, PersonState, PersonEntityManager
from .ground_scale import GroundScaleModel
from .ownership import OwnershipRecord


class PresenceZone(str, Enum):
    NEAR = "NEAR"
    MID = "MID"
    FAR = "FAR"
    GONE = "GONE"
    OCCLUDED = "OCCLUDED"
    UNKNOWN = "UNKNOWN"
    AMBIGUOUS = "AMBIGUOUS"


class PresenceClassifier:
    """
    Classifies owner distance and presence state (NEAR, MID, FAR, GONE, OCCLUDED, UNKNOWN)
    with debounced confirmation times (hysteresis).
    """

    def __init__(self, config: Dict[str, Any], ground_scale: GroundScaleModel):
        self.config = config
        self.ground_scale = ground_scale

        pres_cfg = config.get("presence", {})
        self.d_near_h = float(pres_cfg.get("d_near_h", 1.2))
        self.d_far_h = float(pres_cfg.get("d_far_h", 1.8))
        self.far_confirm_time = float(pres_cfg.get("far_confirm", 2.0))
        self.near_confirm_time = float(pres_cfg.get("near_confirm", 1.5))
        self.occ_grace = float(pres_cfg.get("occ_grace", 8.0))
        self.pause_max = float(pres_cfg.get("pause_max", 20.0))

        # Tracking state per incident/object:
        # obj_id -> {last_confirmed_zone, pending_zone, pending_start_t, first_far_t}
        self.states: Dict[str, Dict[str, Any]] = {}

    def update(
        self,
        frame: Frame,
        obj: ObjectEntity,
        ownership: OwnershipRecord,
        person_manager: PersonEntityManager,
    ) -> Tuple[PresenceZone, float, Optional[float]]:
        """
        Evaluates presence for the locked owner.
        Returns: (confirmed_presence_zone, distance_in_H, first_far_crossing_t)
        """
        t = frame.t
        st = self.states.setdefault(
            obj.entity_id,
            {
                "confirmed_zone": PresenceZone.NEAR,
                "pending_zone": None,
                "pending_start_t": None,
                "first_far_t": None,
                "unknown_start_t": None,
            },
        )

        owner_id = ownership.owner_entity
        candidates = ownership.candidates or ([owner_id] if owner_id else [])

        # If no owner identified (orphan), handle via orphan policy outside
        if not owner_id or not candidates:
            return (PresenceZone.UNKNOWN, float("inf"), None)

        # Evaluate candidate presence (if ambiguous, best candidate determines presence)
        best_zone = PresenceZone.UNKNOWN
        min_dist_h = float("inf")

        for cid in candidates:
            ent = person_manager.entities.get(cid)
            zone, dist_h = self._classify_entity_raw(ent, obj, frame.support_boxes, t)
            if dist_h <= min_dist_h or best_zone == PresenceZone.UNKNOWN:
                min_dist_h = dist_h
                best_zone = zone

        # Check Appendix C.1: Only if third_party_counts is explicitly enabled
        if self.config.get("ownership", {}).get("third_party_counts", False):
            if best_zone in {PresenceZone.FAR, PresenceZone.GONE}:
                for other_id, other_ent in person_manager.entities.items():
                    if other_ent.state == PersonState.ACTIVE and other_id not in candidates:
                        _, other_dist = self._classify_entity_raw(other_ent, obj, frame.support_boxes, t)
                        if other_dist <= self.d_near_h:
                            best_zone = PresenceZone.AMBIGUOUS
                            break

        # Apply debounced confirmation hysteresis
        confirmed = st["confirmed_zone"]

        if best_zone in {PresenceZone.FAR, PresenceZone.GONE}:
            if st["first_far_t"] is None:
                st["first_far_t"] = t

            if confirmed not in {PresenceZone.FAR, PresenceZone.GONE}:
                if st["pending_zone"] != best_zone:
                    st["pending_zone"] = best_zone
                    st["pending_start_t"] = t
                elif (t - st["pending_start_t"]) >= self.far_confirm_time:
                    confirmed = best_zone
                    st["confirmed_zone"] = best_zone
                    st["pending_zone"] = None
            else:
                confirmed = best_zone
                st["confirmed_zone"] = best_zone

        elif best_zone == PresenceZone.NEAR:
            st["first_far_t"] = None
            if confirmed != PresenceZone.NEAR:
                if st["pending_zone"] != PresenceZone.NEAR:
                    st["pending_zone"] = PresenceZone.NEAR
                    st["pending_start_t"] = t
                elif (t - st["pending_start_t"]) >= self.near_confirm_time:
                    confirmed = PresenceZone.NEAR
                    st["confirmed_zone"] = PresenceZone.NEAR
                    st["pending_zone"] = None
        else:
            # MID, OCCLUDED, UNKNOWN, AMBIGUOUS: hold current confirmed mode
            st["pending_zone"] = None
            st["pending_start_t"] = None

        return (confirmed, min_dist_h, st["first_far_t"])

    def _classify_entity_raw(
        self,
        ent: Optional[PersonEntity],
        obj: ObjectEntity,
        support_boxes: List[Box],
        t: float,
    ) -> Tuple[PresenceZone, float]:
        if ent is None:
            return (PresenceZone.GONE, 9999.0)

        if ent.state == PersonState.EXITED:
            return (PresenceZone.GONE, 9999.0)

        # Find any support furniture the bag is placed on (Appendix C.2)
        sup_box = None
        for sb in support_boxes:
            if sb.contains_point(obj.last_box.center) or (sb.y1 <= obj.last_box.y2 <= sb.y2 + 20):
                sup_box = sb
                break

        h_local = self.ground_scale.get_h(obj.last_box.ground_point[1])
        foot_pt = ent.get_predicted_foot(t) if ent.state == PersonState.GHOST else ent.last_foot
        dist_h = compute_normalized_distance(
            person_foot=foot_pt,
            object_ground=obj.last_box.ground_point,
            h_local=h_local,
            support_box=sup_box,
        )

        if ent.state == PersonState.ACTIVE:
            if dist_h <= self.d_near_h:
                return (PresenceZone.NEAR, dist_h)
            elif dist_h >= self.d_far_h:
                return (PresenceZone.FAR, dist_h)
            else:
                return (PresenceZone.MID, dist_h)

        elif ent.state == PersonState.GHOST:
            ghost_age = (t - ent.ghost_start_t) if ent.ghost_start_t else 0.0
            if ghost_age <= self.occ_grace:
                return (PresenceZone.OCCLUDED, dist_h)
            else:
                if dist_h >= self.d_far_h:
                    return (PresenceZone.FAR, dist_h)
                else:
                    return (PresenceZone.UNKNOWN, dist_h)

        return (PresenceZone.GONE, float("inf"))
