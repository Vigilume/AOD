from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np

from .geometry import point_distance
from .adapter import Frame
from .object_entities import ObjectEntity, ObjectMotionState
from .person_entities import PersonEntity, PersonEntityManager
from .interaction import InteractionAnalyzer
from .ground_scale import GroundScaleModel


@dataclass
class OwnershipRecord:
    owner_entity: Optional[str] = None
    raw_ids_seen: List[int] = field(default_factory=list)
    method: str = "unknown"  # "carry" | "provenance" | "unknown"
    confidence: float = 0.0
    candidates: List[str] = field(default_factory=list)
    locked_at: Optional[float] = None
    is_orphan: bool = False
    is_baseline: bool = False


class OwnershipManager:
    """
    Assigns and locks object ownership at drop onset. Protects ownership against
    bystanders, manages provenance searches for pre-existing objects, and enforces
    orphan policies.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        ground_scale: GroundScaleModel,
        interaction: InteractionAnalyzer,
    ):
        self.config = config
        self.ground_scale = ground_scale
        self.interaction = interaction

        own_cfg = config.get("ownership", {})
        self.third_party_counts = bool(own_cfg.get("third_party_counts", False))
        self.orphan_policy = str(own_cfg.get("orphan_policy", "ignore"))
        self.warmup_s = float(own_cfg.get("warmup_s", 30.0))
        self.prov_window = float(own_cfg.get("prov_window", 10.0))
        self.prov_dist_h = float(own_cfg.get("prov_dist_h", 0.8))

        self.stream_start_t: Optional[float] = None
        self.records: Dict[str, OwnershipRecord] = {}

    def get_ownership(self, obj_id: str) -> Optional[OwnershipRecord]:
        return self.records.get(obj_id)

    def update(
        self,
        frame: Frame,
        objects: List[ObjectEntity],
        links: Dict[str, Dict[str, float]],
        persons: List[PersonEntity],
        person_manager: PersonEntityManager,
    ):
        t = frame.t
        if self.stream_start_t is None:
            self.stream_start_t = t

        is_in_warmup = (t - self.stream_start_t) <= self.warmup_s

        for obj in objects:
            rec = self.records.setdefault(obj.entity_id, OwnershipRecord())

            # If already locked, ownership does not change unless explicitly picked up
            if rec.locked_at is not None:
                continue

            # Drop trigger: object transitioned to STATIC
            if obj.motion_state == ObjectMotionState.STATIC and obj.static_onset_t:
                # 1. Attempt carrier lookup from link history
                carrier_id, score, candidates = self.interaction.find_carrier_at_drop(
                    obj.entity_id, obj.static_onset_t
                )

                if carrier_id:
                    rec.owner_entity = carrier_id
                    rec.method = "carry"
                    rec.confidence = score
                    rec.candidates = candidates
                    rec.locked_at = obj.static_onset_t
                    rec.is_baseline = False
                    obj.is_baseline = False
                    if carrier_id in person_manager.entities:
                        rec.raw_ids_seen = sorted(list(person_manager.entities[carrier_id].raw_ids_seen))
                    continue

                # 2. Provenance fallback: object first detected static without carry history
                prov_owner, prov_score = self._search_provenance(obj, person_manager, t)
                if prov_owner:
                    rec.owner_entity = prov_owner
                    rec.method = "provenance"
                    rec.confidence = prov_score
                    rec.candidates = [prov_owner]
                    rec.locked_at = obj.static_onset_t or t
                    rec.is_baseline = False
                    obj.is_baseline = False
                    if prov_owner in person_manager.entities:
                        rec.raw_ids_seen = sorted(list(person_manager.entities[prov_owner].raw_ids_seen))
                    continue

                # 3. No carrier found: check if already present at stream start (baseline scenery)
                is_stream_start = (obj.first_seen_t - self.stream_start_t) <= self.warmup_s
                if is_stream_start:
                    rec.is_baseline = True
                    obj.is_baseline = True
                else:
                    rec.is_orphan = True
                    rec.method = "unknown"
                    rec.locked_at = obj.static_onset_t or t

    def _search_provenance(
        self,
        obj: ObjectEntity,
        person_manager: PersonEntityManager,
        current_t: float,
    ) -> Tuple[Optional[str], float]:
        """
        Searches trajectory history for a person who stood at the bag location
        in the prov_window seconds before it appeared and then moved away.
        """
        # Reject border-truncated objects from provenance linking
        box = obj.last_box
        if box.x1 <= 10.0 or box.y1 <= 10.0 or box.x2 >= 1910.0 or box.y2 >= 1070.0:
            return (None, 0.0)

        obj_ground = obj.last_box.ground_point
        h_local = self.ground_scale.get_h(obj_ground[1])
        max_dist_px = self.prov_dist_h * h_local

        best_cand: Optional[str] = None
        best_departure_dist = 0.0

        for p_id, p_ent in person_manager.entities.items():
            # Check trajectory points within prov_window before obj detection
            was_near = False
            for pt_t, pt_foot in p_ent.trajectory:
                if (obj.first_seen_t - self.prov_window) <= pt_t <= obj.first_seen_t:
                    if point_distance(pt_foot, obj_ground) <= max_dist_px:
                        was_near = True
                        break

            if was_near:
                # Check that person subsequently moved away
                cur_dist = point_distance(p_ent.last_foot, obj_ground)
                if cur_dist > max_dist_px and cur_dist > best_departure_dist:
                    best_cand = p_id
                    best_departure_dist = cur_dist

        if best_cand:
            return (best_cand, 0.65)  # Provenance confidence ceiling

        return (None, 0.0)
