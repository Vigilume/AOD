from __future__ import annotations
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import Box, point_distance
from .adapter import PersonObs, Frame
from .ground_scale import GroundScaleModel


class PersonState(str, Enum):
    ACTIVE = "ACTIVE"
    GHOST = "GHOST"
    EXITED = "EXITED"
    DISCARDED = "DISCARDED"


@dataclass
class PersonEntity:
    entity_id: str
    raw_ids_seen: Set[int] = field(default_factory=set)

    # Spatial & kinematic state
    last_box: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    last_foot: Tuple[float, float] = (0.0, 0.0)
    velocity: Tuple[float, float] = (0.0, 0.0)  # px/s
    last_kp: Optional[np.ndarray] = None
    foot_quality: str = "bbox"
    truncated: bool = False

    # Timing & lifecycle
    state: PersonState = PersonState.ACTIVE
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    ghost_start_t: Optional[float] = None
    exited_t: Optional[float] = None
    trajectory: List[Tuple[float, Tuple[float, float]]] = field(default_factory=list)  # [(t, foot)]

    # Proximity intent (Appendix C.1)
    entered_near_bag: bool = False

    def get_predicted_foot(self, t: float) -> Tuple[float, float]:
        """Predicts foot location using decaying velocity for ghosts."""
        dt = max(0.0, t - self.last_seen_t)
        decay = math.exp(-0.5 * dt)
        return (
            self.last_foot[0] + self.velocity[0] * dt * decay,
            self.last_foot[1] + self.velocity[1] * dt * decay,
        )


class PersonEntityManager:
    """
    Tracks person entities across ID switches, occlusions (ghosts), and scene exits.
    Decouples ownership logic from tracker-level ID fragmentation.
    """

    def __init__(self, config: Dict[str, Any], ground_scale: GroundScaleModel):
        self.config = config
        self.ground_scale = ground_scale
        p_cfg = config.get("person", {})

        self.ghost_ttl = float(p_cfg.get("ghost_ttl", 10.0))
        self.exited_ttl = float(p_cfg.get("exited_ttl", 300.0))
        self.max_speed_h = float(p_cfg.get("max_speed_h_per_s", 1.5))
        self.border_margin = float(config.get("border_margin", 8.0))

        self.next_entity_idx = 1
        self.entities: Dict[str, PersonEntity] = {}

    def _next_id(self) -> str:
        eid = f"E{self.next_entity_idx}"
        self.next_entity_idx += 1
        return eid

    def is_near_border(self, box: Box, frame_size: Tuple[int, int]) -> bool:
        w, h = frame_size
        return (
            box.x1 <= self.border_margin
            or box.y1 <= self.border_margin
            or box.x2 >= (w - self.border_margin)
            or box.y2 >= (h - self.border_margin)
        )

    def update(self, frame: Frame) -> List[PersonEntity]:
        t = frame.t
        observations = frame.persons
        w, h = frame.size

        # 1. Update ground scale model with untruncated standing observations
        for obs in observations:
            self.ground_scale.add_sample(
                ground_y=obs.foot[1],
                box_height=obs.box.height,
                box_width=obs.box.width,
                truncated=obs.truncated,
                kp=obs.kp,
            )

        # 2. Match active & ghost entities against frame observations
        cand_entities = [
            e for e in self.entities.values()
            if e.state in {PersonState.ACTIVE, PersonState.GHOST}
        ]
        matched_obs_indices = set()
        matched_ent_ids = set()

        if cand_entities and observations:
            cost_matrix = np.full((len(cand_entities), len(observations)), 1e6, dtype=np.float32)

            for i, ent in enumerate(cand_entities):
                pred_foot = ent.get_predicted_foot(t)
                h_local = self.ground_scale.get_h(pred_foot[1])

                # Dynamic gating radius (increases for ghosts)
                ghost_age = (t - ent.ghost_start_t) if ent.state == PersonState.GHOST and ent.ghost_start_t else 0.0
                gate_radius_px = (0.8 + self.max_speed_h * ghost_age) * h_local

                for j, obs in enumerate(observations):
                    dist_px = point_distance(pred_foot, obs.foot)
                    if dist_px <= gate_radius_px:
                        norm_dist = dist_px / max(h_local, 20.0)
                        # Box height ratio penalty
                        h_ratio = abs(obs.box.height - ent.last_box.height) / max(ent.last_box.height, 20.0)
                        cost = norm_dist + 0.3 * h_ratio

                        # Raw ID bonus
                        if obs.raw_id in ent.raw_ids_seen:
                            cost -= 0.2

                        cost_matrix[i, j] = cost

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 1.5:  # Assignment threshold
                    ent = cand_entities[r]
                    obs = observations[c]

                    # Check for impossible single-frame jump (> 2.5 H)
                    h_local = self.ground_scale.get_h(ent.last_foot[1])
                    if point_distance(ent.last_foot, obs.foot) > 2.5 * h_local and (t - ent.last_seen_t) < 0.2:
                        continue  # Suspected identity swap, skip matching

                    self._update_matched_entity(ent, obs, t)
                    matched_ent_ids.add(ent.entity_id)
                    matched_obs_indices.add(c)

        # 3. Spawn new entities for unmatched observations (or check EXITED stitching)
        for j, obs in enumerate(observations):
            if j in matched_obs_indices:
                continue

            new_ent = PersonEntity(
                entity_id=self._next_id(),
                raw_ids_seen={obs.raw_id},
                last_box=obs.box,
                last_foot=obs.foot,
                last_kp=obs.kp,
                foot_quality=obs.foot_quality,
                truncated=obs.truncated,
                state=PersonState.ACTIVE,
                first_seen_t=t,
                last_seen_t=t,
            )
            new_ent.trajectory.append((t, obs.foot))
            self.entities[new_ent.entity_id] = new_ent

        # 4. Handle unmatched entities (transition ACTIVE -> GHOST or EXITED)
        for ent in cand_entities:
            if ent.entity_id in matched_ent_ids:
                continue

            age_unmatched = t - ent.last_seen_t

            if ent.state == PersonState.ACTIVE:
                # Check if last seen near border
                if self.is_near_border(ent.last_box, (w, h)):
                    ent.state = PersonState.EXITED
                    ent.exited_t = t
                else:
                    ent.state = PersonState.GHOST
                    ent.ghost_start_t = t
            elif ent.state == PersonState.GHOST:
                if (t - (ent.ghost_start_t or t)) > self.ghost_ttl:
                    ent.state = PersonState.DISCARDED

        # 5. Purge expired EXITED and DISCARDED entities
        expired_ids = []
        for eid, ent in self.entities.items():
            if ent.state == PersonState.EXITED and (t - (ent.exited_t or t)) > self.exited_ttl:
                expired_ids.append(eid)
            elif ent.state == PersonState.DISCARDED and (t - ent.last_seen_t) > 60.0:
                expired_ids.append(eid)

        for eid in expired_ids:
            self.entities.pop(eid, None)

        return [e for e in self.entities.values() if e.state in {PersonState.ACTIVE, PersonState.GHOST}]

    def _update_matched_entity(self, ent: PersonEntity, obs: PersonObs, t: float):
        dt = max(1e-4, t - ent.last_seen_t)
        ent.velocity = (
            (obs.foot[0] - ent.last_foot[0]) / dt,
            (obs.foot[1] - ent.last_foot[1]) / dt,
        )
        ent.last_box = obs.box
        ent.last_foot = obs.foot
        ent.last_kp = obs.kp
        ent.foot_quality = obs.foot_quality
        ent.truncated = obs.truncated
        ent.raw_ids_seen.add(obs.raw_id)
        ent.last_seen_t = t
        ent.state = PersonState.ACTIVE
        ent.ghost_start_t = None
        ent.exited_t = None
        ent.trajectory.append((t, obs.foot))

        # Keep trajectory history bounded (last 60s)
        ent.trajectory = [pt for pt in ent.trajectory if (t - pt[0]) <= 60.0]
