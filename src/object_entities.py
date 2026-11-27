from __future__ import annotations
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import Box, iou, ioa, point_distance
from .adapter import ObjectObs, PersonObs, Frame


class ObjectLifecycle(str, Enum):
    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    LOST_OCCLUDED = "LOST_OCCLUDED"
    LOST_MISSED = "LOST_MISSED"
    VANISHED = "VANISHED"


class ObjectMotionState(str, Enum):
    MOVING = "MOVING"
    STATIC = "STATIC"


@dataclass
class ObjectEntity:
    entity_id: str
    class_group: str = "bag"
    class_votes: Dict[str, float] = field(default_factory=dict)
    raw_ids_seen: Set[int] = field(default_factory=set)

    # Spatial state
    last_box: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    last_center: Tuple[float, float] = (0.0, 0.0)
    velocity: Tuple[float, float] = (0.0, 0.0)  # px/s
    last_seen_t: float = 0.0
    first_seen_t: float = 0.0
    hits: int = 1
    recent_centers: List[Tuple[float, Tuple[float, float]]] = field(default_factory=list)  # [(t, (cx, cy))]

    # Lifecycle & Motion
    lifecycle: ObjectLifecycle = ObjectLifecycle.TENTATIVE
    motion_state: ObjectMotionState = ObjectMotionState.MOVING
    anchor_center: Optional[Tuple[float, float]] = None
    static_onset_t: Optional[float] = None
    displacement_history: List[Tuple[float, float]] = field(default_factory=list)  # [(t, disp_from_anchor)]

    # Incident association
    incident_id: Optional[str] = None
    is_baseline: bool = False

    def update_class_vote(self, class_name: str, conf: float):
        if not class_name:
            class_name = "bag"
        self.class_votes[class_name] = self.class_votes.get(class_name, 0.0) + conf

    @property
    def primary_class(self) -> str:
        if not self.class_votes:
            return "bag"
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]


class ObjectEntityManager:
    """
    Manages object entity lifecycle, position-based tracking, duplicate suppression,
    hysteresis-based static/moving classification, and resurrection.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        det_cfg = config.get("detection", {})
        ent_cfg = config.get("entity", {})
        stat_cfg = ent_cfg.get("static", {})

        self.conf_enter = float(det_cfg.get("conf_enter", 0.28))
        self.conf_keep = float(det_cfg.get("conf_keep", 0.15))
        self.dedupe_iou = float(det_cfg.get("dedupe_iou", 0.5))
        self.dedupe_contain = float(det_cfg.get("dedupe_contain", 0.8))

        self.confirm_hits = int(ent_cfg.get("confirm_hits", 5))
        self.missed_ttl = float(ent_cfg.get("missed_ttl", 5.0))
        self.occluded_ttl = float(ent_cfg.get("occluded_ttl", 15.0))
        self.resurrect_window = float(ent_cfg.get("resurrect_window", 120.0))

        self.static_enter_disp_w = float(stat_cfg.get("enter_disp_w", 0.25))
        self.static_enter_time = float(stat_cfg.get("enter_time", 2.0))
        self.static_exit_disp_w = float(stat_cfg.get("exit_disp_w", 0.6))
        self.static_exit_time = float(stat_cfg.get("exit_time", 0.5))
        self.static_exit_hard_w = float(stat_cfg.get("exit_disp_hard_w", 1.2))

        self.next_entity_idx = 1
        self.active_entities: Dict[str, ObjectEntity] = {}
        self.vanished_entities: Dict[str, ObjectEntity] = {}

    def _next_id(self) -> str:
        eid = f"OB{self.next_entity_idx}"
        self.next_entity_idx += 1
        return eid

    def suppress_duplicates(self, observations: List[ObjectObs]) -> List[ObjectObs]:
        """Merges duplicate boxes in the same frame regardless of raw ID."""
        if len(observations) <= 1:
            return observations

        # Sort by confidence descending
        sorted_obs = sorted(observations, key=lambda o: o.conf, reverse=True)
        kept: List[ObjectObs] = []

        for obs in sorted_obs:
            is_dup = False
            for k in kept:
                overlap_iou = iou(obs.box, k.box)
                containment = max(ioa(obs.box, k.box), ioa(k.box, obs.box))
                if overlap_iou > self.dedupe_iou or containment > self.dedupe_contain:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(obs)

        return kept

    def update(self, frame: Frame, persons: List[PersonObs]) -> List[ObjectEntity]:
        t = frame.t
        # 1. Deduplicate same-frame observations
        valid_obs = [
            o for o in frame.objects
            if o.conf >= self.conf_keep and o.box.width >= 10.0 and o.box.height >= 10.0
        ]
        deduped_obs = self.suppress_duplicates(valid_obs)

        # 2. Match observations to active entities
        active_list = list(self.active_entities.values())
        matched_obs_indices = set()
        matched_ent_ids = set()

        if active_list and deduped_obs:
            cost_matrix = np.full((len(active_list), len(deduped_obs)), 1e6, dtype=np.float32)

            for i, ent in enumerate(active_list):
                diag = max(ent.last_box.diagonal, 20.0)
                # Predicted center
                if ent.motion_state == ObjectMotionState.STATIC and ent.anchor_center:
                    pred_center = ent.anchor_center
                else:
                    dt = max(0.0, min(1.0, t - ent.last_seen_t))
                    pred_center = (
                        ent.last_center[0] + ent.velocity[0] * dt,
                        ent.last_center[1] + ent.velocity[1] * dt,
                    )

                for j, obs in enumerate(deduped_obs):
                    dist = point_distance(pred_center, obs.box.center)
                    # Gating at 0.75 * diagonal
                    if dist <= diag * 0.75:
                        box_iou = iou(ent.last_box, obs.box)
                        norm_dist = dist / diag
                        cost = 0.7 * norm_dist + 0.3 * (1.0 - box_iou)
                        # Raw ID bonus
                        if obs.raw_id is not None and obs.raw_id in ent.raw_ids_seen:
                            cost -= 0.1
                        cost_matrix[i, j] = cost

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 0.8:
                    ent = active_list[r]
                    obs = deduped_obs[c]
                    self._update_entity_with_obs(ent, obs, t)
                    matched_ent_ids.add(ent.entity_id)
                    matched_obs_indices.add(c)

        # 3. Handle unmatched observations: attempt resurrection or spawn tentative
        for j, obs in enumerate(deduped_obs):
            if j in matched_obs_indices:
                continue

            # Must meet conf_enter to create a new entity
            if obs.conf < self.conf_enter:
                continue

            # Check resurrection against recently vanished entities
            resurrected = self._attempt_resurrection(obs, t)
            if not resurrected:
                new_ent = ObjectEntity(
                    entity_id=self._next_id(),
                    last_box=obs.box,
                    last_center=obs.box.center,
                    last_seen_t=t,
                    first_seen_t=t,
                    hits=1,
                    lifecycle=ObjectLifecycle.TENTATIVE,
                )
                if obs.raw_id is not None:
                    new_ent.raw_ids_seen.add(obs.raw_id)
                new_ent.update_class_vote(obs.cls, obs.conf)
                new_ent.recent_centers.append((t, obs.box.center))
                self.active_entities[new_ent.entity_id] = new_ent

        # 4. Handle unmatched active entities (lifecycle progression)
        to_vanish = []
        for ent in active_list:
            if ent.entity_id in matched_ent_ids:
                continue

            age_unmatched = t - ent.last_seen_t

            if ent.lifecycle == ObjectLifecycle.TENTATIVE:
                if age_unmatched > 2.0:
                    # Drop unconfirmed tentative
                    to_vanish.append(ent.entity_id)
            elif ent.lifecycle in {ObjectLifecycle.CONFIRMED, ObjectLifecycle.LOST_OCCLUDED, ObjectLifecycle.LOST_MISSED}:
                # Check if occluded by any person
                is_occluded = any(ioa(ent.last_box, p.box) > 0.3 for p in persons)
                if is_occluded:
                    ent.lifecycle = ObjectLifecycle.LOST_OCCLUDED
                    if age_unmatched > self.occluded_ttl:
                        to_vanish.append(ent.entity_id)
                else:
                    ent.lifecycle = ObjectLifecycle.LOST_MISSED
                    effective_missed_ttl = 25.0 if ent.motion_state == ObjectMotionState.STATIC else self.missed_ttl
                    if age_unmatched > effective_missed_ttl:
                        to_vanish.append(ent.entity_id)

        for eid in to_vanish:
            ent = self.active_entities.pop(eid, None)
            if ent:
                ent.lifecycle = ObjectLifecycle.VANISHED
                self.vanished_entities[eid] = ent

        # 5. Clean up old vanished entities beyond resurrect_window
        vanished_expired = [
            eid for eid, ent in self.vanished_entities.items()
            if (t - ent.last_seen_t) > self.resurrect_window
        ]
        for eid in vanished_expired:
            self.vanished_entities.pop(eid, None)

        # 6. Update motion states with hysteresis
        for ent in self.active_entities.values():
            self._update_motion_state(ent, t)

        return list(self.active_entities.values())

    def _update_entity_with_obs(self, ent: ObjectEntity, obs: ObjectObs, t: float):
        dt = max(1e-4, t - ent.last_seen_t)
        new_center = obs.box.center
        ent.velocity = (
            (new_center[0] - ent.last_center[0]) / dt,
            (new_center[1] - ent.last_center[1]) / dt,
        )
        ent.last_box = obs.box
        ent.last_center = new_center
        ent.last_seen_t = t
        ent.hits += 1
        if obs.raw_id is not None:
            ent.raw_ids_seen.add(obs.raw_id)
        ent.update_class_vote(obs.cls, obs.conf)
        ent.recent_centers.append((t, new_center))

        # Trim history beyond 5 seconds
        ent.recent_centers = [item for item in ent.recent_centers if (t - item[0]) <= 5.0]

        # Tentative promotion
        if ent.lifecycle == ObjectLifecycle.TENTATIVE:
            if ent.hits >= self.confirm_hits and (t - ent.first_seen_t) <= 2.5:
                ent.lifecycle = ObjectLifecycle.CONFIRMED
        elif ent.lifecycle in {ObjectLifecycle.LOST_OCCLUDED, ObjectLifecycle.LOST_MISSED}:
            ent.lifecycle = ObjectLifecycle.CONFIRMED

    def _attempt_resurrection(self, obs: ObjectObs, t: float) -> bool:
        """Checks if a newly detected object matches the anchor of a recently vanished entity."""
        obs_center = obs.box.center
        best_cand: Optional[ObjectEntity] = None
        min_dist = float("inf")

        for ent in self.vanished_entities.values():
            anchor = ent.anchor_center or ent.last_center
            dist = point_distance(obs_center, anchor)
            max_resurrect_dist = max(ent.last_box.diagonal, 80.0)
            if dist <= max_resurrect_dist and dist < min_dist:
                min_dist = dist
                best_cand = ent

        if best_cand:
            # Resurrect
            self.vanished_entities.pop(best_cand.entity_id)
            best_cand.last_box = obs.box
            best_cand.last_center = obs_center
            best_cand.last_seen_t = t
            best_cand.lifecycle = ObjectLifecycle.CONFIRMED
            best_cand.hits += 1
            if obs.raw_id is not None:
                best_cand.raw_ids_seen.add(obs.raw_id)
            best_cand.update_class_vote(obs.cls, obs.conf)
            self.active_entities[best_cand.entity_id] = best_cand
            return True

        return False

    def _update_motion_state(self, ent: ObjectEntity, t: float):
        w = max(ent.last_box.width, 20.0)

        if ent.motion_state == ObjectMotionState.MOVING:
            # Check transition to STATIC:
            # Displacement from median center over enter_time <= enter_disp_w
            recent = [c for c in ent.recent_centers if (t - c[0]) <= self.static_enter_time]
            if len(recent) >= 5 and (t - recent[0][0]) >= (self.static_enter_time - 0.2):
                xs = [c[1][0] for c in recent]
                ys = [c[1][1] for c in recent]
                med_x = float(np.median(xs))
                med_y = float(np.median(ys))
                max_disp = max(point_distance((med_x, med_y), pt[1]) for pt in recent)

                if max_disp <= self.static_enter_disp_w * w:
                    ent.motion_state = ObjectMotionState.STATIC
                    ent.anchor_center = (med_x, med_y)
                    ent.static_onset_t = t
                    ent.displacement_history.clear()

        elif ent.motion_state == ObjectMotionState.STATIC:
            anchor = ent.anchor_center or ent.last_center
            cur_disp = point_distance(ent.last_center, anchor)
            ent.displacement_history.append((t, cur_disp))
            # Keep displacement history bounded
            ent.displacement_history = [
                d for d in ent.displacement_history if (t - d[0]) <= (self.static_exit_time + 0.5)
            ]

            # Check hard jump
            if cur_disp >= self.static_exit_hard_w * w:
                ent.motion_state = ObjectMotionState.MOVING
                ent.anchor_center = None
                ent.static_onset_t = None
                ent.displacement_history.clear()
            else:
                # Check sustained displacement >= exit_disp_w for exit_time
                exit_candidates = [
                    d for d in ent.displacement_history if (t - d[0]) <= self.static_exit_time
                ]
                if exit_candidates and (t - exit_candidates[0][0]) >= (self.static_exit_time - 0.1):
                    if all(d[1] >= self.static_exit_disp_w * w for d in exit_candidates):
                        ent.motion_state = ObjectMotionState.MOVING
                        ent.anchor_center = None
                        ent.static_onset_t = None
                        ent.displacement_history.clear()
