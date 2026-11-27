from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from .geometry import Box, ioa, point_distance, get_torso_box, wrist_proximity
from .adapter import PersonObs, ObjectObs, Frame
from .object_entities import ObjectEntity, ObjectMotionState
from .person_entities import PersonEntity
from .ground_scale import GroundScaleModel


@dataclass
class InteractionRecord:
    held: bool = False
    held_enter_t: Optional[float] = None
    held_leave_t: Optional[float] = None
    # Ring buffer of (timestamp, person_entity_id, link_score)
    link_history: List[Tuple[float, str, float]] = field(default_factory=list)


class InteractionAnalyzer:
    """
    Computes spatial-temporal link scores between people and bags using pose
    keypoints (wrist, torso) or bounding box fallbacks, tracks HELD state,
    and detects drops and pickups.
    """

    def __init__(self, config: Dict[str, Any], ground_scale: GroundScaleModel):
        self.config = config
        self.ground_scale = ground_scale
        int_cfg = config.get("interaction", {})
        self.use_pose = config.get("use_pose", {})

        self.hold_enter = float(int_cfg.get("hold_enter", 0.6))
        self.hold_exit = float(int_cfg.get("hold_exit", 0.3))
        self.hold_enter_time = float(int_cfg.get("hold_enter_time", 0.3))
        self.hold_exit_time = float(int_cfg.get("hold_exit_time", 0.5))
        self.carrier_window = float(int_cfg.get("carrier_window", 8.0))
        self.carrier_min_mean = float(int_cfg.get("carrier_min_mean", 0.4))
        self.ambiguity_ratio = float(int_cfg.get("ambiguity_ratio", 0.7))
        self.drop_min_sep_h = float(int_cfg.get("drop_min_separation_h", 0.3))

        # Maps object_entity_id -> InteractionRecord
        self.records: Dict[str, InteractionRecord] = {}

    def compute_link_score(
        self,
        person: PersonEntity,
        obj: ObjectEntity,
        t: float,
    ) -> float:
        """Computes person-object link score L in [0, 1]."""
        p_box = person.last_box
        o_box = obj.last_box
        h_local = self.ground_scale.get_h(person.last_foot[1])

        link_score = 0.0

        if self.use_pose.get("held", True) and person.last_kp is not None:
            kp = person.last_kp
            wrist_scores = []
            # Check left wrist (9) and right wrist (10)
            for widx in [9, 10]:
                if widx < len(kp):
                    wx, wy, wc = kp[widx]
                    if wc >= 0.25 and not (np.isnan(wx) or np.isnan(wy)):
                        wrist_scores.append(wrist_proximity((wx, wy), o_box))

            hand_score = max(wrist_scores) if wrist_scores else 0.0

            # Torso overlap (for worn backpacks)
            torso_box = get_torso_box(kp)
            torso_score = ioa(o_box, torso_box) if torso_box else 0.0

            link_score = max(hand_score, torso_score)
        else:
            # Box-only fallback
            containment = ioa(o_box, p_box)
            foot_dist = point_distance(person.last_foot, o_box.ground_point) / max(h_local, 20.0)
            prox_score = max(0.0, 1.0 - foot_dist / 0.8)
            link_score = max(containment, prox_score * 0.7)

        # Co-motion enhancement when both entities are moving
        vp = person.velocity
        vo = obj.velocity
        sp_p = math.sqrt(vp[0] ** 2 + vp[1] ** 2)
        sp_o = math.sqrt(vo[0] ** 2 + vo[1] ** 2)

        if sp_p > 15.0 and sp_o > 15.0:
            cos_sim = (vp[0] * vo[0] + vp[1] * vo[1]) / (sp_p * sp_o)
            if cos_sim > 0.5:
                # Strong co-motion agreement
                link_score = min(1.0, link_score * 1.25)
            elif cos_sim < -0.2:
                link_score *= 0.7

        return float(np.clip(link_score, 0.0, 1.0))

    def update(
        self,
        frame: Frame,
        persons: List[PersonEntity],
        objects: List[ObjectEntity],
    ) -> Dict[str, Dict[str, float]]:
        """
        Updates link history, computes HELD states, and returns link scores {obj_id: {person_id: score}}.
        """
        t = frame.t
        scores: Dict[str, Dict[str, float]] = {}

        for obj in objects:
            rec = self.records.setdefault(obj.entity_id, InteractionRecord())
            scores[obj.entity_id] = {}
            max_score = 0.0

            for p in persons:
                score = self.compute_link_score(p, obj, t)
                scores[obj.entity_id][p.entity_id] = score
                if score > 0.1:
                    rec.link_history.append((t, p.entity_id, score))
                if score > max_score:
                    max_score = score

            # Prune link history beyond carrier_window
            rec.link_history = [
                item for item in rec.link_history if (t - item[0]) <= self.carrier_window
            ]

            # Update HELD state with hysteresis
            if not rec.held:
                if max_score >= self.hold_enter:
                    if rec.held_enter_t is None:
                        rec.held_enter_t = t
                    elif (t - rec.held_enter_t) >= self.hold_enter_time:
                        rec.held = True
                        rec.held_leave_t = None
                else:
                    rec.held_enter_t = None
            else:
                if max_score <= self.hold_exit:
                    if rec.held_leave_t is None:
                        rec.held_leave_t = t
                    elif (t - rec.held_leave_t) >= self.hold_exit_time:
                        rec.held = False
                        rec.held_enter_t = None
                else:
                    rec.held_leave_t = None

        return scores

    def find_carrier_at_drop(
        self,
        obj_id: str,
        t_drop: float,
    ) -> Tuple[Optional[str], float, List[str]]:
        """
        Finds the person entity responsible for dropping the object.
        Returns: (best_carrier_id, confidence, candidates_list).
        """
        rec = self.records.get(obj_id)
        if not rec or not rec.link_history:
            return (None, 0.0, [])

        # Accumulate link scores in the window leading up to t_drop
        window_start = t_drop - self.carrier_window
        scores_by_person: Dict[str, List[float]] = {}

        for item_t, p_id, score in rec.link_history:
            if window_start <= item_t <= t_drop + 0.5:
                scores_by_person.setdefault(p_id, []).append(score)

        if not scores_by_person:
            return (None, 0.0, [])

        # Calculate mean scores
        means = {
            p_id: float(np.mean(vals))
            for p_id, vals in scores_by_person.items()
        }

        sorted_cands = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
        winner_id, winner_score = sorted_cands[0]

        if winner_score < self.carrier_min_mean:
            return (None, winner_score, [])

        candidates = [winner_id]
        if len(sorted_cands) > 1:
            runner_up_id, runner_up_score = sorted_cands[1]
            if runner_up_score >= winner_score * self.ambiguity_ratio:
                candidates.append(runner_up_id)

        return (winner_id, winner_score, candidates)

    def check_pickup(
        self,
        obj_id: str,
        t: float,
        persons: List[PersonEntity],
    ) -> Tuple[bool, Optional[str]]:
        """
        Verifies if an object transitioning from STATIC to MOVING was actually picked up by a person.
        Requires high interaction link score (L >= hold_enter or held == True) within recent window.
        Prevents detector jitter from falsely resolving incidents.
        """
        rec = self.records.get(obj_id)
        if not rec:
            return (False, None)

        # Check if currently held
        if rec.held:
            # Find person with highest recent score
            recent_links = [item for item in rec.link_history if (t - item[0]) <= 1.0]
            if recent_links:
                best_p = max(recent_links, key=lambda x: x[2])[1]
                return (True, best_p)

        # Check recent link history within +/- 1.0s
        recent_links = [
            item for item in rec.link_history
            if (t - item[0]) <= 1.0 and item[2] >= self.hold_enter
        ]
        if recent_links:
            best_p = max(recent_links, key=lambda x: x[2])[1]
            return (True, best_p)

        return (False, None)

