from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any
from .geometry import Box


@dataclass
class Event:
    schema_version: str
    event_type: str
    event_stage: str
    event_id: str
    incident_id: str
    camera_id: str
    t_dropped: Optional[float]
    t_owner_left: Optional[float]
    t_warning: Optional[float]
    t_alarm: Optional[float]
    objects: List[Dict[str, Any]]
    owner: Dict[str, Any]
    confidence: Dict[str, float]
    flags: List[str]
    evidence: Dict[str, Any]
    description: str
    retrieval: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def format_timestamp_text(epoch_s: Optional[float]) -> str:
    if epoch_s is None:
        return "unknown time"
    try:
        dt = datetime.fromtimestamp(epoch_s)
        return dt.strftime("%H:%M:%S")
    except Exception:
        return f"{epoch_s:.1f}s"


def generate_description(
    stage: str,
    obj_class: str,
    location_desc: str,
    t_dropped: Optional[float],
    t_left: Optional[float],
    t_current: float,
    resolution: Optional[str] = None,
) -> str:
    time_drop_str = format_timestamp_text(t_dropped)
    time_left_str = format_timestamp_text(t_left)

    if stage == "alarm":
        unattended_s = int(t_current - (t_left or t_current))
        return (
            f"A {obj_class} was left {location_desc} at {time_drop_str}. "
            f"The person who brought it walked away at {time_left_str} "
            f"and has not returned after {unattended_s} seconds."
        )
    elif stage == "resolved":
        res_reason = resolution.replace("_", " ") if resolution else "resolved"
        return f"Incident for {obj_class} at {location_desc} was resolved ({res_reason})."
    elif stage == "warning":
        return f"Warning: {obj_class} left unattended at {location_desc}."
    return f"Incident stage {stage} for {obj_class} at {location_desc}."


def generate_retrieval_keywords(
    camera_id: str,
    obj_class: str,
    stage: str,
    resolution: Optional[str] = None,
) -> List[str]:
    keywords = ["abandoned", obj_class, camera_id, stage]
    if resolution:
        keywords.append(resolution)
    return list(dict.fromkeys(keywords))
