from __future__ import annotations
import json
import os
from typing import Dict, Any, Optional


class StatePersistence:
    """Checkpoints and restores active incidents and baseline objects to disk."""

    def __init__(self, checkpoint_path: Optional[str] = None):
        self.checkpoint_path = checkpoint_path

    def save_checkpoint(self, state_dict: Dict[str, Any]):
        if not self.checkpoint_path:
            return
        try:
            os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
            with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(state_dict, f, indent=2)
        except Exception:
            pass

    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            return None
        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
