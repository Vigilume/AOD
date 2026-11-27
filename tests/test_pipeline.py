from __future__ import annotations
import os
import sys
import unittest

# Ensure abandoned_object is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from abandoned_object.src.module import AbandonedObjectModule
from abandoned_object.tools.synth import generate_scenario
from abandoned_object.src.geometry import Box, iou, ioa, compute_normalized_distance


class TestGeometry(unittest.TestCase):
    def test_iou_and_ioa(self):
        b1 = Box(0, 0, 100, 100)
        b2 = Box(50, 0, 150, 100)
        self.assertAlmostEqual(iou(b1, b2), 5000 / 15000, places=3)
        self.assertAlmostEqual(ioa(b1, b2), 0.5, places=3)

    def test_normalized_distance(self):
        p_foot = (100.0, 500.0)
        o_ground = (100.0, 500.0)
        dist = compute_normalized_distance(p_foot, o_ground, h_local=200.0)
        self.assertAlmostEqual(dist, 0.0)

        # 300px horizontal separation with H=200px -> 1.5H
        p_foot2 = (400.0, 500.0)
        dist2 = compute_normalized_distance(p_foot2, o_ground, h_local=200.0)
        self.assertAlmostEqual(dist2, 1.5)


class TestScenarios(unittest.TestCase):
    def setUp(self):
        self.config_path = "abandoned_object/config/cam01.yaml"

    def test_scenario_s1_abandonment(self):
        """S1: Owner drops bag, walks away -> Exactly one alarm fires."""
        module = AbandonedObjectModule(self.config_path)
        frames = generate_scenario("S1")
        alarms = []

        for f in frames:
            events = module.update(f)
            for ev in events:
                if ev.event_stage == "alarm":
                    alarms.append(ev)

        self.assertEqual(len(alarms), 1, "Expected exactly 1 alarm for scenario S1")
        self.assertEqual(alarms[0].event_type, "abandoned_object")
        self.assertIn("backpack", alarms[0].description.lower())

    def test_scenario_s2_owner_returns_before_alarm(self):
        """S2: Owner returns before t_alarm -> No alarm should fire."""
        module = AbandonedObjectModule(self.config_path)
        frames = generate_scenario("S2")
        alarms = []

        for f in frames:
            events = module.update(f)
            for ev in events:
                if ev.event_stage == "alarm":
                    alarms.append(ev)

        self.assertEqual(len(alarms), 0, "No alarm should fire when owner returns in time")

    def test_scenario_s4_stranger_sitting_beside_bag(self):
        """S4: Stranger sits next to bag, owner leaves -> Alarm fires (bystander immunity)."""
        module = AbandonedObjectModule(self.config_path)
        frames = generate_scenario("S4")
        alarms = []

        for f in frames:
            events = module.update(f)
            for ev in events:
                if ev.event_stage == "alarm":
                    alarms.append(ev)

        self.assertEqual(len(alarms), 1, "Stranger must not prevent the alarm from firing")

    def test_scenario_s12_worn_backpack(self):
        """S12: Person stands still wearing a backpack -> No alarm."""
        module = AbandonedObjectModule(self.config_path)
        frames = generate_scenario("S12")
        alarms = []

        for f in frames:
            events = module.update(f)
            for ev in events:
                if ev.event_stage == "alarm":
                    alarms.append(ev)

        self.assertEqual(len(alarms), 0, "Wearing a backpack while static must not trigger alarm")


if __name__ == "__main__":
    unittest.main()
