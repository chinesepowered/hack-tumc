import unittest

import numpy as np

from driver import drive
from participants.tyre_strategy import (
    choose_pit_compound,
    choose_starting_tyre,
    recommend_pit_action,
)
from simulation.grand_prix.policy import CarState, Observation, RaceSituation


class TyreStrategyTest(unittest.TestCase):
    def test_starting_tyre_adapts_to_track_degradation(self):
        low_deg_race = {
            "track_length_m": 343.3,
            "total_laps": 10,
            "pit_window_start_lap": 2,
            "pit_window_end_lap": 9,
            "track_degradation": 0.85,
            "track_abrasion": 0.85,
            "mandatory_two_compounds": True,
            "available_compounds": ["soft", "medium", "hard"],
        }
        high_deg_race = {
            "track_length_m": 470.9,
            "total_laps": 10,
            "pit_window_start_lap": 2,
            "pit_window_end_lap": 9,
            "track_degradation": 1.35,
            "track_abrasion": 1.25,
            "mandatory_two_compounds": True,
            "available_compounds": ["soft", "medium", "hard"],
        }
        self.assertIn(choose_starting_tyre(low_deg_race), ("soft", "medium"))
        self.assertIn(choose_starting_tyre(high_deg_race), ("medium", "hard"))
        self.assertNotEqual(choose_starting_tyre(low_deg_race), "hard")
        self.assertNotEqual(choose_starting_tyre(high_deg_race), "soft")
        self.assertEqual(drive.choose_starting_tyre(high_deg_race), choose_starting_tyre(high_deg_race))

    def test_pit_compound_satisfies_two_compound_rule(self):
        next_compound = choose_pit_compound(
            current_compound="soft",
            compounds_used=("soft",),
            remaining_laps=6,
            track_degradation=1.35,
            total_laps=10,
            two_compound_satisfied=False,
        )
        self.assertIn(next_compound, ("medium", "hard"))

    def test_recommend_pit_action_triggers_near_cliff_and_final_window_lap(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        worn_situation = RaceSituation(
            2, 4, 10, 2.0, 3.0, 0.72, True, "pending", False, False,
            tyre_compound="soft", tyre_age_laps=3.5, compounds_used=("soft",),
            track_degradation=1.25, track_abrasion=1.15, two_compound_satisfied=False,
        )
        obs = Observation(frame, 5.0, 100, "race", 0.65, situation=worn_situation,
                          car_state=CarState(0.0, 0.65, 0, "soft"))
        pit, compound = recommend_pit_action(obs)
        self.assertTrue(pit)
        self.assertIn(compound, ("medium", "hard"))

        fresh_situation = RaceSituation(
            2, 2, 10, 2.0, 3.0, 0.98, True, "pending", False, False,
            tyre_compound="medium", tyre_age_laps=1.1, compounds_used=("medium",),
            track_degradation=0.85, track_abrasion=0.85, two_compound_satisfied=False,
        )
        obs_fresh = Observation(frame, 5.0, 20, "race", 0.15, situation=fresh_situation,
                                car_state=CarState(0.0, 0.15, 0, "medium"))
        self.assertEqual(recommend_pit_action(obs_fresh), (False, None))

    def test_pit_compound_uses_actual_track_length(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        situation = RaceSituation(
            2, 5, 10, 2.0, 3.0, 0.72, True, "pending", False, False,
            tyre_compound="medium", tyre_age_laps=4.5, compounds_used=("medium",),
            track_degradation=1.0, track_abrasion=1.0, two_compound_satisfied=False,
        )
        obs = Observation(frame, 5.0, 100, "race", 0.75, situation=situation,
                          car_state=CarState(0.0, 0.75, 0, "medium"))
        # Short track favors soft for remaining 5 laps; very long track favors hard.
        _, short_pick = recommend_pit_action(obs, track_length_m=220.0)
        _, long_pick = recommend_pit_action(obs, track_length_m=650.0)
        self.assertEqual(short_pick, "soft")
        self.assertEqual(long_pick, "hard")


if __name__ == "__main__":
    unittest.main()
