import unittest

import numpy as np

from dashboard.model import forward_pose
from dashboard.trajectory import (
    PERIOD_SECONDS, RAMP_SECONDS, animation_angles, validate_trajectory,
)


class TrajectoryTests(unittest.TestCase):
    def test_c1_entry_and_periodic_seam(self):
        delta = 1e-5
        for start in [(0, 0, 0), (30, 30, 30), (0, 30, 0), (10, 15, 20)]:
            np.testing.assert_array_equal(animation_angles(0, start), start)
            velocity_at_start = (np.array(animation_angles(delta, start)) - start) / delta
            np.testing.assert_allclose(velocity_at_start, 0.0, atol=2e-4)
            for seam in [RAMP_SECONDS, RAMP_SECONDS + PERIOD_SECONDS]:
                center = np.array(animation_angles(seam, start))
                left = (center - animation_angles(seam - delta, start)) / delta
                right = (animation_angles(seam + delta, start) - center) / delta
                np.testing.assert_allclose(left, right, atol=2e-4, rtol=0)
            for time in [RAMP_SECONDS, RAMP_SECONDS + 0.4, RAMP_SECONDS + 7.9]:
                np.testing.assert_allclose(animation_angles(time, start),
                                           animation_angles(time + PERIOD_SECONDS, start), atol=1e-12)

    def test_ramps_remain_feasible_from_actuator_corners(self):
        from itertools import product
        for start in product((0.0, 30.0), repeat=3):
            for time in np.linspace(0.0, RAMP_SECONDS, 17):
                angles = animation_angles(time, start)
                self.assertTrue(all(0.0 <= value <= 30.0 for value in angles))
                self.assertLess(forward_pose(*angles)["max_attachment_error_mm"], 1e-5)

    def test_full_cycle_closure_branch_and_orientation_excursions(self):
        report = validate_trajectory(sample_count=121)
        self.assertLess(report["max_attachment_error_mm"], 1e-5)
        self.assertLess(report["max_fine_passive_difference_deg"], 1e-8)
        self.assertLess(report["max_fine_frame_element_difference"], 1e-8)
        self.assertLess(report["max_adjacent_passive_step_deg"], 3.0)
        self.assertTrue(all(excursion > 5.0 for excursion in report["euler_excursion_deg"]))

    def test_rejects_nonfinite_time_and_invalid_start(self):
        for elapsed, start in [(float("nan"), (0, 0, 0)), (1, (0, 0)),
                               (1, (0, 0, 31)), (1, (0, -1, 2))]:
            with self.assertRaises(ValueError):
                animation_angles(elapsed, start)


if __name__ == "__main__":
    unittest.main()
