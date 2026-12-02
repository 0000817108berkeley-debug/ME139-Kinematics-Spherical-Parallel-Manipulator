import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from dashboard.jacobian import (
    manipulator_jacobian, inverse_angular_jacobian, jacobian_outputs, jacobian_text,
)
from dashboard.model import forward_pose


class JacobianTests(unittest.TestCase):
    def test_world_angular_velocity_matches_independent_fk_differences(self):
        epsilon_deg = 1e-4
        for angles in ([15,15,15], [10,15,20], [0.1,29.9,15.2], [29.9,0.1,17]):
            pose = forward_pose(*angles)
            matrix = manipulator_jacobian(pose['frames'])
            self.assertEqual(matrix.shape, (6, 3))
            np.testing.assert_array_equal(matrix[:3], np.zeros((3,3)))
            for i in range(3):
                offset = epsilon_deg * np.eye(3)[i]
                plus = forward_pose(*(np.array(angles) + offset))['frames']['g_hip']
                minus = forward_pose(*(np.array(angles) - offset))['frames']['g_hip']
                derivative = Rotation.from_matrix(plus.rotation @ minus.rotation.T).as_rotvec() / (2*np.deg2rad(epsilon_deg))
                np.testing.assert_allclose(matrix[3:, i], derivative, atol=1e-7, rtol=0)
            # A common drum rate gives exactly world yaw without passive motion.
            np.testing.assert_allclose(matrix @ np.ones(3), [0,0,0,0,0,1], atol=1e-10)

    def test_inverse_angular_round_trips_random_joint_and_world_rates(self):
        rng = np.random.default_rng(139)
        for angles in rng.uniform(0, 30, (24, 3)):
            with self.subTest(angles=angles):
                frames = forward_pose(*angles)['frames']
                matrix = manipulator_jacobian(frames)
                inverse = inverse_angular_jacobian(matrix)
                np.testing.assert_allclose(inverse @ matrix[3:], np.eye(3), atol=1e-12)
                np.testing.assert_allclose(matrix[3:] @ inverse, np.eye(3), atol=1e-12)
                drum_rates = rng.normal(size=3)
                omega = rng.normal(size=3)
                np.testing.assert_allclose(inverse @ (matrix[3:] @ drum_rates), drum_rates, atol=1e-12)
                np.testing.assert_allclose(matrix[3:] @ (inverse @ omega), omega, atol=1e-12)

    def test_outputs_calculate_jacobian_once_and_keep_old_format(self):
        frames = forward_pose(10, 15, 20)['frames']
        with patch('dashboard.jacobian.manipulator_jacobian', wraps=manipulator_jacobian) as compute:
            outputs = jacobian_outputs(frames)
        compute.assert_called_once_with(frames)
        self.assertEqual(outputs['jacobian'], jacobian_text(frames))
        self.assertEqual(len(outputs['jacobian'].splitlines()), 6)
        self.assertEqual(len(outputs['inverse_jacobian'].splitlines()), 3)
        self.assertIn('rectangular', outputs['status'])
        self.assertIn('condition number', outputs['status'])
        self.assertIn('rad/s', outputs['status'])

    def test_rank_deficient_or_ill_conditioned_inverse_is_not_silently_replaced(self):
        for angular, reason in ((np.diag([1., 1., 0.]), 'rank deficient'),
                                (np.diag([1., 1., 1e-10]), 'ill-conditioned')):
            matrix = np.vstack((np.zeros((3, 3)), angular))
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    inverse_angular_jacobian(matrix)
                with patch('dashboard.jacobian.manipulator_jacobian', return_value=matrix):
                    outputs = jacobian_outputs({})
                self.assertEqual(len(outputs['jacobian'].splitlines()), 6)
                self.assertIn(reason, outputs['inverse_jacobian'])
                self.assertIn('No pseudoinverse', outputs['status'])

    def test_forward_singularity_clears_both_display_outputs(self):
        with patch('dashboard.jacobian.manipulator_jacobian', side_effect=ValueError('Closure is singular')):
            outputs = jacobian_outputs({})
        self.assertIn('unavailable', outputs['jacobian'])
        self.assertIn('Closure is singular', outputs['inverse_jacobian'])


if __name__ == '__main__':
    unittest.main()
