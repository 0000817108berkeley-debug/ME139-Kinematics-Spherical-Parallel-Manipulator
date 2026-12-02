import unittest
from unittest.mock import patch

import numpy as np
from dashboard.app import app, build_fk_update, update_inverse_view, update_workspace_view
from dashboard.model import forward_pose, inverse_pose
from dashboard.jacobian import manipulator_jacobian, jacobian_outputs
from dashboard.trajectory import animation_angles


def layout_nodes():
    layout = app.server.test_client().get('/_dash-layout').get_json()
    nodes = {}

    def walk(value):
        if isinstance(value, dict):
            props = value.get('props', {})
            if 'id' in props:
                nodes[props['id']] = props
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(layout)
    return nodes


def matrix_from_text(text):
    return np.array([[float(value) for value in line.strip('[]').split()]
                     for line in text.splitlines()])


def ik_outputs(result):
    callback = next(callback for name, callback in app.callback_map.items()
                    if 'ik-jacobian.children' in name)
    return {output.component_id: value for output, value in zip(callback['output'], result)}


class ApplicationFlowTests(unittest.TestCase):
    def assert_consistent_matrix_pair(self, forward, inverse):
        matrix = matrix_from_text(forward)
        inverse_matrix = matrix_from_text(inverse)
        self.assertEqual(matrix.shape, (6, 3))
        self.assertEqual(inverse_matrix.shape, (3, 3))
        np.testing.assert_array_equal(matrix[:3], np.zeros((3, 3)))
        # Values are deliberately formatted to six decimal places in the UI.
        np.testing.assert_allclose(matrix[3:] @ inverse_matrix, np.eye(3), atol=3e-6, rtol=0)
        np.testing.assert_allclose(inverse_matrix @ matrix[3:], np.eye(3), atol=3e-6, rtol=0)

    def test_all_four_panels_remain_visible_and_ik_controls_are_removed(self):
        nodes = layout_nodes()
        for key in ('fk', 'ik', 'intermediate', 'workspace'):
            self.assertNotEqual(nodes[key + '-panel'].get('style', {}).get('display'), 'none')
        for removed in ('view-tabs', 'ik-animation-button', 'ik-animation-interval', 'transfer-fk'):
            self.assertNotIn(removed, nodes)
        for callback in app.callback_map.values():
            for dependency in callback['inputs'] + callback['state']:
                self.assertIn(dependency['id'], nodes)

    def test_first_server_layout_has_home_outputs_before_any_browser_callback(self):
        nodes = layout_nodes()
        home = forward_pose(0, 0, 0)
        expected = jacobian_outputs(home['frames'])
        for identifier in ('fk-angle-values', 'fk-orientation', 'fk-status',
                           'ik-joints', 'ik-orientation', 'ik-status', 'intermediate-values'):
            value = nodes[identifier].get('children')
            self.assertIsInstance(value, str, identifier)
            self.assertTrue(value.strip(), identifier)
            self.assertNotIn('Awaiting', value, identifier)
        for prefix in ('fk', 'ik'):
            matrix = matrix_from_text(nodes[prefix + '-matrix']['children'])
            np.testing.assert_allclose(matrix, home['frames']['g_hip'].matrix, atol=5e-7)
            self.assertEqual(nodes[prefix + '-jacobian']['children'], expected['jacobian'])
            self.assertEqual(nodes[prefix + '-inverse-jacobian']['children'], expected['inverse_jacobian'])
            self.assert_consistent_matrix_pair(nodes[prefix + '-jacobian']['children'],
                                               nodes[prefix + '-inverse-jacobian']['children'])
        np.testing.assert_allclose(nodes['fk-pose']['data']['angles_deg'], [0, 0, 0])

    def test_manual_and_animation_updates_use_one_authoritative_pose(self):
        client = app.server.test_client()
        for index, angles in enumerate(([10,15,20], animation_angles(6), animation_angles(12))):
            with patch('dashboard.app.forward_pose', wraps=forward_pose) as solve, \
                    patch('dashboard.jacobian.manipulator_jacobian', wraps=manipulator_jacobian) as jacobian:
                response = client.post('/api/fk', json={'angles': list(angles), 'sequence': index})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(solve.call_count, 1)
                self.assertEqual(jacobian.call_count, 1)
            result = response.get_json()
            self.assertEqual(result['sequence'], index)
            expected = forward_pose(*angles)
            np.testing.assert_allclose(result['pose']['passive_deg'], expected['passive_angles_deg'])
            np.testing.assert_allclose(result['pose']['euler_deg'], expected['euler_xyz_deg'])
            self.assertEqual(len(result['traces']), 14)
            self.assert_consistent_matrix_pair(result['jacobian'], result['inverse_jacobian'])
            self.assertIn('condition number', result['jacobian_status'])
            expected_jacobian = jacobian_outputs(expected['frames'])
            self.assertEqual(result['jacobian'], expected_jacobian['jacobian'])
            self.assertEqual(result['inverse_jacobian'], expected_jacobian['inverse_jacobian'])

    def test_independent_ik_sliders_and_workspace_slice(self):
        for target in ([0,0,15], [1,0,15], [1,1,15], [1,1,16]):
            result = update_inverse_view(*target, ['on'], None)
            self.assertIn('Verified', result[0])
            self.assertFalse(result[-1]['empty'])
            outputs = ik_outputs(result)
            self.assert_consistent_matrix_pair(outputs['ik-jacobian'], outputs['ik-inverse-jacobian'])
        figure, count = update_workspace_view(20)
        self.assertIn('full_figure', figure)
        self.assertIn('cached orientation samples', count)

    def test_invalid_fk_clears_pose_and_malformed_requests_fail(self):
        result = build_fk_update([31,0,0])
        self.assertIsNone(result['pose'])
        self.assertTrue(result['empty'])
        self.assertEqual(result['traces'], [])
        self.assertIn('not verified', result['jacobian'])
        self.assertIn('not verified', result['inverse_jacobian'])
        client = app.server.test_client()
        self.assertEqual(client.post('/api/fk', json={'angles': [1,2]}).status_code, 400)

    def test_ik_uses_solved_frames_for_both_jacobians_without_another_fk(self):
        solution = inverse_pose(1, 1, 16)
        self.assertTrue(solution['valid'])
        expected = jacobian_outputs(solution['frames'])
        with patch('dashboard.app.inverse_pose', return_value=solution) as solve, \
                patch('dashboard.app.forward_pose', side_effect=AssertionError('Additional FK solve')), \
                patch('dashboard.model.forward_pose', side_effect=AssertionError('Additional FK solve')), \
                patch('dashboard.jacobian.manipulator_jacobian', wraps=manipulator_jacobian) as jacobian:
            outputs = ik_outputs(update_inverse_view(1, 1, 16, ['on'], None))
        solve.assert_called_once_with(1, 1, 16, None)
        jacobian.assert_called_once_with(solution['frames'])
        self.assertEqual(outputs['ik-jacobian'], expected['jacobian'])
        self.assertEqual(outputs['ik-inverse-jacobian'], expected['inverse_jacobian'])

    def test_invalid_ik_clears_both_jacobians_and_achieved_outputs(self):
        valid = ik_outputs(update_inverse_view(1, 1, 16, ['on'], None))
        outputs = ik_outputs(update_inverse_view(0, 60, 0, ['on'], valid['ik-last-solution']))
        self.assertEqual(outputs['ik-joints'], 'No valid solution')
        self.assertEqual(outputs['ik-orientation'], 'No achieved pose')
        self.assertIn('not verified', outputs['ik-matrix'])
        self.assertIn('not verified', outputs['ik-jacobian'])
        self.assertIn('not verified', outputs['ik-inverse-jacobian'])
        self.assertTrue(outputs['ik-render-data']['empty'])
        self.assertEqual(outputs['ik-render-data']['traces'], [])


if __name__ == '__main__':
    unittest.main()
