"""Rigid transformations using column vectors and a parent-from-child convention."""

import numpy as np


class RigidTransform:
    """Pose of a child frame relative to a parent frame.

    T_parent_child maps child coordinates into parent coordinates:
        p_parent = R @ p_child + t
    Rotation columns are the child axes expressed in the parent frame;
    translation is the child origin expressed in the parent frame.
    Use consistent length units for translations and points.
    """

    def __init__(self, rotation=None, translation=None):
        """Construct from a 3x3 rotation and length-3 translation (identity defaults)."""
        rotation = np.eye(3) if rotation is None else np.array(rotation, dtype=float)
        translation = np.zeros(3) if translation is None else np.array(translation, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("rotation must be a finite 3x3 matrix")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0):
            raise ValueError("rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-8, rtol=0):
            raise ValueError("rotation must have determinant +1")
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("translation must be a finite length-3 vector")
        self._matrix = np.eye(4)
        self._matrix[:3, :3] = rotation
        self._matrix[:3, 3] = translation

    @classmethod
    def from_matrix(cls, matrix):
        """Construct from a homogeneous 4x4 matrix, validating its rigid form."""
        matrix = np.array(matrix, dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("matrix must be a finite 4x4 matrix")
        if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
            raise ValueError("matrix bottom row must be [0, 0, 0, 1]")
        return cls(matrix[:3, :3], matrix[:3, 3])

    @property
    def matrix(self):
        """Return a copy of the 4x4 homogeneous matrix."""
        return self._matrix.copy()

    @property
    def rotation(self):
        """Return a copy of the 3x3 rotation matrix."""
        return self._matrix[:3, :3].copy()

    @property
    def translation(self):
        """Return a copy of the length-3 translation vector."""
        return self._matrix[:3, 3].copy()

    def inverse(self):
        """Return T_child_parent for this T_parent_child."""
        rotation_inverse = self.rotation.T
        return RigidTransform(rotation_inverse, -rotation_inverse @ self.translation)

    def __matmul__(self, other):
        """Compose poses: T_A_B @ T_B_C = T_A_C.

        Frame names are a caller convention, not checked by this class.
        """
        if not isinstance(other, RigidTransform):
            return NotImplemented
        return RigidTransform.from_matrix(self._matrix @ other._matrix)

    def transform_point(self, point):
        """Map one length-3 point from child coordinates to parent coordinates."""
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("point must be a finite length-3 vector")
        return self.rotation @ point + self.translation

    def transform_vector(self, vector):
        """Rotate a free vector (such as a joint axis), without translation."""
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("vector must be a finite length-3 vector")
        return self.rotation @ vector

    def __repr__(self):
        return f"RigidTransform(\n{self._matrix!s}\n)"
