"""Mechanism constants, rigid transforms, measured geometry, and home frames.

Angles are degrees and distances are millimetres. Rigid transforms use column
vectors and the parent-from-child convention.
"""
import numpy as np


# Shared immutable conventions.
DRUM_HOME_AZIMUTHS_DEG = (300.0, 180.0, 60.0)
DRUM_ANGLE_LIMITS_DEG = (0.0, 30.0)
HIP_CENTER_MM = (0.0, 0.0, 243.175)
PLATFORM_RADIUS = 60.0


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


# Measured/corrected mechanism geometry and home initialization.
# Link vectors [x, y, z] in mm: driven links in the corresponding drum frame,
# arc links in the corresponding joint frame.
# Assume y = 0 and positive x/z components for the measured configuration.
# The first (unlabeled) pair is treated as the bottom pair.

# Bottom
bottom_driven_link = np.array([74.954, 0.000, 120.047])
bottom_arc_link = np.array([60.000, 0.000, 106.000])

# Middle
middle_driven_link = np.array([64.467, 0.000, 107.653])
middle_arc_link = np.array([60.000, 0.000, 91.000])

# Top
top_driven_link = np.array([53.740, 0.000, 95.260])
top_arc_link = np.array([60.000, 0.000, 76.000])

# Preserve raw CAD components before the approved frame/concurrency correction.
measured_driven_links = {l: globals()[f"{l}_driven_link"].copy() for l in ("top", "middle", "bottom")}
measured_arc_links = {l: globals()[f"{l}_arc_link"].copy() for l in ("top", "middle", "bottom")}
HIP_CENTER = np.array(HIP_CENTER_MM)
for _level, _height in (("top", 94.175), ("middle", 71.175), ("bottom", 48.175)):
    _axial = measured_arc_links[_level][2]
    # Idealize passive axes to meet at the confirmed ball center, retaining
    # their direction and the measured arc axial distances.
    globals()[f"{_level}_driven_link"] = np.array([
        _axial / np.sqrt(2), 0., HIP_CENTER[2] - _height - _axial / np.sqrt(2)])
    # Re-express the measured arc offset by -45 degrees about joint-local z.
    globals()[f"{_level}_arc_link"] = np.array([
        PLATFORM_RADIUS / np.sqrt(2), -PLATFORM_RADIUS / np.sqrt(2), _axial])


def rotation_z(angle_degrees):
    """Rotation about +z; positive is CCW viewed from above. Input in degrees."""
    angle = np.deg2rad(angle_degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def home_joint_rotation(drum_pose):
    """Joint axes in world coordinates for a drum with outward x and world +z.

    Joint z points inward and 45 degrees above horizontal. Joint x is the
    most upward perpendicular direction rotated 45 degrees clockwise when
    viewed from positive joint z toward the joint origin.
    """
    world_up = np.array([0.0, 0.0, 1.0])
    outward = drum_pose.rotation[:, 0]
    joint_z = (world_up - outward) / np.sqrt(2.0)

    # Project world up onto the plane normal to joint z.
    upward_perpendicular = world_up - np.dot(world_up, joint_z) * joint_z
    upward_perpendicular /= np.linalg.norm(upward_perpendicular)

    # Rodrigues rotation by -45 degrees; the axial term is zero here.
    angle = np.deg2rad(-45.0)
    joint_x = (
        np.cos(angle) * upward_perpendicular
        + np.sin(angle) * np.cross(joint_z, upward_perpendicular)
    )
    joint_y = np.cross(joint_z, joint_x)
    return np.column_stack((joint_x, joint_y, joint_z))


def home_h_pose(joint_pose, arc_link):
    """World pose from a joint-local offset, with radial z and world-up y."""
    position = joint_pose.transform_point(arc_link)
    # Radial direction is determined at the new origin, not the drum origin.
    radial = np.array([position[0], position[1], 0.0])
    radius = np.linalg.norm(radial)
    if radius == 0.0:
        raise ValueError("Outward direction is undefined on the world z-axis")
    h_z = radial / radius
    h_y = np.array([0.0, 0.0, 1.0])
    h_x = np.cross(h_y, h_z)
    return RigidTransform(
        rotation=np.column_stack((h_x, h_y, h_z)), translation=position
    )


# Spatial/world frame: origin [0, 0, 0], aligned with the world axes.
g_S = RigidTransform()

# Home poses (all joint angles zero), expressed relative to the spatial frame.
# Each transform maps coordinates from the named frame into spatial coordinates.
# Drum translations are in mm; all drum z-axes align with world +z.
# Middle x points along world -x. Top/bottom are +120/-120 degrees from middle.
home_g_top_drum = RigidTransform(
    rotation=rotation_z(DRUM_HOME_AZIMUTHS_DEG[0]), translation=[0.0, 0.0, 94.175]
)
home_g_middle_drum = RigidTransform(
    rotation=rotation_z(DRUM_HOME_AZIMUTHS_DEG[1]), translation=[0.0, 0.0, 71.175]
)
home_g_bottom_drum = RigidTransform(
    rotation=rotation_z(DRUM_HOME_AZIMUTHS_DEG[2]), translation=[0.0, 0.0, 48.175]
)

# Driven-link offsets are expressed in their corresponding drum frames (mm).
# Convert joint origins to spatial coordinates: p_S_joint = R_S_drum @ offset + p_S_drum.
# Joint axes follow the inward/upward z and clockwise x convention above.
home_g_top_joint = RigidTransform(
    rotation=home_joint_rotation(home_g_top_drum),
    translation=home_g_top_drum.transform_point(top_driven_link),
)
home_g_middle_joint = RigidTransform(
    rotation=home_joint_rotation(home_g_middle_drum),
    translation=home_g_middle_drum.transform_point(middle_driven_link),
)
home_g_bottom_joint = RigidTransform(
    rotation=home_joint_rotation(home_g_bottom_drum),
    translation=home_g_bottom_drum.transform_point(bottom_driven_link),
)

# H-frame home poses expressed in the spatial/world frame (top, middle, bottom).
# p_S_h = R_S_joint @ arc_link + p_S_joint.
home_g_h1 = home_h_pose(home_g_top_joint, top_arc_link)
home_g_h2 = home_h_pose(home_g_middle_joint, middle_arc_link)
home_g_h3 = home_h_pose(home_g_bottom_joint, bottom_arc_link)

# Home hip origin: measured mean height, constrained by design to world z.
# This is a reference-frame choice, not a correction to the measured links.
# Apply only at home; do not clamp a moving hip pose in a future FK solver.
home_h_positions = np.array([
    home_g_h1.translation, home_g_h2.translation, home_g_h3.translation
])
home_hip_measured_centroid = home_h_positions.mean(axis=0)
home_hip_position = HIP_CENTER.copy()
# Retain the adjustment (mm) for inspection rather than hiding CAD residuals.
home_hip_origin_correction = home_hip_position - home_hip_measured_centroid

# Use the actual plane normal, choosing its upward-facing sign. Rounded CAD
# dimensions produce a tiny tilt, so this need not equal world +z exactly.
hip_edge_12 = home_h_positions[1] - home_h_positions[0]
hip_edge_13 = home_h_positions[2] - home_h_positions[0]
home_hip_z = np.cross(hip_edge_12, hip_edge_13)
hip_normal_length = np.linalg.norm(home_hip_z)
if hip_normal_length <= 1e-12 * np.linalg.norm(hip_edge_12) * np.linalg.norm(hip_edge_13):
    raise ValueError("Hip plane requires three distinct, non-collinear H origins")
home_hip_z /= hip_normal_length
if home_hip_z[2] < 0.0:
    home_hip_z = -home_hip_z

# Consistent in-plane x: project world +x, falling back to +y if parallel to z.
hip_x_reference = np.array([1.0, 0.0, 0.0])
if abs(np.dot(hip_x_reference, home_hip_z)) > 0.99:
    hip_x_reference = np.array([0.0, 1.0, 0.0])
home_hip_x = hip_x_reference - np.dot(hip_x_reference, home_hip_z) * home_hip_z
home_hip_x /= np.linalg.norm(home_hip_x)
home_hip_y = np.cross(home_hip_z, home_hip_x)
home_g_hip = RigidTransform(
    rotation=np.column_stack((home_hip_x, home_hip_y, home_hip_z)),
    translation=home_hip_position,
)

# Attachment poses relative to the chosen hip frame. Use these measured offsets
# in future platform closure equations instead of assuming an exactly centered,
# perfectly symmetric attachment triangle. They reconstruct the world H poses.
home_g_hip_h1 = home_g_hip.inverse() @ home_g_h1
home_g_hip_h2 = home_g_hip.inverse() @ home_g_h2
home_g_hip_h3 = home_g_hip.inverse() @ home_g_h3
