
import numpy as np

from config import (
    TABLE_Z,
    PLATE_HEIGHT,
    PLATE_X_MIN,
    PLATE_X_MAX,
    PLATE_Y_MIN,
    PLATE_Y_MAX,

    PRINTER_X_MIN,
    PRINTER_X_MAX,
    PRINTER_Y_MIN,
    PRINTER_Y_MAX,
    PRINTER_Z_MIN,
    PRINTER_Z_MAX,

    COLLISION_SAMPLE_SPACING,
    COLLISION_SAFETY_MARGIN,
    LINK_COLLISION_RADII,

    GRIPPER_OPEN_WIDTH,
    GRIPPER_BODY_WIDTH,
    GRIPPER_BODY_LENGTH,
    GRIPPER_BODY_DEPTH,
    GRIPPER_BODY_OFFSET,

    GRIPPER_FINGER_LENGTH,
    GRIPPER_FINGER_THICKNESS,
    GRIPPER_FINGER_DEPTH,

    OBJECT_WIDTH,

    PAYLOAD_LENGTH,
    PAYLOAD_WIDTH,
    PAYLOAD_HEIGHT,
    PAYLOAD_SAFETY_MARGIN
)

from forward_kinematics import forward_kinematics


# ============================================================
# PAYLOAD CALIBRATION
# ============================================================

REFERENCE_PAYLOAD_OFFSET = np.array([
    8.387997,
    -21.179118,
    3.164221
])

REFERENCE_JOINT_ANGLES = np.array([
    4.5,
    31.5,
    44.1,
    58.5,
    0.0
])


# ============================================================
# ROTATION MATRICES
# ============================================================

def rotation_z(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])


def rotation_y(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c,  0, s],
        [0,  1, 0],
        [-s, 0, c]
    ])


def get_tool_rotation(joint_angles):

    q = np.radians(joint_angles)

    base = q[0]

    pitch = q[1] + q[2] + q[3]

    roll = q[4]

    return (
        rotation_z(base)
        @ rotation_y(pitch)
        @ rotation_z(roll)
    )


# ============================================================
# PRINTER OBSTACLES
# ============================================================

def get_obstacles():

    wall = 10.0

    obstacles = {

        "left_boundary": (
            np.array([
                PRINTER_X_MIN,
                PRINTER_Y_MAX,
                PRINTER_Z_MIN
            ]),
            np.array([
                PRINTER_X_MAX + wall,
                PRINTER_Y_MAX + wall,
                PRINTER_Z_MAX + wall
            ])
        ),

        "right_boundary": (
            np.array([
                PRINTER_X_MIN,
                PRINTER_Y_MIN - wall,
                PRINTER_Z_MIN
            ]),
            np.array([
                PRINTER_X_MAX + wall,
                PRINTER_Y_MIN,
                PRINTER_Z_MAX + wall
            ])
        ),

        "rear_boundary": (
            np.array([
                PRINTER_X_MAX,
                PRINTER_Y_MIN,
                PRINTER_Z_MIN
            ]),
            np.array([
                PRINTER_X_MAX + wall,
                PRINTER_Y_MAX,
                PRINTER_Z_MAX + wall
            ])
        ),

        "upper_boundary": (
            np.array([
                PRINTER_X_MIN,
                PRINTER_Y_MIN,
                PRINTER_Z_MAX
            ]),
            np.array([
                PRINTER_X_MAX,
                PRINTER_Y_MAX,
                PRINTER_Z_MAX + wall
            ])
        ),

        "lower_boundary": (
            np.array([
                PRINTER_X_MIN,
                PRINTER_Y_MIN,
                TABLE_Z
            ]),
            np.array([
                PRINTER_X_MAX,
                PRINTER_Y_MAX,
                PRINTER_Z_MIN
            ])
        ),

        "build_plate": (
            np.array([
                PLATE_X_MIN,
                PLATE_Y_MIN,
                PLATE_HEIGHT - 3.0
            ]),
            np.array([
                PLATE_X_MAX,
                PLATE_Y_MAX,
                PLATE_HEIGHT
            ])
        ),

        "front_lower": (
            np.array([
                PRINTER_X_MIN - wall,
                PRINTER_Y_MIN,
                TABLE_Z
            ]),
            np.array([
                PRINTER_X_MIN,
                PRINTER_Y_MAX,
                PRINTER_Z_MIN
            ])
        )
    }

    return obstacles


# ============================================================
# LINK COLLISION DETECTION
# ============================================================

def sample_link(start, end):

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    length = np.linalg.norm(end - start)

    number_of_samples = max(
        2,
        int(np.ceil(length / COLLISION_SAMPLE_SPACING)) + 1
    )

    return np.linspace(
        start,
        end,
        number_of_samples
    )


def check_point_collision(point, clearance, obstacles):

    point = np.asarray(point, dtype=float)

    collisions = []

    for obstacle_name, bounds in obstacles.items():

        box_min, box_max = bounds

        closest_point = np.clip(
            point,
            box_min,
            box_max
        )

        distance = np.linalg.norm(
            point - closest_point
        )

        if distance <= clearance:

            collisions.append(obstacle_name)

    if point[2] - clearance <= TABLE_Z:

        collisions.append("tabletop")

    return collisions


# ============================================================
# CORRECTED GRIPPER GEOMETRY
# ============================================================

def get_gripper_geometry(
    joint_angles,
    gripper_open=True
):

    positions = forward_kinematics(joint_angles)

    origin = positions["wrist_rotation"]

    rotation = get_tool_rotation(joint_angles)

    if gripper_open:

        opening = GRIPPER_OPEN_WIDTH

    else:

        opening = OBJECT_WIDTH

    body_center = np.array([
        0.0,
        0.0,
        GRIPPER_BODY_OFFSET
        + GRIPPER_BODY_LENGTH / 2
    ])

    finger_offset = (
        opening / 2
        + GRIPPER_FINGER_THICKNESS / 2
    )

    finger_z = (
        GRIPPER_BODY_OFFSET
        + GRIPPER_BODY_LENGTH
        + GRIPPER_FINGER_LENGTH / 2
    )

    # Fingers open along the local Y-axis.
    # At zero wrist roll, both fingers have equal height.

    components = {

        "gripper_body": {

            "center": body_center,

            "dimensions": [
                GRIPPER_BODY_DEPTH,
                GRIPPER_BODY_WIDTH,
                GRIPPER_BODY_LENGTH
            ]
        },

        "left_finger": {

            "center": [
                0,
                -finger_offset,
                finger_z
            ],

            "dimensions": [
                GRIPPER_FINGER_DEPTH,
                GRIPPER_FINGER_THICKNESS,
                GRIPPER_FINGER_LENGTH
            ]
        },

        "right_finger": {

            "center": [
                0,
                finger_offset,
                finger_z
            ],

            "dimensions": [
                GRIPPER_FINGER_DEPTH,
                GRIPPER_FINGER_THICKNESS,
                GRIPPER_FINGER_LENGTH
            ]
        }
    }

    for component in components.values():

        component["center"] = (
            origin
            + rotation @ np.asarray(component["center"])
        )

        component["rotation"] = rotation

    return components


# ============================================================
# CARRIED OBJECT GEOMETRY
# ============================================================

def get_payload_geometry(
    joint_angles,
    grasp_rotation,
    object_orientation=0.0,
    payload_offset=None
):

    positions = forward_kinematics(joint_angles)

    tool_rotation = get_tool_rotation(joint_angles)

    grasp_rotation = np.asarray(
        grasp_rotation,
        dtype=float
    )

    # Use the calibrated reference grasp to estimate
    # the payload offset in the gripper coordinate system.

    if payload_offset is None:

        reference_rotation = get_tool_rotation(
            REFERENCE_JOINT_ANGLES
        )

        local_offset = (
            reference_rotation.T
            @ REFERENCE_PAYLOAD_OFFSET
        )

    else:

        # Optional object-specific offset at pickup,
        # expressed in robot coordinates.

        local_offset = (
            grasp_rotation.T
            @ np.asarray(payload_offset, dtype=float)
        )

    payload_center = (
        positions["tcp"]
        + tool_rotation @ local_offset
    )

    # Initial orientation of the upright object.

    theta = np.radians(object_orientation)

    initial_object_rotation = rotation_z(theta)

    # Object orientation relative to the gripper.

    relative_rotation = (
        grasp_rotation.T
        @ initial_object_rotation
    )

    # Current object orientation.

    object_rotation = (
        tool_rotation
        @ relative_rotation
    )

    return {

        "center": payload_center,

        "dimensions": [
            PAYLOAD_LENGTH,
            PAYLOAD_WIDTH,
            PAYLOAD_HEIGHT
        ],

        "rotation": object_rotation
    }


# ============================================================
# COMPONENT HEIGHT AND CLEARANCE
# ============================================================

def get_component_minimum_z(component, margin=0.0):

    center = np.asarray(
        component["center"],
        dtype=float
    )

    dimensions = np.asarray(
        component["dimensions"],
        dtype=float
    )

    rotation = np.asarray(
        component["rotation"],
        dtype=float
    )

    half_dimensions = dimensions / 2 + margin

    vertical_extent = np.sum(
        np.abs(rotation[2, :]) * half_dimensions
    )

    return float(
        center[2] - vertical_extent
    )


def get_payload_clearance(
    joint_angles,
    grasp_rotation,
    object_orientation=0.0,
    surface_z=TABLE_Z,
    payload_offset=None
):

    payload = get_payload_geometry(
        joint_angles,
        grasp_rotation,
        object_orientation,
        payload_offset
    )

    minimum_z = get_component_minimum_z(payload)

    return minimum_z - surface_z


# ============================================================
# ORIENTED BOUNDING BOX COLLISION DETECTION
# ============================================================

def check_box_collision(
    center,
    dimensions,
    rotation,
    box_min,
    box_max,
    margin=COLLISION_SAFETY_MARGIN
):

    center = np.asarray(center, dtype=float)

    dimensions = np.asarray(
        dimensions,
        dtype=float
    )

    rotation = np.asarray(
        rotation,
        dtype=float
    )

    box_min = np.asarray(box_min, dtype=float)

    box_max = np.asarray(box_max, dtype=float)

    half_a = dimensions / 2 + margin

    center_b = (box_min + box_max) / 2

    half_b = (box_max - box_min) / 2

    axes_a = rotation

    axes_b = np.eye(3)

    translation = center_b - center

    axes = []

    for i in range(3):

        axes.append(axes_a[:, i])

        axes.append(axes_b[:, i])

    for i in range(3):

        for j in range(3):

            axis = np.cross(
                axes_a[:, i],
                axes_b[:, j]
            )

            if np.linalg.norm(axis) > 1e-8:

                axes.append(axis)

    # Separating Axis Theorem

    for axis in axes:

        axis = axis / np.linalg.norm(axis)

        distance = abs(
            np.dot(translation, axis)
        )

        radius_a = np.sum(
            half_a * np.abs(axes_a.T @ axis)
        )

        radius_b = np.sum(
            half_b * np.abs(axes_b.T @ axis)
        )

        if distance > radius_a + radius_b:

            return False

    return True


# ============================================================
# COMPLETE ROBOT COLLISION CHECK
# ============================================================

def check_collision(
    joint_angles,
    gripper_open=True,
    carrying_object=False,
    object_orientation=0.0,
    grasp_rotation=None,
    payload_offset=None
):

    positions = forward_kinematics(joint_angles)

    obstacles = get_obstacles()

    collisions = []

    # --------------------------------------------------------
    # Check robot arm links
    # --------------------------------------------------------

    links = {

        "upper_arm": (
            positions["shoulder"],
            positions["elbow"]
        ),

        "forearm": (
            positions["elbow"],
            positions["wrist"]
        ),

        "wrist": (
            positions["wrist"],
            positions["wrist_rotation"]
        )
    }

    for link_name, endpoints in links.items():

        start, end = endpoints

        points = sample_link(start, end)

        clearance = (
            LINK_COLLISION_RADII[link_name]
            + COLLISION_SAFETY_MARGIN
            + COLLISION_SAMPLE_SPACING / 2
        )

        detected_obstacles = set()

        for point in points:

            detected_obstacles.update(
                check_point_collision(
                    point,
                    clearance,
                    obstacles
                )
            )

        for obstacle in sorted(detected_obstacles):

            collisions.append({

                "link": link_name,

                "obstacle": obstacle
            })

    # --------------------------------------------------------
    # Check gripper components
    # --------------------------------------------------------

    components = get_gripper_geometry(
        joint_angles,
        gripper_open=gripper_open
    )

    # --------------------------------------------------------
    # Include carried object when applicable
    # --------------------------------------------------------

    if carrying_object:

        if gripper_open:

            raise ValueError(
                "Cannot carry object with open gripper."
            )

        if grasp_rotation is None:

            raise ValueError(
                "Grasp rotation is required "
                "when carrying an object."
            )

        components["carried_object"] = (
            get_payload_geometry(
                joint_angles,
                grasp_rotation,
                object_orientation,
                payload_offset
            )
        )

    # --------------------------------------------------------
    # Check component collisions
    # --------------------------------------------------------

    for component_name, component in components.items():

        center = np.asarray(component["center"])

        dimensions = np.asarray(component["dimensions"])

        rotation = np.asarray(component["rotation"])

        if component_name == "carried_object":

            margin = PAYLOAD_SAFETY_MARGIN

        else:

            margin = COLLISION_SAFETY_MARGIN

        for obstacle_name, bounds in obstacles.items():

            box_min, box_max = bounds

            collision = check_box_collision(
                center,
                dimensions,
                rotation,
                box_min,
                box_max,
                margin=margin
            )

            if collision:

                collisions.append({

                    "link": component_name,

                    "obstacle": obstacle_name
                })

        # Check tabletop clearance.

        minimum_z = get_component_minimum_z(
            component,
            margin=margin
        )

        if minimum_z <= TABLE_Z:

            collisions.append({

                "link": component_name,

                "obstacle": "tabletop"
            })

    return {

        "collision": len(collisions) > 0,

        "details": collisions
    }
