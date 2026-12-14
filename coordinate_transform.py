import cv2
import numpy as np

from config import (
    CAMERA_CALIBRATION_FILE,
    PLATE_CALIBRATION_FILE,
    PLATE_HEIGHT,
    OBJECT_TOP_Z,
    OBJECT_GRASP_Z
)


# ==================================================
# 1. LOAD INTRINSIC CALIBRATION
# ==================================================

with np.load(CAMERA_CALIBRATION_FILE) as calibration:

    camera_matrix = calibration["camera_matrix"]

    distortion_coefficients = calibration[
        "distortion_coefficients"
    ]

    image_size = tuple(
        calibration["image_size"].astype(int)
    )


# ==================================================
# 2. LOAD EXTRINSIC CALIBRATION
# ==================================================

with np.load(PLATE_CALIBRATION_FILE) as calibration:

    rotation_matrix = calibration["rotation_matrix"]

    rotation_vector = calibration["rotation_vector"]

    translation_vector = calibration[
        "translation_vector"
    ]

    camera_position = calibration[
        "camera_position"
    ].flatten()

    robot_to_camera = calibration["robot_to_camera"]

    camera_to_robot = calibration["camera_to_robot"]

    extrinsic_image_size = tuple(
        calibration["image_size"].astype(int)
    )


if image_size != extrinsic_image_size:

    raise RuntimeError(
        "Intrinsic and extrinsic resolutions do not match."
    )


# ==================================================
# 3. CONVERT PIXEL TO CAMERA RAY
# ==================================================

def pixel_to_camera_ray(u, v):

    pixel = np.array(
        [[[u, v]]],
        dtype=np.float64
    )

    normalized = cv2.undistortPoints(
        pixel,
        camera_matrix,
        distortion_coefficients
    )

    x_normalized, y_normalized = normalized[0, 0]

    camera_ray = np.array([
        x_normalized,
        y_normalized,
        1.0
    ])

    return camera_ray


# ==================================================
# 4. CONVERT CAMERA RAY TO ROBOT RAY
# ==================================================

def camera_ray_to_robot_ray(camera_ray):

    robot_ray = rotation_matrix.T @ camera_ray

    return robot_ray


# ==================================================
# 5. CALCULATE RAY-PLANE INTERSECTION
# ==================================================

def intersect_plane(robot_ray, z_plane):

    if abs(robot_ray[2]) < 1e-10:

        raise ValueError(
            "Camera ray is parallel to the plane."
        )

    scale = (
        z_plane - camera_position[2]
    ) / robot_ray[2]

    if scale <= 0:

        raise ValueError(
            "Intersection is behind the camera."
        )

    point = camera_position + scale * robot_ray

    return point


# ==================================================
# 6. PIXEL TO ROBOT COORDINATES
# ==================================================

def pixel_to_robot(u, v, z_plane=PLATE_HEIGHT):

    camera_ray = pixel_to_camera_ray(u, v)

    robot_ray = camera_ray_to_robot_ray(camera_ray)

    robot_point = intersect_plane(
        robot_ray,
        z_plane
    )

    return robot_point


# ==================================================
# 7. ROBOT COORDINATES TO PIXEL
# ==================================================

def robot_to_pixel(x, y, z):

    robot_point = np.array(
        [[x, y, z]],
        dtype=np.float64
    )

    camera_point = (
        rotation_matrix @ robot_point[0]
        + translation_vector.flatten()
    )

    if camera_point[2] <= 0:

        raise ValueError(
            "Point is behind the camera."
        )

    image_point, _ = cv2.projectPoints(
        robot_point,
        rotation_vector,
        translation_vector,
        camera_matrix,
        distortion_coefficients
    )

    u, v = image_point[0, 0]

    return u, v


# ==================================================
# 8. PIXEL TO OBJECT GRASP POSITION
# ==================================================

def pixel_to_grasp(u, v):

    # Calculate the center of the object top surface

    object_top = pixel_to_robot(
        u,
        v,
        OBJECT_TOP_Z
    )

    # Retain X and Y and lower Z to grasp height

    grasp_position = np.array([
        object_top[0],
        object_top[1],
        OBJECT_GRASP_Z
    ])

    return grasp_position


# ==================================================
# 9. BASIC TRANSFORMATION TEST
# ==================================================

if __name__ == "__main__":

    print("\nCoordinate Transformation Test")
    print("=" * 45)

    print("\nCamera position:")
    print(camera_position)

    print("\nRotation matrix:")
    print(rotation_matrix)

    u = image_size[0] / 2
    v = image_size[1] / 2

    print(f"\nTest pixel: ({u}, {v})")

    plate_point = pixel_to_robot(
        u,
        v,
        PLATE_HEIGHT
    )

    object_point = pixel_to_robot(
        u,
        v,
        OBJECT_TOP_Z
    )

    grasp_point = pixel_to_grasp(u, v)

    print("\nBuild plate coordinates:")
    print(plate_point)

    print("\nObject top coordinates:")
    print(object_point)

    print("\nObject grasp coordinates:")
    print(grasp_point)

    reconstructed_pixel = robot_to_pixel(
        *plate_point
    )

    print("\nReconstructed pixel:")
    print(reconstructed_pixel)

    round_trip_error = np.linalg.norm(
        np.array(reconstructed_pixel)
        - np.array([u, v])
    )

    print(
        f"\nRound-trip error: "
        f"{round_trip_error:.6f} pixels"
    )