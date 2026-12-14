import cv2
import numpy as np

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    CAMERA_CALIBRATION_FILE,
    PLATE_CALIBRATION_FILE,
    CHECKERBOARD_SIZE,
    CHECKERBOARD_SQUARE_SIZE,
    CHECKERBOARD_REFERENCE,
    CAMERA_HEIGHT
)


# ==================================================
# 1. LOAD INTRINSIC CAMERA CALIBRATION
# ==================================================

with np.load(CAMERA_CALIBRATION_FILE) as calibration:

    camera_matrix = calibration["camera_matrix"]

    distortion_coefficients = calibration[
        "distortion_coefficients"
    ]

    image_size = tuple(
        calibration["image_size"].astype(int)
    )

print("Intrinsic camera calibration loaded.")


# ==================================================
# 2. GENERATE PHYSICAL CHECKERBOARD COORDINATES
# ==================================================

columns, rows = CHECKERBOARD_SIZE

reference_x, reference_y, reference_z = (
    CHECKERBOARD_REFERENCE
)

object_points = []

# Generate points from top-left to bottom-right

for row in range(rows):

    for column in range(columns):

        x = reference_x + (
            rows - 1 - row
        ) * CHECKERBOARD_SQUARE_SIZE

        y = reference_y - (
            column * CHECKERBOARD_SQUARE_SIZE
        )

        z = reference_z

        object_points.append([x, y, z])

object_points = np.array(
    object_points,
    dtype=np.float32
)

print("\nPhysical checkerboard coordinates:")
print(object_points)


# ==================================================
# 3. CONNECT TO CAMERA
# ==================================================

camera = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():
    raise RuntimeError("Unable to connect to camera.")

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT_PIXELS
)

print("\nCamera connected successfully.")

print("\nControls:")
print("S - Perform extrinsic calibration")
print("Q - Quit")


# ==================================================
# 4. CORNER REFINEMENT PARAMETERS
# ==================================================

criteria = (
    cv2.TERM_CRITERIA_EPS
    + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


# ==================================================
# 5. DETECT CHECKERBOARD
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to capture frame.")
            break

        height, width = frame.shape[:2]

        if (width, height) != image_size:

            raise RuntimeError(
                "Camera resolution does not match "
                "intrinsic calibration."
            )

        display = frame.copy()

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        found, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD_SIZE,
            None
        )

        if found:

            refined_corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )


            # ======================================
            # 6. STANDARDIZE CORNER ORDER
            # ======================================

            corner_grid = refined_corners.reshape(
                rows,
                columns,
                2
            )

            # Ensure rows run from top to bottom

            if (
                corner_grid[0, :, 1].mean()
                > corner_grid[-1, :, 1].mean()
            ):

                corner_grid = corner_grid[::-1, :, :]


            # Ensure columns run from left to right

            if (
                corner_grid[:, 0, 0].mean()
                > corner_grid[:, -1, 0].mean()
            ):

                corner_grid = corner_grid[:, ::-1, :]

            image_points = np.ascontiguousarray(
                corner_grid.reshape(-1, 1, 2),
                dtype=np.float32
            )

            cv2.drawChessboardCorners(
                display,
                CHECKERBOARD_SIZE,
                image_points,
                True
            )


            # Label the four outer internal corners

            corner_indices = {
                "TL": 0,
                "TR": columns - 1,
                "BL": (rows - 1) * columns,
                "BR": rows * columns - 1
            }

            for label, index in corner_indices.items():

                u, v = image_points[index, 0]

                position = (int(u), int(v))

                cv2.circle(
                    display,
                    position,
                    7,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    display,
                    label,
                    (int(u) + 10, int(v) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            status = "Checkerboard detected"

            color = (0, 255, 0)

        else:

            status = "Checkerboard not detected"

            color = (0, 0, 255)

        cv2.putText(
            display,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow(
            "ME556 - Extrinsic Calibration",
            display
        )

        key = cv2.waitKey(1) & 0xFF


        # ==========================================
        # 7. CALCULATE EXTRINSIC PARAMETERS
        # ==========================================

        if key in (ord("s"), ord("S")):

            if not found:

                print("Checkerboard not detected.")

                continue

            success, rotation_vector, translation_vector = (
                cv2.solvePnP(
                    object_points,
                    image_points,
                    camera_matrix,
                    distortion_coefficients,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
            )

            if not success:

                print("Extrinsic calibration failed.")

                continue


            # ======================================
            # 8. CALCULATE ROTATION MATRIX
            # ======================================

            rotation_matrix, _ = cv2.Rodrigues(
                rotation_vector
            )

            print("\nRotation Vector:")
            print(rotation_vector)

            print("\nRotation Matrix:")
            print(rotation_matrix)

            print("\nTranslation Vector:")
            print(translation_vector)


            # ======================================
            # 9. CALCULATE CAMERA POSITION
            # ======================================

            camera_position = (
                -rotation_matrix.T
                @ translation_vector
            )

            camera_x, camera_y, camera_z = (
                camera_position.flatten()
            )

            print("\nCamera Position in Robot Coordinates")
            print("=" * 45)

            print(f"X: {camera_x:.4f} mm")
            print(f"Y: {camera_y:.4f} mm")
            print(f"Z: {camera_z:.4f} mm")

            print(
                f"\nMeasured camera height: "
                f"{CAMERA_HEIGHT:.4f} mm"
            )

            height_error = camera_z - CAMERA_HEIGHT

            print(
                f"Camera height difference: "
                f"{height_error:.4f} mm"
            )


            # ======================================
            # 10. CALCULATE REPROJECTION ERROR
            # ======================================

            projected_points, _ = cv2.projectPoints(
                object_points,
                rotation_vector,
                translation_vector,
                camera_matrix,
                distortion_coefficients
            )

            detected = image_points.reshape(-1, 2)

            projected = projected_points.reshape(-1, 2)

            residuals = detected - projected

            point_errors = np.linalg.norm(
                residuals,
                axis=1
            )

            rms_error = np.sqrt(
                np.mean(point_errors ** 2)
            )

            print("\nExtrinsic Calibration Accuracy")
            print("=" * 45)

            print(
                f"RMS reprojection error: "
                f"{rms_error:.4f} pixels"
            )

            print(
                f"Maximum point error: "
                f"{np.max(point_errors):.4f} pixels"
            )


            # ======================================
            # 11. GENERATE TRANSFORMATION MATRICES
            # ======================================

            robot_to_camera = np.eye(4)

            robot_to_camera[:3, :3] = rotation_matrix

            robot_to_camera[:3, 3] = (
                translation_vector.flatten()
            )

            camera_to_robot = np.linalg.inv(
                robot_to_camera
            )

            print("\nRobot-to-Camera Transformation:")
            print(robot_to_camera)

            print("\nCamera-to-Robot Transformation:")
            print(camera_to_robot)


            # ======================================
            # 12. SAVE CALIBRATION PARAMETERS
            # ======================================

            np.savez(
                PLATE_CALIBRATION_FILE,
                rotation_vector=rotation_vector,
                rotation_matrix=rotation_matrix,
                translation_vector=translation_vector,
                camera_position=camera_position,
                robot_to_camera=robot_to_camera,
                camera_to_robot=camera_to_robot,
                object_points=object_points,
                image_points=image_points,
                image_size=np.array(image_size),
                rms_error=rms_error
            )

            cv2.imwrite(
                "plate_calibration_reference.png",
                display
            )

            print(
                f"\nCalibration saved to: "
                f"{PLATE_CALIBRATION_FILE}"
            )

            print("\nExtrinsic calibration complete.")

            break

        elif key in (ord("q"), ord("Q")):

            break

finally:

    camera.release()

    cv2.destroyAllWindows()

    print("\nCamera disconnected.")