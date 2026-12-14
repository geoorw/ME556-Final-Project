import cv2
import numpy as np

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    CAMERA_CALIBRATION_FILE
)


# ==================================================
# 1. LOAD CAMERA CALIBRATION PARAMETERS
# ==================================================

with np.load(CAMERA_CALIBRATION_FILE) as calibration:

    camera_matrix = calibration["camera_matrix"]

    distortion_coefficients = calibration[
        "distortion_coefficients"
    ]

    image_size = tuple(
        calibration["image_size"].astype(int)
    )

    rms_error = float(calibration["rms_error"])


print("\nCamera calibration loaded successfully.")

print("\nCamera matrix:")
print(camera_matrix)

print("\nDistortion coefficients:")
print(distortion_coefficients)

print(f"\nCalibration RMS error: {rms_error:.4f} pixels")

print(f"Calibration resolution: {image_size}")


# ==================================================
# 2. CONNECT TO CAMERA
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


# ==================================================
# 3. VERIFY CAMERA RESOLUTION
# ==================================================

success, frame = camera.read()

if not success:

    camera.release()

    raise RuntimeError("Unable to capture image.")

height, width = frame.shape[:2]

if (width, height) != image_size:

    camera.release()

    raise RuntimeError(
        "Camera resolution does not match calibration."
    )

print("\nCamera connected successfully.")


# ==================================================
# 4. GENERATE UNDISTORTION MAPS
# ==================================================

map_x, map_y = cv2.initUndistortRectifyMap(
    camera_matrix,
    distortion_coefficients,
    None,
    camera_matrix,
    image_size,
    cv2.CV_32FC1
)

print("Undistortion maps generated.")

print("\nControls:")
print("S - Save comparison images")
print("Q - Quit")


# ==================================================
# 5. LIVE IMAGE UNDISTORTION
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Unable to capture frame.")

            break

        if frame.shape[:2] != (height, width):

            print("Camera resolution changed.")

            break

        # Apply lens distortion correction
        corrected = cv2.remap(
            frame,
            map_x,
            map_y,
            cv2.INTER_LINEAR
        )

        # Create display copies
        original_display = frame.copy()

        corrected_display = corrected.copy()

        # Label original image
        cv2.putText(
            original_display,
            "Original Image",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Label corrected image
        cv2.putText(
            corrected_display,
            "Undistorted Image",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Combine images horizontally
        comparison = np.hstack(
            (original_display, corrected_display)
        )

        # Resize comparison for display only
        comparison_display = cv2.resize(
            comparison,
            None,
            fx=0.5,
            fy=0.5
        )

        cv2.imshow(
            "ME556 - Undistortion Comparison",
            comparison_display
        )

        key = cv2.waitKey(1) & 0xFF


        # Save full-resolution images
        if key in (ord("s"), ord("S")):

            cv2.imwrite(
                "original_image.png",
                frame
            )

            cv2.imwrite(
                "undistorted_image.png",
                corrected
            )

            cv2.imwrite(
                "undistortion_comparison.png",
                comparison
            )

            print("Comparison images saved.")


        # Quit program
        elif key in (ord("q"), ord("Q")):

            break


# ==================================================
# 6. RELEASE CAMERA
# ==================================================

finally:

    camera.release()

    cv2.destroyAllWindows()

    print("\nCamera disconnected.")