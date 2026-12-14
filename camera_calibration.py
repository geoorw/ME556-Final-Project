import cv2
import numpy as np
import glob
import os

from config import (
    CHECKERBOARD_SIZE,
    CHECKERBOARD_SQUARE_SIZE,
    CALIBRATION_IMAGE_DIR,
    CAMERA_CALIBRATION_FILE
)


# ==================================================
# 1. CORNER REFINEMENT PARAMETERS
# ==================================================

criteria = (
    cv2.TERM_CRITERIA_EPS
    + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


# ==================================================
# 2. GENERATE PHYSICAL CHECKERBOARD COORDINATES
# ==================================================

columns, rows = CHECKERBOARD_SIZE

object_template = np.zeros(
    (columns * rows, 3),
    dtype=np.float32
)

object_template[:, :2] = np.mgrid[
    0:columns,
    0:rows
].T.reshape(-1, 2)

object_template *= CHECKERBOARD_SQUARE_SIZE


# ==================================================
# 3. INITIALIZE POINT STORAGE
# ==================================================

object_points = []
image_points = []
valid_images = []

image_size = None


# ==================================================
# 4. LOAD CALIBRATION IMAGES
# ==================================================

images = sorted(
    glob.glob(
        os.path.join(
            CALIBRATION_IMAGE_DIR,
            "*.png"
        )
    )
)

print(f"\nFound {len(images)} calibration images.")

if len(images) == 0:
    raise RuntimeError("No calibration images found.")


# ==================================================
# 5. DETECT CHECKERBOARD CORNERS
# ==================================================

for filename in images:

    image = cv2.imread(filename)

    if image is None:
        print(f"Unable to read: {filename}")
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    current_size = gray.shape[::-1]

    if image_size is None:
        image_size = current_size

    if current_size != image_size:
        print(f"Skipped inconsistent resolution: {filename}")
        continue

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

        object_points.append(
            object_template.copy()
        )

        image_points.append(refined_corners)

        valid_images.append(filename)

        print(f"SUCCESS: {filename}")

    else:

        print(f"FAILED: {filename}")


# ==================================================
# 6. VERIFY CALIBRATION DATA
# ==================================================

print("\nCalibration Data Summary")
print("=" * 45)

print(f"Total images: {len(images)}")
print(f"Valid images: {len(valid_images)}")
print(f"Image resolution: {image_size}")

print(
    f"Total point correspondences: "
    f"{len(valid_images) * columns * rows}"
)

if len(valid_images) < 10:
    raise RuntimeError(
        "Insufficient valid calibration images."
    )


# ==================================================
# 7. CALCULATE CAMERA INTRINSIC PARAMETERS
# ==================================================

print("\nCalculating camera calibration...")

(
    rms_error,
    camera_matrix,
    distortion_coefficients,
    rotation_vectors,
    translation_vectors

) = cv2.calibrateCamera(
    object_points,
    image_points,
    image_size,
    None,
    None
)


# ==================================================
# 8. DISPLAY INTRINSIC CAMERA MATRIX
# ==================================================

print("\nCamera Intrinsic Matrix")
print("=" * 45)

print(camera_matrix)

fx = camera_matrix[0, 0]
fy = camera_matrix[1, 1]

cx = camera_matrix[0, 2]
cy = camera_matrix[1, 2]

print(f"\nFocal length fx: {fx:.4f} pixels")
print(f"Focal length fy: {fy:.4f} pixels")

print(f"Principal point cx: {cx:.4f} pixels")
print(f"Principal point cy: {cy:.4f} pixels")


# ==================================================
# 9. DISPLAY DISTORTION COEFFICIENTS
# ==================================================

print("\nDistortion Coefficients")
print("=" * 45)

distortion_names = [
    "k1",
    "k2",
    "p1",
    "p2",
    "k3"
]

for name, value in zip(
    distortion_names,
    distortion_coefficients.flatten()
):
    print(f"{name}: {value:.8f}")


# ==================================================
# 10. CALCULATE PER-IMAGE REPROJECTION ERROR
# ==================================================

# ==================================================
# 10. CALCULATE PER-IMAGE REPROJECTION ERROR
# ==================================================

print("\nReprojection Error per Image")
print("=" * 45)

per_image_errors = []

for i in range(len(object_points)):

    # Project physical points into image coordinates
    projected_points, _ = cv2.projectPoints(
        object_points[i],
        rotation_vectors[i],
        translation_vectors[i],
        camera_matrix,
        distortion_coefficients
    )

    # Ensure both arrays have identical dimensions
    detected = image_points[i].reshape(-1, 2)
    projected = projected_points.reshape(-1, 2)

    # Verify array dimensions
    assert detected.shape == projected.shape

    # Calculate corresponding point differences
    residuals = detected - projected

    # Calculate Euclidean distance for each point
    point_errors = np.linalg.norm(
        residuals,
        axis=1
    )

    # Calculate RMS error for this image
    error = np.sqrt(
        np.mean(point_errors ** 2)
    )

    per_image_errors.append(error)

    filename = os.path.basename(
        valid_images[i]
    )

    print(f"{filename}: {error:.4f} pixels")


# Independently verify OpenCV's overall RMS error

calculated_rms = np.sqrt(
    np.mean(np.array(per_image_errors) ** 2)
)

print(
    f"\nIndependently calculated RMS: "
    f"{calculated_rms:.4f} pixels"
)

print(
    f"OpenCV calculated RMS: "
    f"{rms_error:.4f} pixels"
)


# ==================================================
# 11. DISPLAY OVERALL CALIBRATION ERROR
# ==================================================

print("\nOverall Calibration Accuracy")
print("=" * 45)

print(f"Overall RMS error: {rms_error:.4f} pixels")

print(
    f"Mean per-image RMS error: "
    f"{np.mean(per_image_errors):.4f} pixels"
)

print(
    f"Maximum per-image RMS error: "
    f"{np.max(per_image_errors):.4f} pixels"
)

worst_index = np.argmax(per_image_errors)

print(
    f"Highest-error image: "
    f"{valid_images[worst_index]}"
)


# ==================================================
# 12. SAVE CAMERA CALIBRATION PARAMETERS
# ==================================================

np.savez(
    CAMERA_CALIBRATION_FILE,
    camera_matrix=camera_matrix,
    distortion_coefficients=distortion_coefficients,
    rotation_vectors=np.array(rotation_vectors),
    translation_vectors=np.array(translation_vectors),
    image_size=np.array(image_size),
    rms_error=rms_error,
    per_image_errors=np.array(per_image_errors),
    valid_images=np.array(valid_images)
)

print(
    f"\nCalibration saved to: "
    f"{CAMERA_CALIBRATION_FILE}"
)

print("\nCamera calibration complete.")