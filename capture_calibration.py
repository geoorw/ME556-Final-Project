import cv2
import os

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    CHECKERBOARD_SIZE,
    CALIBRATION_IMAGE_COUNT,
    CALIBRATION_IMAGE_DIR
)


# ==================================================
# 1. CREATE CALIBRATION IMAGE DIRECTORY
# ==================================================

os.makedirs(CALIBRATION_IMAGE_DIR, exist_ok=True)


# ==================================================
# 2. CONNECT TO CAMERA
# ==================================================

camera = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():
    print("Unable to connect to camera.")
    exit()

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT_PIXELS
)

print("Camera connected successfully.")

print("\nCalibration Instructions:")
print("S - Save valid calibration image")
print("Q - Quit calibration")


# ==================================================
# 3. CORNER REFINEMENT PARAMETERS
# ==================================================

criteria = (
    cv2.TERM_CRITERIA_EPS
    + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

image_count = 0


# ==================================================
# 4. CAPTURE CALIBRATION IMAGES
# ==================================================

try:

    while image_count < CALIBRATION_IMAGE_COUNT:

        success, frame = camera.read()

        if not success:
            print("Unable to capture image.")
            break

        # Preserve original image
        display = frame.copy()

        # Convert image to grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Detect internal checkerboard corners
        found, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD_SIZE,
            None
        )

        if found:

            # Refine detected corner positions
            refined_corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            # Draw detected corners
            cv2.drawChessboardCorners(
                display,
                CHECKERBOARD_SIZE,
                refined_corners,
                found
            )

            status = "Checkerboard detected"
            color = (0, 255, 0)

        else:

            status = "Checkerboard not detected"
            color = (0, 0, 255)


        # Display detection status
        cv2.putText(
            display,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Display number of saved images
        cv2.putText(
            display,
            f"Images: {image_count}/{CALIBRATION_IMAGE_COUNT}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "ME556 - Camera Calibration",
            display
        )

        key = cv2.waitKey(1) & 0xFF


        # Save calibration image
        if key in (ord("s"), ord("S")):

            if found:

                filename = os.path.join(
                    CALIBRATION_IMAGE_DIR,
                    f"calibration_{image_count + 1:02d}.png"
                )

                if os.path.exists(filename):
                    print("File already exists. Move previous images first.")
                    break

                saved = cv2.imwrite(filename, frame)

                if saved:
                    image_count += 1
                    print(f"Saved: {filename}")
                else:
                    print("Unable to save image.")

            else:

                print("Cannot save: checkerboard not detected.")


        # Quit calibration
        elif key in (ord("q"), ord("Q")):

            break


# ==================================================
# 5. RELEASE CAMERA
# ==================================================

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nCamera disconnected.")
    print(f"Total calibration images: {image_count}")