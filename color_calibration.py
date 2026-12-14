import cv2
import numpy as np
import json
import os

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    PLATE_CORNERS,
    COLOR_THRESHOLDS_FILE
)

from coordinate_transform import (
    robot_to_pixel,
    image_size
)


# ==================================================
# 1. INITIAL SETTINGS
# ==================================================

WINDOW_NAME = "ME556 - Color Calibration"

active_color = "red"

current_hsv = None

thresholds = {

    "red": {
        "h_min": 170,
        "h_max": 10,
        "s_min": 130,
        "s_max": 255,
        "v_min": 180,
        "v_max": 255
    },

    "blue": {
        "h_min": 95,
        "h_max": 135,
        "s_min": 100,
        "s_max": 255,
        "v_min": 100,
        "v_max": 255
    },

    "orange": {
        "h_min": 11,
        "h_max": 25,
        "s_min": 150,
        "s_max": 255,
        "v_min": 150,
        "v_max": 255
    }
}


# ==================================================
# 2. LOAD PREVIOUSLY SAVED THRESHOLDS
# ==================================================

if os.path.exists(COLOR_THRESHOLDS_FILE):

    with open(COLOR_THRESHOLDS_FILE, "r") as file:

        saved_thresholds = json.load(file)

    for color in thresholds:

        if color in saved_thresholds:

            thresholds[color].update(
                saved_thresholds[color]
            )

    print("Previous HSV thresholds loaded.")


# ==================================================
# 3. BUILD PLATE REGION OF INTEREST
# ==================================================

corner_order = [
    "front_left",
    "front_right",
    "rear_right",
    "rear_left"
]

plate_pixels = []

for corner in corner_order:

    robot_point = PLATE_CORNERS[corner]

    u, v = robot_to_pixel(*robot_point)

    plate_pixels.append([
        round(u),
        round(v)
    ])

plate_polygon = np.array(
    plate_pixels,
    dtype=np.int32
)

roi_mask = np.zeros(
    (image_size[1], image_size[0]),
    dtype=np.uint8
)

cv2.fillPoly(
    roi_mask,
    [plate_polygon],
    255
)


# ==================================================
# 4. HSV SEGMENTATION FUNCTION
# ==================================================

def create_color_mask(hsv, values):

    h_min = values["h_min"]
    h_max = values["h_max"]

    s_min = values["s_min"]
    s_max = values["s_max"]

    v_min = values["v_min"]
    v_max = values["v_max"]

    if h_min <= h_max:

        lower = np.array([
            h_min, s_min, v_min
        ])

        upper = np.array([
            h_max, s_max, v_max
        ])

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

    else:

        # Handle hue wraparound for red

        lower_1 = np.array([
            h_min, s_min, v_min
        ])

        upper_1 = np.array([
            179, s_max, v_max
        ])

        lower_2 = np.array([
            0, s_min, v_min
        ])

        upper_2 = np.array([
            h_max, s_max, v_max
        ])

        mask_1 = cv2.inRange(
            hsv, lower_1, upper_1
        )

        mask_2 = cv2.inRange(
            hsv, lower_2, upper_2
        )

        mask = cv2.bitwise_or(
            mask_1,
            mask_2
        )

    return mask


# ==================================================
# 5. DISPLAY SETTINGS
# ==================================================

# Resize each image to fit both views on one screen

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360


# ==================================================
# 6. MOUSE CALLBACK FOR HSV SAMPLING
# ==================================================

def mouse_callback(event, x, y, flags, param):

    if event != cv2.EVENT_LBUTTONDOWN:

        return

    if current_hsv is None:

        return

    # Only sample the original image on the left

    if not (
        0 <= x < DISPLAY_WIDTH
        and 0 <= y < DISPLAY_HEIGHT
    ):

        return

    height, width = current_hsv.shape[:2]

    # Convert display coordinates to original pixels

    u = int(x * width / DISPLAY_WIDTH)

    v = int(y * height / DISPLAY_HEIGHT)

    h, s, value = current_hsv[v, u]

    region = current_hsv[
        max(0, v - 5):min(height, v + 6),
        max(0, u - 5):min(width, u + 6)
    ]

    median_hsv = np.median(
        region.reshape(-1, 3),
        axis=0
    )

    print("\nHSV Sample")
    print("=" * 35)

    print(f"Pixel: ({u}, {v})")

    print(f"H: {h}")
    print(f"S: {s}")
    print(f"V: {value}")

    print(
        f"Local median HSV: "
        f"{median_hsv.round(1)}"
    )


# ==================================================
# 7. CREATE SINGLE WINDOW
# ==================================================

def nothing(value):

    pass


cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_AUTOSIZE
)

cv2.setMouseCallback(
    WINDOW_NAME,
    mouse_callback
)


# ==================================================
# 8. CREATE HSV SLIDERS
# ==================================================

trackbar_names = {

    "h_min": "H Min",
    "h_max": "H Max",

    "s_min": "S Min",
    "s_max": "S Max",

    "v_min": "V Min",
    "v_max": "V Max"
}

for key, name in trackbar_names.items():

    maximum = 179 if key.startswith("h") else 255

    cv2.createTrackbar(
        name,
        WINDOW_NAME,
        thresholds[active_color][key],
        maximum,
        nothing
    )


# ==================================================
# 9. TRACKBAR FUNCTIONS
# ==================================================

def load_trackbars(color):

    for key, name in trackbar_names.items():

        cv2.setTrackbarPos(
            name,
            WINDOW_NAME,
            thresholds[color][key]
        )


def read_trackbars():

    values = {}

    for key, name in trackbar_names.items():

        values[key] = cv2.getTrackbarPos(
            name,
            WINDOW_NAME
        )

    return values


# ==================================================
# 10. CONNECT TO CAMERA
# ==================================================

camera = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():

    cv2.destroyAllWindows()

    raise RuntimeError(
        "Unable to connect to camera."
    )

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT_PIXELS
)


# ==================================================
# 11. DISPLAY CONTROLS
# ==================================================

print("\nColor Calibration Controls")
print("=" * 40)

print("1 - Red")
print("2 - Blue")
print("3 - Orange")

print("Left click - Sample HSV")

print("S - Save all HSV thresholds")

print("Q - Quit")


# ==================================================
# 12. LIVE CAMERA LOOP
# ==================================================

kernel = np.ones(
    (3, 3),
    dtype=np.uint8
)

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Unable to capture frame.")

            break

        height, width = frame.shape[:2]

        if (width, height) != image_size:

            raise RuntimeError(
                "Camera resolution does not "
                "match calibration."
            )


        # Convert image to HSV

        current_hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )


        # Read current slider values

        thresholds[active_color] = read_trackbars()


        # Create color segmentation mask

        mask = create_color_mask(
            current_hsv,
            thresholds[active_color]
        )


        # Restrict detection to build plate

        mask = cv2.bitwise_and(
            mask,
            roi_mask
        )


        # Remove small isolated pixels

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )


        # Fill small gaps

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )


        # Prepare original camera image

        display = frame.copy()

        cv2.polylines(
            display,
            [plate_polygon],
            True,
            (0, 255, 0),
            2
        )


        # Convert binary mask to BGR

        mask_display = cv2.cvtColor(
            mask,
            cv2.COLOR_GRAY2BGR
        )


        # Resize both images

        display = cv2.resize(
            display,
            (DISPLAY_WIDTH, DISPLAY_HEIGHT)
        )

        mask_display = cv2.resize(
            mask_display,
            (DISPLAY_WIDTH, DISPLAY_HEIGHT),
            interpolation=cv2.INTER_NEAREST
        )


        # Label original camera image

        cv2.putText(
            display,
            f"Original | {active_color.upper()}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


        # Label binary mask

        cv2.putText(
            mask_display,
            "Binary Mask",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


        # Combine both images horizontally

        combined = np.hstack([
            display,
            mask_display
        ])


        # Display everything in one window

        cv2.imshow(
            WINDOW_NAME,
            combined
        )

        key = cv2.waitKey(1) & 0xFF


        # ==========================================
        # 13. KEYBOARD CONTROLS
        # ==========================================

        if key == ord("1"):

            active_color = "red"

            load_trackbars(active_color)

            print("\nCalibrating RED")


        elif key == ord("2"):

            active_color = "blue"

            load_trackbars(active_color)

            print("\nCalibrating BLUE")


        elif key == ord("3"):

            active_color = "orange"

            load_trackbars(active_color)

            print("\nCalibrating ORANGE")


        elif key in (ord("s"), ord("S")):

            thresholds[active_color] = (
                read_trackbars()
            )

            with open(
                COLOR_THRESHOLDS_FILE,
                "w"
            ) as file:

                json.dump(
                    thresholds,
                    file,
                    indent=4
                )

            print("\nHSV thresholds saved.")

            print(
                json.dumps(
                    thresholds,
                    indent=4
                )
            )


        elif key in (ord("q"), ord("Q")):

            break


# ==================================================
# 14. RELEASE CAMERA
# ==================================================

finally:

    camera.release()

    cv2.destroyAllWindows()

    print("\nCamera disconnected.")