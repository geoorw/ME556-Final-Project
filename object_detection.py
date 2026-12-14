
import cv2
import numpy as np
import json

from collections import deque

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    COLOR_THRESHOLDS_FILE,
    OBJECT_COLORS,
    OBJECT_LENGTH,
    OBJECT_WIDTH,
    OBJECT_TOP_Z,
    OBJECT_GRASP_Z,
    OBJECT_APPROACH_Z,
    PLATE_CORNERS,
    PLATE_X_MIN,
    PLATE_X_MAX,
    PLATE_Y_MIN,
    PLATE_Y_MAX
)

from coordinate_transform import (
    pixel_to_robot,
    robot_to_pixel,
    image_size
)


# ==================================================
# 1. DETECTION CONFIGURATION
# ==================================================

WINDOW_NAME = "ME556 - Object Detection"

MIN_CONTOUR_AREA = 300

DIMENSION_TOLERANCE = 30.0

MIN_RECTANGULARITY = 0.40

ROI_MARGIN = 15

# Temporal filtering parameters

HISTORY_LENGTH = 10

MIN_VALID_DETECTIONS = 8

MAX_MISSED_FRAMES = 5

MAX_POSITION_VARIATION = 2.0

MAX_ORIENTATION_VARIATION = 5.0

# Reset tracking if an object moves significantly

TRACK_RESET_DISTANCE = 5.0

# Optional brightness compensation

BRIGHTNESS_OFFSET = 15

brightness_compensation = False

# Display and diagnostic settings

debug_mode = False

display_mode = "normal"

COLOR_BGR = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "orange": (0, 165, 255)
}


# ==================================================
# 2. LOAD HSV CALIBRATION
# ==================================================

with open(COLOR_THRESHOLDS_FILE, "r") as file:

    thresholds = json.load(file)

print("HSV calibration loaded successfully.")

for color in OBJECT_COLORS:

    if color not in thresholds:

        raise RuntimeError(
            f"Missing HSV calibration for {color}"
        )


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
top_pixels = []

for corner in corner_order:

    x, y, z = PLATE_CORNERS[corner]

    # Build plate surface

    u, v = robot_to_pixel(x, y, z)

    plate_pixels.append([
        round(u),
        round(v)
    ])

    # Object top surface

    u, v = robot_to_pixel(
        x,
        y,
        OBJECT_TOP_Z
    )

    top_pixels.append([
        round(u),
        round(v)
    ])


plate_polygon = np.array(
    plate_pixels,
    dtype=np.int32
)

top_polygon = np.array(
    top_pixels,
    dtype=np.int32
)


# Combine the two projected boundaries

combined_points = np.vstack([
    plate_polygon,
    top_polygon
])

roi_polygon = cv2.convexHull(
    combined_points
)

roi_mask = np.zeros(
    (image_size[1], image_size[0]),
    dtype=np.uint8
)

cv2.fillPoly(
    roi_mask,
    [roi_polygon],
    255
)


# Expand ROI slightly to prevent clipping near edges

roi_kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (
        ROI_MARGIN * 2 + 1,
        ROI_MARGIN * 2 + 1
    )
)

roi_mask = cv2.dilate(
    roi_mask,
    roi_kernel
)


# ==================================================
# 4. MORPHOLOGICAL FILTERS
# ==================================================

opening_kernel = np.ones(
    (3, 3),
    dtype=np.uint8
)

closing_kernel = np.ones(
    (5, 5),
    dtype=np.uint8
)


# ==================================================
# 5. CREATE HSV COLOR MASK
# ==================================================

def create_color_mask(hsv, color):

    values = thresholds[color]

    h_min = values["h_min"]
    h_max = values["h_max"]

    s_min = values["s_min"]
    s_max = values["s_max"]

    v_min = values["v_min"]
    v_max = values["v_max"]

    # Normal hue range

    if h_min <= h_max:

        mask = cv2.inRange(
            hsv,
            np.array([
                h_min,
                s_min,
                v_min
            ]),
            np.array([
                h_max,
                s_max,
                v_max
            ])
        )

    # Hue wraparound for red

    else:

        mask_1 = cv2.inRange(
            hsv,
            np.array([
                h_min,
                s_min,
                v_min
            ]),
            np.array([
                179,
                s_max,
                v_max
            ])
        )

        mask_2 = cv2.inRange(
            hsv,
            np.array([
                0,
                s_min,
                v_min
            ]),
            np.array([
                h_max,
                s_max,
                v_max
            ])
        )

        mask = cv2.bitwise_or(
            mask_1,
            mask_2
        )

    # Restrict detection to expanded ROI

    mask = cv2.bitwise_and(
        mask,
        roi_mask
    )

    # Remove small isolated regions

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        opening_kernel
    )

    # Fill small holes and gaps

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        closing_kernel
    )

    mask = cv2.bitwise_and(
        mask,
        roi_mask
    )

    return mask


# ==================================================
# 6. CONTOUR COORDINATE TRANSFORMATION
# ==================================================

def contour_to_robot(contour):

    robot_points = []

    for point in contour:

        u, v = point[0]

        x, y, z = pixel_to_robot(
            float(u),
            float(v),
            OBJECT_TOP_Z
        )

        robot_points.append([
            x,
            y
        ])

    return np.array(
        robot_points,
        dtype=np.float32
    )


# ==================================================
# 7. ORIENTATION FUNCTIONS
# ==================================================

def normalize_angle(angle):

    return (
        (angle + 45.0) % 90.0
    ) - 45.0


def average_orientation(angles):

    # Multiply by four to account for
    # the 90-degree symmetry of a square

    radians = np.radians(
        np.array(angles) * 4.0
    )

    mean_sin = np.mean(
        np.sin(radians)
    )

    mean_cos = np.mean(
        np.cos(radians)
    )

    mean_angle = np.degrees(
        np.arctan2(
            mean_sin,
            mean_cos
        )
    ) / 4.0

    return normalize_angle(
        mean_angle
    )


# ==================================================
# 8. PHYSICAL BUILD PLATE VALIDATION
# ==================================================

def inside_build_plate(box_robot):

    # Allow a small measurement tolerance

    margin = 2.0

    for x, y in box_robot:

        if not (
            PLATE_X_MIN - margin
            <= x <=
            PLATE_X_MAX + margin
        ):

            return False

        if not (
            PLATE_Y_MIN - margin
            <= y <=
            PLATE_Y_MAX + margin
        ):

            return False

    return True


# ==================================================
# 9. AUTOMATIC OBJECT DETECTION
# ==================================================

def detect_objects(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # Optional global brightness compensation

    if brightness_compensation:

        value = hsv[:, :, 2].astype(
            np.int16
        )

        value = np.clip(
            value + BRIGHTNESS_OFFSET,
            0,
            255
        )

        hsv[:, :, 2] = value.astype(
            np.uint8
        )

    detected_objects = []

    masks = {}

    diagnostics = {}

    for color in OBJECT_COLORS:

        mask = create_color_mask(
            hsv,
            color
        )

        masks[color] = mask

        diagnostics[color] = []

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Examine largest contours first

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        candidates = []

        for contour in contours:

            area = cv2.contourArea(
                contour
            )

            if area < MIN_CONTOUR_AREA:

                continue

            # Transform contour into robot coordinates

            robot_contour = contour_to_robot(
                contour
            )

            rectangle = cv2.minAreaRect(
                robot_contour
            )

            center, dimensions, angle = rectangle

            x, y = center

            width, length = dimensions

            if width <= 0 or length <= 0:

                continue

            # Calculate rectangularity

            physical_area = cv2.contourArea(
                robot_contour
            )

            rectangle_area = width * length

            rectangularity = (
                physical_area / rectangle_area
            )

            # Validate dimensions

            if (
                abs(width - OBJECT_WIDTH)
                > DIMENSION_TOLERANCE

                or

                abs(length - OBJECT_LENGTH)
                > DIMENSION_TOLERANCE
            ):

                diagnostics[color].append(
                    f"Size rejected: "
                    f"{width:.1f} x {length:.1f} mm"
                )

                continue

            # Validate rectangularity

            if rectangularity < MIN_RECTANGULARITY:

                diagnostics[color].append(
                    f"Shape rejected: "
                    f"{rectangularity:.3f}"
                )

                continue

            # Calculate physical rectangle corners

            box_robot = cv2.boxPoints(
                rectangle
            )

            # Confirm object is physically on plate

            if not inside_build_plate(
                box_robot
            ):

                diagnostics[color].append(
                    "Outside physical plate"
                )

                continue

            # Calculate orientation

            edge = (
                box_robot[1]
                - box_robot[0]
            )

            orientation = np.degrees(
                np.arctan2(
                    edge[1],
                    edge[0]
                )
            )

            orientation = normalize_angle(
                orientation
            )

            # Project center into camera coordinates

            u, v = robot_to_pixel(
                x,
                y,
                OBJECT_TOP_Z
            )

            # Project rectangle corners

            box_pixels = []

            for corner_x, corner_y in box_robot:

                corner_u, corner_v = robot_to_pixel(
                    corner_x,
                    corner_y,
                    OBJECT_TOP_Z
                )

                box_pixels.append([
                    round(corner_u),
                    round(corner_v)
                ])

            box_pixels = np.array(
                box_pixels,
                dtype=np.int32
            )

            # Calculate dimension error

            dimension_error = (
                abs(width - OBJECT_WIDTH)
                +
                abs(length - OBJECT_LENGTH)
            )

            # Candidate quality score

            quality_score = (
                rectangularity
                -
                dimension_error / 20.0
            )

            candidates.append({

                "color": color,

                "pixel_center": (
                    float(u),
                    float(v)
                ),

                "top_center": (
                    float(x),
                    float(y),
                    OBJECT_TOP_Z
                ),

                "grasp_position": (
                    float(x),
                    float(y),
                    OBJECT_GRASP_Z
                ),

                "approach_position": (
                    float(x),
                    float(y),
                    OBJECT_APPROACH_Z
                ),

                "width": float(width),

                "length": float(length),

                "orientation": float(
                    orientation
                ),

                "rectangularity": float(
                    rectangularity
                ),

                "box_pixels": box_pixels,

                "quality_score": quality_score
            })

        # We currently expect one object per color

        if candidates:

            best_candidate = max(
                candidates,
                key=lambda obj: obj["quality_score"]
            )

            detected_objects.append(
                best_candidate
            )

        elif not diagnostics[color]:

            diagnostics[color].append(
                "No sufficiently large contour"
            )

    return (
        detected_objects,
        masks,
        diagnostics
    )


# ==================================================
# 10. INITIALIZE OBJECT TRACKING
# ==================================================

tracks = {}

for color in OBJECT_COLORS:

    tracks[color] = {

        "history": deque(
            maxlen=HISTORY_LENGTH
        ),

        "valid_history": deque(
            maxlen=HISTORY_LENGTH
        ),

        "last_object": None,

        "missed_frames": 0
    }


# ==================================================
# 11. RESET TRACKING
# ==================================================

def reset_tracking():

    for color in OBJECT_COLORS:

        tracks[color]["history"].clear()

        tracks[color]["valid_history"].clear()

        tracks[color]["last_object"] = None

        tracks[color]["missed_frames"] = 0


# ==================================================
# 12. TEMPORAL OBJECT TRACKING
# ==================================================

def update_tracks(objects):

    current_objects = {

        obj["color"]: obj

        for obj in objects
    }

    tracked_objects = []

    for color in OBJECT_COLORS:

        track = tracks[color]

        fresh_detection = (
            color in current_objects
        )

        if fresh_detection:

            obj = current_objects[color]

            # Reset averaging if the object has moved

            if track["last_object"] is not None:

                previous_position = np.array(
                    track["last_object"]["top_center"][:2]
                )

                current_position = np.array(
                    obj["top_center"][:2]
                )

                displacement = np.linalg.norm(
                    current_position
                    - previous_position
                )

                angle_change = abs(
                    normalize_angle(
                        obj["orientation"]
                        -
                        track["last_object"]["orientation"]
                    )
                )

                if (
                    displacement > TRACK_RESET_DISTANCE

                    or

                    angle_change > 10.0
                ):

                    track["history"].clear()

                    track["valid_history"].clear()

            track["history"].append(
                obj
            )

            track["valid_history"].append(
                True
            )

            track["last_object"] = obj

            track["missed_frames"] = 0

        else:

            track["missed_frames"] += 1

            track["history"].append(
                None
            )

            track["valid_history"].append(
                False
            )

        # Remove objects that have been missing too long

        if (
            track["missed_frames"]
            > MAX_MISSED_FRAMES
        ):

            track["history"].clear()

            track["valid_history"].clear()

            track["last_object"] = None

            continue

        if track["last_object"] is None:

            continue

        history = [

            item

            for item in track["history"]

            if item is not None
        ]

        if not history:

            continue

        # Average physical coordinates

        positions = np.array([

            item["top_center"][:2]

            for item in history
        ])

        mean_position = np.mean(
            positions,
            axis=0
        )

        x, y = mean_position

        # Average orientation

        orientations = [

            item["orientation"]

            for item in history
        ]

        mean_orientation = average_orientation(
            orientations
        )

        # Average measured dimensions

        mean_width = np.mean([

            item["width"]

            for item in history
        ])

        mean_length = np.mean([

            item["length"]

            for item in history
        ])

        # Evaluate position stability

        position_variation = np.max(
            np.linalg.norm(
                positions - mean_position,
                axis=1
            )
        )

        # Evaluate orientation stability

        orientation_variation = max([

            abs(
                normalize_angle(
                    angle - mean_orientation
                )
            )

            for angle in orientations
        ])

        valid_count = sum(
            track["valid_history"]
        )

        # Check average dimensions

        accurate_dimensions = (

            abs(mean_width - OBJECT_WIDTH)
            <= 2.0

            and

            abs(mean_length - OBJECT_LENGTH)
            <= 2.0
        )

        # Preliminary vision readiness

        ready = (

            fresh_detection

            and

            len(track["valid_history"])
            == HISTORY_LENGTH

            and

            valid_count >= MIN_VALID_DETECTIONS

            and

            position_variation
            <= MAX_POSITION_VARIATION

            and

            orientation_variation
            <= MAX_ORIENTATION_VARIATION

            and

            accurate_dimensions

            and

            track["last_object"]["rectangularity"]
            >= 0.85
        )

        # Copy most recent detection

        tracked = track["last_object"].copy()

        # Replace coordinates with averaged values

        tracked["top_center"] = (
            float(x),
            float(y),
            OBJECT_TOP_Z
        )

        tracked["grasp_position"] = (
            float(x),
            float(y),
            OBJECT_GRASP_Z
        )

        tracked["approach_position"] = (
            float(x),
            float(y),
            OBJECT_APPROACH_Z
        )

        tracked["orientation"] = float(
            mean_orientation
        )

        tracked["width"] = float(
            mean_width
        )

        tracked["length"] = float(
            mean_length
        )

        tracked["pixel_center"] = robot_to_pixel(
            x,
            y,
            OBJECT_TOP_Z
        )

        tracked["fresh"] = fresh_detection

        tracked["ready"] = ready

        tracked["valid_count"] = valid_count

        tracked["position_variation"] = float(
            position_variation
        )

        tracked["orientation_variation"] = float(
            orientation_variation
        )

        tracked["missed_frames"] = (
            track["missed_frames"]
        )

        tracked_objects.append(
            tracked
        )

    return tracked_objects


# ==================================================
# 13. TEXT DISPLAY HELPER
# ==================================================

def draw_text(
    image,
    text,
    position,
    scale=0.5,
    color=(255, 255, 255)
):

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        3
    )

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1
    )


# ==================================================
# 14. DRAW TRACKED OBJECTS
# ==================================================

def draw_objects(
    frame,
    objects,
    raw_count,
    diagnostics
):

    display = frame.copy()

    # Actual build plate boundary

    cv2.polylines(
        display,
        [plate_polygon],
        True,
        (0, 255, 0),
        2
    )

    # Show elevated ROI in diagnostic mode

    if debug_mode:

        cv2.polylines(
            display,
            [top_polygon],
            True,
            (255, 255, 0),
            2
        )

    for obj in objects:

        color = COLOR_BGR[
            obj["color"]
        ]

        u, v = obj["pixel_center"]

        u = round(u)
        v = round(v)

        x, y, z = obj["top_center"]

        if not obj["fresh"]:

            status = "STALE"

            status_color = (
                150, 150, 150
            )

            color = status_color

        elif obj["ready"]:

            status = "VISION READY"

            status_color = (
                0, 255, 0
            )

        else:

            status = "TRACKING"

            status_color = (
                0, 255, 255
            )

        # Draw latest detected rectangle

        cv2.polylines(
            display,
            [obj["box_pixels"]],
            True,
            color,
            2
        )

        # Draw averaged center point

        cv2.circle(
            display,
            (u, v),
            5,
            status_color,
            -1
        )

        labels = [

            f"{obj['color'].upper()} | {status}",

            f"X: {x:.1f} mm",

            f"Y: {y:.1f} mm",

            f"Z: {z:.1f} mm",

            f"Angle: {obj['orientation']:.1f} deg",

            f"{obj['width']:.1f} x "
            f"{obj['length']:.1f} mm",

            f"Valid: {obj['valid_count']}/"
            f"{HISTORY_LENGTH}"
        ]

        text_x = max(
            5,
            min(
                u + 15,
                display.shape[1] - 250
            )
        )

        text_y = max(
            20,
            min(
                v - 50,
                display.shape[0] - 150
            )
        )

        for i, label in enumerate(labels):

            draw_text(
                display,
                label,
                (
                    text_x,
                    text_y + i * 19
                ),
                color=(
                    status_color

                    if i == 0

                    else (255, 255, 255)
                )
            )

    ready_count = sum(

        obj["ready"]

        for obj in objects
    )

    draw_text(
        display,
        f"Detected: {raw_count}",
        (20, 30),
        0.7,
        (0, 255, 0)
    )

    draw_text(
        display,
        f"Tracked: {len(objects)}",
        (20, 60),
        0.7
    )

    draw_text(
        display,
        f"Vision ready: {ready_count}",
        (20, 90),
        0.7
    )

    draw_text(
        display,
        f"Brightness: "
        f"{'ON' if brightness_compensation else 'OFF'}",
        (20, 120)
    )

    # Display rejection reasons

    if debug_mode:

        y_position = 160

        for color in OBJECT_COLORS:

            messages = diagnostics[color]

            message = (

                messages[0]

                if messages

                else "Contour accepted"
            )

            draw_text(
                display,
                f"{color.upper()}: {message}",
                (20, y_position),
                0.5
            )

            y_position += 25

    return display


# ==================================================
# 15. DISPLAY SEGMENTATION MASKS
# ==================================================

def draw_masks(frame, masks):

    panel_width = 640
    panel_height = 360

    original = cv2.resize(
        frame,
        (panel_width, panel_height)
    )

    draw_text(
        original,
        "Original camera image",
        (10, 25),
        0.6
    )

    panels = [original]

    for color in OBJECT_COLORS:

        mask = masks[color]

        mask_display = cv2.cvtColor(
            mask,
            cv2.COLOR_GRAY2BGR
        )

        mask_display = cv2.resize(
            mask_display,
            (panel_width, panel_height),
            interpolation=cv2.INTER_NEAREST
        )

        draw_text(
            mask_display,
            f"{color.upper()} MASK",
            (10, 25),
            0.6,
            COLOR_BGR[color]
        )

        panels.append(
            mask_display
        )

    top_row = np.hstack([
        panels[0],
        panels[1]
    ])

    bottom_row = np.hstack([
        panels[2],
        panels[3]
    ])

    return np.vstack([
        top_row,
        bottom_row
    ])


# ==================================================
# 16. PRINT OBJECT INFORMATION
# ==================================================

def print_objects(objects):

    print("\nDETECTED OBJECTS")
    print("=" * 50)

    for obj in objects:

        print(
            f"\nColor: "
            f"{obj['color'].upper()}"
        )

        print(
            "Fresh detection:",
            obj["fresh"]
        )

        print(
            "Vision ready:",
            obj["ready"]
        )

        print(
            "Pixel center:",
            np.round(
                obj["pixel_center"],
                2
            )
        )

        print(
            "Top center:",
            np.round(
                obj["top_center"],
                2
            )
        )

        print(
            "Grasp position:",
            np.round(
                obj["grasp_position"],
                2
            )
        )

        print(
            "Approach position:",
            np.round(
                obj["approach_position"],
                2
            )
        )

        print(
            f"Width: "
            f"{obj['width']:.2f} mm"
        )

        print(
            f"Length: "
            f"{obj['length']:.2f} mm"
        )

        print(
            f"Orientation: "
            f"{obj['orientation']:.2f} degrees"
        )

        print(
            f"Rectangularity: "
            f"{obj['rectangularity']:.3f}"
        )

        print(
            f"Position variation: "
            f"{obj['position_variation']:.2f} mm"
        )

        print(
            f"Orientation variation: "
            f"{obj['orientation_variation']:.2f} degrees"
        )

        print(
            f"Valid detections: "
            f"{obj['valid_count']}/"
            f"{HISTORY_LENGTH}"
        )

        print(
            f"Missed frames: "
            f"{obj['missed_frames']}"
        )

    print("\n" + "=" * 50)


# ==================================================
# 17. PRINT DIAGNOSTICS
# ==================================================

def print_diagnostics(diagnostics):

    print("\nDETECTION DIAGNOSTICS")
    print("=" * 50)

    for color in OBJECT_COLORS:

        print(f"\n{color.upper()}")

        if not diagnostics[color]:

            print("No rejection messages.")

        else:

            for message in diagnostics[color][:5]:

                print(message)


# ==================================================
# 18. MAIN CAMERA LOOP
# ==================================================

def main():

    global debug_mode
    global display_mode
    global brightness_compensation

    camera = cv2.VideoCapture(
        CAMERA_ID,
        cv2.CAP_AVFOUNDATION
    )

    if not camera.isOpened():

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

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_AUTOSIZE
    )

    print("\nObject Detection Controls")
    print("=" * 40)

    print("P - Print object information")
    print("S - Save screenshot")
    print("M - Toggle segmentation masks")
    print("D - Toggle diagnostic overlay")
    print("B - Toggle brightness compensation")
    print("R - Reset tracking")
    print("Q - Quit")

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

            # Detect objects in current frame

            objects, masks, diagnostics = (
                detect_objects(frame)
            )

            # Update temporal tracking

            tracked_objects = update_tracks(
                objects
            )

            # Select display mode

            if display_mode == "normal":

                display = draw_objects(
                    frame,
                    tracked_objects,
                    len(objects),
                    diagnostics
                )

            else:

                display = draw_masks(
                    frame,
                    masks
                )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            key = cv2.waitKey(1) & 0xFF

            # Print object information

            if key in (ord("p"), ord("P")):

                print_objects(
                    tracked_objects
                )

                print_diagnostics(
                    diagnostics
                )

            # Save screenshot

            elif key in (ord("s"), ord("S")):

                if display_mode == "normal":

                    filename = (
                        "object_detection_result.png"
                    )

                else:

                    filename = (
                        "object_detection_masks.png"
                    )

                cv2.imwrite(
                    filename,
                    display
                )

                print(
                    f"Saved {filename}"
                )

            # Toggle mask display

            elif key in (ord("m"), ord("M")):

                if display_mode == "normal":

                    display_mode = "masks"

                else:

                    display_mode = "normal"

            # Toggle diagnostic overlay

            elif key in (ord("d"), ord("D")):

                debug_mode = not debug_mode

                print(
                    f"Diagnostic mode: "
                    f"{debug_mode}"
                )

            # Toggle brightness compensation

            elif key in (ord("b"), ord("B")):

                brightness_compensation = (
                    not brightness_compensation
                )

                reset_tracking()

                print(
                    f"Brightness compensation: "
                    f"{brightness_compensation}"
                )

            # Reset object tracking

            elif key in (ord("r"), ord("R")):

                reset_tracking()

                print("Tracking reset.")

            # Exit program

            elif key in (ord("q"), ord("Q")):

                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("\nCamera disconnected.")


if __name__ == "__main__":

    main()
