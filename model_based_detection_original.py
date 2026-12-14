import cv2
import numpy as np
from scipy.optimize import minimize


import cv2
import numpy as np
import json
import time

from scipy.optimize import minimize

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    OBJECT_COLORS,
    OBJECT_LENGTH,
    OBJECT_WIDTH,
    OBJECT_HEIGHT,
    PLATE_HEIGHT,
    OBJECT_TOP_Z,
    OBJECT_GRASP_Z,
    OBJECT_APPROACH_Z,
    PLATE_X_MIN,
    PLATE_X_MAX,
    PLATE_Y_MIN,
    PLATE_Y_MAX,
    PLATE_CORNERS
)

from coordinate_transform import (
    pixel_to_robot,
    robot_to_pixel,
    camera_matrix,
    distortion_coefficients,
    rotation_vector,
    translation_vector,
    image_size
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

WINDOW_NAME = "ME556 - Model Based Detection"

COLOR_THRESHOLDS_FILE = "color_thresholds.json"

MIN_CONTOUR_AREA = 500

MIN_IOU = 0.85

ROI_MARGIN = 15

POSITION_SEARCH_RANGE = 30.0

COLOR_BGR = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "orange": (0, 165, 255)
}

OPENING_KERNEL = np.ones(
    (3, 3), dtype=np.uint8
)

CLOSING_KERNEL = np.ones(
    (5, 5), dtype=np.uint8
)


# ==================================================
# 2. LOAD HSV THRESHOLDS
# ==================================================

with open(COLOR_THRESHOLDS_FILE, "r") as file:

    thresholds = json.load(file)

print("HSV calibration loaded.")


# ==================================================
# 3. CREATE BUILD PLATE ROI
# ==================================================

def create_roi():

    points = []

    for corner in PLATE_CORNERS.values():

        x, y, z = corner

        for height in [PLATE_HEIGHT, OBJECT_TOP_Z]:

            u, v = robot_to_pixel(
                x, y, height
            )

            points.append([
                round(u),
                round(v)
            ])

    points = np.array(
        points,
        dtype=np.int32
    )

    polygon = cv2.convexHull(points)

    mask = np.zeros(
        (image_size[1], image_size[0]),
        dtype=np.uint8
    )

    cv2.fillPoly(
        mask,
        [polygon],
        255
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            ROI_MARGIN * 2 + 1,
            ROI_MARGIN * 2 + 1
        )
    )

    mask = cv2.dilate(
        mask,
        kernel
    )

    return mask


ROI_MASK = create_roi()


# ==================================================
# 4. HSV COLOR SEGMENTATION
# ==================================================

def create_color_mask(hsv, color):

    values = thresholds[color]

    h_min = values["h_min"]
    h_max = values["h_max"]

    s_min = values["s_min"]
    s_max = values["s_max"]

    v_min = values["v_min"]
    v_max = values["v_max"]

    if h_min <= h_max:

        mask = cv2.inRange(
            hsv,
            np.array([h_min, s_min, v_min]),
            np.array([h_max, s_max, v_max])
        )

    else:

        mask_1 = cv2.inRange(
            hsv,
            np.array([h_min, s_min, v_min]),
            np.array([179, s_max, v_max])
        )

        mask_2 = cv2.inRange(
            hsv,
            np.array([0, s_min, v_min]),
            np.array([h_max, s_max, v_max])
        )

        mask = cv2.bitwise_or(
            mask_1,
            mask_2
        )

    mask = cv2.bitwise_and(
        mask,
        ROI_MASK
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        OPENING_KERNEL
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        CLOSING_KERNEL
    )

    return cv2.bitwise_and(
        mask,
        ROI_MASK
    )


# ==================================================
# 5. GENERATE 3D CUBOID VERTICES
# ==================================================

def generate_cuboid(x, y, theta):

    half_length = OBJECT_LENGTH / 2.0
    half_width = OBJECT_WIDTH / 2.0

    # Local object coordinates

    vertices = np.array([

        # Bottom vertices

        [-half_length, -half_width, 0],
        [ half_length, -half_width, 0],
        [ half_length,  half_width, 0],
        [-half_length,  half_width, 0],

        # Top vertices

        [-half_length, -half_width, OBJECT_HEIGHT],
        [ half_length, -half_width, OBJECT_HEIGHT],
        [ half_length,  half_width, OBJECT_HEIGHT],
        [-half_length,  half_width, OBJECT_HEIGHT]

    ], dtype=np.float64)

    # Convert angle to radians

    angle = np.radians(theta)

    # Rotation about the Z axis

    rotation_z = np.array([

        [np.cos(angle), -np.sin(angle), 0],

        [np.sin(angle),  np.cos(angle), 0],

        [0, 0, 1]

    ])

    # Rotate the object

    vertices = vertices @ rotation_z.T

    # Translate into robot coordinates

    vertices += np.array([
        x,
        y,
        PLATE_HEIGHT
    ])

    return vertices


# ==================================================
# 6. PROJECT CUBOID INTO CAMERA IMAGE
# ==================================================

def project_cuboid(x, y, theta):

    vertices = generate_cuboid(
        x,
        y,
        theta
    )

    image_points, _ = cv2.projectPoints(

        vertices,

        rotation_vector,

        translation_vector,

        camera_matrix,

        distortion_coefficients
    )

    return image_points.reshape(
        -1, 2
    )


# ==================================================
# 7. GENERATE PROJECTED SILHOUETTE
# ==================================================

def projected_silhouette(x, y, theta):

    image_points = project_cuboid(
        x,
        y,
        theta
    )

    hull = cv2.convexHull(

        image_points.astype(
            np.float32
        )
    )

    return hull


# ==================================================
# 8. PHYSICAL BUILD PLATE VALIDATION
# ==================================================

def inside_build_plate(x, y, theta):

    vertices = generate_cuboid(
        x,
        y,
        theta
    )

    bottom_vertices = vertices[:4]

    margin = 2.0

    for vertex in bottom_vertices:

        px, py, pz = vertex

        if not (
            PLATE_X_MIN - margin
            <= px <=
            PLATE_X_MAX + margin
        ):

            return False

        if not (
            PLATE_Y_MIN - margin
            <= py <=
            PLATE_Y_MAX + margin
        ):

            return False

    return True


# ==================================================
# 9. INTERSECTION OVER UNION
# ==================================================

def calculate_iou(observed_hull, model_hull):

    observed_area = cv2.contourArea(
        observed_hull
    )

    model_area = cv2.contourArea(
        model_hull
    )

    intersection_area, _ = (
        cv2.intersectConvexConvex(
            observed_hull,
            model_hull
        )
    )

    intersection_area = max(
        0.0,
        intersection_area
    )

    union_area = (
        observed_area
        + model_area
        - intersection_area
    )

    if union_area <= 0:

        return 0.0

    iou = intersection_area / union_area

    return float(
        np.clip(iou, 0.0, 1.0)
    )


# ==================================================
# 10. OPTIMIZATION OBJECTIVE
# ==================================================

def objective(parameters, observed_hull):

    x, y, theta = parameters

    model_hull = projected_silhouette(
        x,
        y,
        theta
    )

    iou = calculate_iou(
        observed_hull,
        model_hull
    )

    return 1.0 - iou


# ==================================================
# 11. NORMALIZE SQUARE ORIENTATION
# ==================================================

def normalize_angle(angle):

    return (
        (angle + 45.0) % 90.0
    ) - 45.0


# ==================================================
# 12. FIT 3D MODEL TO OBSERVED CONTOUR
# ==================================================

def fit_cuboid(contour, color):

    observed_hull = cv2.convexHull(
        contour.astype(np.float32)
    )

    # Initial estimate from contour centroid

    moments = cv2.moments(contour)

    if moments["m00"] == 0:

        return None

    u = moments["m10"] / moments["m00"]
    v = moments["m01"] / moments["m00"]

    # Use the middle height for initialization.
    # This is only an initial estimate.

    initial_position = pixel_to_robot(
        u,
        v,
        OBJECT_GRASP_Z
    )

    x_initial = float(initial_position[0])
    y_initial = float(initial_position[1])

    # Optimization bounds

    x_lower = max(
        PLATE_X_MIN,
        x_initial - POSITION_SEARCH_RANGE
    )

    x_upper = min(
        PLATE_X_MAX,
        x_initial + POSITION_SEARCH_RANGE
    )

    y_lower = max(
        PLATE_Y_MIN,
        y_initial - POSITION_SEARCH_RANGE
    )

    y_upper = min(
        PLATE_Y_MAX,
        y_initial + POSITION_SEARCH_RANGE
    )

    if x_lower >= x_upper:

        return None

    if y_lower >= y_upper:

        return None

    x_initial = np.clip(
        x_initial,
        x_lower,
        x_upper
    )

    y_initial = np.clip(
        y_initial,
        y_lower,
        y_upper
    )

    bounds = [

        (x_lower, x_upper),

        (y_lower, y_upper),

        (-90.0, 90.0)
    ]

    # Try multiple initial orientations
    # to reduce local-minimum problems.

    initial_angles = [
        -30.0,
        0.0,
        30.0
    ]

    best_result = None

    for initial_angle in initial_angles:

        initial_guess = np.array([

            x_initial,

            y_initial,

            initial_angle
        ])

        result = minimize(

            objective,

            initial_guess,

            args=(observed_hull,),

            method="Powell",

            bounds=bounds,

            options={

                "maxiter": 100,

                "xtol": 0.05,

                "ftol": 0.0001
            }
        )

        if not np.isfinite(result.fun):

            continue

        if not np.all(np.isfinite(result.x)):

            continue

        if (
            best_result is None

            or

            result.fun < best_result.fun
        ):

            best_result = result

    if best_result is None:

        return None

    # Extract optimized pose

    x, y, theta = best_result.x

    theta = normalize_angle(theta)

    model_points = project_cuboid(
        x,
        y,
        theta
    )

    model_hull = projected_silhouette(
        x,
        y,
        theta
    )

    iou = calculate_iou(
        observed_hull,
        model_hull
    )

    # Compare the actual contour with its hull.
    # Low solidity indicates incomplete or
    # irregular segmentation.

    hull_area = cv2.contourArea(
        observed_hull
    )

    contour_area = cv2.contourArea(
        contour
    )

    solidity = (
        contour_area / hull_area
        if hull_area > 0
        else 0.0
    )

    valid_location = inside_build_plate(
        x,
        y,
        theta
    )

    # Preliminary model-fit acceptance

    accepted = (

        iou >= MIN_IOU

        and

        solidity >= 0.90

        and

        valid_location

        and

        best_result.success
    )

    top_center_pixel = robot_to_pixel(
        x,
        y,
        OBJECT_TOP_Z
    )

    return {

        "color": color,

        "x": float(x),

        "y": float(y),

        "orientation": float(theta),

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

        "pixel_center": top_center_pixel,

        "model_points": model_points,

        "observed_hull": observed_hull,

        "model_hull": model_hull,

        "iou": float(iou),

        "solidity": float(solidity),

        "inside_plate": valid_location,

        "optimizer_success": bool(
            best_result.success
        ),

        "accepted": accepted
    }


# ==================================================
# 13. EXTRACT OBJECT CONTOURS
# ==================================================

def detect_contours(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    objects = []

    masks = {}

    for color in OBJECT_COLORS:

        mask = create_color_mask(
            hsv,
            color
        )

        masks[color] = mask

        contours, _ = cv2.findContours(

            mask,

            cv2.RETR_EXTERNAL,

            cv2.CHAIN_APPROX_SIMPLE
        )

        valid_contours = [

            contour

            for contour in contours

            if cv2.contourArea(contour)
            >= MIN_CONTOUR_AREA
        ]

        if not valid_contours:

            continue

        # Current experiment uses one block
        # of each color.

        largest_contour = max(

            valid_contours,

            key=cv2.contourArea
        )

        objects.append({

            "color": color,

            "contour": largest_contour
        })

    return objects, masks


# ==================================================
# 14. FIT ALL DETECTED OBJECTS
# ==================================================

def estimate_objects(objects):

    results = []

    for obj in objects:

        color = obj["color"]

        print(
            f"\nFitting {color.upper()} model..."
        )

        start_time = time.perf_counter()

        result = fit_cuboid(
            obj["contour"],
            color
        )

        elapsed_time = (
            time.perf_counter()
            - start_time
        )

        if result is None:

            print("Model fitting failed.")

            continue

        result["processing_time"] = (
            elapsed_time
        )

        results.append(result)

        print(
            f"IoU: {result['iou']:.4f}"
        )

        print(
            f"Processing time: "
            f"{elapsed_time:.3f} seconds"
        )

    return results


# ==================================================
# 15. DRAW TEXT
# ==================================================

def draw_text(
    image,
    text,
    position,
    color=(255, 255, 255),
    scale=0.5
):

    cv2.putText(

        image,

        text,

        position,

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        (0, 0, 0),

        3,

        cv2.LINE_AA
    )

    cv2.putText(

        image,

        text,

        position,

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        color,

        1,

        cv2.LINE_AA
    )


# ==================================================
# 16. DRAW LIVE COLOR CONTOURS
# ==================================================

def draw_contours(frame, objects):

    display = frame.copy()

    for obj in objects:

        color = COLOR_BGR[
            obj["color"]
        ]

        cv2.drawContours(

            display,

            [obj["contour"]],

            -1,

            color,

            2
        )

    draw_text(

        display,

        f"Color objects: {len(objects)}",

        (20, 30),

        (0, 255, 0),

        0.7
    )

    draw_text(

        display,

        "F: Fit 3D models",

        (20, 60)
    )

    return display


# ==================================================
# 17. DRAW PROJECTED 3D MODEL
# ==================================================

def draw_model(frame, result):

    points = np.round(

        result["model_points"]

    ).astype(np.int32)

    color = COLOR_BGR[
        result["color"]
    ]

    # Observed silhouette: white

    observed_hull = np.round(

        result["observed_hull"]

    ).astype(np.int32)

    cv2.polylines(

        frame,

        [observed_hull],

        True,

        (255, 255, 255),

        1
    )

    # Bottom rectangle

    cv2.polylines(

        frame,

        [points[:4]],

        True,

        color,

        1
    )

    # Vertical edges

    for i in range(4):

        cv2.line(

            frame,

            tuple(points[i]),

            tuple(points[i + 4]),

            color,

            1
        )

    # Top rectangle: green

    cv2.polylines(

        frame,

        [points[4:]],

        True,

        (0, 255, 0),

        2
    )

    # Top center

    u, v = result["pixel_center"]

    u = round(u)
    v = round(v)

    status_color = (

        (0, 255, 0)

        if result["accepted"]

        else (0, 165, 255)
    )

    cv2.circle(

        frame,

        (u, v),

        5,

        status_color,

        -1
    )

    status = (

        "FIT ACCEPTED"

        if result["accepted"]

        else "CHECK FIT"
    )

    labels = [

        f"{result['color'].upper()} | {status}",

        f"X: {result['x']:.1f} mm",

        f"Y: {result['y']:.1f} mm",

        f"Z: {OBJECT_TOP_Z:.1f} mm",

        f"Angle: {result['orientation']:.1f} deg",

        f"IoU: {result['iou']:.3f}"
    ]

    text_x = max(
        5,
        min(u + 15, frame.shape[1] - 250)
    )

    text_y = max(
        20,
        min(v - 45, frame.shape[0] - 130)
    )

    for i, label in enumerate(labels):

        draw_text(

            frame,

            label,

            (text_x, text_y + i * 20),

            status_color
            if i == 0
            else (255, 255, 255)
        )


# ==================================================
# 18. DRAW MASK VIEW
# ==================================================

def draw_masks(frame, masks):

    width = CAMERA_WIDTH // 2
    height = CAMERA_HEIGHT_PIXELS // 2

    original = cv2.resize(
        frame,
        (width, height)
    )

    panels = [original]

    for color in OBJECT_COLORS:

        mask = cv2.cvtColor(

            masks[color],

            cv2.COLOR_GRAY2BGR
        )

        mask = cv2.resize(

            mask,

            (width, height),

            interpolation=cv2.INTER_NEAREST
        )

        draw_text(

            mask,

            color.upper() + " MASK",

            (10, 25),

            COLOR_BGR[color]
        )

        panels.append(mask)

    return np.vstack([

        np.hstack(panels[:2]),

        np.hstack(panels[2:])
    ])


# ==================================================
# 19. PRINT MODEL FITTING RESULTS
# ==================================================

def print_results(results):

    print("\nMODEL BASED POSE ESTIMATION")

    print("=" * 50)

    for obj in results:

        print(
            f"\nColor: {obj['color'].upper()}"
        )

        print(
            "Top center:",
            np.round(obj["top_center"], 2)
        )

        print(
            "Grasp position:",
            np.round(obj["grasp_position"], 2)
        )

        print(
            "Approach position:",
            np.round(obj["approach_position"], 2)
        )

        print(
            f"Orientation: "
            f"{obj['orientation']:.2f} degrees"
        )

        print(
            f"IoU: {obj['iou']:.4f}"
        )

        print(
            f"Solidity: {obj['solidity']:.4f}"
        )

        print(
            "Inside build plate:",
            obj["inside_plate"]
        )

        print(
            "Optimizer success:",
            obj["optimizer_success"]
        )

        print(
            "Fit accepted:",
            obj["accepted"]
        )

        print(
            f"Processing time: "
            f"{obj['processing_time']:.3f} seconds"
        )

    print("\n" + "=" * 50)


# ==================================================
# 20. MAIN CAMERA LOOP
# ==================================================

def main():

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

    frozen_display = None

    results = []

    show_masks = False

    print("\nMODEL BASED DETECTION")

    print("=" * 40)

    print("F - Fit 3D models and freeze image")
    print("R - Return to live camera")
    print("M - Toggle segmentation masks")
    print("P - Print fitting results")
    print("S - Save current image")
    print("Q - Quit")

    try:

        while True:

            success, frame = camera.read()

            if not success:

                break

            height, width = frame.shape[:2]

            if (width, height) != image_size:

                raise RuntimeError(
                    "Camera resolution does not "
                    "match calibration."
                )

            objects, masks = detect_contours(
                frame
            )

            if frozen_display is not None:

                display = frozen_display

            elif show_masks:

                display = draw_masks(
                    frame,
                    masks
                )

            else:

                display = draw_contours(
                    frame,
                    objects
                )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            key = cv2.waitKey(1) & 0xFF

            # Fit models to current frame

            if key in (ord("f"), ord("F")):

                results = estimate_objects(
                    objects
                )

                frozen_display = frame.copy()

                for result in results:

                    draw_model(
                        frozen_display,
                        result
                    )

                accepted_count = sum(

                    obj["accepted"]

                    for obj in results
                )

                draw_text(

                    frozen_display,

                    f"Models fitted: {len(results)}",

                    (20, 30),

                    (0, 255, 0),

                    0.7
                )

                draw_text(

                    frozen_display,

                    f"Accepted fits: {accepted_count}",

                    (20, 60),

                    (0, 255, 0),

                    0.7
                )

                draw_text(

                    frozen_display,

                    "FROZEN IMAGE - R to resume",

                    (20, 90),

                    (0, 255, 255)
                )

                print_results(results)

            # Return to live camera

            elif key in (ord("r"), ord("R")):

                frozen_display = None

                results = []

                show_masks = False

            # Toggle segmentation masks

            elif key in (ord("m"), ord("M")):

                frozen_display = None

                results = []

                show_masks = not show_masks

            # Print results

            elif key in (ord("p"), ord("P")):

                print_results(results)

            # Save screenshot

            elif key in (ord("s"), ord("S")):

                filename = (
                    "model_based_detection_result.png"
                )

                cv2.imwrite(
                    filename,
                    display
                )

                print(f"Saved {filename}")

            # Quit

            elif key in (ord("q"), ord("Q")):

                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("\nCamera disconnected.")


if __name__ == "__main__":

    main()
