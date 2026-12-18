import cv2
import numpy as np
import math
import os
import urllib.request

from collections import deque

import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


WIDTH = 960
HEIGHT = 540

MODEL_FILE = "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/"
    "mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

BRUSH_SIZE = 4
ERASER_SIZE = 35

MAX_HANDS = 1


BLUE = (255, 190, 80)
GREEN = (140, 235, 120)
RED = (140, 100, 255)
YELLOW = (60, 210, 255)

COLORS = [
    BLUE,
    GREEN,
    RED,
    YELLOW
]


WRIST = 0

THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


def download_model():

    if os.path.exists(MODEL_FILE):
        return

    print("Downloading hand landmark model...")
    print()

    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_FILE
    )

    print("Model downloaded.")
    print()


def create_detector():

    base_options = python.BaseOptions(
        model_asset_path=MODEL_FILE
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    return detector


# ===================== =====================


def landmarks_to_matrix(hand, width, height):

    X = []

    for landmark in hand:

        x = landmark.x * width
        y = landmark.y * height

        X.append([x, y])

    return np.array(
        X,
        dtype=np.float64
    )


def calculate_centroid(X):

    return np.mean(
        X,
        axis=0
    )


def center_points(X, centroid):

    return X - centroid


def covariance_matrix(X_centered):

    n = X_centered.shape[0]

    C = (
        X_centered.T @ X_centered
    ) / (n - 1)

    return C


def calculate_pca(X_centered):

    C = covariance_matrix(
        X_centered
    )

    eigenvalues, eigenvectors = np.linalg.eigh(C)

    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = eigenvalues[order]

    eigenvectors = eigenvectors[:, order]

    principal_axis = eigenvectors[:, 0]

    return (
        C,
        eigenvalues,
        eigenvectors,
        principal_axis
    )


def orient_axis(axis, wrist, index_mcp):

    reference = index_mcp - wrist

    if np.dot(axis, reference) < 0:

        axis = -axis

    return axis


def rotation_matrix(angle):

    c = math.cos(angle)
    s = math.sin(angle)

    return np.array([
        [c, -s],
        [s,  c]
    ])


def normalize_hand(X, centroid, principal_axis):

    X_centered = X - centroid

    angle = math.atan2(
        principal_axis[1],
        principal_axis[0]
    )

    R = rotation_matrix(
        -angle
    )

    X_normalized = X_centered @ R.T

    return (
        X_normalized,
        R,
        angle
    )


# =====================  =====================


def make_vector(p1, p2):

    return np.array(
        p2,
        dtype=np.float64
    ) - np.array(
        p1,
        dtype=np.float64
    )


def vector_length(v):

    return np.linalg.norm(v)


def vector_angle(v1, v2):

    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)

    if n1 == 0 or n2 == 0:
        return 180.0

    value = np.dot(v1, v2) / (
        n1 * n2
    )

    value = np.clip(
        value,
        -1.0,
        1.0
    )

    return math.degrees(
        math.acos(value)
    )


def finger_angle(X, mcp, pip, tip):

    v1 = make_vector(
        X[mcp],
        X[pip]
    )

    v2 = make_vector(
        X[pip],
        X[tip]
    )

    return vector_angle(
        v1,
        v2
    )


def finger_length(X, mcp, pip, dip, tip):

    a = vector_length(
        make_vector(
            X[mcp],
            X[pip]
        )
    )

    b = vector_length(
        make_vector(
            X[pip],
            X[dip]
        )
    )

    c = vector_length(
        make_vector(
            X[dip],
            X[tip]
        )
    )

    return a + b + c


def recognize_gesture(X_normalized):

    index_angle = finger_angle(
        X_normalized,
        INDEX_MCP,
        INDEX_PIP,
        INDEX_TIP
    )

    index_length = finger_length(
        X_normalized,
        INDEX_MCP,
        INDEX_PIP,
        INDEX_DIP,
        INDEX_TIP
    )

    middle_angle = finger_angle(
        X_normalized,
        MIDDLE_MCP,
        MIDDLE_PIP,
        MIDDLE_TIP
    )

    ring_angle = finger_angle(
        X_normalized,
        RING_MCP,
        RING_PIP,
        RING_TIP
    )

    pinky_angle = finger_angle(
        X_normalized,
        PINKY_MCP,
        PINKY_PIP,
        PINKY_TIP
    )

    index_straight = index_angle < 35
    middle_straight = middle_angle < 35
    ring_straight = ring_angle < 35
    pinky_straight = pinky_angle < 35

    if (
        index_straight
        and not middle_straight
        and not ring_straight
        and not pinky_straight
    ):
        return "DRAW"

    straight_count = sum([
        index_straight,
        middle_straight,
        ring_straight,
        pinky_straight
    ])

    if straight_count >= 3:

        return "PALM"

    return "HOVER"


def map_point_to_canvas(
    point,
    input_size,
    output_size
):

    x, y = point

    input_w, input_h = input_size
    output_w, output_h = output_size

    sx = output_w / input_w
    sy = output_h / input_h

    A = np.array([
        [sx, 0],
        [0, sy]
    ])

    b = np.array([
        0,
        0
    ])

    p = np.array([
        x,
        y
    ])

    result = A @ p + b

    return tuple(
        result.astype(int)
    )


class VectorSmoother:

    def __init__(
        self,
        alpha=0.35
    ):

        self.alpha = alpha

        self.previous = None

    def update(self, point):

        point = np.array(
            point,
            dtype=np.float64
        )

        if self.previous is None:

            self.previous = point

            return tuple(
                point.astype(int)
            )

        result = (
            self.alpha * point
            +
            (1 - self.alpha)
            * self.previous
        )

        self.previous = result

        return tuple(
            result.astype(int)
        )

    def reset(self):

        self.previous = None


# ===================== =====================


class Painter:

    def __init__(self):

        self.canvas = np.zeros(
            (HEIGHT, WIDTH, 3),
            dtype=np.uint8
        )

        self.color = BLUE

        self.eraser = False

        self.brush_size = BRUSH_SIZE

        self.previous_point = None

        self.undo_stack = deque(
            maxlen=20
        )

    def save_state(self):

        self.undo_stack.append(
            self.canvas.copy()
        )

    def clear(self):

        self.save_state()

        self.canvas[:] = 0

        self.previous_point = None

    def undo(self):

        if self.undo_stack:

            self.canvas = (
                self.undo_stack.pop()
            )

        self.previous_point = None

    def draw(self, point):

        if self.previous_point is None:

            self.previous_point = point

            return

        if self.eraser:

            color = (
                0,
                0,
                0
            )

            size = ERASER_SIZE

        else:

            color = self.color

            size = self.brush_size

        cv2.line(
            self.canvas,
            self.previous_point,
            point,
            color,
            size,
            cv2.LINE_AA
        )

        self.previous_point = point

    def combine(self, frame):

        gray = cv2.cvtColor(
            self.canvas,
            cv2.COLOR_BGR2GRAY
        )

        _, mask = cv2.threshold(
            gray,
            1,
            255,
            cv2.THRESH_BINARY
        )

        inverse = cv2.bitwise_not(
            mask
        )

        camera_part = cv2.bitwise_and(
            frame,
            frame,
            mask=inverse
        )

        drawing_part = cv2.bitwise_and(
            self.canvas,
            self.canvas,
            mask=mask
        )

        return cv2.add(
            camera_part,
            drawing_part
        )


def draw_ui(
    frame,
    painter,
    gesture,
    eigenvalues,
    angle
):

    cv2.rectangle(
        frame,
        (0, 0),
        (WIDTH, 85),
        (30, 30, 30),
        -1
    )

    positions = [
        20,
        80,
        140,
        200
    ]

    for i, x in enumerate(positions):

        cv2.rectangle(
            frame,
            (x, 15),
            (x + 45, 60),
            COLORS[i],
            -1
        )

        cv2.putText(
            frame,
            str(i + 1),
            (x + 17, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

    cv2.rectangle(
        frame,
        (270, 15),
        (315, 60),
        (220, 220, 220),
        -1
    )

    cv2.putText(
        frame,
        "E",
        (286, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "C Clear   U Undo   +/- Brush   Q Quit",
        (350, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "Gesture: " + gesture,
        (20, HEIGHT - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    if eigenvalues is not None:

        cv2.putText(
            frame,
            f"PCA: {eigenvalues[0]:.0f}, "
            f"{eigenvalues[1]:.0f}",
            (250, HEIGHT - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    cv2.putText(
        frame,
        f"Angle: {math.degrees(angle):.1f}",
        (500, HEIGHT - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


def draw_landmarks(
    frame,
    X,
    centroid,
    principal_axis,
    angle
):

    DOT_COLOR = (255, 255, 160)
    CENTROID_COLOR = (170, 255, 190)
    AXIS_COLOR = (255, 170, 255)
    TIP_COLOR = (90, 180, 255)

    for point in X:

        cv2.circle(
            frame,
            (int(point[0]), int(point[1])),
            3,
            DOT_COLOR,
            -1,
            cv2.LINE_AA
        )

    cx = int(centroid[0])
    cy = int(centroid[1])

    cv2.circle(
        frame,
        (cx, cy),
        5,
        CENTROID_COLOR,
        -1,
        cv2.LINE_AA
    )

    axis_length = 100

    end = (
        int(cx + principal_axis[0] * axis_length),
        int(cy + principal_axis[1] * axis_length)
    )

    cv2.arrowedLine(
        frame,
        (cx, cy),
        end,
        AXIS_COLOR,
        2,
        cv2.LINE_AA,
        tipLength=0.12
    )

    index_tip = X[INDEX_TIP]

    cv2.circle(
        frame,
        (int(index_tip[0]), int(index_tip[1])),
        9,
        TIP_COLOR,
        2,
        cv2.LINE_AA
    )


def main():

    download_model()

    detector = create_detector()

    cap = cv2.VideoCapture(0)

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )

    if not cap.isOpened():

        print("Could not open camera.")

        detector.close()

        return

    # ==========================================

    painter = Painter()

    smoother = VectorSmoother(
        alpha=0.30
    )

    print()
    print("======================================")
    print("          LINEAR ALGEBRA AIR PAINT")
    print("======================================")
    print()
    print("Index finger = DRAW")
    print("Open palm    = CLEAR")
    print("Hover        = MOVE WITHOUT DRAWING")
    print()
    print("1 = Blue")
    print("2 = Green")
    print("3 = Red")
    print("4 = Yellow")
    print("E = Eraser")
    print("C = Clear")
    print("U = Undo")
    print("+/- = Brush size")
    print("Q / ESC = Quit")
    print()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(
            frame,
            1
        )

        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(
            mp_image
        )

        gesture = "IDLE"

        eigenvalues = None
        principal_axis = None
        centroid = None
        pca_angle = 0

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            X = landmarks_to_matrix(
                hand,
                WIDTH,
                HEIGHT
            )

            centroid = calculate_centroid(
                X
            )

            X_centered = center_points(
                X,
                centroid
            )

            (
                covariance,
                eigenvalues,
                eigenvectors,
                principal_axis
            ) = calculate_pca(
                X_centered
            )

            principal_axis = orient_axis(
                principal_axis,
                X[WRIST],
                X[INDEX_MCP]
            )

            (
                X_normalized,
                R,
                pca_angle
            ) = normalize_hand(
                X,
                centroid,
                principal_axis
            )

            gesture = recognize_gesture(
                X_normalized
            )

            draw_landmarks(
                frame,
                X,
                centroid,
                principal_axis,
                pca_angle
            )

            index_tip = X[
                INDEX_TIP
            ]

            if gesture == "DRAW":

                point = map_point_to_canvas(
                    index_tip,
                    (WIDTH, HEIGHT),
                    (WIDTH, HEIGHT)
                )

                point = smoother.update(
                    point
                )

                painter.draw(
                    point
                )

            else:

                painter.previous_point = None

                if gesture != "DRAW":

                    smoother.reset()

            if gesture == "PALM":

                if not hasattr(
                    painter,
                    "palm_counter"
                ):

                    painter.palm_counter = 0

                painter.palm_counter += 1

                if painter.palm_counter > 25:

                    painter.clear()

                    painter.palm_counter = 0

            else:

                painter.palm_counter = 0

        else:

            painter.previous_point = None

            smoother.reset()

        output = painter.combine(
            frame
        )

        draw_ui(
            output,
            painter,
            gesture,
            eigenvalues,
            pca_angle
        )

        cv2.imshow(
            "Linear Algebra Air Paint",
            output
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:

            break

        elif key == ord("1"):

            painter.color = BLUE
            painter.eraser = False

        elif key == ord("2"):

            painter.color = GREEN
            painter.eraser = False

        elif key == ord("3"):

            painter.color = RED
            painter.eraser = False

        elif key == ord("4"):

            painter.color = YELLOW
            painter.eraser = False

        elif key == ord("e"):

            painter.eraser = not painter.eraser

        elif key == ord("c"):

            painter.clear()

        elif key == ord("u"):

            painter.undo()

        elif key in (
            ord("+"),
            ord("=")
        ):

            painter.brush_size = min(
                painter.brush_size + 2,
                30
            )

        elif key == ord("-"):

            painter.brush_size = max(
                painter.brush_size - 2,
                2
            )

    cap.release()

    detector.close()

    cv2.destroyAllWindows()


if __name__ == "__main__":

    main()


# =====================  =====================