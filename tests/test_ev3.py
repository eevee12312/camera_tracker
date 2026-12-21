
import cv2
import mediapipe as mp
import ev3_dc as ev3

# ==============================
# CONFIGURATION
# ==============================

EV3_MAC = "00:16:53:65:77:3D"
MOTOR_PORT = ev3.PORT_A

CAMERA_INDEX = 0

DEADZONE = 0.08

MAX_SPEED = 50
MIN_SPEED = 12
KP = 45

# ==============================
# MEDIAPIPE HAND DETECTION
# ==============================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ==============================
# CAMERA
# ==============================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")

# ==============================
# EV3 MOTOR
# ==============================

motor = ev3.Motor(
    MOTOR_PORT,
    protocol=ev3.BLUETOOTH,
    host=EV3_MAC
)

print("Motor connected!")
print("Hand tracking started. Press Q to quit.")


# ==============================
# MOTOR CONTROL
# ==============================

def control_motor(nx):

    if abs(nx) < DEADZONE:
        motor.stop()
        return 0

    speed = int(abs(nx) * KP)

    speed = max(MIN_SPEED, min(speed, MAX_SPEED))

    # Hand right -> rotate left
    # Hand left -> rotate right

    direction = -1 if nx > 0 else 1

    motor.start_move(
        speed=speed,
        direction=direction
    )

    return speed * direction


# ==============================
# MAIN LOOP
# ==============================

try:

    while True:

        success, frame = camera.read()

        if not success:
            break

        height, width = frame.shape[:2]

        cx = width // 2
        cy = height // 2

        # Convert BGR to RGB
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Process hands
        results = hands.process(rgb)

        # Draw camera center
        cv2.drawMarker(
            frame,
            (cx, cy),
            (255, 0, 0),
            cv2.MARKER_CROSS,
            25,
            2
        )

        if results.multi_hand_landmarks:

            # Get first detected hand
            hand_landmarks = results.multi_hand_landmarks[0]

            # Draw all hand landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Palm landmarks:
            # 0  = Wrist
            # 5  = Index finger base
            # 9  = Middle finger base
            # 13 = Ring finger base
            # 17 = Pinky finger base

            palm_points = [0, 5, 9, 13, 17]

            palm_x = sum(
                hand_landmarks.landmark[i].x
                for i in palm_points
            ) / len(palm_points)

            palm_y = sum(
                hand_landmarks.landmark[i].y
                for i in palm_points
            ) / len(palm_points)

            # Convert normalized coordinates to pixels
            hx = int(palm_x * width)
            hy = int(palm_y * height)

            # Horizontal normalized offset
            dx = hx - cx
            nx = dx / (width / 2)

            # Control EV3 motor
            motor_speed = control_motor(nx)

            # Draw palm center
            cv2.circle(
                frame,
                (hx, hy),
                10,
                (0, 255, 0),
                -1
            )

            # Draw tracking line
            cv2.line(
                frame,
                (cx, cy),
                (hx, hy),
                (0, 255, 255),
                2
            )

            # Display information
            cv2.putText(
                frame,
                f"X Offset: {nx:+.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Motor Speed: {motor_speed}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            if abs(nx) < DEADZONE:
                status = "CENTERED"
                color = (0, 255, 0)
            else:
                status = "TRACKING"
                color = (0, 165, 255)

            cv2.putText(
                frame,
                status,
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        else:

            # Stop if hand disappears
            motor.stop()

            cv2.putText(
                frame,
                "No hand detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow("EV3 Hand Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    motor.stop()

    camera.release()
    hands.close()

    cv2.destroyAllWindows()

    print("Tracking stopped.")
