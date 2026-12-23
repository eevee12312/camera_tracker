#TODO: make trackign smoother
import cv2
import mediapipe as mp
import ev3_dc as ev3
from time import monotonic
import os
from dotenv import load_dotenv
# ==============================
# CONFIGURATION
# ==============================



# ==============================
# CONFIGURATION
# ==============================
EV3_MAC = str(os.getenv("EV3_MAC"))
MOTOR_PORT = ev3.PORT_A
CAMERA_INDEX = 2

# Tracking settings
DEADZONE = 0.15
KP = 1

MAX_SPEED = 3
MIN_SPEED = 1

# Lower alpha = smoother but slower tracking
SMOOTHING_ALPHA = 0.2

# Minimum time between motor commands (seconds)
UPDATE_INTERVAL = 0.15

# Change to -1 if the motor moves the wrong way
MOTOR_DIRECTION = 1

# ==============================
# MEDIAPIPE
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
    hands.close()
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
# CONTROLLER STATE
# ==============================

smoothed_nx = None
last_update = 0.0
current_speed = 0

# ==============================
# MOTOR CONTROL
# ==============================

def stop_motor():
    global current_speed

    if current_speed != 0:
        motor.stop()
        current_speed = 0


def control_motor(nx):
    global smoothed_nx
    global last_update
    global current_speed

    # Smooth the hand position
    if smoothed_nx is None:
        smoothed_nx = nx
    else:
        smoothed_nx += SMOOTHING_ALPHA * (
            nx - smoothed_nx
        )

    error = smoothed_nx

    # Stop immediately when centered
    if abs(error) < DEADZONE:
        stop_motor()
        return 0

    now = monotonic()

    # Limit Bluetooth motor command frequency
    if now - last_update < UPDATE_INTERVAL:
        return current_speed

    # Calculate proportional speed
    speed = int(abs(error) * KP)

    speed = max(MIN_SPEED, min(speed, MAX_SPEED))

    # Determine direction
    direction = 1 if error > 0 else -1
    direction *= MOTOR_DIRECTION

    target_speed = speed * direction

    # Only send a command if speed or direction changed
    if target_speed != current_speed:

        motor.start_move(
            speed=speed,
            direction=direction
        )

        current_speed = target_speed

    last_update = now

    return current_speed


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

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        # Draw center line
        cv2.line(
            frame,
            (cx, 0),
            (cx, height),
            (255, 0, 0),
            2
        )

        # Draw deadzone boundaries
        zone_width = int(DEADZONE * width / 2)

        cv2.line(
            frame,
            (cx - zone_width, 0),
            (cx - zone_width, height),
            (0, 255, 255),
            1
        )

        cv2.line(
            frame,
            (cx + zone_width, 0),
            (cx + zone_width, height),
            (0, 255, 255),
            1
        )

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            palm_points = [0, 5, 9, 13, 17]

            palm_x = sum(
                hand.landmark[i].x
                for i in palm_points
            ) / len(palm_points)

            palm_y = sum(
                hand.landmark[i].y
                for i in palm_points
            ) / len(palm_points)

            hx = int(palm_x * width)
            hy = int(palm_y * height)

            nx = (hx - cx) / (width / 2)

            motor_speed = control_motor(nx)

            # Draw palm center
            cv2.circle(
                frame,
                (hx, hy),
                10,
                (0, 255, 0),
                -1
            )

            cv2.line(
                frame,
                (cx, cy),
                (hx, hy),
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Raw X: {nx:+.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Smooth X: {smoothed_nx:+.2f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Motor Speed: {motor_speed}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2
            )

            status = (
                "CENTERED"
                if motor_speed == 0
                else "TRACKING"
            )

            cv2.putText(
                frame,
                status,
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        else:

            # Stop immediately if the hand disappears
            stop_motor()

            # Reset smoothing for the next detection
            smoothed_nx = None

            cv2.putText(
                frame,
                "No hand detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2
            )

        cv2.imshow("EV3 Hand Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    motor.stop()
    motor.close()

    camera.release()
    hands.close()

    cv2.destroyAllWindows()

    print("Tracking stopped.")
