
import cv2
import mediapipe as mp

#current hand signs: spread, fist,1 finger, 2 fingers

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
camera = cv2.VideoCapture(2)


def recognize_gesture(hand, handedness):
    """
    Recognize gestures using hand landmark positions.
    """

    lm = hand.landmark

    # Check which fingers are extended
    index = lm[8].y < lm[6].y
    middle = lm[12].y < lm[10].y
    ring = lm[16].y < lm[14].y
    pinky = lm[20].y < lm[18].y

    # Thumb extension (depends on left/right hand)
    if handedness == "Right":
        thumb = lm[4].x < lm[3].x
    else:
        thumb = lm[4].x > lm[3].x

    fingers = [thumb, index, middle, ring, pinky]
    count = sum(fingers)

    # Recognize gestures
    if index and middle and ring and pinky:
        return "OPEN PALM"

    elif not any(fingers):
        return "FIST"

    elif index and not middle and not ring and not pinky:
        return "POINTING"

    elif index and middle and not ring and not pinky:
        return "PEACE"

    elif thumb and not index and not middle and not ring and not pinky:
        return "THUMBS UP"

    else:
        return f"{count} FINGERS"


while camera.isOpened():

    success, frame = camera.read()

    if not success:
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hands
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            # Draw hand landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Get hand side
            hand_side = handedness.classification[0].label

            # Recognize gesture
            gesture = recognize_gesture(
                hand_landmarks,
                hand_side
            )

            # Display gesture
            x = int(hand_landmarks.landmark[0].x * frame.shape[1])
            y = int(hand_landmarks.landmark[0].y * frame.shape[0])

            cv2.putText(
                frame,
                f"{hand_side}: {gesture}",
                (x - 50, y - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    cv2.imshow("AI Hand Tracker", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
hands.close()
cv2.destroyAllWindows()
