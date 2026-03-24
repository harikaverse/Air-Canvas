import cv2
import numpy as np
import mediapipe as mp

print("🎨 Smart Air Canvas - Line Drawing Mode")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
draw_color = (255, 0, 0)  # Default Blue

prev_x, prev_y = 0, 0

# Colors
colors = {
    "Blue": (255, 0, 0),
    "Green": (0, 255, 0),
    "Red": (0, 0, 255),
    "Yellow": (0, 255, 255),
    "Eraser": (0, 0, 0)
}

def draw_palette(frame):
    x = 10
    for color in colors:
        cv2.rectangle(frame, (x, 10), (x + 80, 60), colors[color], -1)
        cv2.putText(frame, color, (x + 5, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        x += 90

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    draw_palette(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            # Index finger tip = landmark 8
            x = int(hand_landmarks.landmark[8].x * frame.shape[1])
            y = int(hand_landmarks.landmark[8].y * frame.shape[0])

            # Detect palette selection
            if y < 60:
                index = x // 90
                if index < len(colors):
                    draw_color = list(colors.values())[index]
                prev_x, prev_y = 0, 0  # reset drawing
            else:
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                # Draw LINE instead of circle
                if draw_color == (0, 0, 0):  # Eraser
                    cv2.line(canvas, (prev_x, prev_y), (x, y),
                             (0, 0, 0), 25)
                else:
                    cv2.line(canvas, (prev_x, prev_y), (x, y),
                             draw_color, 5)

                prev_x, prev_y = x, y

            cv2.circle(frame, (x, y), 8, draw_color, -1)

    else:
        prev_x, prev_y = 0, 0  # reset if hand not detected

    output = cv2.add(frame, canvas)

    cv2.imshow("🎨 Air Canvas - Line Mode", output)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()