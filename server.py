from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import math

app = Flask(__name__)

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    model_complexity=0  # faster on CPU
)

HAND_LENGTH_CM = 5
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows camera fix

mode = 1  # 1 = one hand, 2 = two hands

def generate_frames():
    global mode

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        pixels_per_cm = None
        left_thumb = None
        right_thumb = None
        index_tip = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                lm = hand_landmarks.landmark
                label = handedness.classification[0].label

                if label == "Right":
                    m_base = (int(lm[17].x * w), int(lm[17].y * h))
                    m_tip = (int(lm[20].x * w), int(lm[20].y * h))
                    ref_px = math.dist(m_base, m_tip)
                    if ref_px > 0:
                        pixels_per_cm = ref_px / HAND_LENGTH_CM

                    right_thumb = (int(lm[4].x * w), int(lm[4].y * h))
                    index_tip = (int(lm[8].x * w), int(lm[8].y * h))

                if label == "Left":
                    left_thumb = (int(lm[4].x * w), int(lm[4].y * h))

        # One hand mode
        if mode == 1 and right_thumb and index_tip and pixels_per_cm:
            dist_px = math.dist(right_thumb, index_tip)
            length_cm = dist_px / pixels_per_cm
            mid = ((right_thumb[0] + index_tip[0]) // 2, (right_thumb[1] + index_tip[1]) // 2)
            cv2.line(frame, right_thumb, index_tip, (0, 0, 255), 2)
            cv2.putText(frame, f"{length_cm:.1f} cm", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Two hands mode
        if mode == 2 and left_thumb and right_thumb and pixels_per_cm:
            dist_px = math.dist(left_thumb, right_thumb)
            length_cm = dist_px / pixels_per_cm
            mid = ((left_thumb[0] + right_thumb[0]) // 2, (left_thumb[1] + right_thumb[1]) // 2)
            cv2.line(frame, left_thumb, right_thumb, (0, 0, 255), 2)
            cv2.putText(frame, f"{length_cm:.1f} cm", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/mode/<int:m>")
def set_mode(m):
    global mode
    mode = m
    return {"mode": mode}


if __name__ == "__main__":
    app.run(debug=True)
