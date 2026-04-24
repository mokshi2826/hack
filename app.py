import cv2
import time
import threading
import winsound
from flask import Flask, Response, render_template
from flask_socketio import SocketIO

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ─── Detection State ───────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

cap = None
camera_lock = threading.Lock()

state = {
    "closed_eyes_start": None,
    "alarm_on": False,
    "alert_active": False,
    "elapsed": 0.0,
    "faces_detected": 0,
    "eyes_detected": False,
    "running": False,
    "frame_count": 0,
    "session_start": None,
    "total_alerts": 0,
}

ALERT_TIME = 2  # seconds


def beep_alarm():
    """Play beep in background thread so it doesn't block the stream."""
    winsound.Beep(2000, 800)


def generate_frames():
    global cap
    with camera_lock:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return

    state["running"] = True
    state["session_start"] = time.time()

    while state["running"]:
        with camera_lock:
            if cap is None or not cap.isOpened():
                break
            ret, frame = cap.read()

        if not ret or frame is None:
            continue

        state["frame_count"] += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        eyes_detected = False
        face_count = len(faces)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (99, 102, 241), 2)
            roi_gray  = gray[y: y + h, x: x + w]
            roi_color = frame[y: y + h, x: x + w]
            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
            if len(eyes) > 0:
                eyes_detected = True
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (52, 211, 153), 2)

        state["faces_detected"] = face_count
        state["eyes_detected"]  = eyes_detected

        alert_active = False
        elapsed_val  = 0.0

        if not eyes_detected:
            if state["closed_eyes_start"] is None:
                state["closed_eyes_start"] = time.time()
            else:
                elapsed_val = time.time() - state["closed_eyes_start"]
                state["elapsed"] = elapsed_val

                if elapsed_val >= ALERT_TIME:
                    alert_active = True
                    # Overlay text on frame
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 90), (30, 30, 80), -1)
                    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                    cv2.putText(frame, "DROWSINESS ALERT!", (30, 58),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 60, 255), 3, cv2.LINE_AA)

                    if not state["alarm_on"]:
                        state["alarm_on"]     = True
                        state["total_alerts"] += 1
                        threading.Thread(target=beep_alarm, daemon=True).start()
        else:
            state["closed_eyes_start"] = None
            state["alarm_on"]          = False
            state["elapsed"]           = 0.0

        state["alert_active"] = alert_active

        # Emit status to frontend via Socket.IO
        socketio.emit("status", {
            "alert":         alert_active,
            "elapsed":       round(elapsed_val, 1),
            "faces":         face_count,
            "eyes":          eyes_detected,
            "total_alerts":  state["total_alerts"],
            "session_time":  round(time.time() - state["session_start"]) if state["session_start"] else 0,
        })

        # Encode frame as JPEG
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    with camera_lock:
        if cap is not None:
            cap.release()
            cap = None
    state["running"] = False


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stop", methods=["POST"])
def stop():
    state["running"] = False
    return ("", 204)


if __name__ == "__main__":
    print("Drowsiness Detection Server starting at http://127.0.0.1:5000")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
