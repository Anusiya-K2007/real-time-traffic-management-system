from flask import Flask, render_template, jsonify, Response
import mysql.connector
import cv2
import time
import threading
import os

app = Flask(__name__)

# ==============================
# CONFIG
# ==============================
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "anu@2007",
    "database": "TrafficDB"
}

CAMERA_INDEX = 0
FRAME_DELAY = 0.03
DB_INTERVAL = 5

# ==============================
# LOAD XML
# ==============================
base_dir = os.path.dirname(__file__)
xml_path = os.path.join(base_dir, 'cars.xml')

car_cascade = cv2.CascadeClassifier(xml_path)

if car_cascade.empty():
    print("❌ ERROR: cars.xml not loaded")
    exit()
else:
    print("✅ cars.xml loaded")

# ==============================
# CAMERA
# ==============================
camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    print("❌ Camera not working")
    exit()
else:
    print("✅ Camera started")

# ==============================
# GLOBALS
# ==============================
vehicle_count = 0
signal_status = "GREEN"
last_db_time = 0

lock = threading.Lock()

# ==============================
# DB
# ==============================
def get_db():
    return mysql.connector.connect(**DB_CONFIG)

# ==============================
# LOGIC
# ==============================
def predict_signal(count):
    if count < 5:
        return "GREEN"
    elif count < 15:
        return "YELLOW"
    else:
        return "RED"

def calculate_density(count):
    if count < 5:
        return "LOW"
    elif count < 15:
        return "MEDIUM"
    else:
        return "HIGH"

# ==============================
# DB THREAD
# ==============================
def db_logger():
    global last_db_time

    while True:
        time.sleep(1)

        if time.time() - last_db_time >= DB_INTERVAL:
            try:
                conn = get_db()
                cursor = conn.cursor()

                with lock:
                    count = vehicle_count
                    signal = signal_status
                    density = calculate_density(count)

                cursor.execute(
                    "INSERT INTO traffic_log (road, vehicles, density, signal_status) VALUES (%s,%s,%s,%s)",
                    ("Main Road", count, density, signal)
                )

                conn.commit()
                cursor.close()
                conn.close()

                last_db_time = time.time()
                print("✅ Data inserted")

            except Exception as e:
                print("❌ DB Error:", e)

# ==============================
# VIDEO STREAM
# ==============================
def gen_frames():
    global vehicle_count, signal_status

    while True:
        success, frame = camera.read()

        if not success:
            print("❌ Camera read failed")
            continue

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cars = car_cascade.detectMultiScale(gray, 1.1, 3)

            count = len(cars)

            with lock:
                vehicle_count = count
                signal_status = predict_signal(count)

            for (x, y, w, h) in cars:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            cv2.putText(frame, f"Vehicles: {count}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            cv2.putText(frame, f"Signal: {signal_status}", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        except Exception as e:
            print("❌ Frame Error:", e)

        ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        frame = buffer.tobytes()

        time.sleep(FRAME_DELAY)

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ==============================
# ROUTES
# ==============================
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data')
def data():
    try:
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM traffic_log ORDER BY id DESC LIMIT 20")
        rows = cursor.fetchall()

        cursor.close()
        conn.close()

        result = []
        for r in rows:
            result.append({
                "id": r[0],
                "road": r[1],
                "vehicles": r[2],
                "density": r[3],
                "signal": r[4],
                "time": str(r[5])
            })

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)})

@app.route('/live_status')
def live_status():
    with lock:
        return jsonify({
            "vehicles": vehicle_count,
            "signal": signal_status
        })

# ==============================
# START THREAD (SAFE)
# ==============================
if not app.debug:
    threading.Thread(target=db_logger, daemon=True).start()

# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=True)