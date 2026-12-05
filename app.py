import os
import math
import time
from collections import deque
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string
from prepare_traffic import build_kaggle_traffic_video

app = Flask(__name__)
os.makedirs("logs", exist_ok=True)

VIDEO_SOURCE = os.environ.get("VIDEO_SOURCE", "traffic_real.mp4")
if VIDEO_SOURCE == "traffic_real.mp4" and not os.path.exists(VIDEO_SOURCE):
    build_kaggle_traffic_video(VIDEO_SOURCE)

# Calibration & Tripwire Constants (800x450 frame)
TRIPWIRE_Y = 250
ROI_Y1, ROI_Y2 = 65, 425
MIN_CONTOUR_AREA = 1400
MAX_DISAPPEARED = 8
MAX_MATCH_DIST = 75.0
PIXELS_PER_METER = 8.5
SPEED_LIMIT_KMH = 80.0

traffic_stats = {
    "total": 0,
    "approaching": 0,
    "departing": 0,
    "avg_speed": 0.0,
    "overspeed_alerts": 0,
    "active_tracks": 0
}


class CentroidTracker:
    """Stateful multi-object tracker assigning persistent IDs and trajectory history."""

    def __init__(self, max_disappeared=8, max_distance=75.0):
        self.next_id = 1
        self.objects = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, cx, cy, bbox):
        self.objects[self.next_id] = {
            "cx": cx,
            "cy": cy,
            "prev_cy": cy,
            "bbox": bbox,
            "disappeared": 0,
            "history": deque([(cx, cy)], maxlen=18),
            "speeds": deque(maxlen=8),
            "counted": False,
            "overspeed_logged": False
        }
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]

    def update(self, detections, fps):
        """detections: list of (cx, cy, (x, y, w, h))"""
        if len(detections) == 0:
            for obj_id in list(self.objects.keys()):
                self.objects[obj_id]["disappeared"] += 1
                if self.objects[obj_id]["disappeared"] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        if len(self.objects) == 0:
            for cx, cy, bbox in detections:
                self.register(cx, cy, bbox)
            return self.objects

        obj_ids = list(self.objects.keys())
        used_rows = set()
        used_cols = set()

        # Compute pairwise Euclidean distances between existing tracks and new centroids
        pairs = []
        for r, obj_id in enumerate(obj_ids):
            ox, oy = self.objects[obj_id]["cx"], self.objects[obj_id]["cy"]
            for c, (dcx, dcy, _) in enumerate(detections):
                dist = math.hypot(dcx - ox, dcy - oy)
                pairs.append((dist, r, c))

        pairs.sort(key=lambda item: item[0])

        for dist, r, c in pairs:
            if r in used_rows or c in used_cols:
                continue
            if dist > self.max_distance:
                continue

            obj_id = obj_ids[r]
            dcx, dcy, bbox = detections[c]
            obj = self.objects[obj_id]

            # Speed estimation from calibrated frame displacement
            px_per_sec = dist * fps
            kmh = (px_per_sec / PIXELS_PER_METER) * 3.6
            if 5.0 <= kmh <= 180.0:
                obj["speeds"].append(kmh)

            obj["prev_cy"] = obj["cy"]
            obj["cx"] = dcx
            obj["cy"] = dcy
            obj["bbox"] = bbox
            obj["disappeared"] = 0
            obj["history"].append((dcx, dcy))

            used_rows.add(r)
            used_cols.add(c)

        # Handle unmatched existing tracks
        for r, obj_id in enumerate(obj_ids):
            if r not in used_rows:
                self.objects[obj_id]["disappeared"] += 1
                if self.objects[obj_id]["disappeared"] > self.max_disappeared:
                    self.deregister(obj_id)

        # Register unmatched new detections
        for c, (dcx, dcy, bbox) in enumerate(detections):
            if c not in used_cols:
                self.register(dcx, dcy, bbox)

        return self.objects


def generate_frames():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter("logs/traffic_showcase.mp4", fourcc, fps, (800, 450))
    recording_done = False
    snapshot_saved = False

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=45, detectShadows=True)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    tracker = CentroidTracker(max_disappeared=MAX_DISAPPEARED, max_distance=MAX_MATCH_DIST)
    recent_crossed_speeds = deque(maxlen=30)
    prev_gray = None
    tripwire_flash = 0
    tripwire_color = (0, 215, 255)

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            if not recording_done:
                out_video.release()
                recording_done = True
                print("[INFO] LinkedIn traffic showcase saved: logs/traffic_showcase.mp4", flush=True)

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            tracker = CentroidTracker(max_disappeared=MAX_DISAPPEARED, max_distance=MAX_MATCH_DIST)
            bg_sub = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=45, detectShadows=True)
            prev_gray = None
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.5)
                continue

        frame = cv2.resize(frame, (800, 450))
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Shadow-Free Foreground Extraction
        fg_mask = bg_sub.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel)

        # Mask out top/bottom borders to focus on active highway zone
        roi_mask = np.zeros_like(fg_mask)
        roi_mask[ROI_Y1:ROI_Y2, 40:760] = fg_mask[ROI_Y1:ROI_Y2, 40:760]

        # 2. Shi-Tomasi Corners + Lucas-Kanade Optical Flow on Foreground Vehicles
        flow_canvas = np.zeros_like(frame)
        if prev_gray is not None:
            p0 = cv2.goodFeaturesToTrack(
                prev_gray, mask=roi_mask, maxCorners=90, qualityLevel=0.22, minDistance=7, blockSize=7
            )
            if p0 is not None and len(p0) > 0:
                p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **lk_params)
                if p1 is not None and status is not None:
                    good_new = p1[status == 1]
                    good_old = p0[status == 1]
                    for new_pt, old_pt in zip(good_new, good_old):
                        nx, ny = new_pt.ravel()
                        ox, oy = old_pt.ravel()
                        disp = math.hypot(nx - ox, ny - oy)
                        if 1.2 <= disp <= 45.0:
                            ex = int(ox + (nx - ox) * 2.2)
                            ey = int(oy + (ny - oy) * 2.2)
                            cv2.arrowedLine(frame, (int(ox), int(oy)), (ex, ey), (0, 255, 255), 2, tipLength=0.35)
                            cv2.arrowedLine(flow_canvas, (int(ox), int(oy)), (ex, ey), (56, 189, 248), 2, tipLength=0.35)

        prev_gray = curr_gray.copy()

        # 3. Extract Vehicle Detections & Update Centroid Tracker
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for cnt in contours:
            if cv2.contourArea(cnt) >= MIN_CONTOUR_AREA:
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w // 2, y + h // 2
                detections.append((cx, cy, (x, y, w, h)))

        tracked_objects = tracker.update(detections, fps)
        traffic_stats["active_tracks"] = len(tracked_objects)

        # Draw Virtual Counting Tripwire
        if tripwire_flash > 0:
            tripwire_flash -= 1
        else:
            tripwire_color = (0, 215, 255)

        cv2.line(frame, (50, TRIPWIRE_Y), (750, TRIPWIRE_Y), tripwire_color, 3)
        cv2.putText(frame, "VIRTUAL COUNTING TRIPWIRE", (55, TRIPWIRE_Y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, tripwire_color, 2)

        # 4. Evaluate Tripwire Crossing, Trajectory Trails & Speed Alerts
        for obj_id, obj in tracked_objects.items():
            if obj["disappeared"] > 0:
                continue

            x, y, w, h = obj["bbox"]
            cx, cy = obj["cx"], obj["cy"]
            prev_cy = obj["prev_cy"]

            avg_obj_speed = round(sum(obj["speeds"]) / len(obj["speeds"]), 1) if obj["speeds"] else 0.0
            is_overspeed = avg_obj_speed > SPEED_LIMIT_KMH
            box_color = (0, 0, 255) if is_overspeed else (0, 225, 0)

            # Draw bounding box & trajectory trail
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            pts = list(obj["history"])
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], (255, 180, 0), 2)

            tag = f"ID #{obj_id} | {avg_obj_speed} km/h"
            if is_overspeed:
                tag += " [OVERSPEED]"
            cv2.putText(frame, tag, (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, box_color, 2)

            # Check Virtual Tripwire Crossing (Sign Change)
            if not obj["counted"]:
                if prev_cy < TRIPWIRE_Y <= cy:
                    obj["counted"] = True
                    traffic_stats["total"] += 1
                    traffic_stats["approaching"] += 1
                    tripwire_flash = 6
                    tripwire_color = (0, 255, 0)
                    if avg_obj_speed > 0:
                        recent_crossed_speeds.append(avg_obj_speed)
                elif prev_cy > TRIPWIRE_Y >= cy:
                    obj["counted"] = True
                    traffic_stats["total"] += 1
                    traffic_stats["departing"] += 1
                    tripwire_flash = 6
                    tripwire_color = (255, 220, 0)
                    if avg_obj_speed > 0:
                        recent_crossed_speeds.append(avg_obj_speed)

            if recent_crossed_speeds:
                traffic_stats["avg_speed"] = round(sum(recent_crossed_speeds) / len(recent_crossed_speeds), 1)

            # Log Overspeed Violation Snapshot Once per Vehicle ID
            if is_overspeed and not obj["overspeed_logged"] and len(obj["speeds"]) >= 3:
                obj["overspeed_logged"] = True
                traffic_stats["overspeed_alerts"] += 1
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"logs/overspeed_ID{obj_id}_{ts}.jpg", frame)

        # Picture-in-Picture Optical Flow Vectors View (Top-Right)
        pip_mask = cv2.cvtColor(roi_mask, cv2.COLOR_GRAY2BGR)
        pip_combined = cv2.addWeighted(pip_mask, 0.45, flow_canvas, 1.0, 0)
        pip_small = cv2.resize(pip_combined, (180, 100))
        cv2.rectangle(pip_small, (0, 0), (179, 99), (56, 189, 248), 2)
        cv2.putText(pip_small, "OPTICAL FLOW", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (56, 189, 248), 1)
        frame[12:112, 608:788] = pip_small

        # Bottom HUD Telemetry Bar
        cv2.rectangle(frame, (0, 418), (800, 450), (15, 23, 42), -1)
        hud = (f"TOTAL: {traffic_stats['total']}  |  APPROACHING: {traffic_stats['approaching']}  |  "
               f"DEPARTING: {traffic_stats['departing']}  |  AVG: {traffic_stats['avg_speed']} km/h  |  "
               f"OVERSPEED: {traffic_stats['overspeed_alerts']}")
        cv2.putText(frame, hud, (14, 439), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (248, 250, 252), 1)

        # Auto-save a clean detection screenshot on the 2nd vehicle crossing
        if not snapshot_saved and traffic_stats["total"] >= 2:
            cv2.imwrite("logs/detection_snapshot.jpg", frame)
            snapshot_saved = True
            print("[INFO] Detection screenshot saved: logs/detection_snapshot.jpg", flush=True)

        if not recording_done:
            out_video.write(frame)

        ret, buffer = cv2.imencode(".jpg", frame)
        if ret:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

        time.sleep(0.04)


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Multi-Object Traffic & Optical Flow Analytics</title>
    <style>
        body { background-color: #0b1120; color: #f8fafc; font-family: 'Segoe UI', Arial, sans-serif; text-align: center; margin: 0; padding: 20px; }
        h1 { color: #38bdf8; margin-bottom: 4px; }
        .subtitle { color: #94a3b8; font-size: 14px; margin-bottom: 18px; }
        .kpi-row { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }
        .kpi-card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 20px; min-width: 125px; }
        .kpi-label { font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }
        .kpi-value { font-size: 24px; font-weight: bold; margin-top: 4px; }
        .green { color: #22c55e; }
        .red { color: #ef4444; }
        .blue { color: #38bdf8; }
        .amber { color: #f59e0b; }
        .video-box { border: 3px solid #334155; border-radius: 12px; display: inline-block; overflow: hidden; box-shadow: 0 12px 30px rgba(0,0,0,0.6); }
    </style>
</head>
<body>
    <h1>Real-Time Multi-Object Traffic & Flow Analytics</h1>
    <div class="subtitle">MOG2 Background Subtraction • Lucas-Kanade Optical Flow • Centroid Multi-Object Tracking</div>

    <div class="kpi-row">
        <div class="kpi-card"><div class="kpi-label">Total Vehicles</div><div class="kpi-value blue" id="total">0</div></div>
        <div class="kpi-card"><div class="kpi-label">Approaching ↓</div><div class="kpi-value green" id="approaching">0</div></div>
        <div class="kpi-card"><div class="kpi-label">Departing ↑</div><div class="kpi-value amber" id="departing">0</div></div>
        <div class="kpi-card"><div class="kpi-label">Avg Speed</div><div class="kpi-value blue" id="avg_speed">0 km/h</div></div>
        <div class="kpi-card"><div class="kpi-label">Overspeed Alerts</div><div class="kpi-value red" id="overspeed">0</div></div>
    </div>

    <div class="video-box">
        <img src="{{ url_for('video_feed') }}" width="800" height="450" alt="Live Traffic Analytics Stream">
    </div>

    <script>
        setInterval(async () => {
            try {
                const res = await fetch('/stats');
                const d = await res.json();
                document.getElementById('total').innerText = d.total;
                document.getElementById('approaching').innerText = d.approaching;
                document.getElementById('departing').innerText = d.departing;
                document.getElementById('avg_speed').innerText = d.avg_speed + ' km/h';
                document.getElementById('overspeed').innerText = d.overspeed_alerts;
            } catch (e) {}
        }, 500);
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/stats")
def stats():
    return jsonify(traffic_stats)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)