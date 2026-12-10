import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ----------------------------- Configuration -----------------------------
# Source: 0 = webcam, "cars.mp4" = video file, "rtsp://..." = IP camera
SOURCE = "cars.mp4"

# Real-world size (meters) of the rectangle marked on the road.
# Measure it as accurately as possible: this is the biggest factor in speed accuracy.
ZONE_WIDTH_M = 20.0
ZONE_LENGTH_M = 30.0

# Pixel corners: bottom-left, bottom-right, top-right, top-left.
# Leave as None to click them on the first frame.
ZONE_POINTS_PX = None

# Detection
MODEL_PATH = "yolov8n.pt"        #use a volov8n only model for detection
VEHICLE_CLASSES = [2, 3, 5, 7]   # car only
CONF = 0.20                      # low threshold; ByteTrack uses low-score boxes to keep IDs
IMGSZ = 960
TRACKER_CFG = "bytetrack.yaml"   # or "botsort.yaml" (slower, handles camera motion)
MIN_BOX_AREA_PX = 900            # ignore tiny, unreliable detections

# Speed estimation
SPEED_WINDOW_S = 1.0      # time window used for the line fit
MIN_WINDOW_S = 0.4        # no speed shown before this much history exists
MIN_SAMPLES = 5           # minimum points needed for a fit
POS_SMOOTHING = 0.5       # EMA on world position (0..1, higher = less smoothing)
SPEED_SMOOTHING = 0.3     # EMA on final speed
MEDIAN_LEN = 5            # median filter over recent speeds to kill spikes
STOPPED_KMH = 3.0         # below this, report 0
MAX_SPEED_KMH = 250.0     # discard impossible values
MAX_ACCEL_KMH_PER_S = 60.0  # limit how fast the displayed speed can change
STALE_TRACK_S = 2.0       # drop state for IDs not seen for this long
SPEED_LIMIT_KMH = 60.0    # highlight and report vehicles over this speed
# -------------------------------------------------------------------------


class LatestFrameReader:
    """Reads a live stream in a thread and always keeps only the newest frame.

    Prevents buffer lag on RTSP/webcam, which otherwise corrupts timing.
    """

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = 0.0
        self.counter = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
                self.stamp = time.perf_counter()
                self.counter += 1

    def read(self, last_counter):
        """Return (frame, timestamp, counter) or None if no new frame yet."""
        with self.lock:
            if self.frame is None or self.counter == last_counter:
                return None
            return self.frame.copy(), self.stamp, self.counter

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)


class SpeedEstimator:
    """Per-track speed from a least-squares fit over smoothed world positions."""

    def __init__(self):
        self.points = deque()          # (t, x_m, y_m)
        self.smooth_pos = None
        self.recent = deque(maxlen=MEDIAN_LEN)
        self.speed = None
        self.last_t = None
        self.last_seen = 0.0

    def update(self, t, x, y):
        self.last_seen = t
        if self.smooth_pos is None:
            self.smooth_pos = np.array([x, y], dtype=np.float64)
        else:
            new = np.array([x, y], dtype=np.float64)
            self.smooth_pos += POS_SMOOTHING * (new - self.smooth_pos)

        self.points.append((t, self.smooth_pos[0], self.smooth_pos[1]))
        while self.points and t - self.points[0][0] > SPEED_WINDOW_S:
            self.points.popleft()

        if len(self.points) < MIN_SAMPLES:
            return self.speed
        arr = np.array(self.points)
        span = arr[-1, 0] - arr[0, 0]
        if span < MIN_WINDOW_S:
            return self.speed

        # Velocity = slope of position vs time (robust to single-frame jitter)
        tt = arr[:, 0] - arr[:, 0].mean()
        denom = float(np.sum(tt * tt))
        if denom <= 1e-9:
            return self.speed
        vx = float(np.sum(tt * (arr[:, 1] - arr[:, 1].mean())) / denom)
        vy = float(np.sum(tt * (arr[:, 2] - arr[:, 2].mean())) / denom)
        raw = float(np.hypot(vx, vy)) * 3.6
        if raw > MAX_SPEED_KMH:
            return self.speed
        if raw < STOPPED_KMH:
            raw = 0.0

        self.recent.append(raw)
        med = float(np.median(self.recent))

        if self.speed is None:
            self.speed = med
        else:
            dt = max(t - (self.last_t or t), 1e-3)
            target = self.speed + SPEED_SMOOTHING * (med - self.speed)
            max_step = MAX_ACCEL_KMH_PER_S * dt
            self.speed += float(np.clip(target - self.speed, -max_step, max_step))
        self.last_t = t
        return self.speed


def pick_zone_points(frame):
    """Let the user click 4 corners of the calibration rectangle."""
    points = []
    window = "Calibration - click 4 corners (BL, BR, TR, TL) | r=reset | Enter=ok"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    labels = ["BL", "BR", "TR", "TL"]

    while True:
        view = frame.copy()
        for i, p in enumerate(points):
            cv2.circle(view, p, 6, (0, 255, 255), -1)
            cv2.putText(view, labels[i], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(points) > 1:
            cv2.polylines(view, [np.array(points, np.int32)],
                          len(points) == 4, (0, 255, 0), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (13, 10) and len(points) == 4:
            break
        elif key == ord("q"):
            raise SystemExit

    cv2.destroyWindow(window)
    return points


def draw_label(img, text, x, y, color):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    y = max(h + base + 4, y)
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + base), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    source = SOURCE
    if isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://")):
        source = str(Path(__file__).resolve().parent / source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open source: {SOURCE}")
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    is_live = isinstance(SOURCE, int) or str(SOURCE).startswith(("rtsp://", "http"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

    ok, first = cap.read()
    if not ok:
        print("Cannot read first frame")
        return

    zone_px = ZONE_POINTS_PX or pick_zone_points(first)
    src = np.array(zone_px, dtype=np.float32)
    dst = np.array([[0, ZONE_LENGTH_M], [ZONE_WIDTH_M, ZONE_LENGTH_M],
                    [ZONE_WIDTH_M, 0], [0, 0]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(src, dst)
    zone_poly = src.astype(np.int32)

    device = 0 if torch.cuda.is_available() else "cpu" # ถ้ามี gpu ของ nvidia ใช้เเต่ถ้าไม่มีใช้ cpu
    model = YOLO(MODEL_PATH)

    estimators = {}
    over_speed_alerted = set()
    frame_number = 0
    t_start = time.perf_counter()
    reader = LatestFrameReader(cap) if is_live else None
    last_counter = 0
    pending = first

    while True:
        if is_live:
            item = reader.read(last_counter)
            if item is None:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            frame, stamp, last_counter = item
            now = stamp - t_start
        else:
            if pending is not None:
                frame, pending = pending, None
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            frame_number += 1
            # Prefer the container timestamp; fall back to frame index
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            now = (pos_ms / 1000.0) if pos_ms > 0 else (
                frame_number / fps if fps > 0 else time.perf_counter() - t_start)

        results = model.track(frame, classes=VEHICLE_CLASSES, conf=CONF,
                              imgsz=IMGSZ, persist=True, verbose=False,
                              tracker=TRACKER_CFG, device=device,
                              quantize=16 if device != "cpu" else None)
        annotated = frame.copy()
        cv2.polylines(annotated, [zone_poly], True, (0, 255, 0), 2)
        boxes = results[0].boxes

        if boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.cpu().tolist()

            for track_id, (x1, y1, x2, y2) in zip(ids, xyxy):
                if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA_PX:
                    continue

                # Bottom-center of the box is the point touching the road
                foot = (float((x1 + x2) / 2), float(y2))
                inside = cv2.pointPolygonTest(zone_poly, foot, False) >= 0

                color = (255, 200, 0)
                label = f"ID {track_id}"
                speed = None

                if inside:
                    world = cv2.perspectiveTransform(
                        np.array([[foot]], dtype=np.float32), homography)[0][0]
                    est = estimators.setdefault(track_id, SpeedEstimator())
                    speed = est.update(now, float(world[0]), float(world[1]))

                if speed is not None:
                    label = f"ID {track_id} | {speed:.0f} km/h"
                    over = SPEED_LIMIT_KMH is not None and speed > SPEED_LIMIT_KMH
                    color = (0, 0, 255) if over else (0, 255, 255)
                    if over and track_id not in over_speed_alerted:
                        print(
                            f"WARNING: ID {track_id} speed is "
                            f"{speed:.1f} km/h (over {SPEED_LIMIT_KMH:g} km/h)",
                            flush=True
                        )
                        over_speed_alerted.add(track_id)

                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                draw_label(annotated, label, int(x1), int(y1) - 6, color)

        # Drop state for tracks that disappeared
        stale_tracks = [
            tid for tid, est in estimators.items()
            if now - est.last_seen > STALE_TRACK_S
        ]
        for tid in stale_tracks:
            del estimators[tid]
            over_speed_alerted.discard(tid)

        cv2.imshow("Realtime Vehicle Speed", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if reader:
        reader.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
