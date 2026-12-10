import ctypes
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import serial
import serial.tools.list_ports
import torch
from ultralytics import YOLO

# ----------------------------- Configuration -----------------------------
# Source: 0 = webcam, "cars.mp4" = video file, "rtsp://..." = IP camera,
#         "screen" = live capture of a screen region (e.g. a CCTV web page in a browser)
SOURCE = "screen"

# Screen capture settings (used only when SOURCE = "screen")
SCREEN_MONITOR = 1        # 1 = primary monitor
SCREEN_FPS = 15.0         # capture rate; frame times are real clock times
SCREEN_RESELECT = False   # True = pick the capture region again on start
# The chosen region is remembered in this file (next to this script)
REGION_FILE = str(Path(__file__).resolve().parent / "capture_region.json")

# Real-world size (meters) of the rectangle marked on the road.
# Measure it as accurately as possible: this is the biggest factor in speed accuracy.
ZONE_WIDTH_M = 10.0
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
SPEED_WARN_KMH = 40.0     # above this the ESP32 shows yellow (still within the limit)
SPEED_LIMIT_KMH = 50.0    # above this the ESP32 shows red and a warning is printed in the terminal

# ESP32 serial link
# SERIAL_PORT: "COM3" (Windows), "/dev/ttyUSB0" (Linux), "/dev/cu.usbserial-XXXX" (macOS),
#              "auto" = first port that looks like an ESP32 USB-serial chip, None = disabled
SERIAL_PORT = "auto"
SERIAL_BAUD = 9600
SERIAL_SEND_HZ = 10.0         # max rate of periodic STATE messages
SERIAL_RECONNECT_S = 3.0      # wait between reconnect attempts
SERIAL_BOOT_WAIT_S = 2.0      # time for the ESP32 to boot after the port opens
# -------------------------------------------------------------------------

# USB vendor IDs of common ESP32 dev board serial chips (CP210x, CH340, FTDI, Espressif native USB)
ESP32_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}


class LatestFrameReader:
    """Reads a live stream in a thread and always keeps only the newest frame.

    Prevents buffer lag on RTSP/webcam, which otherwise corrupts timing.
    """

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.RLock()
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


def enable_dpi_awareness():
    """Make Windows report real pixel coordinates on scaled displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def load_region():
    path = Path(REGION_FILE)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        if all(k in data for k in ("left", "top", "width", "height")):
            return data
    except (OSError, ValueError):
        pass
    return None


def save_region(region):
    try:
        Path(REGION_FILE).write_text(json.dumps(region))
    except OSError as exc:
        print(f"Cannot save region: {exc}", flush=True)


def select_region(sct, monitor):
    """Let the user drag a rectangle over a screenshot of the monitor."""
    full = np.ascontiguousarray(np.array(sct.grab(monitor))[:, :, :3])
    h, w = full.shape[:2]
    scale = min(1.0, 1280 / w, 720 / h)
    view = cv2.resize(full, None, fx=scale, fy=scale) if scale < 1.0 else full

    window = "Select CCTV area - drag, then Enter/Space | c = cancel"
    x, y, rw, rh = cv2.selectROI(window, view, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(window)
    if rw == 0 or rh == 0:
        raise SystemExit("No region selected.")

    # Back to full-resolution coordinates; even sizes for video-friendly frames
    return {
        "left": monitor["left"] + int(x / scale),
        "top": monitor["top"] + int(y / scale),
        "width": max(int(rw / scale) // 2 * 2, 2),
        "height": max(int(rh / scale) // 2 * 2, 2),
    }


class ScreenFrameReader:
    """Captures a screen region in a thread and always keeps only the newest frame.

    Same interface as LatestFrameReader. Each frame is stamped with the real
    clock (time.perf_counter) at the moment it was grabbed, so speed values stay
    correct even when the machine cannot keep up with SCREEN_FPS.
    """

    def __init__(self, monitor_index, fps, reselect):
        # Lazy import: mss is only needed for screen capture
        import mss

        self._mss = mss
        enable_dpi_awareness()
        with mss.mss() as sct:
            if monitor_index >= len(sct.monitors):
                raise SystemExit(f"Monitor {monitor_index} not found.")
            self.monitor = dict(sct.monitors[monitor_index])
            region = None if reselect else load_region()
            if region is None:
                region = select_region(sct, self.monitor)
                save_region(region)
        self.region = region
        print(f"Screen region: {region}", flush=True)

        self.period = 1.0 / fps
        self.lock = threading.RLock()
        self.frame = None
        self.stamp = 0.0
        self.counter = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        # mss handles are bound to the thread that created them
        with self._mss.mss() as sct:
            next_t = time.perf_counter()
            while self.running:
                shot = sct.grab(self.region)
                stamp = time.perf_counter()
                frame = np.ascontiguousarray(np.array(shot)[:, :, :3])  # BGRA -> BGR
                with self.lock:
                    self.frame = frame
                    self.stamp = stamp
                    self.counter += 1
                next_t += self.period
                sleep_s = next_t - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    next_t = time.perf_counter()  # fell behind, resync

    def read(self, last_counter):
        """Return (frame, timestamp, counter) or None if no new frame yet."""
        with self.lock:
            if self.frame is None or self.counter == last_counter:
                return None
            return self.frame.copy(), self.stamp, self.counter

    def wait_first(self, timeout=5.0):
        """Block until the first frame exists and return it (or None)."""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            item = self.read(0)
            if item is not None:
                return item[0]
            time.sleep(0.01)
        return None

    def preview_position(self, width, height):
        """Top-left screen position for the preview window that does not cover the
        captured region (otherwise the detector would see its own output).
        Returns None when there is no free space on this monitor."""
        r, m = self.region, self.monitor
        gap = 10
        right_x = r["left"] + r["width"] + gap
        if right_x + width <= m["left"] + m["width"]:
            return right_x, r["top"]
        below_y = r["top"] + r["height"] + gap
        if below_y + height <= m["top"] + m["height"]:
            return r["left"], below_y
        left_x = r["left"] - gap - width
        if left_x >= m["left"]:
            return left_x, r["top"]
        return None

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)


class ESP32Link:
    """Non-blocking serial link to an ESP32.

    Messages (one ASCII line each):
      HELLO / CFG,<warn> / STATE,<count>,<max_kmh>,<over> / ALERT,<id>,<kmh> / CLR
    Writes never raise: a failure closes the port and a reconnect is tried later,
    so a missing or unplugged ESP32 never stops the detector.
    """

    def __init__(self, port, baud):
        self.port_name = port
        self.baud = baud
        self.ser = None
        self.lock = threading.RLock()
        self.next_try = 0.0
        self.last_state_t = 0.0
        self.running = True
        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.rx_thread.start()

    @property
    def connected(self):
        return self.ser is not None

    def _resolve_port(self):
        if self.port_name != "auto":
            return self.port_name
        for p in serial.tools.list_ports.comports():
            if p.vid in ESP32_USB_VIDS:
                return p.device
        return None

    def _open(self):
        """Try to open the port. Returns True on success."""
        now = time.perf_counter()
        if now < self.next_try:
            return False
        self.next_try = now + SERIAL_RECONNECT_S

        port = self._resolve_port()
        if port is None:
            print("ESP32: no serial port found", flush=True)
            return False
        try:
            ser = serial.Serial()
            ser.port = port
            ser.baudrate = self.baud
            ser.timeout = 0.1
            ser.write_timeout = 0.2
            # Keep DTR/RTS low so opening the port does not reset most boards
            ser.dtr = False
            ser.rts = False
            ser.open()
        except (serial.SerialException, OSError) as exc:
            print(f"ESP32: cannot open {port}: {exc}", flush=True)
            return False

        time.sleep(SERIAL_BOOT_WAIT_S)
        ser.reset_input_buffer()
        with self.lock:
            self.ser = ser
        print(f"ESP32: connected on {port}", flush=True)
        self._write("HELLO")
        self._write(f"CFG,{SPEED_WARN_KMH:g}")
        return True

    def _close(self):
        with self.lock:
            ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except (serial.SerialException, OSError):
                pass
            print("ESP32: disconnected", flush=True)

    def _write(self, text):
        with self.lock:
            ser = self.ser
            if ser is None:
                return False
            try:
                ser.write((text + "\n").encode("ascii"))
                return True
            except (serial.SerialException, OSError):
                pass
        self._close()
        return False

    def _rx_loop(self):
        """Print error lines coming from the ESP32."""
        while self.running:
            ser = self.ser
            if ser is None:
                time.sleep(0.05)
                continue
            try:
                raw = ser.readline()
            except (serial.SerialException, OSError):
                self._close()
                continue
            if not raw:
                continue
            text = raw.decode("ascii", errors="ignore").strip()
            if text.startswith("ERR"):
                print(f"ESP32: {text}", flush=True)

    def send_state(self, count, max_speed, over):
        """Periodic update, rate limited to SERIAL_SEND_HZ."""
        if not self.connected:
            self._open()
            return
        now = time.perf_counter()
        if now - self.last_state_t < 1.0 / SERIAL_SEND_HZ:
            return
        self.last_state_t = now
        self._write(f"STATE,{count},{max_speed:.1f},{1 if over else 0}")

    def send_alert(self, track_id, speed):
        self._write(f"ALERT,{track_id},{speed:.1f}")

    def stop(self):
        self.running = False
        self._write("CLR")
        self._close()
        self.rx_thread.join(timeout=1.0)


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
    is_screen = SOURCE == "screen"
    cap = None
    reader = None
    fps = 0.0

    if is_screen:
        is_live = True
        reader = ScreenFrameReader(SCREEN_MONITOR, SCREEN_FPS, SCREEN_RESELECT)
        first = reader.wait_first()
        if first is None:
            print("Cannot grab the screen")
            reader.stop()
            return
    else:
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

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(MODEL_PATH)

    esp32 = ESP32Link(SERIAL_PORT, SERIAL_BAUD) if SERIAL_PORT else None

    estimators = {}
    over_speed_alerted = set()
    frame_number = 0
    t_start = time.perf_counter()
    if reader is None and is_live:
        reader = LatestFrameReader(cap)
    last_counter = 0
    pending = first

    window_name = "Realtime Vehicle Speed"
    if is_screen:
        # Keep the preview off the captured region so the detector never sees itself
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        pos = reader.preview_position(first.shape[1], first.shape[0])
        if pos is not None:
            cv2.moveWindow(window_name, pos[0], pos[1])
        else:
            print("WARNING: no free screen space for the preview window. "
                  "Move it away from the captured region or detection will see itself.",
                  flush=True)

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

        # Per-frame summary sent to the ESP32
        vehicles_in_zone = 0
        max_speed = 0.0
        any_over = False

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
                    vehicles_in_zone += 1  # only vehicles with a measured speed
                    max_speed = max(max_speed, speed)
                    any_over = any_over or over
                    if over and track_id not in over_speed_alerted:
                        print(
                            f"WARNING: ID {track_id} speed is "
                            f"{speed:.1f} km/h (over {SPEED_LIMIT_KMH:g} km/h)",
                            flush=True
                        )
                        over_speed_alerted.add(track_id)
                        if esp32:
                            esp32.send_alert(track_id, speed)

                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                draw_label(annotated, label, int(x1), int(y1) - 6, color)

        if esp32:
            esp32.send_state(vehicles_in_zone, max_speed, any_over)

        # Drop state for tracks that disappeared
        stale_tracks = [
            tid for tid, est in estimators.items()
            if now - est.last_seen > STALE_TRACK_S
        ]
        for tid in stale_tracks:
            del estimators[tid]
            over_speed_alerted.discard(tid)

        cv2.imshow(window_name, annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if esp32:
        esp32.stop()
    if reader:
        reader.stop()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
