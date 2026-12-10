from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage
from ultralytics import YOLO

from app_config import AppConfig, source_key
from evidence_store import EvidenceStore


VEHICLE_CLASSES = [2, 3, 5, 7]
CONFIDENCE = 0.20
IMAGE_SIZE = 640
MIN_BOX_AREA_PX = 900
SPEED_WINDOW_S = 1.0
MIN_WINDOW_S = 0.4
MIN_SAMPLES = 5
POS_SMOOTHING = 0.5
SPEED_SMOOTHING = 0.3
MEDIAN_LEN = 5
STOPPED_KMH = 3.0
MAX_SPEED_KMH = 250.0
MAX_ACCEL_KMH_PER_S = 60.0
STALE_TRACK_S = 2.0


class SpeedEstimator:
    def __init__(self) -> None:
        self.points: deque[tuple[float, float, float]] = deque()
        self.smooth_pos: np.ndarray | None = None
        self.recent: deque[float] = deque(maxlen=MEDIAN_LEN)
        self.speed: float | None = None
        self.last_t: float | None = None
        self.last_seen = 0.0

    def update(self, t: float, x: float, y: float) -> float | None:
        self.last_seen = t
        current = np.array([x, y], dtype=np.float64)
        if self.smooth_pos is None:
            self.smooth_pos = current
        else:
            self.smooth_pos += POS_SMOOTHING * (current - self.smooth_pos)

        self.points.append((t, float(self.smooth_pos[0]), float(self.smooth_pos[1])))
        while self.points and t - self.points[0][0] > SPEED_WINDOW_S:
            self.points.popleft()

        if len(self.points) < MIN_SAMPLES:
            return self.speed
        values = np.asarray(self.points, dtype=np.float64)
        span = values[-1, 0] - values[0, 0]
        if span < MIN_WINDOW_S:
            return self.speed

        times = values[:, 0] - values[:, 0].mean()
        denominator = float(np.sum(times * times))
        if denominator <= 1e-9:
            return self.speed
        vx = float(np.sum(times * (values[:, 1] - values[:, 1].mean())) / denominator)
        vy = float(np.sum(times * (values[:, 2] - values[:, 2].mean())) / denominator)
        raw = float(np.hypot(vx, vy)) * 3.6
        if raw > MAX_SPEED_KMH:
            return self.speed
        if raw < STOPPED_KMH:
            raw = 0.0

        self.recent.append(raw)
        median = float(np.median(self.recent))
        if self.speed is None:
            self.speed = median
        else:
            dt = max(t - (self.last_t if self.last_t is not None else t), 1e-3)
            target = self.speed + SPEED_SMOOTHING * (median - self.speed)
            max_step = MAX_ACCEL_KMH_PER_S * dt
            self.speed += float(np.clip(target - self.speed, -max_step, max_step))
        self.last_t = t
        return self.speed


class _CaptureSource:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cap: cv2.VideoCapture | None = None
        self.screen_capture = None
        self.screen_module = None
        self.frame_number = 0
        self.fps = 0.0
        self.live = config.source_type in {"camera", "rtsp", "screen"}
        self._reader_stop = threading.Event()
        self._reader_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_stamp = 0.0
        self._frame_counter = 0
        self._last_consumed_counter = 0
        self._reader_thread: threading.Thread | None = None

        if config.source_type == "screen":
            try:
                import mss
            except ImportError as exc:
                raise RuntimeError("ยังไม่ได้ติดตั้ง mss สำหรับจับภาพหน้าจอ") from exc
            self.screen_module = mss
            self.screen_capture = mss.mss()
        else:
            if config.source_type == "camera":
                try:
                    source: int | str = int(config.source or "0")
                except ValueError as exc:
                    raise RuntimeError("หมายเลขกล้องไม่ถูกต้อง") from exc
            else:
                source = str(Path(config.source).expanduser()) if config.source_type == "video" else config.source.strip()

            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if config.source_type == "rtsp":
                self.cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000)
                self.cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000)
            if not self.cap.isOpened():
                self.close()
                raise RuntimeError(f"เปิดแหล่งภาพไม่ได้: {config.source or config.source_type}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
            if self.live:
                self._reader_thread = threading.Thread(
                    target=self._read_live_frames,
                    name="latest-camera-frame",
                    daemon=True,
                )
                self._reader_thread.start()

    def _read_live_frames(self) -> None:
        assert self.cap is not None
        while not self._reader_stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            with self._reader_lock:
                self._latest_frame = frame
                self._latest_stamp = time.perf_counter()
                self._frame_counter += 1

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self.config.source_type == "screen":
            monitor = self.screen_capture.monitors[1] if len(self.screen_capture.monitors) > 1 else self.screen_capture.monitors[0]
            region = self.config.screen_region or {
                "left": monitor["left"],
                "top": monitor["top"],
                "width": monitor["width"],
                "height": monitor["height"],
            }
            left = max(int(region["left"]), int(monitor["left"]))
            top = max(int(region["top"]), int(monitor["top"]))
            right = min(left + int(region["width"]), int(monitor["left"] + monitor["width"]))
            bottom = min(top + int(region["height"]), int(monitor["top"] + monitor["height"]))
            if right - left < 2 or bottom - top < 2:
                raise RuntimeError("พื้นที่จับภาพหน้าจออยู่นอกจอ")
            shot = self.screen_capture.grab(
                {"left": left, "top": top, "width": right - left, "height": bottom - top}
            )
            frame = np.ascontiguousarray(np.asarray(shot)[:, :, :3])
            return True, frame, time.perf_counter()

        assert self.cap is not None
        if self.live:
            with self._reader_lock:
                if (
                    self._latest_frame is None
                    or self._frame_counter == self._last_consumed_counter
                ):
                    return True, None, time.perf_counter()
                frame = self._latest_frame.copy()
                stamp = self._latest_stamp
                self._last_consumed_counter = self._frame_counter
            return True, frame, stamp

        ok, frame = self.cap.read()
        if not ok:
            return False, None, 0.0
        self.frame_number += 1
        if self.live:
            timestamp = time.perf_counter()
        else:
            pos_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = pos_ms / 1000.0 if pos_ms > 0 else (
                self.frame_number / self.fps if self.fps > 0 else time.perf_counter()
            )
        return True, frame, timestamp

    def close(self) -> None:
        self._reader_stop.set()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.5)
            self._reader_thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.screen_capture is not None:
            self.screen_capture.close()
            self.screen_capture = None


class _SerialLink:
    USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.ser = None
        self.next_try = 0.0
        self.last_state_t = 0.0
        self.last_status = "ปิดใช้งาน"

    @property
    def connected(self) -> bool:
        return self.ser is not None

    def _connect(self) -> None:
        now = time.perf_counter()
        if now < self.next_try:
            return
        self.next_try = now + 3.0
        try:
            import serial
            from serial.tools import list_ports
        except ImportError:
            self.last_status = "ไม่พบ pyserial"
            return

        port = self.config.serial_port.strip()
        if port.lower() == "auto":
            port = ""
            for candidate in list_ports.comports():
                if candidate.vid in self.USB_VIDS:
                    port = candidate.device
                    break
            if not port:
                self.last_status = "ไม่พบ ESP32"
                return
        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=self.config.serial_baud,
                timeout=0.1,
                write_timeout=0.2,
            )
            time.sleep(0.4)
            self.ser.reset_input_buffer()
            self._write("HELLO")
            self._write(f"CFG,{self.config.speed_warn_kmh:g}")
            self.last_status = f"เชื่อมต่อ {port}"
        except (serial.SerialException, OSError):
            self._close()
            self.last_status = "เชื่อมต่อ ESP32 ไม่ได้"

    def _write(self, message: str) -> None:
        if self.ser is None:
            return
        try:
            self.ser.write((message + "\n").encode("ascii"))
        except Exception:
            self._close()
            self.last_status = "ESP32 หลุดการเชื่อมต่อ"

    def send_state(self, count: int, max_speed: float, over: bool) -> None:
        if self.ser is None:
            self._connect()
            return
        now = time.perf_counter()
        if now - self.last_state_t >= 0.1:
            self.last_state_t = now
            self._write(f"STATE,{count},{max_speed:.1f},{1 if over else 0}")

    def send_alert(self, track_id: int, speed: float) -> None:
        self._write(f"ALERT,{track_id},{speed:.1f}")

    def _close(self) -> None:
        ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def close(self) -> None:
        if self.ser is not None:
            self._write("CLR")
        self._close()


class DetectionWorker(QObject):
    frame_available = Signal()
    metrics_ready = Signal(object)
    alert_raised = Signal(object)
    status_changed = Signal(str, str)
    error_raised = Signal(str)
    finished = Signal()

    def __init__(self, config: AppConfig, evidence_store: EvidenceStore | None = None) -> None:
        super().__init__()
        self.config = config
        self.evidence_store = evidence_store or EvidenceStore()
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_image: QImage | None = None
        self._frame_signal_pending = False

    def request_stop(self) -> None:
        self._stop_event.set()

    def take_latest_frame(self) -> QImage | None:
        with self._frame_lock:
            frame = self._latest_image
            self._frame_signal_pending = False
            return QImage(frame) if frame is not None else None

    def _publish_frame(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(
            rgb.data,
            width,
            height,
            int(rgb.strides[0]),
            QImage.Format.Format_RGB888,
        ).copy()
        should_signal = False
        with self._frame_lock:
            self._latest_image = image
            if not self._frame_signal_pending:
                self._frame_signal_pending = True
                should_signal = True
        if should_signal:
            self.frame_available.emit()

    @Slot()
    def run(self) -> None:
        source: _CaptureSource | None = None
        serial_link: _SerialLink | None = None
        try:
            self.status_changed.emit("engine", "กำลังโหลดโมเดล")
            if self._stop_event.is_set():
                return
            model_path = Path(self.config.model_path).expanduser()
            if not model_path.is_file():
                raise RuntimeError(f"ไม่พบไฟล์โมเดล: {model_path}")
            model = YOLO(str(model_path))
            if self._stop_event.is_set():
                return
            device: int | str = 0 if torch.cuda.is_available() else "cpu"
            self.status_changed.emit("engine", "กำลังตรวจจับ")
            self.status_changed.emit("device", "GPU" if device == 0 else "CPU")

            source = _CaptureSource(self.config)
            evidence_store = self.evidence_store
            zone_points = self.config.zone_points
            use_zone = (
                bool(zone_points)
                and self.config.calibration_source
                == source_key(
                    self.config.source_type,
                    self.config.source,
                    self.config.screen_region,
                )
            )
            homography = None
            zone_poly = None
            if use_zone:
                src_points = np.asarray(zone_points, dtype=np.float32)
                destination = np.asarray(
                    [
                        [0.0, self.config.zone_length_m],
                        [self.config.zone_width_m, self.config.zone_length_m],
                        [self.config.zone_width_m, 0.0],
                        [0.0, 0.0],
                    ],
                    dtype=np.float32,
                )
                homography = cv2.getPerspectiveTransform(src_points, destination)
                zone_poly = src_points.astype(np.int32)
            else:
                self.status_changed.emit("calibration", "ยังไม่ได้ปรับเทียบ")

            serial_link = _SerialLink(self.config)
            if self.config.serial_enabled:
                self.status_changed.emit("serial", "กำลังเชื่อมต่อ")
            else:
                self.status_changed.emit("serial", "ปิดใช้งาน")
            self.status_changed.emit("source", "เชื่อมต่อแล้ว")

            estimators: dict[int, SpeedEstimator] = {}
            alerted: set[int] = set()
            last_metrics_t = 0.0
            live_frame_deadline = 0.0
            last_wait_status_t = 0.0
            frame_size: tuple[int, int] | None = None

            while not self._stop_event.is_set():
                ok, frame, now = source.read()
                if frame is None and ok:
                    if self.config.source_type in {"camera", "rtsp"}:
                        if time.perf_counter() - last_wait_status_t >= 1.0:
                            self.status_changed.emit("source", "รอภาพจากกล้อง")
                            last_wait_status_t = time.perf_counter()
                        time.sleep(0.01)
                        continue
                if not ok or frame is None:
                    if self.config.source_type == "video":
                        self.status_changed.emit("source", "วิดีโอจบแล้ว")
                        break
                    self.status_changed.emit("source", "รอภาพจากกล้อง")
                    time.sleep(0.05)
                    continue

                frame_size = (frame.shape[1], frame.shape[0])
                result = model.track(
                    frame,
                    classes=VEHICLE_CLASSES,
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    persist=True,
                    verbose=False,
                    tracker="bytetrack.yaml",
                    device=device,
                    quantize=16 if device != "cpu" else None,
                )[0]
                annotated = frame.copy()
                if zone_poly is not None:
                    cv2.polylines(annotated, [zone_poly], True, (40, 150, 30), 2)

                active_count = 0
                max_speed = 0.0
                any_over = False
                alert_events: list[dict[str, object]] = []
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    ids = boxes.id.int().cpu().tolist()
                    coordinates = boxes.xyxy.cpu().tolist()
                    for track_id, (x1, y1, x2, y2) in zip(ids, coordinates):
                        if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA_PX:
                            continue
                        inside = False
                        speed: float | None = None
                        foot = (float((x1 + x2) / 2), float(y2))
                        if zone_poly is not None and homography is not None:
                            inside = cv2.pointPolygonTest(zone_poly, foot, False) >= 0
                            if inside:
                                world = cv2.perspectiveTransform(
                                    np.asarray([[foot]], dtype=np.float32), homography
                                )[0][0]
                                estimator = estimators.setdefault(track_id, SpeedEstimator())
                                speed = estimator.update(now, float(world[0]), float(world[1]))

                        over = (
                            speed is not None
                            and self.config.speed_limit_kmh > 0
                            and speed > self.config.speed_limit_kmh
                        )
                        warning = (
                            speed is not None
                            and self.config.speed_warn_kmh > 0
                            and speed >= self.config.speed_warn_kmh
                        )
                        if speed is not None:
                            active_count += 1
                            max_speed = max(max_speed, speed)
                            any_over = any_over or over
                        if over and track_id not in alerted:
                            payload = {
                                "track_id": track_id,
                                "speed": float(speed),
                                "limit": self.config.speed_limit_kmh,
                            }
                            alert_events.append(payload)
                            alerted.add(track_id)
                            if self.config.serial_enabled and serial_link is not None:
                                serial_link.send_alert(track_id, float(speed))

                        color = (
                            (25, 30, 220)
                            if over
                            else (30, 165, 225)
                            if warning
                            else (45, 145, 30)
                            if speed is not None
                            else (180, 125, 30)
                        )
                        cv2.rectangle(
                            annotated,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            color,
                            2,
                        )
                        label = f"ID {track_id}"
                        if speed is not None:
                            label += f" | {speed:.0f} km/h"
                        (text_width, text_height), baseline = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                        )
                        label_y = max(text_height + baseline + 4, int(y1))
                        cv2.rectangle(
                            annotated,
                            (int(x1), label_y - text_height - baseline - 5),
                            (int(x1) + text_width + 8, label_y + 2),
                            color,
                            cv2.FILLED,
                        )
                        cv2.putText(
                            annotated,
                            label,
                            (int(x1) + 4, label_y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

                for track_id in list(estimators):
                    if now - estimators[track_id].last_seen > STALE_TRACK_S:
                        del estimators[track_id]
                        alerted.discard(track_id)

                self._publish_frame(annotated)
                for payload in alert_events:
                    try:
                        evidence_path = evidence_store.save_violation(
                            annotated.copy(),
                            self.config,
                            int(payload["track_id"]),
                            float(payload["speed"]),
                            max_speed,
                            now if self.config.source_type == "video" else None,
                        )
                        payload["evidence_path"] = str(evidence_path)
                    except Exception as exc:
                        self.error_raised.emit(f"บันทึกภาพหลักฐานไม่ได้: {exc}")
                    self.alert_raised.emit(payload)
                current = time.perf_counter()
                if current - last_metrics_t >= 0.2:
                    self.metrics_ready.emit(
                        {
                            "count": active_count,
                            "max_speed": max_speed,
                            "over": any_over,
                            "warning": max_speed >= self.config.speed_warn_kmh > 0,
                            "calibrated": use_zone,
                            "frame_size": frame_size,
                        }
                    )
                    last_metrics_t = current

                if self.config.serial_enabled and serial_link is not None:
                    previous_status = serial_link.last_status
                    serial_link.send_state(active_count, max_speed, any_over)
                    if serial_link.last_status != previous_status:
                        self.status_changed.emit("serial", serial_link.last_status)

                if self.config.source_type == "screen":
                    live_frame_deadline += 1.0 / 15.0
                    delay = live_frame_deadline - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        live_frame_deadline = time.perf_counter()

        except Exception as exc:
            self.error_raised.emit(str(exc))
            self.status_changed.emit("source", "เกิดข้อผิดพลาด")
        finally:
            if self._stop_event.is_set():
                self.status_changed.emit("source", "หยุดแล้ว")
            if serial_link is not None:
                serial_link.close()
            if source is not None:
                source.close()
            self.status_changed.emit("engine", "หยุดแล้ว")
            self.finished.emit()


def read_preview_frame(config: AppConfig) -> np.ndarray:
    source = _CaptureSource(config)
    try:
        deadline = time.perf_counter() + (4.0 if source.live else 0.0)
        while True:
            ok, frame, _ = source.read()
            if ok and frame is not None:
                return frame
            if not ok or time.perf_counter() >= deadline:
                raise RuntimeError("อ่านภาพตัวอย่างจากแหล่งภาพไม่ได้")
            time.sleep(0.02)
    finally:
        source.close()

