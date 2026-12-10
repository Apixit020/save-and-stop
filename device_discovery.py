from __future__ import annotations

import os
import threading

import cv2
from PySide6.QtCore import QObject, Signal, Slot


class CameraDiscoveryWorker(QObject):
    devices_found = Signal(object)
    finished = Signal()

    def __init__(self, max_index: int = 8) -> None:
        super().__init__()
        self.max_index = max_index
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    @Slot()
    def run(self) -> None:
        devices: list[tuple[int, str]] = []
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        consecutive_misses = 0
        try:
            for index in range(self.max_index + 1):
                if self._cancelled.is_set():
                    break
                camera = None
                found = False
                try:
                    camera = cv2.VideoCapture(index, backend)
                    if camera.isOpened():
                        ok, frame = camera.read()
                        if ok and frame is not None and frame.size > 0:
                            devices.append((index, f"กล้อง USB #{index}"))
                            found = True
                except (cv2.error, OSError):
                    found = False
                finally:
                    if camera is not None:
                        camera.release()
                consecutive_misses = 0 if found else consecutive_misses + 1
                if consecutive_misses >= 2:
                    break
        finally:
            self.devices_found.emit(devices)
            self.finished.emit()

