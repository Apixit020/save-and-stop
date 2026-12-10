from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtGui import QImage

from app_config import AppConfig, PROJECT_DIR


class EvidenceStore:
    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir or PROJECT_DIR / "output"

    @staticmethod
    def _now() -> datetime:
        return datetime.now().astimezone()

    @staticmethod
    def _source_label(config: AppConfig) -> str:
        if config.source_type == "video":
            return Path(config.source).name
        if config.source_type == "camera":
            return f"USB camera {config.source}"
        if config.source_type == "rtsp":
            return "RTSP stream"
        return "screen capture"

    @staticmethod
    def _append_csv(path: Path, header: list[str], row: list[object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not path.exists() or path.stat().st_size == 0
        if not needs_header:
            with path.open("r", newline="", encoding="utf-8") as file:
                existing_header = next(csv.reader(file), [])
                old_rows = []
                if existing_header != header:
                    file.seek(0)
                    old_rows = list(csv.DictReader(file))
            if existing_header != header:
                merged_header = list(header) + [name for name in existing_header if name not in header]
                temporary = path.with_suffix(path.suffix + ".tmp")
                with temporary.open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=merged_header)
                    writer.writeheader()
                    writer.writerows(old_rows)
                temporary.replace(path)
                row = list(row) + [""] * (len(merged_header) - len(row))
                header = merged_header
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if needs_header:
                writer.writerow(header)
            writer.writerow(row)

    def save_snapshot(self, image: QImage, config: AppConfig) -> Path:
        if image.isNull():
            raise ValueError("ไม่มีภาพสำหรับบันทึก")
        now = self._now()
        folder = self.output_dir / "captures"
        folder.mkdir(parents=True, exist_ok=True)
        filename = f"capture_{now.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        path = folder / filename
        if not image.save(str(path), "JPEG", 95):
            raise OSError(f"บันทึกภาพไม่ได้: {path}")
        self._append_csv(
            self.output_dir / "captures.csv",
            ["captured_at", "source_type", "source", "image"],
            [
                now.isoformat(timespec="seconds"),
                config.source_type,
                self._source_label(config),
                filename,
            ],
        )
        return path

    def list_records(self) -> list[dict[str, object]]:
        """Return saved snapshots and violation evidence, newest first."""
        records: list[dict[str, object]] = []
        captures_csv = self.output_dir / "captures.csv"
        try:
            with captures_csv.open("r", newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    filename = Path(row.get("image", "")).name
                    path = self.output_dir / "captures" / filename
                    if filename and path.is_file():
                        records.append(
                            {
                                "kind": "capture",
                                "timestamp": row.get("captured_at", ""),
                                "source": row.get("source", ""),
                                "path": str(path),
                            }
                        )
        except (OSError, csv.Error):
            pass

        violations_csv = self.output_dir / "violations.csv"
        try:
            with violations_csv.open("r", newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    filename = Path(row.get("snapshot", "")).name
                    path = self.output_dir / "violations" / filename
                    if filename and path.is_file():
                        records.append(
                            {
                                "kind": "violation",
                                "timestamp": row.get("wall_time", ""),
                                "source": row.get("source", ""),
                                "track_id": row.get("track_id", ""),
                                "speed": row.get("speed_at_alert_kmh", ""),
                                "path": str(path),
                            }
                        )
        except (OSError, csv.Error):
            pass

        records.sort(key=lambda item: str(item.get("timestamp", "")), reverse=True)
        return records

    def save_violation(
        self,
        frame: np.ndarray,
        config: AppConfig,
        track_id: int,
        speed_kmh: float,
        max_speed_kmh: float,
        video_time_s: float | None,
    ) -> Path:
        if frame is None or frame.size == 0:
            raise ValueError("ไม่มีภาพหลักฐานสำหรับบันทึก")
        now = self._now()
        folder = self.output_dir / "violations"
        folder.mkdir(parents=True, exist_ok=True)
        filename = f"{now.strftime('%Y%m%d_%H%M%S_%f')}_id{track_id}.jpg"
        path = folder / filename
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"บันทึกภาพหลักฐานไม่ได้: {path}")
        csv_path = self.output_dir / "violations.csv"
        self._append_csv(
            csv_path,
            [
                "wall_time",
                "video_time_s",
                "track_id",
                "speed_at_alert_kmh",
                "max_speed_kmh",
                "snapshot",
                "source",
            ],
            [
                now.isoformat(timespec="seconds"),
                f"{video_time_s:.2f}" if video_time_s is not None else "",
                track_id,
                f"{speed_kmh:.1f}",
                f"{max_speed_kmh:.1f}",
                filename,
                self._source_label(config),
            ],
        )
        return path

