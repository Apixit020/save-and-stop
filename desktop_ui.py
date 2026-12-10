from __future__ import annotations

import copy
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QDoubleSpinBox,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from app_config import (
    AppConfig,
    activate_source_profile,
    remember_active_source,
    save_config,
    source_key,
)
from device_discovery import CameraDiscoveryWorker
from evidence_store import EvidenceStore
from vision_engine import DetectionWorker, read_preview_frame


APP_STYLE = """
QMainWindow, QDialog { background: #f7f5f0; }
QWidget { color: #26343a; font-family: "Segoe UI"; font-size: 14px; }
QLabel#brandTitle { font-size: 25px; font-weight: 700; color: #26343a; }
QLabel#brandSubtitle { font-size: 15px; color: #617078; }
QLabel#sectionTitle { font-size: 23px; font-weight: 700; color: #26343a; }
QLabel#statusText { font-size: 15px; font-weight: 600; }
QLabel#mutedText { color: #6b777c; }
QLabel#metricLabel { color: #e6ecec; font-size: 15px; }
QLabel#metricValue { color: #ffffff; font-size: 31px; font-weight: 700; }
QLabel#metricAccent { color: #f5b33b; font-size: 31px; font-weight: 700; }
QLabel#metricAlert { color: #ffb94e; font-size: 19px; font-weight: 700; }
QPushButton {
    min-height: 46px;
    padding: 0 18px;
    border: 1px solid #aeb8b8;
    border-radius: 10px;
    background: #fbfaf7;
    color: #334248;
    font-size: 15px;
    font-weight: 600;
}
QPushButton:hover { background: #edf1ed; border-color: #7e9188; }
QPushButton:pressed { background: #e2e9e3; }
QPushButton:disabled { color: #9ca5a4; background: #ecebe6; }
QPushButton#primaryButton {
    border: none;
    background: #087a35;
    color: #ffffff;
    font-size: 17px;
    font-weight: 700;
}
QPushButton#primaryButton:hover { background: #096b31; }
QPushButton#primaryButton:pressed { background: #075727; }
QPushButton#secondaryButton { background: #fbfaf7; border: 1px solid #95a19f; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    min-height: 38px;
    padding: 0 10px;
    border: 1px solid #c5cdca;
    border-radius: 7px;
    background: #ffffff;
    selection-background-color: #177a3b;
}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 2px solid #168044;
}
QCheckBox { spacing: 9px; }
QCheckBox::indicator { width: 18px; height: 18px; }
QFrame#header { background: #fbfaf7; border-bottom: 1px solid #e4e5df; }
QFrame#sidebar { background: #e9e8df; border-radius: 14px; }
QPushButton#navButton { text-align: left; background: transparent; border: 1px solid transparent; }
QPushButton#navButton:hover { background: #f5f4ed; border-color: #c5cdca; }
QPushButton#navButton:checked { background: #d7e7d7; border-color: #87a88c; color: #14572f; }
QFrame#statusStrip { background: #eeece5; border-radius: 12px; }
QFrame#metricsBar { background: #34464b; border-radius: 13px; }
QFrame#videoFrame { background: #202a2e; border: 1px solid #d5d8d1; border-radius: 13px; }
QFrame#metricDivider { background: #819093; max-width: 1px; }
QDialogButtonBox QPushButton { min-width: 95px; }
"""


class VideoCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = QImage()
        self.setMinimumSize(560, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setObjectName("videoCanvas")

    def set_image(self, image: QImage | None) -> None:
        self._image = QImage(image) if image is not None else QImage()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202a2e"))
        if self._image.isNull():
            painter.setPen(QColor("#d9e0dc"))
            painter.setFont(QFont("Segoe UI", 18, QFont.Weight.DemiBold))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "พร้อมเริ่มเฝ้าระวัง")
            painter.setPen(QColor("#aab8b2"))
            hint_rect = self.rect().adjusted(30, 48, -30, -22)
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(
                hint_rect,
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                "เลือกแหล่งภาพและเริ่มตรวจจับเพื่อดูภาพสด",
            )
            return
        scaled = self._image.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        painter.drawImage(x, y, scaled)


class CalibrationCanvas(QLabel):
    def __init__(self, frame: cv2.Mat, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.frame_width = frame.shape[1]
        self.frame_height = frame.shape[0]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._base_pixmap = QPixmap.fromImage(
            QImage(
                rgb.data,
                self.frame_width,
                self.frame_height,
                int(rgb.strides[0]),
                QImage.Format.Format_RGB888,
            ).copy()
        )
        self.points: list[list[float]] = []
        self.setMinimumSize(560, 320)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setStyleSheet("background: #202a2e; border-radius: 8px;")

    def _fit_rect(self):
        if self._base_pixmap.isNull():
            return self.rect()
        scale = min(
            self.width() / self.frame_width,
            self.height() / self.frame_height,
        )
        width = self.frame_width * scale
        height = self.frame_height * scale
        return (
            (self.width() - width) / 2,
            (self.height() - height) / 2,
            width,
            height,
        )

    def _display_pixmap(self) -> QPixmap:
        rect = self._fit_rect()
        pixmap = self._base_pixmap.scaled(
            max(int(rect[2]), 1),
            max(int(rect[3]), 1),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#f7ad36"), 3))
        painter.setBrush(QColor("#f7ad36"))
        scaled_points = [
            (int(point[0] * pixmap.width() / self.frame_width),
             int(point[1] * pixmap.height() / self.frame_height))
            for point in self.points
        ]
        for index, point in enumerate(scaled_points):
            painter.drawEllipse(point[0] - 6, point[1] - 6, 12, 12)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(point[0] + 9, point[1] - 8, ["BL", "BR", "TR", "TL"][index])
            painter.setPen(QPen(QColor("#f7ad36"), 3))
        if len(scaled_points) > 1:
            for first, second in zip(scaled_points, scaled_points[1:]):
                painter.drawLine(*first, *second)
            if len(scaled_points) == 4:
                painter.drawLine(*scaled_points[-1], *scaled_points[0])
        painter.end()
        return pixmap

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202a2e"))
        x, y, width, height = self._fit_rect()
        painter.drawPixmap(int(x), int(y), self._display_pixmap())

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or len(self.points) >= 4:
            return
        x0, y0, width, height = self._fit_rect()
        x = event.position().x()
        y = event.position().y()
        if not (x0 <= x <= x0 + width and y0 <= y <= y0 + height):
            return
        px = (x - x0) * self.frame_width / width
        py = (y - y0) * self.frame_height / height
        self.points.append([float(px), float(py)])
        self.update()


class CalibrationDialog(QDialog):
    def __init__(self, frame: cv2.Mat, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ปรับเทียบพื้นที่วัด")
        self.setMinimumSize(760, 620)
        self.points: list[list[float]] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        title = QLabel("กำหนดมุมพื้นที่วัดความเร็ว")
        title.setObjectName("sectionTitle")
        help_text = QLabel(
            "คลิกตามลำดับ BL → BR → TR → TL เพื่อกำหนดกรอบบนถนนให้ครบ 4 จุด"
        )
        help_text.setObjectName("mutedText")
        self.canvas = CalibrationCanvas(frame)
        self.count_label = QLabel("เลือกแล้ว 0 จาก 4 จุด")
        self.count_label.setObjectName("statusText")
        self.canvas.installEventFilter(self)

        controls = QHBoxLayout()
        self.reset_button = QPushButton("เริ่มเลือกใหม่")
        self.reset_button.setObjectName("secondaryButton")
        self.reset_button.clicked.connect(self.reset_points)
        controls.addWidget(self.count_label)
        controls.addStretch(1)
        controls.addWidget(self.reset_button)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("บันทึกจุด")
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName("primaryButton")
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(False)
        self.buttons.accepted.connect(self.accept_points)
        self.buttons.rejected.connect(self.reject)

        layout.addWidget(title)
        layout.addWidget(help_text)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(controls)
        layout.addWidget(self.buttons)

        self._count_timer = QTimer(self)
        self._count_timer.timeout.connect(self._update_count)
        self._count_timer.start(120)

    def _update_count(self) -> None:
        count = len(self.canvas.points)
        self.count_label.setText(f"เลือกแล้ว {count} จาก 4 จุด")
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(count == 4)

    def reset_points(self) -> None:
        self.canvas.points.clear()
        self.canvas.update()
        self._update_count()

    def accept_points(self) -> None:
        if len(self.canvas.points) == 4:
            self.points = copy.deepcopy(self.canvas.points)
            self.accept()


class SettingsDialog(QDialog):
    """Settings shared by every source; calibration dimensions are source-specific."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.base_config = copy.deepcopy(config)
        self.setWindowTitle("ตั้งค่าระบบ")
        self.setMinimumWidth(580)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(14)
        title = QLabel("ตั้งค่าระบบตรวจจับ")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)
        self.width_m = self._double_spin(config.zone_width_m, 0.1, 1000.0, 1)
        self.length_m = self._double_spin(config.zone_length_m, 0.1, 2000.0, 1)
        self.warn_kmh = self._double_spin(config.speed_warn_kmh, 0.0, 250.0, 0)
        self.limit_kmh = self._double_spin(config.speed_limit_kmh, 0.0, 250.0, 0)
        self.serial_enabled = QCheckBox("เชื่อมต่อ ESP32 ผ่าน USB Serial")
        self.serial_enabled.setChecked(config.serial_enabled)
        self.serial_port = QComboBox()
        self.serial_port.setMinimumWidth(230)
        self.serial_refresh_button = QPushButton("รีเฟรชพอร์ต")
        self.serial_refresh_button.setObjectName("secondaryButton")
        self.serial_refresh_button.clicked.connect(lambda checked=False: self._refresh_serial_ports())
        self.serial_baud = QSpinBox()
        self.serial_baud.setRange(300, 921600)
        self.serial_baud.setValue(config.serial_baud)
        serial_row = QWidget()
        serial_layout = QHBoxLayout(serial_row)
        serial_layout.setContentsMargins(0, 0, 0, 0)
        serial_layout.setSpacing(8)
        serial_layout.addWidget(self.serial_port, 1)
        serial_layout.addWidget(self.serial_refresh_button)
        serial_layout.addWidget(self.serial_baud)
        self._refresh_serial_ports(config.serial_port)
        form.addRow("ความกว้างพื้นที่วัด (เมตร)", self.width_m)
        form.addRow("ความยาวพื้นที่วัด (เมตร)", self.length_m)
        form.addRow("ระดับเตือน (กม./ชม.)", self.warn_kmh)
        form.addRow("จำกัดความเร็ว (กม./ชม.)", self.limit_kmh)
        form.addRow(self.serial_enabled)
        form.addRow("พอร์ต / baud rate", serial_row)
        layout.addLayout(form)

        note = QLabel("ขนาดพื้นที่วัดเป็นค่าของแหล่งภาพปัจจุบัน ส่วนความเร็วและ ESP32 ใช้ร่วมกันทุกเมนู")
        note.setWordWrap(True)
        note.setObjectName("mutedText")
        layout.addWidget(note)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save
        )
        self.button_box.button(QDialogButtonBox.StandardButton.Save).setText("บันทึกการตั้งค่า")
        self.button_box.button(QDialogButtonBox.StandardButton.Save).setObjectName("primaryButton")
        self.button_box.accepted.connect(self.accept_settings)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    @staticmethod
    def _double_spin(value: float, minimum: float, maximum: float, decimals: int) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def current_config(self) -> AppConfig:
        config = copy.deepcopy(self.base_config)
        config.zone_width_m = self.width_m.value()
        config.zone_length_m = self.length_m.value()
        config.speed_warn_kmh = self.warn_kmh.value()
        config.speed_limit_kmh = self.limit_kmh.value()
        config.serial_enabled = self.serial_enabled.isChecked()
        config.serial_port = str(self.serial_port.currentData() or "auto")
        config.serial_baud = self.serial_baud.value()
        return config

    def _refresh_serial_ports(self, preferred: str | None = None) -> None:
        if preferred is None:
            preferred = str(self.serial_port.currentData() or self.base_config.serial_port)
        self.serial_port.clear()
        self.serial_port.addItem("อัตโนมัติ (เลือกพอร์ต ESP32)", "auto")
        try:
            from serial.tools import list_ports
            ports = list_ports.comports()
        except ImportError:
            ports = []
            self.serial_port.addItem("ติดตั้ง pyserial เพื่อค้นหาพอร์ต", "auto")
        except Exception:
            ports = []
            self.serial_port.addItem("ค้นหาพอร์ตไม่ได้ — ตรวจการเชื่อมต่ออีกครั้ง", "auto")
        else:
            for port in ports:
                description = str(port.description or "").strip()
                label = f"{port.device} — {description}" if description else str(port.device)
                self.serial_port.addItem(label, str(port.device))
        if preferred and preferred != "auto" and self.serial_port.findData(preferred) < 0:
            self.serial_port.addItem(f"{preferred} (ยังไม่พบอุปกรณ์)", preferred)
        self.serial_port.setCurrentIndex(max(0, self.serial_port.findData(preferred)))

    def accept_settings(self) -> None:
        if self.limit_kmh.value() > 0 and self.warn_kmh.value() > self.limit_kmh.value():
            QMessageBox.warning(self, "ตรวจสอบค่าความเร็ว", "ระดับเตือนไม่ควรสูงกว่าค่าจำกัดความเร็ว")
            return
        self.accept()


class MainWindow(QMainWindow):
    SOURCE_MENUS = {"video", "camera", "screen"}
    MENU_LABELS = {
        "video": ("วิดีโอ", "วิเคราะห์จากไฟล์วิดีโอ"),
        "camera": ("กล้อง USB / RTSP", "เฝ้าระวังภาพสดจากกล้อง"),
        "screen": ("จับภาพหน้าจอ", "เลือกพื้นที่หน้าจอเพื่อวิเคราะห์"),
        "gallery": ("ภาพที่บันทึก", "ภาพถ่ายและหลักฐานเหตุการณ์"),
    }

    def __init__(self, config: AppConfig, auto_start: bool = False) -> None:
        super().__init__()
        self.config = copy.deepcopy(config)
        if not self.config.source_profiles:
            remember_active_source(self.config)
        self.store = EvidenceStore()
        self._auto_start = auto_start
        self._worker: DetectionWorker | None = None
        self._thread: QThread | None = None
        self._source_status = "พร้อมเริ่ม"
        self._serial_status = "ปิดใช้งาน"
        self._engine_status = "พร้อม"
        self._device_status = "—"
        self._latest_image: QImage | None = None
        self._running_menu: str | None = None
        self._loading_controls = False
        self._camera_scan_thread: QThread | None = None
        self._camera_scan_worker: CameraDiscoveryWorker | None = None
        self._camera_devices_scanned = False
        self.active_menu = self._menu_for_source(self.config.source_type)
        self.form_menu = self.active_menu

        self.setWindowTitle("Save & Stop — ระบบตรวจจับความเร็วรถ")
        self.setMinimumSize(1180, 780)
        self.resize(1480, 980)
        self._build_ui()
        self._set_source_form_from_config(self.config)
        self._select_menu(self.active_menu, initial=True)
        self._update_status_display()
        self._load_idle_preview()
        if auto_start:
            QTimer.singleShot(500, self.start_detection)

    @staticmethod
    def _menu_for_source(source_type: str) -> str:
        if source_type == "video":
            return "video"
        if source_type in {"camera", "rtsp"}:
            return "camera"
        return "screen"

    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(230)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(12, 16, 12, 14)
        side_layout.setSpacing(10)
        brand = QLabel("SAVE & STOP")
        brand.setObjectName("brandTitle")
        brand.setStyleSheet("font-size: 20px; padding: 0 8px;")
        brand_note = QLabel("ระบบตรวจวัดความเร็ว")
        brand_note.setObjectName("mutedText")
        brand_note.setStyleSheet("padding: 0 8px 14px 8px;")
        side_layout.addWidget(brand)
        side_layout.addWidget(brand_note)

        self.nav_buttons: dict[str, QPushButton] = {}
        for menu, label in (
            ("video", "วิดีโอ"),
            ("camera", "กล้อง USB / RTSP"),
            ("screen", "จับภาพหน้าจอ"),
            ("gallery", "ภาพที่บันทึก"),
        ):
            button = QPushButton(label)
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setMinimumHeight(48)
            button.clicked.connect(lambda checked=False, key=menu: self._select_menu(key))
            self.nav_buttons[menu] = button
            side_layout.addWidget(button)
        side_layout.addStretch(1)
        side_note = QLabel("รุ่นภาคสนาม\nภาพล่าสุดเท่านั้น เพื่อลดความหน่วง")
        side_note.setObjectName("mutedText")
        side_note.setWordWrap(True)
        side_note.setStyleSheet("padding: 8px;")
        side_layout.addWidget(side_note)
        root.addWidget(sidebar)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(12)
        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        title_group = QVBoxLayout()
        self.page_title = QLabel()
        self.page_title.setObjectName("sectionTitle")
        self.page_subtitle = QLabel()
        self.page_subtitle.setObjectName("mutedText")
        title_group.addWidget(self.page_title)
        title_group.addWidget(self.page_subtitle)
        header_layout.addLayout(title_group, 1)
        self.settings_button = QPushButton("ตั้งค่าระบบ")
        self.settings_button.setObjectName("secondaryButton")
        self.settings_button.clicked.connect(self.open_settings)
        header_layout.addWidget(self.settings_button)
        right_layout.addWidget(header)

        self.page_stack = QStackedWidget()
        self.monitor_page = self._build_monitor_page()
        self.gallery_page = self._build_gallery_page()
        self.page_stack.addWidget(self.monitor_page)
        self.page_stack.addWidget(self.gallery_page)
        right_layout.addWidget(self.page_stack, 1)
        root.addWidget(right, 1)
        self.setCentralWidget(central)

    def _build_monitor_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.source_controls_stack = QStackedWidget()
        self.source_controls_stack.addWidget(self._build_video_controls())
        self.source_controls_stack.addWidget(self._build_camera_controls())
        self.source_controls_stack.addWidget(self._build_screen_controls())
        layout.addWidget(self.source_controls_stack)

        actions = QHBoxLayout()
        self.start_button = QPushButton("เริ่มตรวจจับ")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.start_button.clicked.connect(self.toggle_detection)
        self.capture_button = QPushButton("บันทึกภาพปัจจุบัน")
        self.capture_button.setObjectName("secondaryButton")
        self.capture_button.setEnabled(False)
        self.capture_button.clicked.connect(self.save_snapshot)
        self.calibration_button = QPushButton("ปรับเทียบ 4 จุด")
        self.calibration_button.setObjectName("secondaryButton")
        self.calibration_button.clicked.connect(self.open_calibration)
        actions.addWidget(self.start_button)
        actions.addWidget(self.capture_button)
        actions.addStretch(1)
        actions.addWidget(self.calibration_button)
        layout.addLayout(actions)

        status = QFrame()
        status.setObjectName("statusStrip")
        status_layout = QHBoxLayout(status)
        status_layout.setContentsMargins(14, 8, 14, 8)
        status_layout.setSpacing(12)
        self.source_label = QLabel("แหล่งภาพ: พร้อมเริ่ม")
        self.source_label.setObjectName("statusText")
        self.run_label = QLabel("พร้อมเริ่ม")
        self.run_label.setStyleSheet(
            "padding: 5px 11px; color: #6b777c; background: #e4e5df; border-radius: 8px; font-weight: 700;"
        )
        self.serial_label = QLabel("ESP32: ปิดใช้งาน")
        self.serial_label.setObjectName("mutedText")
        self.device_label = QLabel("ประมวลผล: —")
        self.device_label.setObjectName("mutedText")
        status_layout.addWidget(self.source_label, 1)
        status_layout.addWidget(self.run_label)
        status_layout.addWidget(self.serial_label)
        status_layout.addWidget(self.device_label)
        layout.addWidget(status)

        video_frame = QFrame()
        video_frame.setObjectName("videoFrame")
        video_layout = QVBoxLayout(video_frame)
        video_layout.setContentsMargins(1, 1, 1, 1)
        self.video = VideoCanvas()
        video_layout.addWidget(self.video)
        layout.addWidget(video_frame, 1)

        metrics = QFrame()
        metrics.setObjectName("metricsBar")
        metrics_layout = QHBoxLayout(metrics)
        metrics_layout.setContentsMargins(22, 12, 22, 12)
        metrics_layout.setSpacing(18)
        count_box = self._metric("รถในพื้นที่", "0 คัน")
        speed_box = self._metric("ความเร็วสูงสุด", "— km/h", accent=True)
        alert_box = self._metric("สถานะเตือน", "ยังไม่มีการแจ้งเตือน", alert=True)
        self.count_value = count_box[1]
        self.speed_value = speed_box[1]
        self.alert_value = alert_box[1]
        metrics_layout.addLayout(count_box[0], 1)
        metrics_layout.addWidget(self._divider())
        metrics_layout.addLayout(speed_box[0], 1)
        metrics_layout.addWidget(self._divider())
        metrics_layout.addLayout(alert_box[0], 1)
        layout.addWidget(metrics)
        return page

    def _build_video_controls(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("statusStrip")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.addWidget(QLabel("ไฟล์วิดีโอ"))
        self.video_path = QLineEdit()
        self.video_path.setPlaceholderText("เลือกไฟล์ MP4, AVI, MOV หรือ MKV")
        self.video_browse = QPushButton("เลือกไฟล์")
        self.video_browse.setObjectName("secondaryButton")
        self.video_browse.clicked.connect(self._browse_video)
        layout.addWidget(self.video_path, 1)
        layout.addWidget(self.video_browse)
        return frame

    def _build_camera_controls(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("statusStrip")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(10)
        layout.addWidget(QLabel("ประเภทกล้อง"))
        self.camera_source_type = QComboBox()
        self.camera_source_type.addItem("กล้อง USB", "camera")
        self.camera_source_type.addItem("กล้องเครือข่าย RTSP", "rtsp")
        self.camera_source_type.currentIndexChanged.connect(self._update_camera_controls)
        self.camera_source_type.currentIndexChanged.connect(self._persist_camera_selection)
        layout.addWidget(self.camera_source_type)
        self.camera_index = QComboBox()
        self.camera_index.setMinimumWidth(210)
        self.camera_index.addItem("กล้อง USB #0 (กดค้นหาเพื่อตรวจสอบ)", "0")
        self.camera_index.currentIndexChanged.connect(self._persist_camera_selection)
        layout.addWidget(self.camera_index, 1)
        self.camera_refresh_button = QPushButton("ค้นหากล้อง")
        self.camera_refresh_button.setObjectName("secondaryButton")
        self.camera_refresh_button.clicked.connect(lambda checked=False: self.refresh_cameras())
        layout.addWidget(self.camera_refresh_button)
        self.camera_scan_label = QLabel("กดค้นหากล้องเพื่อโหลดรายการอุปกรณ์")
        self.camera_scan_label.setObjectName("mutedText")
        layout.addWidget(self.camera_scan_label)
        self.rtsp_url = QLineEdit()
        self.rtsp_url.setPlaceholderText("rtsp://user:password@host:554/stream")
        layout.addWidget(self.rtsp_url, 1)
        self._update_camera_controls()
        return frame

    def _build_screen_controls(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("statusStrip")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(8)
        layout.addWidget(QLabel("พื้นที่หน้าจอ: ซ้าย"))
        self.screen_left = QSpinBox()
        self.screen_left.setRange(-32768, 32768)
        layout.addWidget(self.screen_left)
        layout.addWidget(QLabel("บน"))
        self.screen_top = QSpinBox()
        self.screen_top.setRange(-32768, 32768)
        layout.addWidget(self.screen_top)
        layout.addWidget(QLabel("กว้าง"))
        self.screen_width = QSpinBox()
        self.screen_width.setRange(2, 16384)
        self.screen_width.setValue(1280)
        layout.addWidget(self.screen_width)
        layout.addWidget(QLabel("สูง"))
        self.screen_height = QSpinBox()
        self.screen_height.setRange(2, 16384)
        self.screen_height.setValue(720)
        layout.addWidget(self.screen_height)
        layout.addStretch(1)
        return frame

    def _build_gallery_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        toolbar = QHBoxLayout()
        hint = QLabel("เลือกภาพเพื่อดูรายละเอียดและภาพขนาดใหญ่")
        hint.setObjectName("mutedText")
        toolbar.addWidget(hint, 1)
        refresh = QPushButton("รีเฟรชรายการ")
        refresh.setObjectName("secondaryButton")
        refresh.clicked.connect(self._refresh_gallery)
        toolbar.addWidget(refresh)
        layout.addLayout(toolbar)

        body = QHBoxLayout()
        self.gallery_list = QListWidget()
        self.gallery_list.setMinimumWidth(350)
        self.gallery_list.currentItemChanged.connect(self._show_gallery_item)
        body.addWidget(self.gallery_list, 1)
        detail = QVBoxLayout()
        self.gallery_preview = QLabel("ยังไม่ได้เลือกรูป")
        self.gallery_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gallery_preview.setMinimumSize(560, 360)
        self.gallery_preview.setStyleSheet("background: #202a2e; color: #d9e0dc; border-radius: 12px;")
        self.gallery_details = QLabel("")
        self.gallery_details.setWordWrap(True)
        self.gallery_details.setObjectName("mutedText")
        detail.addWidget(self.gallery_preview, 1)
        detail.addWidget(self.gallery_details)
        body.addLayout(detail, 2)
        layout.addLayout(body, 1)
        return page

    @staticmethod
    def _metric(label_text: str, value_text: str, accent: bool = False, alert: bool = False):
        box = QVBoxLayout()
        box.setSpacing(2)
        label = QLabel(label_text)
        label.setObjectName("metricLabel")
        value = QLabel(value_text)
        value.setObjectName("metricAlert" if alert else "metricAccent" if accent else "metricValue")
        box.addWidget(label)
        box.addWidget(value)
        return box, value

    @staticmethod
    def _divider() -> QFrame:
        divider = QFrame()
        divider.setObjectName("metricDivider")
        divider.setFrameShape(QFrame.Shape.VLine)
        return divider

    def _update_camera_controls(self, *_args) -> None:
        is_usb = self.camera_source_type.currentData() == "camera"
        self.camera_index.setVisible(is_usb)
        self.camera_refresh_button.setVisible(is_usb)
        self.camera_scan_label.setVisible(is_usb)
        self.rtsp_url.setVisible(not is_usb)

    def refresh_cameras(self) -> None:
        if self._camera_scan_thread is not None:
            return
        self.camera_scan_label.setText("กำลังค้นหากล้อง USB…")
        self.camera_refresh_button.setEnabled(False)
        thread = QThread(self)
        worker = CameraDiscoveryWorker()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.devices_found.connect(self._camera_scan_completed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._camera_scan_finished)
        self._camera_scan_thread = thread
        self._camera_scan_worker = worker
        thread.start()

    def _camera_scan_completed(self, devices: list[tuple[int, str]]) -> None:
        selected = str(self.camera_index.currentData() or self.config.source or "0")
        self.camera_index.blockSignals(True)
        self.camera_index.clear()
        found_indices: set[str] = set()
        for index, label in devices:
            value = str(index)
            found_indices.add(value)
            self.camera_index.addItem(label, value)
        if selected not in found_indices:
            suffix = " (ตั้งค่าเดิม — ยังไม่พบ)" if devices else " (ไม่พบอุปกรณ์ — เลือกเพื่อทดลองได้)"
            self.camera_index.addItem(f"กล้อง USB #{selected}{suffix}", selected)
            if devices:
                selected = str(devices[0][0])
        if self.camera_index.count() == 0:
            self.camera_index.addItem("กล้อง USB #0 (ไม่พบอุปกรณ์)", "0")
        self.camera_index.setCurrentIndex(max(0, self.camera_index.findData(selected)))
        self.camera_index.blockSignals(False)
        self._camera_devices_scanned = True
        self.camera_scan_label.setText(
            f"พบกล้อง USB {len(devices)} ตัว" if devices else "ไม่พบกล้อง USB — ตรวจสายหรือกดค้นหาอีกครั้ง"
        )
        if self.form_menu == "camera" and self.camera_source_type.currentData() == "camera":
            self._persist_camera_selection()

    def _camera_scan_finished(self) -> None:
        thread, self._camera_scan_thread = self._camera_scan_thread, None
        self._camera_scan_worker = None
        self.camera_refresh_button.setEnabled(True)
        if thread is not None:
            thread.deleteLater()

    def _persist_camera_selection(self, *_args) -> None:
        if self._loading_controls or self.form_menu != "camera":
            return
        self.config = self._current_source_config()
        try:
            save_config(self.config)
        except OSError as exc:
            self.statusBar().showMessage(f"บันทึกอุปกรณ์ที่เลือกไม่ได้: {exc}", 6000)

    def _profile_for_type(self, source_type: str) -> dict | None:
        key = self.config.last_sources.get(source_type)
        if key in self.config.source_profiles:
            profile = self.config.source_profiles[key]
            if profile.get("source_type") == source_type:
                return profile
        matches = [
            profile
            for profile in self.config.source_profiles.values()
            if isinstance(profile, dict) and profile.get("source_type") == source_type
        ]
        return matches[-1] if matches else None

    def _profile_for_menu(self, menu: str) -> dict | None:
        key = self.config.last_sources.get("camera_menu" if menu == "camera" else menu)
        if key in self.config.source_profiles:
            profile = self.config.source_profiles[key]
            if profile.get("source_type") in ({"camera", "rtsp"} if menu == "camera" else {menu}):
                return profile
        valid = {"camera", "rtsp"} if menu == "camera" else {menu}
        matches = [
            profile
            for profile in self.config.source_profiles.values()
            if isinstance(profile, dict) and profile.get("source_type") in valid
        ]
        return matches[-1] if matches else None

    def _set_source_form_from_config(self, config: AppConfig) -> None:
        self._loading_controls = True
        video_profile = self._profile_for_type("video")
        camera_profile = self._profile_for_type("camera")
        rtsp_profile = self._profile_for_type("rtsp")
        try:
            camera_index = int(config.source or "0") if config.source_type == "camera" else int((camera_profile or {}).get("source", "0") or 0)
        except (TypeError, ValueError):
            camera_index = 0
        self.video_path.setText(
            config.source if config.source_type == "video" else str((video_profile or {}).get("source", AppConfig.defaults().source))
        )
        camera_data = str(camera_index)
        camera_choice = self.camera_index.findData(camera_data)
        if camera_choice < 0:
            self.camera_index.addItem(f"กล้อง USB #{camera_data} (ตั้งค่าเดิม)", camera_data)
            camera_choice = self.camera_index.count() - 1
        self.camera_index.setCurrentIndex(camera_choice)
        self.rtsp_url.setText(
            config.source if config.source_type == "rtsp" else str((rtsp_profile or {}).get("source", ""))
        )
        camera_kind = config.source_type if config.source_type in {"camera", "rtsp"} else "camera"
        self.camera_source_type.setCurrentIndex(max(0, self.camera_source_type.findData(camera_kind)))
        region = config.screen_region or (self._profile_for_type("screen") or {}).get("screen_region") or {
            "left": 0, "top": 0, "width": 1280, "height": 720
        }
        self.screen_left.setValue(int(region.get("left", 0)))
        self.screen_top.setValue(int(region.get("top", 0)))
        self.screen_width.setValue(max(2, int(region.get("width", 1280))))
        self.screen_height.setValue(max(2, int(region.get("height", 720))))
        self.source_controls_stack.setCurrentIndex({"video": 0, "camera": 1, "screen": 2}[self.form_menu])
        self._update_camera_controls()
        self._loading_controls = False

    def _read_source_controls(self) -> tuple[str, str, dict[str, int] | None]:
        if self.form_menu == "video":
            return "video", self.video_path.text().strip(), self.config.screen_region
        if self.form_menu == "camera":
            source_type = str(self.camera_source_type.currentData())
            source = str(self.camera_index.currentData() or self.config.source or "0") if source_type == "camera" else self.rtsp_url.text().strip()
            return source_type, source, self.config.screen_region
        return "screen", "screen", {
            "left": self.screen_left.value(),
            "top": self.screen_top.value(),
            "width": self.screen_width.value(),
            "height": self.screen_height.value(),
        }

    def _current_source_config(self) -> AppConfig:
        source_type, source, region = self._read_source_controls()
        current_key = source_key(self.config.source_type, self.config.source, self.config.screen_region)
        next_key = source_key(source_type, source, region)
        if current_key == next_key:
            config = copy.deepcopy(self.config)
        else:
            config = activate_source_profile(self.config, source_type, source, region)
        config.source_type = source_type
        config.source = source
        if region is not None:
            config.screen_region = dict(region)
        remember_active_source(config)
        return config

    def _default_source_for_menu(self, menu: str) -> tuple[str, str, dict[str, int] | None]:
        profile = self._profile_for_menu(menu)
        if profile:
            return (
                str(profile.get("source_type", menu)),
                str(profile.get("source", "")),
                profile.get("screen_region"),
            )
        if menu == "video":
            return "video", AppConfig.defaults().source, None
        if menu == "camera":
            return "camera", "0", None
        default_region = AppConfig.defaults().screen_region or {
            "left": 0, "top": 0, "width": 1280, "height": 720
        }
        return "screen", "screen", self.config.screen_region or default_region

    def _select_menu(self, menu: str, initial: bool = False) -> None:
        if self._worker is not None and menu in self.SOURCE_MENUS and menu != self._running_menu:
            QMessageBox.information(self, "กำลังตรวจจับ", "กรุณาหยุดการตรวจจับก่อนเปลี่ยนแหล่งภาพ")
            menu = "gallery" if self.active_menu == "gallery" else self._running_menu or "video"
        if menu not in self.MENU_LABELS:
            return

        if menu in self.SOURCE_MENUS and menu != self.form_menu:
            self.config = self._current_source_config()
            source_type, source, region = self._default_source_for_menu(menu)
            self.config = activate_source_profile(self.config, source_type, source, region)
            self.form_menu = menu
            self._set_source_form_from_config(self.config)
            self._latest_image = None
            self.capture_button.setEnabled(False)
            self.video.set_image(None)
            self._load_idle_preview()
        elif menu in self.SOURCE_MENUS and initial:
            self.form_menu = menu
        self.active_menu = menu
        self.nav_buttons[menu].setChecked(True)
        self.page_title.setText(self.MENU_LABELS[menu][0])
        self.page_subtitle.setText(self.MENU_LABELS[menu][1])
        self.page_stack.setCurrentWidget(self.gallery_page if menu == "gallery" else self.monitor_page)
        self.calibration_button.setEnabled(self._worker is None and menu != "gallery")
        if menu == "gallery":
            self._refresh_gallery()
        self._update_status_display()

    def _browse_video(self) -> None:
        start_dir = str(Path(self.video_path.text()).expanduser().parent) if self.video_path.text() else ""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "เลือกไฟล์วิดีโอ",
            start_dir,
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*.*)",
        )
        if filename:
            self.video_path.setText(filename)

    def _load_idle_preview(self) -> None:
        if self.form_menu != "video":
            return
        try:
            preview = read_preview_frame(self._current_source_config())
            rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            image = QImage(
                rgb.data,
                rgb.shape[1],
                rgb.shape[0],
                int(rgb.strides[0]),
                QImage.Format.Format_RGB888,
            ).copy()
            self.video.set_image(image)
        except Exception:
            self.video.set_image(None)

    def _update_status_display(self) -> None:
        self.source_label.setText(f"แหล่งภาพ: {self._source_status}")
        self.serial_label.setText(f"ESP32: {self._serial_status}")
        self.device_label.setText(f"ประมวลผล: {self._device_status}")
        if self._worker is None:
            self.run_label.setText("พร้อมเริ่ม")
            self.run_label.setStyleSheet(
                "padding: 5px 11px; color: #6b777c; background: #e4e5df; border-radius: 8px; font-weight: 700;"
            )
            self.start_button.setText("เริ่มตรวจจับ")
            self.start_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
            self.capture_button.setEnabled(self._latest_image is not None)
        else:
            self.run_label.setText("กำลังตรวจจับ")
            self.run_label.setStyleSheet(
                "padding: 5px 11px; color: #176b35; background: #dcebdc; border-radius: 8px; font-weight: 700;"
            )
            self.start_button.setText("หยุดตรวจจับ")
            self.start_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
            self.capture_button.setEnabled(self._latest_image is not None)

    def toggle_detection(self) -> None:
        if self._worker is None:
            self.start_detection()
        else:
            self.stop_detection()

    def start_detection(self) -> None:
        if self._worker is not None:
            return
        config = self._current_source_config()
        if config.source_type in {"video", "rtsp"} and not config.source.strip():
            QMessageBox.warning(self, "ข้อมูลไม่ครบ", "กรุณาเลือกไฟล์วิดีโอหรือใส่ URL ของกล้อง")
            return
        if config.source_type == "video" and not Path(config.source).expanduser().is_file():
            QMessageBox.warning(self, "ไม่พบวิดีโอ", f"ตรวจไม่พบไฟล์ {config.source}")
            return
        if not Path(config.model_path).expanduser().is_file():
            QMessageBox.critical(self, "ไม่พบโมเดล", f"ตรวจไม่พบไฟล์ {config.model_path}")
            return
        self.config = config
        self._running_menu = self.form_menu
        try:
            save_config(self.config)
        except OSError as exc:
            QMessageBox.warning(self, "บันทึกการตั้งค่าไม่ได้", str(exc))

        self._worker = DetectionWorker(copy.deepcopy(self.config), self.store)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.frame_available.connect(self._show_latest_frame)
        self._worker.metrics_ready.connect(self._update_metrics)
        self._worker.alert_raised.connect(self._show_alert)
        self._worker.status_changed.connect(self._update_worker_status)
        self._worker.error_raised.connect(self._show_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread_finished)
        self._source_status = "กำลังเชื่อมต่อ"
        self._engine_status = "กำลังเริ่ม"
        self._device_status = "กำลังตรวจสอบ"
        self._update_status_display()
        self.source_controls_stack.setEnabled(False)
        self.calibration_button.setEnabled(False)
        self._thread.start()

    def stop_detection(self) -> None:
        if self._worker is None:
            return
        self._worker.request_stop()
        self._source_status = "กำลังหยุด"
        self.start_button.setEnabled(False)
        self._update_status_display()

    def _thread_finished(self) -> None:
        self._worker = None
        self._running_menu = None
        thread, self._thread = self._thread, None
        self.start_button.setEnabled(True)
        self.source_controls_stack.setEnabled(True)
        self.calibration_button.setEnabled(self.active_menu != "gallery")
        if thread is not None:
            thread.deleteLater()
        self._update_status_display()

    def _show_latest_frame(self) -> None:
        if self._worker is None:
            return
        image = self._worker.take_latest_frame()
        if image is not None:
            self._latest_image = image
            self.video.set_image(image)
            self.capture_button.setEnabled(True)

    def _update_metrics(self, payload: dict) -> None:
        count = int(payload.get("count", 0))
        max_speed = float(payload.get("max_speed", 0.0))
        self.count_value.setText(f"{count} คัน")
        self.speed_value.setText(f"{max_speed:.0f} km/h" if count else "— km/h")
        if not payload.get("calibrated", False):
            self.alert_value.setText("ต้องปรับเทียบ")
            self.alert_value.setStyleSheet("color: #f5b33b;")
        elif payload.get("over", False):
            self.alert_value.setText("เกินกำหนด")
            self.alert_value.setStyleSheet("color: #ff7167;")
        elif payload.get("warning", False):
            self.alert_value.setText("เตือนความเร็ว")
            self.alert_value.setStyleSheet("color: #f5b33b;")
        else:
            self.alert_value.setText("ปกติ")
            self.alert_value.setStyleSheet("color: #bfe9c6;")

    def _show_alert(self, payload: dict) -> None:
        track_id = int(payload["track_id"])
        speed = float(payload["speed"])
        limit = float(payload["limit"])
        self.alert_value.setText(f"ID {track_id} · {speed:.0f} / {limit:.0f} km/h")
        self.alert_value.setStyleSheet("color: #ff7167;")
        saved = " บันทึกภาพหลักฐานแล้ว" if payload.get("evidence_path") else ""
        self.statusBar().showMessage(
            f"แจ้งเตือน: รถ ID {track_id} ใช้ความเร็ว {speed:.1f} กม./ชม.{saved}",
            8000,
        )
        if self.active_menu == "gallery":
            self._refresh_gallery()

    def _update_worker_status(self, category: str, value: str) -> None:
        if category == "source":
            self._source_status = value
        elif category == "serial":
            self._serial_status = value
        elif category == "engine":
            self._engine_status = value
        elif category == "device":
            self._device_status = value
        elif category == "calibration" and value == "ยังไม่ได้ปรับเทียบ":
            self.statusBar().showMessage("ยังไม่ได้ปรับเทียบ — ระบบจะแสดงกรอบรถแต่ไม่คำนวณความเร็ว")
        self._update_status_display()

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, "เกิดข้อผิดพลาด", message)

    def save_snapshot(self) -> None:
        if self._latest_image is None or self._latest_image.isNull():
            self.statusBar().showMessage("ยังไม่มีภาพสำหรับบันทึก", 4000)
            return
        try:
            path = self.store.save_snapshot(QImage(self._latest_image), self._current_source_config())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "บันทึกภาพไม่ได้", str(exc))
            return
        self.statusBar().showMessage(f"บันทึกภาพแล้ว: {path.name}", 5000)
        if self.active_menu == "gallery":
            self._refresh_gallery()

    def open_calibration(self) -> None:
        if self._worker is not None:
            QMessageBox.information(self, "กำลังตรวจจับ", "กรุณาหยุดตรวจจับก่อนปรับเทียบพื้นที่")
            return
        config = self._current_source_config()
        try:
            frame = read_preview_frame(config)
        except Exception as exc:
            QMessageBox.warning(self, "เปิดภาพตัวอย่างไม่ได้", str(exc))
            return
        dialog = CalibrationDialog(frame, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.points:
            config.zone_points = dialog.points
            config.calibration_source = source_key(config.source_type, config.source, config.screen_region)
            self.config = config
            remember_active_source(self.config)
            try:
                save_config(self.config)
            except OSError as exc:
                QMessageBox.warning(self, "บันทึกการปรับเทียบไม่ได้", str(exc))
            self.statusBar().showMessage("บันทึกจุดปรับเทียบแล้ว", 4000)

    def open_settings(self) -> None:
        if self._worker is not None:
            QMessageBox.information(
                self,
                "หยุดการตรวจจับก่อน",
                "กรุณาหยุดการตรวจจับก่อนเปลี่ยนค่าความเร็วหรือการเชื่อมต่อ ESP32",
            )
            return
        self.config = self._current_source_config()
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config = dialog.current_config()
            remember_active_source(self.config)
            try:
                save_config(self.config)
            except OSError as exc:
                QMessageBox.warning(self, "บันทึกการตั้งค่าไม่ได้", str(exc))
            self.statusBar().showMessage("บันทึกการตั้งค่าแล้ว", 4000)

    def _refresh_gallery(self) -> None:
        if not hasattr(self, "gallery_list"):
            return
        self.gallery_list.clear()
        for record in self.store.list_records():
            path = Path(record["path"])
            item = QListWidgetItem()
            pixmap = QPixmap(str(path))
            if not pixmap.isNull():
                item.setIcon(QIcon(pixmap.scaled(88, 58, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)))
            kind_label = "ภาพถ่าย" if record["kind"] == "capture" else "หลักฐานความเร็วเกิน"
            item.setText(f"{kind_label}\n{record.get('timestamp', '')} · {record.get('source') or 'ไม่ระบุแหล่งภาพ'}")
            item.setData(Qt.ItemDataRole.UserRole, record)
            self.gallery_list.addItem(item)
        if self.gallery_list.count() == 0:
            self.gallery_preview.setPixmap(QPixmap())
            self.gallery_preview.setText("ยังไม่มีภาพที่บันทึก")
            self.gallery_details.setText("")

    def _show_gallery_item(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None = None) -> None:
        if current is None:
            return
        record = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(record, dict):
            return
        path = Path(record["path"])
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.gallery_preview.setPixmap(QPixmap())
            self.gallery_preview.setText("เปิดภาพไม่ได้")
        else:
            self.gallery_preview.setText("")
            self.gallery_preview.setPixmap(
                pixmap.scaled(
                    self.gallery_preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        details = [
            f"ประเภท: {'ภาพถ่าย' if record['kind'] == 'capture' else 'หลักฐานความเร็วเกิน'}",
            f"เวลา: {record.get('timestamp', '—')}",
            f"แหล่งภาพ: {record.get('source') or 'ไม่ระบุแหล่งภาพ'}",
        ]
        if record.get("track_id") is not None:
            details.append(f"รถ ID {record['track_id']} · {record.get('speed', '—')} กม./ชม.")
        details.append(str(path))
        self.gallery_details.setText("\n".join(details))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        current = self.gallery_list.currentItem() if hasattr(self, "gallery_list") else None
        if current is not None and self.page_stack.currentWidget() is self.gallery_page:
            self._show_gallery_item(current)

    def closeEvent(self, event) -> None:
        if self._camera_scan_worker is not None:
            self._camera_scan_worker.cancel()
        if self._camera_scan_thread is not None:
            self._camera_scan_thread.quit()
            self._camera_scan_thread.wait(10000)
        if self._worker is not None:
            self._worker.request_stop()
            if self._thread is not None:
                self._thread.quit()
                self._thread.wait(10000)
        event.accept()

