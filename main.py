from __future__ import annotations

import argparse
import sys

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from app_config import AppConfig, load_config
from desktop_ui import APP_STYLE, MainWindow


def main() -> int:
    parser = argparse.ArgumentParser(description="Save & Stop vehicle speed monitor")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="เปิดวิดีโอตัวอย่างและเริ่มตรวจจับทันที",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv[:1])
    app.setOrganizationName("SaveAndStop")
    app.setApplicationName("SaveAndStop")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(APP_STYLE)

    config = AppConfig.defaults() if args.demo else load_config()
    window = MainWindow(config, auto_start=args.demo)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

