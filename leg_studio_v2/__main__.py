"""Launch Five-Bar Leg Studio with python -m leg_studio_v2."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .ui.app import LegStudioWindow


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = LegStudioWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
