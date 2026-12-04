"""Launch Five-Bar Leg Studio with python -m leg_studio_v2."""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from .ui.app import LegStudioWindow
from .ui.opengl_assembly import configure_opengl_surface_format
from .ui.theme import apply_theme, configure_application_metadata, saved_theme


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    configure_application_metadata()
    configure_opengl_surface_format()
    app = QApplication.instance() or QApplication(sys.argv)
    # Select Fusion before any window is created so native OS light/dark and
    # platform widget metrics cannot change the selected application theme.
    apply_theme(app, saved_theme())
    window = LegStudioWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
