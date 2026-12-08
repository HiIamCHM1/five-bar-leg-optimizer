"""Launch Five-Bar Leg Studio with python -m leg_studio_v2 [--demo]."""

from __future__ import annotations

import argparse
import logging
import sys

from PySide6.QtWidgets import QApplication

from .ui.app import LegStudioWindow
from .ui.opengl_assembly import configure_opengl_surface_format
from .ui.theme import apply_theme, configure_application_metadata, saved_theme


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--demo", action="store_true", help="Enable the class-demo bar and Demo menu.")
    args, remaining = parser.parse_known_args(raw_args)

    logging.basicConfig(level=logging.INFO)
    configure_application_metadata()
    configure_opengl_surface_format()
    qt_argv = [sys.argv[0], *remaining]
    app = QApplication.instance() or QApplication(qt_argv)
    # Select Fusion before any window is created so native OS light/dark and
    # platform widget metrics cannot change the selected application theme.
    apply_theme(app, saved_theme())
    window = LegStudioWindow(demo_mode=args.demo)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
