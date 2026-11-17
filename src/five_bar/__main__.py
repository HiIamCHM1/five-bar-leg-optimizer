"""Console entry point of the five-bar application.

``python -m five_bar`` and the ``five-bar`` console script both land here.
The module keeps the Qt import out of the import path of the core, so
``import five_bar`` never pulls a GUI toolkit into a headless process.
"""

from __future__ import annotations

import sys

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """Start the desktop application.

    Parameters
    ----------
    argv : list[str] or None
        The arguments to parse. ``sys.argv[1:]`` when None.

    Returns
    -------
    int
        The process exit code.
    """
    from .app import main as app_main

    return app_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
