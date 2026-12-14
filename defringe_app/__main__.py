"""Launch the defringe window. Also the PyInstaller entry."""

from __future__ import annotations

import sys
from multiprocessing import freeze_support
from pathlib import Path


def _ensure_gpt_on_path() -> None:
    """The v4 engine imports the reference scripts as top-level modules."""
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    roots.append(Path(__file__).resolve().parents[1])
    for root in roots:
        gpt = root / "reference" / "gpt"
        if gpt.is_dir():
            entry = str(gpt)
            if entry not in sys.path:
                sys.path.insert(0, entry)
            return


class _NullIO:
    def write(self, s: str) -> int:
        return len(s or "")

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _install_stdio() -> None:
    """A windowed exe has no console; print() must not see None."""
    if sys.stdout is None:
        sys.stdout = _NullIO()
    if sys.stderr is None:
        sys.stderr = _NullIO()


def main() -> None:
    freeze_support()
    _install_stdio()
    _ensure_gpt_on_path()
    from defringe_app.gui import run

    run()


if __name__ == "__main__":
    main()
