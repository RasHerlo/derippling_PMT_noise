"""Point the suite2p repo at one cleaned channel stack."""

from __future__ import annotations

import json
from pathlib import Path

from . import APP_VERSION

HANDOFF_NAME = "suite2p_handoff.json"


def write_suite2p_handoff(
    out_dir: Path,
    *,
    raw_tif: Path,
    channel: str,
    app_version: str = APP_VERSION,
) -> Path:
    """Write ``defringe_v4/suite2p_handoff.json`` next to the cleaned TIFF.

    ChanA and ChanB stay separate single-channel jobs. Suite2p misreads a
    folder of both cleaned stacks if ``nchannels`` is 2.
    """
    out_dir = Path(out_dir)
    raw_tif = Path(raw_tif)
    families_path = out_dir / "families.json"
    meta: dict = {}
    if families_path.is_file():
        meta = json.loads(families_path.read_text(encoding="utf-8"))
    shape = meta.get("shape") or [None, None, None]
    if len(shape) != 3:
        shape = [None, None, None]
    cleaned = out_dir / f"{raw_tif.stem}_defringed_v4.tif"
    payload = {
        "for": "suite2p",
        "app": "DefringeV4",
        "app_version": app_version,
        "engine": "v4",
        "channel": channel,
        "nchannels": 1,
        "functional_chan": 1,
        "raw_tif": str(raw_tif.resolve()),
        "cleaned_tif": str(cleaned.resolve()),
        "data_path": [str(out_dir.resolve())],
        "n_frames": shape[0],
        "height": shape[1],
        "width": shape[2],
        "note": (
            "Point suite2p at cleaned_tif with nchannels=1. "
            "ChanA and ChanB are separate jobs. "
            "Do not put both cleaned stacks in one data folder with nchannels=2."
        ),
    }
    path = out_dir / HANDOFF_NAME
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
