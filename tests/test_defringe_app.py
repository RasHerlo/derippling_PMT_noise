"""In-place app: locked knobs, skip-complete, suite2p handover."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "reference" / "gpt"))

from batch_defringe.library import catalog_path  # noqa: E402
from batch_defringe.process import ProcessResult  # noqa: E402
from batch_defringe.process_v4 import AGREE_MIN, ALPHA_LIVE  # noqa: E402
from defringe_app.batch import WRITE_REMOVED, locked_knobs, plan_stacks, run_batch  # noqa: E402
from defringe_app.handoff import HANDOFF_NAME, write_suite2p_handoff  # noqa: E402


def _touch_complete(chan: Path, stem: str) -> None:
    out = chan / "defringe_v4"
    out.mkdir(parents=True)
    (out / f"{stem}_defringed_v4.tif").write_bytes(b"clean")
    (out / "per_frame.csv").write_text("frame\n", encoding="utf-8")
    (out / "mask_patterns.npz").write_bytes(b"npz")
    (out / "mask_recipe.json").write_text("{}", encoding="utf-8")
    (out / "families.json").write_text(
        json.dumps({"shape": [4, 8, 8], "channel": chan.name}),
        encoding="utf-8",
    )


def test_catalog_resolves():
    assert catalog_path().is_file()


def test_knobs_are_locked_to_the_engine():
    knobs = dict(locked_knobs())
    assert knobs["Live alpha rungs"] == ", ".join(f"{a:.2f}" for a in ALPHA_LIVE)
    assert knobs["Agreement minimum"] == f"{AGREE_MIN:.2f}"
    assert WRITE_REMOVED is False


def test_settings_widgets_are_disabled():
    from defringe_app.gui import App

    app = App()
    try:
        frames = [w for w in app.winfo_children() if w.winfo_class() == "TLabelframe"]
        assert len(frames) == 1
        states = [
            str(child.cget("state"))
            for child in frames[0].winfo_children()
            if child.winfo_class() in ("TEntry", "TCheckbutton")
        ]
        assert states
        assert all(state == "disabled" for state in states)
        assert app.write_removed.get() is False
    finally:
        app.destroy()


def test_handoff_is_one_channel():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "defringe_v4"
        out.mkdir()
        raw = Path(tmp) / "ChanA_stk.tif"
        raw.write_bytes(b"raw")
        (out / "families.json").write_text(
            json.dumps({"shape": [10, 32, 32]}),
            encoding="utf-8",
        )
        path = write_suite2p_handoff(out, raw_tif=raw, channel="ChanA")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert path.name == HANDOFF_NAME
        assert payload["nchannels"] == 1
        assert payload["channel"] == "ChanA"
        assert payload["n_frames"] == 10
        assert payload["cleaned_tif"].endswith("ChanA_stk_defringed_v4.tif")
        assert "nchannels=2" in payload["note"]


def test_complete_stack_is_skipped_and_still_gets_a_handoff():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        chan = root / "DATA" / "ChanA"
        chan.mkdir(parents=True)
        (chan / "ChanA_stk.tif").write_bytes(b"raw")
        _touch_complete(chan, "ChanA_stk")
        calls = []

        def _process(*_a, **_k):
            calls.append(True)
            raise AssertionError("engine should not run")

        code = run_batch(root, process=_process)
        assert code == 0
        assert calls == []
        handoff = json.loads((chan / "defringe_v4" / HANDOFF_NAME).read_text(encoding="utf-8"))
        assert handoff["nchannels"] == 1
        assert plan_stacks(root)[0].complete is True


def test_incomplete_stack_is_processed_in_place():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        chan = root / "DATA" / "ChanB"
        chan.mkdir(parents=True)
        tif = chan / "ChanB_stk.tif"
        tif.write_bytes(b"raw")
        seen = {}

        def _process(tif_path, **kwargs):
            seen.update(kwargs)
            out = Path(tif_path).parent / "defringe_v4"
            out.mkdir(parents=True, exist_ok=True)
            (out / "families.json").write_text(
                json.dumps({"shape": [2, 4, 4]}),
                encoding="utf-8",
            )
            cleaned = out / f"{Path(tif_path).stem}_defringed_v4.tif"
            cleaned.write_bytes(b"clean")
            return ProcessResult(status="ok", message="done", out_tif=cleaned, out_dir=out)

        code = run_batch(root, process=_process)
        assert code == 0
        assert seen["write_removed"] is False
        assert seen["slim_pdf"] is True
        assert seen["write_means"] is False
        assert seen["skip_existing"] is False
        handoff = json.loads((chan / "defringe_v4" / HANDOFF_NAME).read_text(encoding="utf-8"))
        assert handoff["channel"] == "ChanB"
        assert (chan / "DEFRINGE_WARNING_NO_EXPERIMENT_XML.txt").is_file()


if __name__ == "__main__":
    test_catalog_resolves()
    test_knobs_are_locked_to_the_engine()
    test_settings_widgets_are_disabled()
    test_handoff_is_one_channel()
    test_complete_stack_is_skipped_and_still_gets_a_handoff()
    test_incomplete_stack_is_processed_in_place()
    print("ok")
