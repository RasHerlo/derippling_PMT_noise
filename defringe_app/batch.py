"""Overnight in-place v4 batch. Writes ``defringe_v4`` beside each channel."""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from batch_defringe.cli import _write_missing_xml_warning
from batch_defringe.discover import StackJob, discover_stacks
from batch_defringe.process import ProcessResult
from batch_defringe.process_v4 import (
    AGREE_MIN,
    ALPHA_LIVE,
    ALPHA_SHUTTER,
    MAX_LINES,
    Q_MIN,
    Y_RADIUS,
    process_stack_v4,
)
from batch_defringe.seed import Q_CLUSTER_TOL, TRACK_SEARCH
from batch_defringe.v4_export import V4_DIR, BatchProgress, artifacts_complete, assert_writable

from .handoff import write_suite2p_handoff

# Shown in the window and applied by this batch. Not read back from the widgets.
WRITE_REMOVED = False
SLIM_PDF = True
WRITE_MEANS = False


def locked_knobs() -> list[tuple[str, str]]:
    """Values the v4 engine actually uses. The window displays these locked."""
    return [
        ("Live alpha rungs", ", ".join(f"{a:.2f}" for a in ALPHA_LIVE)),
        ("Shutter alpha rungs", ", ".join(f"{a:.2f}" for a in ALPHA_SHUTTER)),
        ("Agreement minimum", f"{AGREE_MIN:.2f}"),
        ("Ridge half-width (bins)", str(Y_RADIUS)),
        ("Max lines per frame", str(MAX_LINES)),
        ("Live track search (bins)", f"±{TRACK_SEARCH}"),
        ("Shutter track search (bins)", "±2"),
        ("Duplicate-line tolerance (bins)", f"{Q_CLUSTER_TOL:g}"),
        ("Minimum q", f"{Q_MIN:g}"),
    ]


@dataclass
class PlannedStack:
    index: int
    job: StackJob
    rel: str
    out_dir: Path
    cleaned: Path
    complete: bool


def v4_output(tif_path: Path) -> tuple[Path, Path]:
    tif_path = Path(tif_path)
    out_dir = tif_path.parent / V4_DIR
    cleaned = out_dir / f"{tif_path.stem}_defringed_v4.tif"
    return out_dir, cleaned


def plan_stacks(root: Path) -> list[PlannedStack]:
    root = Path(root).resolve()
    planned: list[PlannedStack] = []
    for i, job in enumerate(discover_stacks(root), start=1):
        out_dir, cleaned = v4_output(job.tif_path)
        try:
            rel = str(job.tif_path.relative_to(root))
        except ValueError:
            rel = str(job.tif_path)
        planned.append(
            PlannedStack(
                index=i,
                job=job,
                rel=rel,
                out_dir=out_dir,
                cleaned=cleaned,
                complete=artifacts_complete(out_dir, cleaned),
            )
        )
    return planned


def _ensure_handoff(item: PlannedStack) -> None:
    assert_writable(item.out_dir / "suite2p_handoff.json")
    write_suite2p_handoff(item.out_dir, raw_tif=item.job.tif_path, channel=item.job.channel)


def run_batch(
    root: Path,
    *,
    cancel: Callable[[], bool] | None = None,
    on_status: Callable[[int, str], None] | None = None,
    process: Callable[..., ProcessResult] = process_stack_v4,
) -> int:
    """Defringe every discovered channel. Complete ``defringe_v4`` folders are skipped.

    Stop is checked between stacks. A later start of the same root continues
    whatever is not yet ``artifacts_complete``.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        print(f"Not a directory: {root}", flush=True)
        return 1

    stacks = plan_stacks(root)
    if not stacks:
        print(
            "No stacks found under DATA/ (looking for ChanA_stk.tif / ChanB_stk.tif).",
            flush=True,
        )
        return 1

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / ".defringe_v4_runs" / run_id
    try:
        assert_writable(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Cannot write a run log under {root}: {exc}", flush=True)
        return 1

    n_done = sum(1 for s in stacks if s.complete)
    print(f"Data root: {root}", flush=True)
    print(
        f"Queue: {len(stacks)} channel stack(s), {n_done} already complete and will be skipped.",
        flush=True,
    )
    print(
        "Each channel folder gets defringe_v4/ (cleaned TIFF, csv, mask files, "
        "slim PDF, suite2p_handoff.json). The removed stack is not written.",
        flush=True,
    )
    print(f"Run log: {run_dir}", flush=True)
    print("Leave the computer awake. Stop waits until the current stack finishes.", flush=True)

    progress = BatchProgress(n_jobs=len(stacks), paths=[run_dir / "progress.txt"])
    summary_path = run_dir / "summary.jsonl"
    errors = 0
    stopped = False

    with open(summary_path, "w", encoding="utf-8") as logfh:
        for item in stacks:
            if cancel is not None and cancel():
                stopped = True
                print("Stopped. Remaining stacks were not started.", flush=True)
                for rest in stacks:
                    if rest.index >= item.index:
                        if on_status is not None and not rest.complete:
                            on_status(rest.index, "cancelled")
                break

            label = f"[{item.index}/{len(stacks)}] {item.rel}  ({item.job.computer}/{item.job.channel})"
            print(f"\n{label}", flush=True)
            progress.begin_job(item.index, str(item.job.tif_path), channel=item.job.channel)
            if on_status is not None:
                on_status(item.index, "running")

            status = "error"
            message = ""
            try:
                if item.complete:
                    _ensure_handoff(item)
                    status = "skipped"
                    message = f"exists: {item.out_dir}"
                    print(f"  skip complete {item.out_dir}", flush=True)
                else:
                    result = process(
                        item.job.tif_path,
                        channel=item.job.channel,
                        computer=item.job.computer,
                        fingerprint=item.job.fingerprint,
                        recording_date=item.job.date_utc,
                        batch_root=root,
                        skip_existing=False,
                        xml_path=item.job.xml_path,
                        data_dir=item.job.data_dir,
                        slim_pdf=SLIM_PDF,
                        write_removed=WRITE_REMOVED,
                        write_means=WRITE_MEANS,
                        progress=progress,
                    )
                    status = result.status
                    message = result.message
                    print(f"  {status}: {message}", flush=True)
                    if status == "ok":
                        if item.job.missing_xml:
                            warn = _write_missing_xml_warning(item.job.tif_path, root)
                            print(f"  no Experiment.xml — wrote {warn.name}", flush=True)
                        _ensure_handoff(item)
                        print(f"  handover: {item.out_dir / 'suite2p_handoff.json'}", flush=True)
            except Exception as exc:  # noqa: BLE001
                status = "error"
                message = str(exc)
                print(f"  error: {exc}", flush=True)
                print(traceback.format_exc(), flush=True)

            if status not in ("ok", "skipped"):
                errors += 1
            progress.end_job(status if status in ("ok", "skipped") else "error")
            if on_status is not None:
                on_status(item.index, status if status in ("ok", "skipped", "error") else "error")
            logfh.write(
                '{"i": %d, "tif": %s, "status": %s, "message": %s}\n'
                % (
                    item.index,
                    _json_str(item.job.tif_path),
                    _json_str(status),
                    _json_str(message),
                )
            )
            logfh.flush()

    if stopped:
        print("Batch stopped. Start the same folder again to continue.", flush=True)
    else:
        print(
            f"Batch finished. ok={progress.ok} skipped={progress.skipped} error={progress.error}",
            flush=True,
        )
    return 1 if errors else 0


def _json_str(value: object) -> str:
    import json

    return json.dumps(str(value))
