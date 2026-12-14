"""Folder picker, locked v4 settings, and an overnight channel queue."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import APP_VERSION
from .batch import WRITE_REMOVED, locked_knobs, plan_stacks, run_batch


class _Tee:
    def __init__(self, emit, log_file):
        self.emit = emit
        self.log_file = log_file
        self.buf = ""

    def write(self, s: str) -> int:
        self.buf += str(s)
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.emit(line)
            if self.log_file is not None:
                self.log_file.write(line + "\n")
                self.log_file.flush()
        return len(s)

    def flush(self) -> None:
        if self.buf:
            self.emit(self.buf)
            if self.log_file is not None:
                self.log_file.write(self.buf + "\n")
                self.log_file.flush()
            self.buf = ""
        if self.log_file is not None:
            self.log_file.flush()


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"Defringe v4  {APP_VERSION}")
        self.geometry("920x760")
        self.minsize(760, 640)
        self._root_path: Path | None = None
        self._plan = []
        self._events: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._close_when_done = False
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(200, self._poll)

    def _build(self) -> None:
        pad = {"padx": 8, "pady": 4}
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="Data root").pack(side="left")
        self.path_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.path_var).pack(side="left", fill="x", expand=True, padx=6)
        self.browse_btn = ttk.Button(top, text="Browse…", command=self._browse)
        self.browse_btn.pack(side="left")
        self.scan_btn = ttk.Button(top, text="Scan", command=self._scan)
        self.scan_btn.pack(side="left", padx=(6, 0))

        self.summary_var = tk.StringVar(value="Choose the folder that contains DATA/ChanA and DATA/ChanB.")
        ttk.Label(self, textvariable=self.summary_var, wraplength=880).pack(fill="x", padx=8)

        actions = ttk.Frame(self)
        actions.pack(fill="x", **pad)
        self.start_btn = ttk.Button(actions, text="Start batch", command=self._start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(actions, text="Stop after current stack", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        cols = ("stack", "channel", "status")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=8)
        self.tree.heading("stack", text="Stack")
        self.tree.heading("channel", text="Channel")
        self.tree.heading("status", text="Status")
        self.tree.column("stack", width=560, anchor="w")
        self.tree.column("channel", width=80, anchor="w")
        self.tree.column("status", width=180, anchor="w")
        self.tree.pack(fill="both", expand=False, padx=8, pady=4)

        locked = ttk.LabelFrame(self, text="Algorithm settings (locked)")
        locked.pack(fill="x", padx=8, pady=4)
        knobs = locked_knobs()
        for i, (label, value) in enumerate(knobs):
            r, c = divmod(i, 2)
            ttk.Label(locked, text=label).grid(row=r, column=c * 2, sticky="w", padx=6, pady=2)
            var = tk.StringVar(value=value)
            entry = ttk.Entry(locked, textvariable=var, width=28, state="disabled")
            entry.grid(row=r, column=c * 2 + 1, sticky="ew", padx=6, pady=2)
        self.write_removed = tk.BooleanVar(value=WRITE_REMOVED)
        removed = ttk.Checkbutton(
            locked,
            text="Write removed stack (*_removed_v4.tif)",
            variable=self.write_removed,
            state="disabled",
        )
        removed.grid(row=(len(knobs) + 1) // 2, column=0, columnspan=4, sticky="w", padx=6, pady=4)
        ttk.Label(
            locked,
            text="These match the v4 batch in this repository and cannot be changed in this release.",
        ).grid(row=(len(knobs) + 1) // 2 + 1, column=0, columnspan=4, sticky="w", padx=6, pady=(0, 6))
        locked.columnconfigure(1, weight=1)
        locked.columnconfigure(3, weight=1)

        log_frame = ttk.Frame(self)
        log_frame.pack(fill="both", expand=True, padx=8, pady=4)
        self.log = tk.Text(log_frame, height=12, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        ttk.Label(
            self,
            text=(
                "Writes defringe_v4/ next to each channel stack and leaves the raw TIFF in place. "
                "A complete folder is skipped, so the same root can run overnight and be continued after a stop."
            ),
            wraplength=880,
        ).pack(fill="x", padx=8, pady=(0, 8))

    def _append_log(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _browse(self) -> None:
        initial = self.path_var.get().strip() or str(Path.home())
        chosen = filedialog.askdirectory(title="Select data root", initialdir=initial, mustexist=True)
        if not chosen:
            return
        self.path_var.set(chosen)
        self._scan()

    def _scan(self) -> None:
        text = self.path_var.get().strip().strip('"')
        if not text:
            self.summary_var.set("Choose a data root first.")
            return
        root = Path(text)
        if not root.is_dir():
            self.summary_var.set(f"Not a directory: {root}")
            return
        self._root_path = root.resolve()
        self.path_var.set(str(self._root_path))
        self._plan = plan_stacks(self._root_path)
        self.tree.delete(*self.tree.get_children())
        n_a = sum(1 for s in self._plan if s.job.channel == "ChanA")
        n_b = sum(1 for s in self._plan if s.job.channel == "ChanB")
        n_done = sum(1 for s in self._plan if s.complete)
        if not self._plan:
            self.summary_var.set("No ChanA_stk.tif or ChanB_stk.tif under a DATA folder.")
            return
        self.summary_var.set(
            f"{len(self._plan)} stacks ({n_a} ChanA, {n_b} ChanB). "
            f"{n_done} already have a complete defringe_v4 folder and will be skipped."
        )
        for item in self._plan:
            status = "complete — skip" if item.complete else "queued"
            if item.job.missing_xml and not item.complete:
                status = "queued · no Experiment.xml"
            self.tree.insert("", "end", iid=str(item.index), values=(item.rel, item.job.channel, status))

    def _set_status(self, index: int, status: str) -> None:
        iid = str(index)
        if not self.tree.exists(iid):
            return
        values = list(self.tree.item(iid, "values"))
        if len(values) >= 3:
            values[2] = status
            self.tree.item(iid, values=values)

    def _start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._scan()
        if not self._plan or self._root_path is None:
            messagebox.showinfo("Defringe v4", "No channel stacks to run.")
            return
        self._cancel.clear()
        self._close_when_done = False
        self.start_btn.configure(state="disabled")
        self.browse_btn.configure(state="disabled")
        self.scan_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._append_log(f"Starting batch in {self._root_path}")
        self._thread = threading.Thread(target=self._worker, name="defringe-batch", daemon=False)
        self._thread.start()

    def _stop(self) -> None:
        self._cancel.set()
        self.stop_btn.configure(state="disabled")
        self._append_log("Stop requested. The current stack will finish.")

    def _worker(self) -> None:
        root = self._root_path
        log_fh = None
        old_out, old_err = sys.stdout, sys.stderr
        code = 1
        try:
            from batch_defringe.v4_export import assert_writable

            run_dir_parent = root / ".defringe_v4_runs"
            assert_writable(run_dir_parent)
            run_dir_parent.mkdir(parents=True, exist_ok=True)
            log_fh = open(run_dir_parent / "latest.log", "a", encoding="utf-8")
            tap = _Tee(lambda line: self._events.put(("log", line)), log_fh)
            sys.stdout = tap
            sys.stderr = tap
            code = run_batch(
                root,
                cancel=self._cancel.is_set,
                on_status=lambda i, status: self._events.put(("status", i, status)),
            )
        except Exception as exc:  # noqa: BLE001
            self._events.put(("log", f"Batch failed: {exc}"))
            code = 1
        finally:
            sys.stdout = old_out
            sys.stderr = old_err
            if log_fh is not None:
                log_fh.close()
        self._events.put(("done", code))

    def _poll(self) -> None:
        try:
            while True:
                kind, *rest = self._events.get_nowait()
                if kind == "log":
                    self._append_log(rest[0])
                elif kind == "status":
                    self._set_status(rest[0], rest[1])
                elif kind == "done":
                    self._finish(rest[0])
        except queue.Empty:
            pass
        self.after(200, self._poll)

    def _finish(self, code: int) -> None:
        self.start_btn.configure(state="normal")
        self.browse_btn.configure(state="normal")
        self.scan_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._append_log("Batch idle." if code == 0 else "Batch stopped with errors. Start the same folder to continue.")
        if self._close_when_done:
            self.destroy()

    def _on_close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._cancel.set()
            self._close_when_done = True
            self.stop_btn.configure(state="disabled")
            messagebox.showinfo(
                "Defringe v4",
                "The current stack will finish, then this window will close. The raw files stay as they are.",
            )
            return
        self.destroy()


def run() -> None:
    app = App()
    app.mainloop()
