"""
tasks.py - run slow work (model training) off the UI thread.

If training ran directly in a button handler, the window would freeze and
Windows would show "Not responding". BackgroundTask runs the work in a thread
and passes results back through a queue that the UI thread polls with after(),
because Tkinter widgets must only be touched from the main thread.
"""

import queue
import threading


class BackgroundTask:
    POLL_MS = 100

    def __init__(self, root, work, on_done, on_error, on_progress=None):
        """
        work(progress)  -> result; call progress(*args) to report progress
        on_done(result), on_error(exception), on_progress(*args) run on the UI thread
        """
        self.root = root
        self.work = work
        self.on_done, self.on_error, self.on_progress = on_done, on_error, on_progress
        self._queue = queue.Queue()
        self._finished = False
        threading.Thread(target=self._run, daemon=True).start()
        self.root.after(self.POLL_MS, self._poll)

    def _run(self):
        try:
            self._queue.put(("done", self.work(self._report)))
        except Exception as exc:
            self._queue.put(("error", exc))

    def _report(self, *args):
        self._queue.put(("progress", args))

    def _poll(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "progress":
                    if self.on_progress:
                        self.on_progress(*payload)
                elif kind == "done":
                    self._finished = True
                    self.on_done(payload)
                else:
                    self._finished = True
                    self.on_error(payload)
        except queue.Empty:
            pass
        if not self._finished:
            self.root.after(self.POLL_MS, self._poll)
