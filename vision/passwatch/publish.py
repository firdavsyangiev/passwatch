"""Send the state of the pass to the API. A dead API must never stop the camera loop."""

from __future__ import annotations

import json
import queue
import threading
import urllib.error
import urllib.request

from .board import Event, PassBoard


class Publisher:
    def __init__(self, url: str, token: str, run_id: str, every_s: float = 0.5) -> None:
        self.url = url.rstrip("/") + "/api/ingest"
        self.token = token
        self.run_id = run_id
        self.every_s = every_s
        self.failed = 0
        self.last_error: str | None = None
        self._last = -1e9
        self._queue: queue.Queue = queue.Queue(maxsize=200)
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def __call__(self, board: PassBoard, events: list[Event]) -> None:
        if not events and board.now - self._last < self.every_s:
            return
        self._last = board.now
        body = {"run_id": self.run_id, "snapshot": board.snapshot(), "events": [e.to_dict() for e in events]}
        try:
            self._queue.put_nowait(body)
        except queue.Full:
            self.failed += 1

    def close(self, timeout: float = 5.0) -> None:
        self._queue.put(None)
        self._thread.join(timeout)

    def _work(self) -> None:
        while (body := self._queue.get()) is not None:
            request = urllib.request.Request(
                self.url,
                json.dumps(body).encode(),
                {"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
            )
            try:
                urllib.request.urlopen(request, timeout=3).close()
            except (urllib.error.URLError, OSError) as e:
                self.failed += 1
                self.last_error = str(e)
