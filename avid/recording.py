"""Opt-in exact HTTP bodies for reproducible local experiments; never log keys."""
from __future__ import annotations

from datetime import datetime, timezone
from contextvars import ContextVar
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


_context = ContextVar("avid_http_record_context", default={})


@contextmanager
def request_context(**metadata):
    token = _context.set(metadata)
    try:
        yield
    finally:
        _context.reset(token)


class HTTPRecord:
    def __init__(self, url, body):
        self.started = time.perf_counter()
        self.trace_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        self.directory = Path(os.environ["AVID_HTTP_RECORD_DIR"]) if os.environ.get("AVID_HTTP_RECORD_DIR") else None
        self.metadata = {"trace_id": self.trace_id, "url": url, "method": "POST",
                         "state": "pending", "experiment_context": dict(_context.get()),
                         "started_utc": datetime.now(timezone.utc).isoformat(),
                         "request_bytes": len(body), "request_sha256": hashlib.sha256(body).hexdigest()}
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._write("request", body)
            self._save_metadata()

    def _write(self, kind, body):
        with gzip.open(self.directory / f"{self.trace_id}.{kind}.json.gz", "wb", compresslevel=1) as handle:
            handle.write(body)

    def finish(self, *, status=None, body=None, error=None):
        if not self.directory:
            return
        self.metadata.update(http_status=status, elapsed_seconds=time.perf_counter()-self.started,
                             finished_utc=datetime.now(timezone.utc).isoformat(), error=error,
                             state="failed" if error else "complete")
        if body is not None:
            self._write("response", body)
            self.metadata.update(response_bytes=len(body), response_sha256=hashlib.sha256(body).hexdigest())
        self._save_metadata()

    def _save_metadata(self):
        path = self.directory / f"{self.trace_id}.metadata.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2)+"\n")
        temp.replace(path)
