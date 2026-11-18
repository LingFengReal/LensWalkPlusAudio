"""Check actual wire-body archives, including malformed and HTTP error replies."""
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from avid.clients import BackendError, post_json


@pytest.mark.parametrize("status,body", [(200, b'{"value": 7}'), (200, b'not-json'), (503, b'{"error":"unavailable"}')])
def test_http_body_recording_preserves_wire_and_failure(tmp_path, monkeypatch, status, body):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setenv("AVID_HTTP_RECORD_DIR", str(tmp_path))
    try:
        if status == 200 and body.startswith(b'{'):
            result = post_json(f"http://127.0.0.1:{server.server_port}/test", {"media": "exact"}, "secret-key", 5)
            assert result["value"] == 7 and result["_lenswalk_http_trace_id"]
        else:
            with pytest.raises(BackendError):
                post_json(f"http://127.0.0.1:{server.server_port}/test", {"media": "exact"}, "secret-key", 5)
    finally:
        server.shutdown()
        worker.join()
        server.server_close()
    metadata = json.loads(next(tmp_path.glob("*.metadata.json")).read_text())
    assert metadata["http_status"] == status
    assert gzip.decompress(next(tmp_path.glob("*.request.json.gz")).read_bytes()) == received[0]
    assert gzip.decompress(next(tmp_path.glob("*.response.json.gz")).read_bytes()) == body
    assert metadata["response_bytes"] == len(body)
    assert "secret-key" not in json.dumps(metadata)
    assert bool(metadata["error"]) == (status != 200 or body == b'not-json')
