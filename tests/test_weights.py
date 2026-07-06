import http.server
import json
import os
import re
import threading
from pathlib import Path

import pytest

import weights


class RangeHandler(http.server.BaseHTTPRequestHandler):
    range_requests = []
    root = "."

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = Path(self.root) / self.path.lstrip("/")
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if rng:
            RangeHandler.range_requests.append((self.path, rng))
            m = re.match(r"bytes=(\d+)-", rng)
            start = int(m.group(1))
            body = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def mirror(tmp_path):
    repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    src = tmp_path / "srv" / repo
    files = {
        "model_index.json": b'{"a":1}',
        "transformer/model.safetensors": os.urandom(64 * 1024),
        "vae/model.safetensors": os.urandom(32 * 1024),
    }
    for rel, data in files.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    manifest = [{"path": rel, "size": len(data)} for rel, data in files.items()]
    (src / "manifest.json").write_text(json.dumps(manifest))

    handler = type("H", (RangeHandler,), {"root": str(tmp_path / "srv")})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    RangeHandler.range_requests.clear()
    yield f"http://127.0.0.1:{srv.server_address[1]}", repo, files, tmp_path
    srv.shutdown()


def test_parallel_download(mirror, monkeypatch):
    base, repo, files, tmp_path = mirror
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path / "w"))
    dest = weights.ensure_weights(repo, base=base, workers=8)
    for rel, data in files.items():
        assert (dest / rel).read_bytes() == data
    assert not (dest / ".incomplete").exists()


def test_resume(mirror, monkeypatch):
    base, repo, files, tmp_path = mirror
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path / "w"))
    dest = Path(tmp_path / "w") / repo.split("/")[-1]
    rel = "transformer/model.safetensors"
    partial = dest / rel
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(files[rel][: 10 * 1024])
    (dest / ".incomplete").touch()

    out = weights.ensure_weights(repo, base=base)
    assert (out / rel).read_bytes() == files[rel]
    assert any(rel in p for p, _ in RangeHandler.range_requests)


def test_existing_dir_skips(mirror, monkeypatch):
    base, repo, files, tmp_path = mirror
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path / "w"))
    dest = Path(tmp_path / "w") / repo.split("/")[-1]
    dest.mkdir(parents=True)
    (dest / "model_index.json").write_bytes(b"x")
    out = weights.ensure_weights(repo, base="http://127.0.0.1:1")
    assert out == dest
    assert (dest / "model_index.json").read_bytes() == b"x"
