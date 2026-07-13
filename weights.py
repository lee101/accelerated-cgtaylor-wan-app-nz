"""Weight download: local dir -> R2 mirror manifest -> HF snapshot fallback."""

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPOS = {
    "t2v": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
}
DEFAULT_BASE = "https://appstatic.app.nz/models"


def weights_dir() -> Path:
    d = os.environ.get("WEIGHTS_DIR")
    if d:
        return Path(d)
    if Path("/runpod-volume").exists():
        return Path("/runpod-volume/models")
    return Path("/weights")


def _fetch_manifest(base: str, repo: str, timeout=30):
    url = f"{base}/{repo}/manifest.json"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _download_file(base: str, repo: str, rel: str, size: int, dest: Path, retries=3):
    url = f"{base}/{repo}/{rel}"
    out = dest / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            have = out.stat().st_size if out.exists() else 0
            if have == size:
                return
            if have > size:
                out.unlink()
                have = 0
            req = urllib.request.Request(url)
            mode = "wb"
            if have:
                req.add_header("Range", f"bytes={have}-")
                mode = "ab"
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status == 200:
                    mode = "wb"
                with open(out, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            if out.stat().st_size == size:
                return
            raise IOError(f"size mismatch {rel}: {out.stat().st_size} != {size}")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _download_from_mirror(base: str, repo: str, dest: Path, workers=12) -> bool:
    try:
        manifest = _fetch_manifest(base, repo)
    except Exception:
        return False
    if not manifest:
        return False
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_file, base, repo, e["path"], e["size"], dest) for e in manifest]
        for f in futs:
            f.result()
    for e in manifest:
        p = dest / e["path"]
        if not p.exists() or p.stat().st_size != e["size"]:
            raise IOError(f"verification failed: {e['path']}")
    return True


def ensure_weights(repo: str, base: str = None, workers=12) -> Path:
    dest = weights_dir() / repo.split("/")[-1]
    if dest.is_dir() and any(dest.iterdir()) and not (dest / ".incomplete").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".incomplete"
    marker.touch()
    base = base or os.environ.get("APPNZ_MODELS_BASE", DEFAULT_BASE)
    if _download_from_mirror(base, repo, dest, workers):
        marker.unlink()
        return dest
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, local_dir=str(dest), max_workers=8)
    marker.unlink()
    return dest
