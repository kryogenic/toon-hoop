"""Assistive ONNX model bundle verification, caching, and auto-download."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

MODELS_REPO = "kryogenic/toon-hoop"
MODELS_TAG = "emote-cutout-v0.2.0"
MODELS_ARCHIVE_NAME = "emote-cutout-models-v1.tar.gz"
MODELS_DIRECT_URL = (
    f"https://github.com/{MODELS_REPO}/releases/download/{MODELS_TAG}/{MODELS_ARCHIVE_NAME}"
)

MODEL_SPECS: dict[str, dict[str, object]] = {
    "hoop_seg.onnx": {
        "size": 31360420,
        "sha256": "da49fd98bde79b85916d301c4cb81a943552e2666566b2c5229c80a6f3343112",
    },
    "dancer_parse.onnx": {
        "size": 32642225,
        "sha256": "0ee03b192ea83f310f7d3d0ee1c059a6a08f325e9b0ad4bffb1cbb3696440498",
    },
    "hand_refine.onnx": {
        "size": 6591274,
        "sha256": "650195bbf6490da98f5d2f8b9955ffcb43f346732e5555fcc031b6b37559eed9",
    },
    "rtmpose_m.onnx": {
        "size": 54330655,
        "sha256": "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
    },
}


def default_models_dir() -> Path:
    """Return the default per-OS cache directory for assistive ONNX models."""
    env_dir = os.environ.get("EMOTE_CUTOUT_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "emote-cutout" / "models" / "v1"
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "emote-cutout" / "models" / "v1"


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_models_dir(
    models_dir: Path,
    specs: dict[str, dict[str, object]] | None = None,
) -> dict[str, Path] | None:
    """Verify all 4 assistive ONNX files exist and match expected sizes & SHA-256 digests."""
    expected = specs or MODEL_SPECS
    resolved: dict[str, Path] = {}
    for fname, meta in expected.items():
        p = models_dir / fname
        if not p.is_file():
            return None
        if meta.get("size") is not None and p.stat().st_size != int(meta["size"]):  # type: ignore[arg-type]
            return None
        if sha256_file(p) != str(meta["sha256"]):
            return None
        resolved[fname] = p
    return resolved


def import_models_archive(
    archive_path: Path,
    models_dir: Path,
    specs: dict[str, dict[str, object]] | None = None,
) -> dict[str, Path]:
    """Extract and SHA-256-verify an assistive models .tar.gz archive atomically into models_dir."""
    expected = specs or MODEL_SPECS
    src = Path(archive_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Models archive not found: {src}")

    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".staging-") as td:
        stage = Path(td)
        with tarfile.open(src, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name not in expected and name != "manifest.json":
                    continue
                if ".." in Path(member.name).parts:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                with fh, (stage / name).open("wb") as out_f:
                    shutil.copyfileobj(fh, out_f)

        for fname, meta in expected.items():
            cand = stage / fname
            if not cand.is_file():
                raise ValueError(f"Models archive {src.name} is missing {fname}")
            if meta.get("size") is not None and cand.stat().st_size != int(meta["size"]):  # type: ignore[arg-type]
                raise ValueError(
                    f"Size mismatch for {fname}: got {cand.stat().st_size}, expected {meta['size']}"
                )
            got_sha = sha256_file(cand)
            if got_sha != str(meta["sha256"]):
                raise ValueError(
                    f"SHA-256 mismatch for {fname}: got {got_sha}, expected {meta['sha256']}"
                )

        # Atomic move into models_dir once all 4 files pass verification
        out_paths: dict[str, Path] = {}
        for fname in expected:
            dst = models_dir / fname
            os.replace(stage / fname, dst)
            out_paths[fname] = dst
        manifest_stage = stage / "manifest.json"
        if manifest_stage.is_file():
            os.replace(manifest_stage, models_dir / "manifest.json")
        return out_paths


def _auth_token() -> str | None:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None


def _http_download(url: str, dest: Path, token: str | None = None, accept: str | None = None) -> None:
    headers = {"User-Agent": "emote-cutout/0.2.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)


def download_models_archive(dest_tar: Path) -> None:
    """Download emote-cutout-models-v1.tar.gz using direct HTTPS, GitHub API, or gh CLI fallback."""
    token = _auth_token()
    part = dest_tar.with_suffix(".part")
    errors: list[str] = []

    # 1. Direct GitHub Release URL (with optional bearer token)
    try:
        _http_download(MODELS_DIRECT_URL, part, token=token)
        os.replace(part, dest_tar)
        return
    except Exception as exc:
        part.unlink(missing_ok=True)
        errors.append(f"direct URL failed ({exc})")

    # 2. GitHub Releases API (supports private repos when GITHUB_TOKEN/GH_TOKEN is set)
    if token:
        try:
            api_url = f"https://api.github.com/repos/{MODELS_REPO}/releases/tags/{MODELS_TAG}"
            req = urllib.request.Request(
                api_url,
                headers={
                    "User-Agent": "emote-cutout/0.2.0",
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                release_json = json.loads(resp.read().decode("utf-8"))
            asset_url = None
            for asset in release_json.get("assets", []):
                if asset.get("name") == MODELS_ARCHIVE_NAME:
                    asset_url = asset.get("url")
                    break
            if not asset_url:
                raise RuntimeError(f"{MODELS_ARCHIVE_NAME} not found in release {MODELS_TAG}")
            _http_download(asset_url, part, token=token, accept="application/octet-stream")
            os.replace(part, dest_tar)
            return
        except Exception as exc:
            part.unlink(missing_ok=True)
            errors.append(f"GitHub API failed ({exc})")

    # 3. gh CLI fallback
    gh = shutil.which("gh")
    if gh is not None:
        try:
            with tempfile.TemporaryDirectory(dir=dest_tar.parent, prefix=".gh-dl-") as td:
                subprocess.run(
                    [
                        gh,
                        "release",
                        "download",
                        MODELS_TAG,
                        "-R",
                        MODELS_REPO,
                        "-p",
                        MODELS_ARCHIVE_NAME,
                        "-D",
                        td,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                dl = Path(td) / MODELS_ARCHIVE_NAME
                if not dl.is_file():
                    raise RuntimeError(f"gh did not produce {MODELS_ARCHIVE_NAME}")
                os.replace(dl, dest_tar)
                return
        except Exception as exc:
            errors.append(f"gh CLI failed ({exc})")

    raise RuntimeError(
        f"Unable to download {MODELS_ARCHIVE_NAME}: {'; '.join(errors)}. "
        f"Pass --models-archive <path> for offline installation or --assist off to use stock BiRefNet."
    )


def resolve_models(
    assist: str = "auto",
    models_dir: Path | None = None,
    models_archive: Path | None = None,
) -> dict[str, Path] | None:
    """Resolve and verify all 4 assistive ONNX models according to --assist {auto,on,off}."""
    mode = assist.lower().strip()
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"Unsupported --assist mode {assist!r}; expected auto, on, or off")
    if mode == "off":
        return None

    target_dir = Path(models_dir).expanduser() if models_dir is not None else default_models_dir()

    if models_archive is not None:
        return import_models_archive(models_archive, target_dir)

    cached = verify_models_dir(target_dir)
    if cached is not None:
        return cached

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target_dir, prefix=".dl-") as td:
            tar_path = Path(td) / MODELS_ARCHIVE_NAME
            print(f"downloading assistive models ({MODELS_ARCHIVE_NAME}) -> {target_dir}...", flush=True)
            download_models_archive(tar_path)
            return import_models_archive(tar_path, target_dir)
    except Exception as exc:
        if mode == "auto":
            print(
                f"warning: assistive models unavailable ({exc}); falling back to stock BiRefNet cutout.",
                file=sys.stderr,
                flush=True,
            )
            return None
        raise
