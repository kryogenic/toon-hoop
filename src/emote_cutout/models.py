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
MODELS_TAG = "emote-cutout-v0.3.0"
MODELS_ARCHIVE_NAME = "emote-cutout-models-v2.tar.gz"
MODELS_DIRECT_URL = (
    f"https://github.com/{MODELS_REPO}/releases/download/{MODELS_TAG}/{MODELS_ARCHIVE_NAME}"
)

# Current v2 trained assistive model specs (hoop-seg-v8-bloom, dancer-parse-v13, hand-refine-v5, rtmpose_m)
MODEL_SPECS: dict[str, dict[str, object]] = {
    "hoop_seg.onnx": {
        "size": 31360456,
        "sha256": "3438b6cddaff408d41667c95a1a6ff9456f4227c1fd2476f2d09a503329e0774",
    },
    "dancer_parse.onnx": {
        "size": 32642225,
        "sha256": "7c1083b9cb77ab22e84cff2b51e5ed11edef757aeae31e8132dc58e72bda6dff",
    },
    "hand_refine.onnx": {
        "size": 6591274,
        "sha256": "5fefc7e9ca7a4b2803cc644fe0c17e36abd92373abe0a7c955100afc1dd0370b",
    },
    "rtmpose_m.onnx": {
        "size": 54330655,
        "sha256": "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
    },
}

# Backwards-compatible v1 assistive model specs (emote-cutout-v0.2.0)
LEGACY_ASSIST_V1_SPECS: dict[str, dict[str, object]] = {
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

TRAINED_ASSIST_V2_SPECS = MODEL_SPECS

MATTING_MODEL_SPECS: dict[str, dict[str, object]] = {
    "vitmatte-stream-ft": {
        "filename": "vitmatte-small-stream-ft.onnx",
        "url": f"https://github.com/{MODELS_REPO}/releases/download/{MODELS_TAG}/vitmatte-small-stream-ft.onnx",
        "release_asset": "vitmatte-small-stream-ft.onnx",
        "size": 103885865,
        "sha256": "0c00469a0f1867cd645a4b171790791cc57746648475e42d1a5c42ca93afd918",
    },
    "vitmatte-small-d646": {
        "filename": "vitmatte_s_d646.onnx",
        "url": "https://huggingface.co/Xenova/vitmatte-small-distinctions-646/resolve/main/onnx/model.onnx",
        "size": 103885865,
        "sha256": "a1cf48234c369faa3ea1711981d961fe1ec71f51e593f9d6553aa5a0e7d557e3",
    },
    "vitmatte-small": {
        "filename": "vitmatte-small-composition-1k.onnx",
        "url": "https://huggingface.co/Xenova/vitmatte-small-composition-1k/resolve/main/onnx/model.onnx",
        "size": 103885865,
        "sha256": "bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225",
    },
    "vitmatte-base": {
        "filename": "vitmatte-base-composition-1k.onnx",
        "url": "https://huggingface.co/Xenova/vitmatte-base-composition-1k/resolve/main/onnx/model.onnx",
        "size": None,
        "sha256": "f6978437f5068849bcbf49b1f4e37b90aaca5155744e9fde4e6c689f70c2b9ee",
    },
    "birefnet-matting": {
        "filename": "birefnet-matting.onnx",
        "url": "https://huggingface.co/emrikol/birefnet-matting-onnx/resolve/main/birefnet-matting.onnx",
        "size": None,
        "sha256": None,
    },
    "edge-matte": {
        "filename": "edge_matte.onnx",
        "url": f"https://github.com/{MODELS_REPO}/releases/download/{MODELS_TAG}/edge_matte.onnx",
        "release_asset": "edge_matte.onnx",
        "size": 13091877,
        "sha256": "d9430278e1bcf580a58ee3c1f199740bc26a10ab6d368e10002da52425766142",
    },
}

# Backwards-compatible aliases for Distinctions-646 refiner helpers
VITMATTE_MODEL_NAME = str(MATTING_MODEL_SPECS["vitmatte-small-d646"]["filename"])
VITMATTE_MODEL_URL = str(MATTING_MODEL_SPECS["vitmatte-small-d646"]["url"])
VITMATTE_MODEL_SPEC: dict[str, object] = {
    "size": MATTING_MODEL_SPECS["vitmatte-small-d646"]["size"],
    "sha256": MATTING_MODEL_SPECS["vitmatte-small-d646"]["sha256"],
}


def default_matting_models_dir(models_dir: Path | None = None) -> Path:
    """Return the default per-OS cache directory for standalone ONNX matting models."""
    env_dir = os.environ.get("EMOTE_CUTOUT_MATTING_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    if models_dir is not None:
        return Path(models_dir).expanduser() / "matting"
    base_env = os.environ.get("EMOTE_CUTOUT_MODELS_DIR")
    if base_env:
        return Path(base_env).expanduser() / "matting"
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "emote-cutout" / "models" / "matting"
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "emote-cutout" / "models" / "matting"


def default_models_dir() -> Path:
    """Return the default per-OS cache directory for assistive ONNX models."""
    env_dir = os.environ.get("EMOTE_CUTOUT_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "emote-cutout" / "models" / "v2"
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "emote-cutout" / "models" / "v2"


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
    """Extract and SHA-256-verify an assistive models .tar.gz archive (v1 or v2) atomically into models_dir."""
    expected_candidates = [specs] if specs is not None else [MODEL_SPECS, LEGACY_ASSIST_V1_SPECS]
    expected_names = set(expected_candidates[0].keys())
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
                if name not in expected_names and name != "manifest.json":
                    continue
                if ".." in Path(member.name).parts:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                with fh, (stage / name).open("wb") as out_f:
                    shutil.copyfileobj(fh, out_f)

        matched_spec: dict[str, dict[str, object]] | None = None
        last_err: ValueError | None = None
        for cand_spec in expected_candidates:
            try:
                for fname, meta in cand_spec.items():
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
                matched_spec = cand_spec
                break
            except ValueError as exc:
                last_err = exc
        if matched_spec is None:
            assert last_err is not None
            raise last_err

        # Atomic move into models_dir once all 4 files pass verification
        out_paths: dict[str, Path] = {}
        for fname in matched_spec:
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
    headers = {"User-Agent": "emote-cutout/0.3.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)


def _download_release_asset(asset_name: str, direct_url: str, dest: Path) -> None:
    """Download a GitHub release asset using direct HTTPS, GitHub API, or gh CLI fallback."""
    token = _auth_token()
    part = dest.with_suffix(dest.suffix + ".part")
    errors: list[str] = []

    # 1. Direct GitHub Release URL (with optional bearer token)
    try:
        _http_download(direct_url, part, token=token)
        os.replace(part, dest)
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
                    "User-Agent": "emote-cutout/0.3.0",
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                release_json = json.loads(resp.read().decode("utf-8"))
            asset_url = None
            for asset in release_json.get("assets", []):
                if asset.get("name") == asset_name:
                    asset_url = asset.get("url")
                    break
            if not asset_url:
                raise RuntimeError(f"{asset_name} not found in release {MODELS_TAG}")
            _http_download(asset_url, part, token=token, accept="application/octet-stream")
            os.replace(part, dest)
            return
        except Exception as exc:
            part.unlink(missing_ok=True)
            errors.append(f"GitHub API failed ({exc})")

    # 3. gh CLI fallback
    gh = shutil.which("gh")
    if gh is not None:
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".gh-dl-") as td:
                subprocess.run(
                    [
                        gh,
                        "release",
                        "download",
                        MODELS_TAG,
                        "-R",
                        MODELS_REPO,
                        "-p",
                        asset_name,
                        "-D",
                        td,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                dl = Path(td) / asset_name
                if not dl.is_file():
                    raise RuntimeError(f"gh did not produce {asset_name}")
                os.replace(dl, dest)
                return
        except Exception as exc:
            errors.append(f"gh CLI failed ({exc})")

    raise RuntimeError(f"Unable to download {asset_name}: {'; '.join(errors)}")


def download_models_archive(dest_tar: Path) -> None:
    """Download emote-cutout-models-v2.tar.gz using direct HTTPS, GitHub API, or gh CLI fallback."""
    try:
        _download_release_asset(MODELS_ARCHIVE_NAME, MODELS_DIRECT_URL, dest_tar)
    except Exception as exc:
        raise RuntimeError(
            f"{exc}. Pass --models-archive <path> for offline installation or --assist off to use stock BiRefNet."
        ) from exc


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

    # Prefer verified v2 bundle in target_dir, then fallback to verified v1 cache if already installed offline
    cached = verify_models_dir(target_dir, specs=MODEL_SPECS)
    if cached is None:
        cached = verify_models_dir(target_dir, specs=LEGACY_ASSIST_V1_SPECS)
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


def verify_single_model(
    path: Path,
    size: int | None = None,
    sha256: str | None = None,
) -> bool:
    """Verify a single ONNX model file exists and matches optional size & SHA-256."""
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != int(size):
        return False
    if sha256 is not None and sha256_file(path) != str(sha256):
        return False
    return True


def resolve_matting_model(
    model_name: str,
    models_dir: Path | None = None,
    onnx_override: Path | None = None,
    required: bool = False,
    specs: dict[str, dict[str, object]] | None = None,
) -> Path | None:
    """Resolve, download, and verify an ONNX matting model (e.g. vitmatte-small, birefnet-matting)."""
    if onnx_override is not None:
        p = Path(onnx_override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Custom matting ONNX model not found: {p}")
        return p

    key = model_name.lower().strip()
    if key in ("", "off", "none", "fallback"):
        return None

    registry = specs or MATTING_MODEL_SPECS
    target_dir = default_matting_models_dir(models_dir)
    base_dir = Path(models_dir).expanduser() if models_dir is not None else default_models_dir()
    search_dirs: list[Path] = [target_dir, base_dir]
    if models_dir is not None and specs is None:
        search_dirs.extend([default_matting_models_dir(None), default_models_dir()])

    if key == "auto":
        # Prefer locally trained fine-tuned stream DCM -> cached Distinctions-646 -> cached Composition-1k
        for cand_key in ("vitmatte-stream-ft", "vitmatte-small-d646", "vitmatte-small"):
            if cand_key not in registry:
                continue
            cmeta = registry[cand_key]
            cfn = str(cmeta["filename"])
            csz = int(cmeta["size"]) if cmeta.get("size") is not None else None  # type: ignore[arg-type]
            csha = str(cmeta["sha256"]) if cmeta.get("sha256") is not None else None
            for cand_dir in search_dirs:
                cand_path = cand_dir / cfn
                if verify_single_model(cand_path, size=csz, sha256=csha):
                    return cand_path
        key = "vitmatte-stream-ft" if "vitmatte-stream-ft" in registry else (
            "vitmatte-small-d646" if "vitmatte-small-d646" in registry else "vitmatte-small"
        )

    if key not in registry:
        raise ValueError(
            f"Unsupported matting model {model_name!r}; expected one of auto, fallback, off, {', '.join(sorted(registry))}"
        )
    meta = registry[key]
    filename = str(meta["filename"])
    url = str(meta["url"]) if meta.get("url") else None
    expected_size = int(meta["size"]) if meta.get("size") is not None else None  # type: ignore[arg-type]
    expected_sha = str(meta["sha256"]) if meta.get("sha256") is not None else None

    for cand_dir in search_dirs:
        dst_cand = cand_dir / filename
        if verify_single_model(dst_cand, size=expected_size, sha256=expected_sha):
            return dst_cand

    dst = target_dir / filename
    if not url:
        if required:
            raise FileNotFoundError(
                f"Local trained model {key!r} ({filename}) not found in {target_dir}. "
                f"Pass --matting-onnx <path> or --edge-matte-onnx <path>."
            )
        return None

    part = target_dir / f".{filename}.part"
    release_asset = str(meta["release_asset"]) if meta.get("release_asset") else None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"downloading matting model ({key}) -> {dst}...", flush=True)
        if release_asset:
            _download_release_asset(release_asset, url, part)
        else:
            _http_download(url, part)
        if expected_size is not None and part.stat().st_size != expected_size:
            raise ValueError(
                f"Size mismatch for {filename}: got {part.stat().st_size}, expected {expected_size}"
            )
        if expected_sha is not None:
            got_sha = sha256_file(part)
            if got_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {filename}: got {got_sha}, expected {expected_sha}"
                )
        os.replace(part, dst)
        return dst
    except Exception as exc:
        part.unlink(missing_ok=True)
        if required:
            raise RuntimeError(
                f"Unable to download matting model {key!r} ({exc}). "
                f"Pass --matting-onnx <path> for offline usage or --matting-model off to skip."
            ) from exc
        print(
            f"warning: matting refiner {key!r} unavailable ({exc}); continuing with offline bright-outline fallback.",
            file=sys.stderr,
            flush=True,
        )
        return None


def resolve_edge_matte_model(
    mode: str = "auto",
    models_dir: Path | None = None,
    onnx_override: Path | None = None,
) -> Path | None:
    """Resolve optional Stage-3 temporal EdgeMatteNet ONNX model (auto-detects cached edge_matte.onnx)."""
    norm = mode.lower().strip()
    if norm not in ("auto", "on", "off"):
        raise ValueError(f"Unsupported --edge-matte {mode!r}; expected auto, on, or off")
    if onnx_override is not None:
        p = Path(onnx_override).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Custom EdgeMatteNet ONNX model not found: {p}")
        return p
    if norm == "off":
        return None
    em_dirs = [default_matting_models_dir(models_dir), Path(models_dir).expanduser() if models_dir else default_models_dir()]
    if models_dir is not None:
        em_dirs.extend([default_matting_models_dir(None), default_models_dir()])
    for cand_dir in em_dirs:
        cand = cand_dir / "edge_matte.onnx"
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    # Auto-download edge_matte.onnx from the release when not yet cached
    em_meta = MATTING_MODEL_SPECS.get("edge-matte", {})
    em_url = str(em_meta["url"]) if em_meta.get("url") else None
    em_asset = str(em_meta["release_asset"]) if em_meta.get("release_asset") else None
    em_size = int(em_meta["size"]) if em_meta.get("size") is not None else None  # type: ignore[arg-type]
    em_sha = str(em_meta["sha256"]) if em_meta.get("sha256") is not None else None
    if em_url and em_asset:
        target_dir = default_matting_models_dir(models_dir)
        dst = target_dir / "edge_matte.onnx"
        part = target_dir / ".edge_matte.onnx.part"
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            print(f"downloading EdgeMatteNet model (edge_matte.onnx) -> {dst}...", flush=True)
            _download_release_asset(em_asset, em_url, part)
            if em_size is not None and part.stat().st_size != em_size:
                raise ValueError(f"Size mismatch for edge_matte.onnx: got {part.stat().st_size}, expected {em_size}")
            if em_sha is not None:
                got_sha = sha256_file(part)
                if got_sha != em_sha:
                    raise ValueError(f"SHA-256 mismatch for edge_matte.onnx: got {got_sha}, expected {em_sha}")
            os.replace(part, dst)
            return dst
        except Exception as exc:
            part.unlink(missing_ok=True)
            if norm == "on":
                raise RuntimeError(
                    f"Unable to download edge_matte.onnx ({exc}). Pass --edge-matte-onnx <path> or --edge-matte off."
                ) from exc
            print(
                f"warning: EdgeMatteNet unavailable ({exc}); continuing with PyMatting ML decontamination.",
                file=sys.stderr,
                flush=True,
            )
            return None
    if norm == "on":
        raise FileNotFoundError(
            f"EdgeMatteNet ONNX model (edge_matte.onnx) not found in {default_matting_models_dir(models_dir)}. "
            "Pass --edge-matte-onnx <path> or --edge-matte off."
        )
    return None


def verify_refine_model(
    path: Path,
    spec: dict[str, object] | None = None,
) -> bool:
    """Verify a cached Distinctions-646 ViTMatte ONNX file matches expected byte size and SHA-256."""
    expected = spec or VITMATTE_MODEL_SPEC
    return verify_single_model(
        path,
        size=int(expected["size"]) if expected.get("size") is not None else None,  # type: ignore[arg-type]
        sha256=str(expected["sha256"]) if expected.get("sha256") is not None else None,
    )


def resolve_refine_model(
    mode: str = "auto",
    models_dir: Path | None = None,
    refine_onnx: Path | None = None,
    url: str | None = None,
    spec: dict[str, object] | None = None,
) -> Path | None:
    """Backwards-compatible resolver for Distinctions-646 ViTMatte ONNX refiner."""
    norm = mode.lower().strip()
    if norm not in ("auto", "vitmatte", "fallback", "off"):
        raise ValueError(f"Unsupported --refine-model {mode!r}; expected auto, vitmatte, fallback, or off")
    if norm in ("off", "fallback"):
        return None
    if refine_onnx is not None:
        custom = Path(refine_onnx).expanduser().resolve()
        if not custom.is_file():
            raise FileNotFoundError(f"Custom refine ONNX model not found: {custom}")
        return custom
    expected = spec or VITMATTE_MODEL_SPEC
    custom_specs = {
        "vitmatte-small-d646": {
            "filename": VITMATTE_MODEL_NAME,
            "url": url or VITMATTE_MODEL_URL,
            "size": expected.get("size"),
            "sha256": expected.get("sha256"),
        }
    }
    return resolve_matting_model(
        model_name="vitmatte-small-d646",
        models_dir=models_dir,
        required=(norm == "vitmatte"),
        specs=custom_specs,
    )
