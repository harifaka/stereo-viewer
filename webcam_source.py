"""Dual live webcam source connector for Stereo Lab.

Discovers cameras from the configurable webcam-layer/hardware backend
(`/cameras.json` and `/api/calibration`) and provides server-side stream/snapshot
proxy helpers so the browser never has to solve self-signed TLS or CORS.
Everything is configured via environment variables; no host or domain is
hardcoded here.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CAMERA_NAME_RE = re.compile(r"^cam[0-9]+$")
DEFAULT_LEFT_CAM = "cam0"
DEFAULT_RIGHT_CAM = "cam1"


def _clean_url(value: str) -> str:
    return (value or "").strip().rstrip("/")


def clean_base_url(value: Any) -> str:
    """Validate an optional caller-supplied HIL base URL.

    The webcam/HIL host is always configurable through the environment or the
    UI; empty input means "use the configured default". Only http(s) URLs are
    accepted so a malformed override cannot turn into another URL scheme.
    """
    text = _clean_url(str(value or ""))
    if not text:
        return ""
    if len(text) > 2048:
        raise ValueError("Webcam base URL is too long.")
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Webcam base URL must be an http:// or https:// URL.")
    return text


def _default_internal_url() -> str:
    host = (os.environ.get("BACKEND_HOST") or "").strip()
    if not host:
        return ""
    try:
        port = int(os.environ.get("BACKEND_INVENTORY_PORT", "8079"))
    except ValueError:
        port = 8079
    return f"http://{host}:{port}"


def config(base_url: Optional[str] = None) -> Dict[str, Any]:
    override = clean_base_url(base_url) if base_url is not None else ""
    if override:
        base = public = internal = override
    else:
        base_url_env = _clean_url(os.environ.get("WEBCAM_BASE_URL", ""))
        public_url = _clean_url(os.environ.get("WEBCAM_PUBLIC_URL", "")) or base_url_env
        internal_url = (
            _clean_url(os.environ.get("WEBCAM_INTERNAL_URL", ""))
            or base_url_env
            or _default_internal_url()
        )
        base = base_url_env or public_url
        public = public_url or base_url_env
        internal = internal_url
    left = (os.environ.get("STEREO_LEFT_CAM") or DEFAULT_LEFT_CAM).strip() or DEFAULT_LEFT_CAM
    right = (os.environ.get("STEREO_RIGHT_CAM") or DEFAULT_RIGHT_CAM).strip() or DEFAULT_RIGHT_CAM
    return {
        "baseUrl": base,
        "publicUrl": public,
        "internalUrl": internal,
        "requestedBaseUrl": override or None,
        "left": left if valid_camera_name(left) else DEFAULT_LEFT_CAM,
        "right": right if valid_camera_name(right) else DEFAULT_RIGHT_CAM,
        "configured": bool(internal),
    }


def valid_camera_name(name: Any) -> bool:
    return isinstance(name, str) and bool(CAMERA_NAME_RE.match(name))


def _ssl_context(url: str) -> Optional[ssl.SSLContext]:
    if url.lower().startswith("https://"):
        return ssl._create_unverified_context()
    return None


def _fetch_bytes(url: str, timeout: float = 4.0) -> Tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"Accept": "*/*", "User-Agent": "stereo-lab-webcam-connector/1.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context(url)) as resp:
        data = resp.read(8 * 1024 * 1024)
        ctype = resp.headers.get("Content-Type", "application/octet-stream")
    return data, ctype


def _fetch_json(url: str, timeout: float = 4.0) -> Any:
    data, _ctype = _fetch_bytes(url, timeout=timeout)
    return json.loads(data.decode("utf-8"))


def _sysfs_model(device: Any) -> str:
    if not isinstance(device, str) or not re.match(r"^/dev/video[0-9]+$", device):
        return ""
    devname = device.rsplit("/", 1)[-1]
    try:
        usb_dir = (Path("/sys/class/video4linux") / devname / "device").resolve(strict=True).parent
        manufacturer = (usb_dir / "manufacturer").read_text(encoding="utf-8", errors="replace").strip()
        product = (usb_dir / "product").read_text(encoding="utf-8", errors="replace").strip()
        return " ".join(part for part in (manufacturer, product) if part).strip()
    except Exception:
        return ""


def _bases(base_url: Optional[str] = None) -> List[str]:
    override = clean_base_url(base_url) if base_url is not None else ""
    if override:
        return [override]
    cfg = config()
    bases: List[str] = []
    for key in ("internalUrl", "publicUrl", "baseUrl"):
        value = cfg.get(key)
        if value and value not in bases:
            bases.append(value)
    return bases


def fetch_cameras(base_url: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
    """Return (cameras, source_base_url, error). Tries internal URL first, then public."""
    errors: List[str] = []
    bases = _bases(base_url)
    for base in bases:
        try:
            payload = _fetch_json(base + "/cameras.json")
            raw_cameras = payload.get("cameras", []) if isinstance(payload, dict) else payload
            if not isinstance(raw_cameras, list):
                raw_cameras = []
            cameras: List[Dict[str, Any]] = []
            for index, cam in enumerate(raw_cameras):
                if not isinstance(cam, dict):
                    continue
                try:
                    slot = int(cam.get("slot", index))
                except (TypeError, ValueError):
                    slot = index
                label = str(cam.get("label") or f"cam{slot}")
                if not valid_camera_name(label):
                    label = f"cam{slot}"
                display_name = str(cam.get("display_name") or "").strip()
                effective_name = str(cam.get("effective_name") or display_name or label).strip() or label
                cameras.append({
                    "id": label,
                    "label": label,
                    "slot": slot,
                    "display_name": display_name,
                    "effective_name": effective_name,
                    "alias_key": cam.get("alias_key") or cam.get("by_path") or label,
                    "model": cam.get("model") or _sysfs_model(cam.get("device")) or "USB V4L2 Camera",
                    "by_path": cam.get("by_path") or "none",
                    "usb_port": cam.get("usb_port") or "none",
                    "id_path": cam.get("id_path") or "none",
                    "device": cam.get("device") or "none",
                    "port": cam.get("port") or "",
                    "format": cam.get("format") or "?",
                    "encoder": cam.get("encoder") or "?",
                    "fps": cam.get("fps") or 0,
                    "resolution": cam.get("resolution") or "?",
                    "online": cam.get("online") is not False,
                    "active": cam.get("active") is not False and cam.get("online") is not False,
                    "stream_url": f"/api/webcam/{label}/stream",
                    "snapshot_url": f"/api/webcam/{label}/snapshot",
                    "state_url": f"/api/webcam/{label}/state",
                })
            cameras.sort(key=lambda c: c["slot"])
            return cameras, base, None
        except Exception as exc:
            errors.append(f"{base}: {exc}")
    return [], None, "; ".join(errors) if errors else "No webcam source URL configured"


def fetch_calibration(base_url: Optional[str] = None) -> Tuple[Optional[Any], Optional[str], Optional[str]]:
    """Fetch calibration JSON from the internal URL, then public fallback."""
    errors: List[str] = []
    for base in _bases(base_url):
        try:
            payload = _fetch_json(base + "/api/calibration", timeout=4.0)
            return payload, base, None
        except Exception as exc:
            errors.append(f"{base}: {exc}")
    return None, None, "; ".join(errors) if errors else "No webcam source URL configured"


def webcam_status(base_url: Optional[str] = None) -> Dict[str, Any]:
    cfg = config(base_url) if base_url else config()
    cameras, source, error = fetch_cameras(base_url) if base_url else fetch_cameras()
    calibration, calibration_source, calibration_error = (None, None, None)
    if cameras:
        calibration, calibration_source, calibration_error = (
            fetch_calibration(base_url) if base_url else fetch_calibration()
        )
    return {
        "configured": cfg["configured"],
        "baseUrl": cfg["baseUrl"],
        "publicUrl": cfg["publicUrl"],
        "internalUrl": cfg["internalUrl"],
        "requestedBaseUrl": cfg.get("requestedBaseUrl"),
        "left": cfg["left"],
        "right": cfg["right"],
        "source": source,
        "cameras": cameras,
        "calibration": calibration,
        "calibrationSource": calibration_source,
        "error": error,
        "calibrationError": calibration_error,
    }


def camera_url(camera: str, suffix: str, base_url: Optional[str] = None) -> str:
    if not valid_camera_name(camera):
        raise ValueError("Invalid camera name")
    override = clean_base_url(base_url) if base_url is not None else ""
    cfg = config(base_url)
    base = override or cfg["internalUrl"] or cfg["publicUrl"] or cfg["baseUrl"]
    if not base:
        raise RuntimeError("Webcam source URL is not configured")
    suffix = suffix.lstrip("/")
    return f"{base}/{camera}/{suffix}"


def _candidate_camera_urls(camera: str, suffix: str, base_url: Optional[str] = None) -> List[str]:
    urls: List[str] = []
    for base in _bases(base_url):
        url = f"{base}/{camera}/{suffix.lstrip('/')}"
        if url not in urls:
            urls.append(url)
    if not urls:
        raise RuntimeError("Webcam source URL is not configured")
    return urls


def open_stream(camera: str, subpath: str = "stream", base_url: Optional[str] = None):
    """Open an upstream ustreamer response (stream/snapshot/state).

    Tries the internal URL first and falls back to the public URL (e.g. when
    the internal inventory host does not proxy camera streams itself). Self-
    signed HTTPS on either URL is accepted with an unverified context.
    """
    if not valid_camera_name(camera):
        raise ValueError("Invalid camera name")
    if subpath not in ("stream", "snapshot", "state"):
        raise ValueError("Invalid camera subpath")
    last_error: Optional[BaseException] = None
    for url in _candidate_camera_urls(camera, subpath, base_url):
        req = urllib.request.Request(url, headers={"Accept": "*/*", "User-Agent": "stereo-lab-webcam-connector/1.0"})
        try:
            return urllib.request.urlopen(req, timeout=15, context=_ssl_context(url))
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Webcam {subpath} unavailable: {last_error}")


def fetch_snapshot(camera: str, base_url: Optional[str] = None) -> Tuple[bytes, str]:
    if not valid_camera_name(camera):
        raise ValueError("Invalid camera name")
    last_error: Optional[BaseException] = None
    for url in _candidate_camera_urls(camera, "snapshot", base_url):
        try:
            return _fetch_bytes(url, timeout=6.0)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Webcam snapshot unavailable: {last_error}")


def fetch_state(camera: str, base_url: Optional[str] = None) -> Tuple[bytes, str]:
    if not valid_camera_name(camera):
        raise ValueError("Invalid camera name")
    with open_stream(camera, "state", base_url) as upstream:
        data = upstream.read(512 * 1024)
        content_type = upstream.headers.get("Content-Type", "application/json")
    return data, content_type
