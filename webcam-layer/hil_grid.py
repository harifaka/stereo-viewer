#!/usr/bin/env python3
"""HIL Studio — multi-camera webcam stream proxy, dark grid UI and 4-layer
V4L2 calibration console.

Stdlib only. It fronts the HIL hardware backend (ustreamer 8080+ / inventory
endpoint) and exposes:
  /                      professional dark grid + stereo mode + settings drawer
  /cameras.json          live inventory passthrough
  /camN/                 unbuffered proxy to upstream ustreamer (stream/state/snapshot)
  /api/calibration       exportable calibration state/presets + live controls
  /api/cameras/<slot>/controls   GET ranges/values; POST allowlisted control change
  /api/calibration/presets       save/load/delete named per-camera JSON presets
  /api/calibration/copy          copy cam0 -> cam1 stereo-matching controls
  /api/calibration/reset         reset camera hardware controls to defaults
  /healthz               200 ok

Environment: BIND_ADDR, PORT, BACKEND_HOST, BACKEND_CAM_PORTS,
BACKEND_INVENTORY_PORT, CAM_INVENTORY_URL, V4L2_BRIDGE_URL (optional remote
v4l2-ctl bridge), CALIBRATION_STATE_FILE. No host, IP or domain is hardcoded.
"""

from __future__ import annotations

import html
import http.client
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_BACKEND_HOST = "127.0.0.1"
DEFAULT_INVENTORY_PORT = 8079
DEFAULT_BASE_PORTS = "8080,8081,8082,8083"
DEFAULT_PORT = 8079
DEFAULT_STATE_FILE = "/tmp/hil-calibration.json"

CAM_PATH_RE = re.compile(r"^/cam(\d+)(/.*)?$")
CAM_NAME_RE = re.compile(r"^cam[0-9]+$")
DEVICE_RE = re.compile(r"^/dev/video[0-9]+$")
PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")
RESOLUTION_RE = re.compile(r"^(\d+)x(\d+)$")
DEFAULT_RESOLUTION = "640x480"
MAX_DISPLAY_NAME_LENGTH = 40
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_FORMAT_BLOCK_RE = re.compile(r"^\s*\[\d+\]:\s*'([^']+)'")
_SIZE_RE = re.compile(r"^\s*Size:\s*(?:Discrete|Stepwise)\s+(\d+)x(\d+)", re.I)
_FPS_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*fps\s*\)", re.I)
HOP_BY_HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
}


# ---------------------------------------------------------------------------
# Environment / URL configuration
# ---------------------------------------------------------------------------

def backend_host() -> str:
    return (os.environ.get("BACKEND_HOST") or os.environ.get("CAM_BACKEND_HOST") or DEFAULT_BACKEND_HOST).strip()


def parse_base_ports(raw: str | None = None) -> list[int]:
    value = raw if raw is not None else (os.environ.get("BACKEND_CAM_PORTS") or os.environ.get("CAM_BASE_PORTS") or DEFAULT_BASE_PORTS)
    ports: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            port = int(part)
        except ValueError:
            continue
        if 1 <= port <= 65535 and port not in ports:
            ports.append(port)
    return ports or [int(p) for p in DEFAULT_BASE_PORTS.split(",")]


def base_ports() -> list[int]:
    return parse_base_ports()


def listen_port() -> int:
    raw = os.environ.get("PORT", str(DEFAULT_PORT))
    try:
        port = int(raw)
    except ValueError:
        return DEFAULT_PORT
    return port if 1 <= port <= 65535 else DEFAULT_PORT


def bind_addr() -> str:
    return os.environ.get("BIND_ADDR", "0.0.0.0")


def inventory_url() -> str:
    raw = (os.environ.get("CAM_INVENTORY_URL") or "").strip()
    host = backend_host()
    if not raw:
        try:
            inv_port = int(os.environ.get("BACKEND_INVENTORY_PORT", str(DEFAULT_INVENTORY_PORT)))
        except ValueError:
            inv_port = DEFAULT_INVENTORY_PORT
        return f"http://{host}:{inv_port}/cameras.json"
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme and parsed.hostname and parsed.port is None and (not parsed.path or parsed.path == "/"):
        return f"{parsed.scheme}://{parsed.hostname}:{DEFAULT_INVENTORY_PORT}/cameras.json"
    return raw


def bridge_url() -> str:
    return (os.environ.get("V4L2_BRIDGE_URL") or "").strip().rstrip("/")


def state_file() -> Path:
    return Path(os.environ.get("CALIBRATION_STATE_FILE") or DEFAULT_STATE_FILE)


def parse_camera_path(path: str) -> tuple[int | None, str | None]:
    match = CAM_PATH_RE.match(path)
    if not match:
        return None, None
    slot = int(match.group(1))
    rest = match.group(2) or ""
    if slot < 0 or slot >= len(base_ports()):
        return None, None
    if rest == "":
        return slot, None
    return slot, rest


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

EMPTY_INVENTORY = {
    "updated_at": None, "count": 0, "max_cameras": 4,
    "fps_tier": "none", "fps": 0, "cameras": [],
}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def sysfs_camera_info(device_path: str) -> dict[str, str]:
    if not device_path or not DEVICE_RE.match(device_path):
        return {}
    devname = Path(device_path).name
    try:
        resolved = (Path("/sys/class/video4linux") / devname / "device").resolve(strict=True)
    except OSError:
        return {}
    usb_dir = resolved.parent
    manufacturer = _read_text(usb_dir / "manufacturer")
    product = _read_text(usb_dir / "product")
    serial = _read_text(usb_dir / "serial")
    info: dict[str, str] = {}
    model = " ".join(p for p in (manufacturer, product) if p).strip()
    if model:
        info["model"] = model
    if manufacturer:
        info["manufacturer"] = manufacturer
    if product:
        info["product"] = product
    if serial:
        info["serial"] = serial
    return info


def _normalize_inventory(data: object) -> dict:
    if not isinstance(data, dict):
        raise ValueError("inventory must be object")
    cameras = data.get("cameras")
    result = dict(data)
    result["cameras"] = [c for c in cameras if isinstance(c, dict)] if isinstance(cameras, list) else []
    result.setdefault("count", len(result["cameras"]))
    return result


def _inventory_cache() -> tuple[dict, bytes, str]:
    try:
        req = urllib.request.Request(inventory_url(), headers={"Accept": "application/json", "User-Agent": "hil-studio/2.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            raw = resp.read(4 * 1024 * 1024)
        data = _normalize_inventory(json.loads(raw.decode("utf-8")))
        aliases = load_alias_table()
        enriched_cameras = []
        for cam in data.get("cameras") or []:
            modes = _normalize_modes(cam.get("modes") or cam.get("supported_modes") or [])
            if not modes:
                modes, _error = read_device_formats(str(cam.get("device") or ""), cam.get("format"))
            enriched_cameras.append(decorate_camera_alias(attach_mode_fields(cam, modes), aliases))
        data["cameras"] = enriched_cameras
        body = (json.dumps(data, indent=2) + "\n").encode("utf-8")
        return data, body, "upstream"
    except Exception:
        fallback = _probe_fallback_inventory()
        aliases = load_alias_table()
        fallback["cameras"] = [decorate_camera_alias(cam, aliases) for cam in fallback.get("cameras") or []]
        return fallback, (json.dumps(fallback, indent=2) + "\n").encode("utf-8"), "fallback"


def _probe_fallback_inventory() -> dict:
    host = backend_host()
    cameras = []
    for slot, port in enumerate(base_ports()):
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/state", timeout=1.5) as resp:
                payload = json.loads(resp.read(256 * 1024).decode("utf-8"))
        except Exception:
            continue
        result = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            continue
        source = result.get("source") if isinstance(result.get("source"), dict) else {}
        if source.get("online") is False:
            continue
        res = source.get("resolution") if isinstance(source.get("resolution"), dict) else {}
        enc = result.get("encoder") if isinstance(result.get("encoder"), dict) else {}
        enc_type = str(enc.get("type") or "CPU")
        cameras.append({
            "slot": slot, "label": f"cam{slot}",
            "by_path": "unknown (inventory unavailable)", "usb_port": "unknown",
            "id_path": "unknown", "device": f"{host}:{port}", "source": "state-probe",
            "port": port, "format": "MJPEG" if enc_type == "HW" else "V4L2",
            "encoder": enc_type, "fps": int(source.get("desired_fps") or 0),
            "resolution": f"{res.get('width', '?')}x{res.get('height', '?')}",
            "stream_url": f"/cam{slot}/stream", "ui_url": f"/cam{slot}/",
        })
    cameras = [attach_mode_fields(cam) for cam in cameras]
    return {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": len(cameras), "max_cameras": len(base_ports()),
        "fps_tier": "unknown", "fps": cameras[0]["fps"] if cameras else 0,
        "cameras": cameras,
    }


def load_inventory() -> tuple[dict, bytes, str]:
    return _inventory_cache()


def inventory_cameras() -> list[dict]:
    data, _raw, _src = load_inventory()
    return data.get("cameras") or []


def camera_by_ref(ref) -> dict | None:
    cameras = inventory_cameras()
    if ref is None:
        return None
    text = str(ref).strip()
    if text.isdigit():
        slot = int(text)
        for cam in cameras:
            if int(cam.get("slot", -1)) == slot:
                return cam
        return None
    for cam in cameras:
        if text in (str(cam.get("label")), str(cam.get("by_path")), str(cam.get("device")), camera_state_key(cam)):
            return cam
    return None


def camera_state_key(cam: dict) -> str:
    by_path = str(cam.get("by_path") or "").strip()
    if by_path and by_path not in ("none", "fallback", "unknown (inventory unavailable)"):
        return by_path
    id_path = str(cam.get("id_path") or "").strip()
    if id_path and id_path != "none":
        return id_path
    return str(cam.get("device") or f"cam{cam.get('slot', 0)}")


def clean_display_name(value) -> str:
    text = _CTRL_CHARS_RE.sub(" ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_DISPLAY_NAME_LENGTH].strip()


def camera_alias_key(cam: dict) -> str:
    by_path = str(cam.get("by_path") or "").strip()
    if by_path and by_path.lower() not in ("none", "fallback", "unknown") and not by_path.lower().startswith("unknown"):
        return by_path
    slot = _cam_slot(cam)
    label = str(cam.get("label") or "").strip()
    if CAM_NAME_RE.match(label):
        return label
    return f"cam{slot}"


def load_alias_table(state: dict | None = None) -> dict[str, str]:
    state = state if state is not None else load_state()
    aliases: dict[str, str] = {}
    for key, value in (state.get("aliases") or {}).items():
        name = clean_display_name(value)
        if isinstance(key, str) and name:
            aliases[key] = name
    for key, record in (state.get("cameras") or {}).items():
        if isinstance(record, dict) and record.get("display_name"):
            name = clean_display_name(record.get("display_name"))
            if name:
                aliases[key] = name
    return aliases


def set_alias_entry(state: dict, key: str, name) -> str:
    clean = clean_display_name(name)
    aliases = state.setdefault("aliases", {})
    if not isinstance(aliases, dict):
        aliases = {}
        state["aliases"] = aliases
    camera_record = state.setdefault("cameras", {}).setdefault(key, {})
    if not isinstance(camera_record, dict):
        camera_record = {}
        state["cameras"][key] = camera_record
    if clean:
        aliases[key] = clean
        camera_record["display_name"] = clean
    else:
        aliases.pop(key, None)
        camera_record["display_name"] = ""
    return clean


def decorate_camera_alias(cam: dict, aliases: dict[str, str]) -> dict:
    result = dict(cam)
    key = camera_alias_key(cam)
    fallback = str(cam.get("label") or f"cam{_cam_slot(cam)}")
    name = clean_display_name(aliases.get(key) or "")
    result["display_name"] = name
    result["effective_name"] = name or fallback
    result["alias_key"] = key
    return result


def alias_entry(cam: dict, state: dict) -> dict:
    key = camera_alias_key(cam)
    aliases = load_alias_table(state)
    name = clean_display_name(aliases.get(key) or "")
    fallback = str(cam.get("label") or f"cam{_cam_slot(cam)}")
    role = software_state(state, key).get("stereo_role", "unassigned")
    return {
        "key": key,
        "slot": cam.get("slot"),
        "label": fallback,
        "by_path": cam.get("by_path") or "none",
        "display_name": name,
        "effective_name": name or fallback,
        "stereo_role": role,
    }


def enrich_camera(cam: dict) -> dict:
    enriched = dict(cam)
    for key, value in sysfs_camera_info(str(cam.get("device") or "")).items():
        enriched.setdefault(key, value)
    if not enriched.get("model"):
        enriched["model"] = "USB V4L2 Camera"
    return attach_mode_fields(enriched)


# ---------------------------------------------------------------------------
# V4L2 allowlisted control bridge + calibration state
# ---------------------------------------------------------------------------

LAYER_DEFINITIONS = [
    {
        "id": 1, "key": "exposure", "name": "Exposure & Sensor",
        "controls": [
            {"id": "exposure_auto", "label": "Exposure mode", "type": "menu", "v4l2": ["exposure_auto", "exposure_auto_priority"],
             "menu": [{"value": 1, "label": "Manual"}, {"value": 3, "label": "Auto / Aperture priority"}]},
            {"id": "exposure_absolute", "label": "Exposure time (absolute)", "type": "int", "v4l2": ["exposure_time_absolute", "exposure_absolute"], "unit": "0.1 ms"},
            {"id": "gain", "label": "Gain", "type": "int", "v4l2": ["gain"]},
            {"id": "iso_sensitivity", "label": "ISO / Sensitivity", "type": "int", "v4l2": ["iso_sensitivity"]},
            {"id": "backlight_compensation", "label": "Backlight compensation", "type": "int", "v4l2": ["backlight_compensation"]},
            {"id": "power_line_frequency", "label": "Anti-flicker / power line", "type": "menu", "v4l2": ["power_line_frequency"],
             "menu": [{"value": 0, "label": "Disabled"}, {"value": 1, "label": "50 Hz"}, {"value": 2, "label": "60 Hz"}]},
        ],
    },
    {
        "id": 2, "key": "color", "name": "Color & Image",
        "controls": [
            {"id": "brightness", "label": "Brightness", "type": "int", "v4l2": ["brightness"]},
            {"id": "contrast", "label": "Contrast", "type": "int", "v4l2": ["contrast"]},
            {"id": "saturation", "label": "Saturation", "type": "int", "v4l2": ["saturation"]},
            {"id": "hue", "label": "Hue", "type": "int", "v4l2": ["hue"]},
            {"id": "gamma", "label": "Gamma", "type": "int", "v4l2": ["gamma"]},
            {"id": "sharpness", "label": "Sharpness", "type": "int", "v4l2": ["sharpness"]},
            {"id": "white_balance_auto", "label": "White balance mode", "type": "menu", "v4l2": ["white_balance_temperature_auto", "white_balance_auto_present"],
             "menu": [{"value": 0, "label": "Manual"}, {"value": 1, "label": "Auto"}]},
            {"id": "white_balance_temperature", "label": "Color temperature", "type": "int", "v4l2": ["white_balance_temperature"], "unit": "K"},
        ],
    },
    {
        "id": 3, "key": "optics", "name": "Optics & Geometry",
        "controls": [
            {"id": "focus_auto", "label": "Focus mode", "type": "menu", "v4l2": ["focus_automatic_continuous", "focus_auto"],
             "menu": [{"value": 0, "label": "Manual"}, {"value": 1, "label": "Auto"}]},
            {"id": "focus_absolute", "label": "Focus (absolute)", "type": "int", "v4l2": ["focus_absolute"]},
            {"id": "zoom_absolute", "label": "Zoom", "type": "int", "v4l2": ["zoom_absolute"]},
            {"id": "pan_absolute", "label": "Pan", "type": "int", "v4l2": ["pan_absolute"]},
            {"id": "tilt_absolute", "label": "Tilt", "type": "int", "v4l2": ["tilt_absolute"]},
            {"id": "resolution", "label": "Resolution", "type": "menu", "software": True, "camera_setting": "resolution"},
            {"id": "orientation", "label": "Software preview orientation", "type": "menu", "software": True, "default": 0,
             "menu": [{"value": 0, "label": "0°"}, {"value": 90, "label": "90°"}, {"value": 180, "label": "180°"}, {"value": 270, "label": "270°"}]},
            {"id": "flip_horizontal", "label": "Horizontal flip (software)", "type": "bool", "software": True, "default": False},
            {"id": "flip_vertical", "label": "Vertical flip (software)", "type": "bool", "software": True, "default": False},
            {"id": "stereo_role", "label": "Stereo role", "type": "menu", "software": True, "default": "unassigned",
             "menu": [{"value": "unassigned", "label": "Unassigned"}, {"value": "left", "label": "Left"}, {"value": "right", "label": "Right"}]},
        ],
    },
]

CONTROL_DEFS = {c["id"]: c for layer in LAYER_DEFINITIONS for c in layer["controls"]}
SOFTWARE_DEFAULTS = {"orientation": 0, "flip_horizontal": False, "flip_vertical": False, "stereo_role": "unassigned"}
HARDWARE_ALIASES = {cid: tuple(d.get("v4l2", [])) for cid, d in CONTROL_DEFS.items() if not d.get("software")}
COPY_CONTROLS = ["exposure_auto", "exposure_absolute", "gain", "iso_sensitivity", "backlight_compensation", "white_balance_auto", "white_balance_temperature", "sharpness"]

_CTRL_LINE_RE = re.compile(r"^\s*([a-z0-9_]+)\s+0x[0-9a-fA-F]+\s+\((int|bool|menu)\)\s*:\s*(.*)$")
_MENU_ITEM_RE = re.compile(r"^\s+(\d+):\s+(.+?)\s*$")
_KV_RE = re.compile(r"([A-Za-z_]+)=([^\s]+)")
_SECTION_RE = re.compile(r"^([A-Z][A-Za-z ]*\bControls)\s*$")
FOCUS_MODE_ALIASES = ("focus_automatic_continuous", "focus_auto")


def _clean_fps(value) -> float | int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    if not number or number < 0:
        return 0
    return int(number) if number.is_integer() else round(number, 2)


def _canonical_format_name(value) -> str:
    text = str(value or "").strip().upper()
    if text in ("MJPG", "MJPEG"):
        return "MJPG"
    return text


def _normalize_modes(raw_modes) -> list[dict]:
    modes: dict[tuple[int, int], dict] = {}
    for item in raw_modes or []:
        if isinstance(item, str):
            resolution = item.strip()
            max_fps = 0
        elif isinstance(item, dict):
            resolution = str(item.get("resolution") or "").strip()
            if not resolution and item.get("width") is not None and item.get("height") is not None:
                resolution = f"{item.get('width')}x{item.get('height')}"
            max_fps = _clean_fps(item.get("max_fps", item.get("fps", 0)))
        else:
            continue
        match = RESOLUTION_RE.match(resolution)
        if not match:
            continue
        width, height = int(match.group(1)), int(match.group(2))
        if width <= 0 or height <= 0:
            continue
        mode = {"resolution": f"{width}x{height}", "width": width, "height": height, "max_fps": max_fps, "fps": max_fps}
        existing = modes.get((width, height))
        if existing is None or max_fps > existing.get("max_fps", 0):
            modes[(width, height)] = mode
    return [modes[key] for key in sorted(modes, key=lambda dims: (dims[0] * dims[1], dims[0], dims[1]))]


def attach_mode_fields(cam: dict, modes: list[dict] | None = None) -> dict:
    normalized = _normalize_modes(modes if modes is not None else (cam.get("modes") or cam.get("supported_modes") or []))
    if not normalized:
        resolution = str(cam.get("resolution") or "").strip()
        if RESOLUTION_RE.match(resolution):
            normalized = _normalize_modes([{"resolution": resolution, "max_fps": cam.get("fps", 0)}])
    result = dict(cam)
    result["modes"] = normalized
    result["supported_modes"] = normalized
    result["supported_resolutions"] = [mode["resolution"] for mode in normalized]
    result["resolutions"] = result["supported_resolutions"]
    return result


def parse_v4l2_formats_output(text: str, active_format: str | None = None) -> list[dict]:
    """Parse `v4l2-ctl --list-formats-ext` into discrete modes sorted ascending.

    Filters to the active capture format (MJPEG/MJPG normalized together) and
    falls back to MJPG then YUYV then the first advertised format. Each mode
    carries the maximum hardware FPS reported across its discrete intervals.
    """
    blocks: list[dict] = []
    current: dict | None = None
    current_size: tuple[int, int] | None = None
    for line in (text or "").splitlines():
        fmt = _FORMAT_BLOCK_RE.match(line)
        if fmt:
            current = {"code": _canonical_format_name(fmt.group(1)), "raw_code": fmt.group(1), "sizes": {}}
            blocks.append(current)
            current_size = None
            continue
        if current is None:
            continue
        size = _SIZE_RE.match(line)
        if size:
            width, height = int(size.group(1)), int(size.group(2))
            if width > 0 and height > 0:
                current_size = (width, height)
                current["sizes"].setdefault(current_size, 0)
            continue
        if current_size is not None:
            fps_match = _FPS_RE.search(line)
            if fps_match:
                fps = _clean_fps(fps_match.group(1))
                if fps > current["sizes"].get(current_size, 0):
                    current["sizes"][current_size] = fps
    if not blocks:
        return []
    selected: dict | None = None
    wanted = _canonical_format_name(active_format)
    if wanted:
        selected = next((block for block in blocks if block["code"] == wanted), None)
    if selected is None:
        for preferred in ("MJPG", "YUYV"):
            selected = next((block for block in blocks if block["code"] == preferred), None)
            if selected is not None:
                break
    if selected is None:
        selected = blocks[0]
    modes = []
    for (width, height), max_fps in sorted(selected["sizes"].items(), key=lambda item: (item[0][0] * item[0][1], item[0][0], item[0][1])):
        modes.append({
            "resolution": f"{width}x{height}",
            "width": width,
            "height": height,
            "max_fps": max_fps,
            "fps": max_fps,
            "format": selected["code"],
        })
    return modes


def parse_v4l2_ctrl_output(text: str) -> dict[str, dict]:
    """Parse `v4l2-ctl --list-ctrls-menus` across all control sections.

    Both `User Controls` and `Camera Controls` (where focus lives on UVC
    cameras) are parsed; section headers only annotate entries and never cause
    later controls to be dropped.
    """
    controls: dict[str, dict] = {}
    current: dict | None = None
    section: str | None = None
    for line in (text or "").splitlines():
        heading = _SECTION_RE.match(line)
        if heading:
            section = heading.group(1).strip()
            current = None
            continue
        match = _CTRL_LINE_RE.match(line)
        if match:
            name, ctype, rest = match.groups()
            pairs = dict(_KV_RE.findall(rest))
            entry: dict = {"name": name, "type": ctype, "section": section}
            for key in ("min", "max", "step", "default", "value"):
                if key in pairs:
                    try:
                        entry[key] = int(pairs[key])
                    except ValueError:
                        entry[key] = pairs[key]
            flags = pairs.get("flags", "")
            if "inactive" in flags:
                entry["inactive"] = True
            entry["raw_flags"] = flags
            current = entry
            controls[name] = entry
            continue
        item = _MENU_ITEM_RE.match(line)
        if item and current is not None and current.get("type") == "menu":
            current.setdefault("menu", []).append({"value": int(item.group(1)), "label": item.group(2).strip()})
    return controls


def _run_v4l2(args: list[str], timeout: float = 3.0) -> tuple[int, str, str]:
    if not DEVICE_RE.match(args[0] if args else ""):
        return 1, "", "invalid device"
    try:
        proc = subprocess.run(["v4l2-ctl", *args], shell=False, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return 1, "", str(exc)


def _run_v4l2_device(device: str, extra_args: list[str], timeout: float = 4.0) -> tuple[int, str, str]:
    if not DEVICE_RE.match(device or ""):
        return 1, "", "invalid device"
    try:
        proc = subprocess.run(
            ["v4l2-ctl", f"--device={device}", *extra_args],
            shell=False, capture_output=True, text=True, timeout=timeout, check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return 1, "", str(exc)


def remote_bridge_request(method: str, path: str, payload: dict | None = None, timeout: float = 3.0) -> dict:
    base = bridge_url()
    if not base:
        raise RuntimeError("V4L2 bridge URL is not configured")
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read(512 * 1024).decode("utf-8"))


def read_device_controls(device: str) -> tuple[dict[str, dict] | None, str | None]:
    """Return (raw_controls, error). Uses local v4l2-ctl when the node is
    present, otherwise an optional allowlisted remote V4L2 bridge."""
    if not device or not DEVICE_RE.match(device):
        return None, "No /dev/video device reported for this camera"
    if os.path.exists(device):
        rc, out, err = _run_v4l2([device, "--list-ctrls-menus"])
        if rc != 0:
            return None, (err or out or "v4l2-ctl failed").strip()[:200]
        return parse_v4l2_ctrl_output(out), None
    if bridge_url():
        try:
            payload = remote_bridge_request("GET", "/api/v4l2/controls?device=" + urllib.parse.quote(device, safe=""))
            return payload.get("controls") or {}, payload.get("error")
        except Exception as exc:
            return None, f"V4L2 bridge error: {exc}"
    return None, "Device node not accessible in this container (no local device or V4L2_BRIDGE_URL)"


def read_device_formats(device: str, active_format: str | None = None) -> tuple[list[dict], str | None]:
    """Return (modes, error) using `v4l2-ctl --device=<dev> --list-formats-ext`."""
    if not device or not DEVICE_RE.match(device):
        return [], "No /dev/video device reported for this camera"
    if os.path.exists(device):
        rc, out, err = _run_v4l2_device(device, ["--list-formats-ext"])
        if rc != 0:
            return [], (err or out or "v4l2-ctl --list-formats-ext failed").strip()[:200]
        modes = parse_v4l2_formats_output(out, active_format)
        return modes, None if modes else "No capture modes reported by device"
    if bridge_url():
        query = urllib.parse.urlencode({"device": device, "format": active_format or ""})
        try:
            payload = remote_bridge_request("GET", "/api/v4l2/formats?" + query, timeout=4.0)
            modes = _normalize_modes(payload.get("modes") or [])
            if not modes and isinstance(payload.get("output"), str):
                modes = parse_v4l2_formats_output(payload.get("output") or "", active_format)
            return modes, payload.get("error")
        except Exception as exc:
            return [], f"V4L2 bridge error: {exc}"
    return [], "Device node not accessible in this container (no local device or V4L2_BRIDGE_URL)"


def camera_modes(cam: dict) -> list[dict]:
    modes = _normalize_modes(cam.get("modes") or cam.get("supported_modes") or [])
    if not modes:
        modes, _error = read_device_formats(str(cam.get("device") or ""), cam.get("format"))
    if not modes:
        resolution = str(cam.get("resolution") or "").strip()
        if RESOLUTION_RE.match(resolution):
            modes = _normalize_modes([{"resolution": resolution, "max_fps": cam.get("fps", 0)}])
    return modes


def resolution_state_file() -> Path:
    return Path(os.environ.get("CAMERA_RESOLUTION_STATE_FILE") or os.environ.get("USTREAMER_RESOLUTION_STATE") or "/tmp/ustreamer-resolutions.json")


def load_resolution_overrides() -> dict[str, str]:
    path = resolution_state_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    table = data.get("resolutions") if isinstance(data.get("resolutions"), dict) else data
    overrides: dict[str, str] = {}
    for key, value in table.items():
        if isinstance(key, str) and isinstance(value, str) and RESOLUTION_RE.match(value.strip()):
            overrides[key] = value.strip()
    return overrides


def save_resolution_overrides(overrides: dict[str, str]) -> None:
    path = resolution_state_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        payload = {"version": 1, "resolutions": dict(sorted(overrides.items()))}
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def _resolution_by_path(cam: dict) -> str:
    by_path = str(cam.get("by_path") or "").strip()
    if by_path and by_path.lower() not in ("none", "fallback", "unknown"):
        return by_path
    return camera_state_key(cam)


def set_camera_resolution(cam: dict, resolution, state: dict | None = None) -> dict:
    state = state if state is not None else load_state()
    modes = camera_modes(cam)
    allowed = {mode["resolution"]: mode for mode in modes}
    desired = str(resolution or "").strip()
    if not RESOLUTION_RE.match(desired) or (allowed and desired not in allowed):
        choices = ", ".join(allowed) if allowed else DEFAULT_RESOLUTION
        raise ValueError(f"Resolution {desired!r} is not supported by this camera ({choices})")
    key = camera_state_key(cam)
    sw = software_state(state, key)
    current = str(sw.get("resolution") or cam.get("resolution") or DEFAULT_RESOLUTION).strip()
    by_path = _resolution_by_path(cam)
    restart = desired != current
    if restart:
        if bridge_url():
            payload = remote_bridge_request("POST", "/api/v4l2/resolution", {
                "by_path": by_path,
                "device": cam.get("device"),
                "slot": cam.get("slot"),
                "format": cam.get("format"),
                "resolution": desired,
            }, timeout=4.0)
            if isinstance(payload, dict) and payload.get("ok") is False:
                raise RuntimeError(payload.get("error") or "Resolution update failed")
        else:
            overrides = load_resolution_overrides()
            overrides[by_path] = desired
            save_resolution_overrides(overrides)
        sw["resolution"] = desired
        save_state(state)
    return {
        "value": desired,
        "by_path": by_path,
        "previous": current,
        "restart": restart,
        "modes": modes,
    }


def resolve_control_alias(raw: dict | None, control_id: str) -> str | None:
    """Return the actual control name reported by the device for an alias id."""
    for candidate in HARDWARE_ALIASES.get(control_id, ()):
        if candidate in (raw or {}):
            return candidate
    return None


def focus_mode_alias(raw: dict | None) -> str | None:
    for candidate in FOCUS_MODE_ALIASES:
        if candidate in (raw or {}):
            return candidate
    return None


def order_focus_updates(values: dict) -> list[tuple[str, object]]:
    """Order focus updates so reverting to auto-focus ends with AF enabled.

    `focus_absolute` is written first (which also disables AF at the driver
    level); any explicit `focus_auto` target is applied afterwards. This keeps
    user changes and baseline reverts deterministic even when the driver marks
    `focus_absolute` inactive while AF is on.
    """
    items = list((values or {}).items())
    absolute = [item for item in items if item[0] == "focus_absolute"]
    auto = [item for item in items if item[0] == "focus_auto"]
    other = [item for item in items if item[0] not in ("focus_absolute", "focus_auto")]
    return absolute + other + auto


def _coerce_control_value(control_id: str, info: dict, value) -> int:
    ctype = info.get("type")
    if ctype == "bool":
        if isinstance(value, bool):
            ival = 1 if value else 0
        elif str(value).lower() in ("0", "1", "true", "false"):
            ival = 1 if str(value).lower() in ("1", "true") else 0
        else:
            raise ValueError("Boolean control expects true/false or 0/1")
    elif ctype == "menu":
        try:
            ival = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Menu control expects an integer value") from exc
        valid = {m["value"] for m in info.get("menu", [])} if info.get("menu") else None
        if valid and ival not in valid:
            raise ValueError(f"Menu value {ival} is not one of {sorted(valid)}")
    else:
        try:
            ival = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Integer control expects an integer value") from exc
        if ("min" in info and ival < info["min"]) or ("max" in info and ival > info["max"]):
            raise ValueError(f"Value {ival} outside range {info.get('min')}..{info.get('max')}")
    return ival


def write_device_control(device: str, control_id: str, value) -> None:
    aliases = HARDWARE_ALIASES.get(control_id)
    if not aliases:
        raise ValueError(f"Unknown or non-hardware control: {control_id}")
    if not DEVICE_RE.match(device or ""):
        raise ValueError("Invalid camera device")
    raw, err = read_device_controls(device)
    if err:
        raise RuntimeError(err)
    alias = resolve_control_alias(raw, control_id)
    if alias is None:
        raise ValueError(f"Control {control_id} is not reported by this sensor")
    info = (raw or {})[alias]
    # `flags=inactive` is informational (e.g. focus_absolute while AF is on)
    # and must not block writes; the driver validates the actual state change.
    ival = _coerce_control_value(control_id, info, value)
    specs: list[str] = []
    if control_id == "focus_absolute":
        af_alias = focus_mode_alias(raw)
        if af_alias:
            specs.append(f"{af_alias}=0")
    specs.append(f"{alias}={ival}")
    if os.path.exists(device):
        # UVC rejects AF-off + focus_absolute in one S_EXT_CTRLS ioctl, so run
        # the same ordered batch as sequential v4l2-ctl writes: AF off first.
        for spec in specs:
            rc, out, err = _run_v4l2([device, f"--set-ctrl={spec}"])
            if rc != 0:
                raise RuntimeError((err or out or "v4l2-ctl --set-ctrl failed").strip()[:200])
        return
    if bridge_url():
        remote_bridge_request("POST", "/api/v4l2/set", {"device": device, "control": alias, "value": ival})
        return
    raise RuntimeError("Device node not accessible in this container")


def load_state() -> dict:
    path = state_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("version", 1)
            data.setdefault("cameras", {})
            data.setdefault("presets", {})
            return data
    except Exception:
        pass
    return {"version": 1, "cameras": {}, "presets": {}}


def save_state(state: dict) -> None:
    path = state_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def software_state(state: dict, key: str) -> dict:
    cam_state = state.setdefault("cameras", {}).setdefault(key, {})
    sw = cam_state.setdefault("software", {})
    for k, v in SOFTWARE_DEFAULTS.items():
        sw.setdefault(k, v)
    return sw


def _control_view(defn: dict, raw: dict | None, key: str, state: dict, access_error: str | None, cam: dict | None = None, camera_count: int = 1) -> dict:
    base = {
        "id": defn["id"], "label": defn["label"], "type": defn.get("type", "int"),
        "software": bool(defn.get("software")), "supported": False,
        "writable": False, "reason": None, "reported": False,
        "min": defn.get("min"), "max": defn.get("max"), "step": defn.get("step"),
        "default": defn.get("default"), "value": None, "menu": defn.get("menu"),
        "unit": defn.get("unit"),
    }
    if defn.get("camera_setting") == "resolution":
        cam = cam or {}
        modes = camera_modes(cam)
        sw = software_state(state, key)
        current = str(sw.get("resolution") or cam.get("resolution") or DEFAULT_RESOLUTION)
        menu = []
        for mode in modes:
            fps = mode.get("max_fps") or mode.get("fps") or 0
            label = f"{mode['resolution']} ({fps} fps max)" if fps else mode["resolution"]
            menu.append({"value": mode["resolution"], "label": label, "max_fps": fps})
        if modes and current not in {m["value"] for m in menu}:
            # Keep the live resolution selectable while the launcher applies a restart.
            if RESOLUTION_RE.match(current):
                menu.insert(0, {"value": current, "label": current, "max_fps": 0})
        hint = None
        if camera_count >= 3:
            hint = (
                "USB 2.0 shared bandwidth: with 3–4 cameras streaming, prefer 1280x720 for all four, "
                "or 1920x1080 on the stereo pair (cam0/cam1) while keeping secondary cameras at 640x480."
            )
        base.update({
            "supported": bool(menu),
            "writable": bool(menu),
            "reported": bool(menu),
            "software": True,
            "value": current,
            "default": DEFAULT_RESOLUTION,
            "menu": menu,
            "modes": modes,
            "hint": hint,
            "reason": None if menu else (access_error or "No capture modes reported by camera"),
        })
        return base
    if defn.get("software"):
        sw = software_state(state, key)
        value = sw.get(defn["id"], defn.get("default"))
        base.update({"supported": True, "writable": True, "reported": True, "value": value})
        if defn["id"] == "orientation":
            base.update({"min": 0, "max": 270, "step": 90, "default": 0})
        elif defn["type"] == "bool":
            base.update({"default": False, "value": bool(value)})
        elif defn["id"] == "stereo_role":
            base.update({"default": "unassigned"})
        return base
    if raw is None:
        base["reason"] = access_error or "Not reported by sensor"
        return base
    alias = None
    for candidate in defn.get("v4l2", []):
        if candidate in raw:
            alias = candidate
            break
    if alias is None:
        base["reason"] = "Not reported by sensor"
        return base
    info = raw[alias]
    ctype = info.get("type", defn.get("type", "int"))
    menu = info.get("menu") or defn.get("menu")
    base.update({
        "reported": True, "v4l2_name": alias, "type": ctype,
        "min": info.get("min"), "max": info.get("max"), "step": info.get("step"),
        "default": info.get("default"), "value": info.get("value"),
        "menu": menu, "inactive": bool(info.get("inactive")),
    })
    # `flags=inactive` is not a capability error: V4L2 marks focus_absolute
    # inactive whenever auto-focus is enabled, but it remains editable and
    # writes auto-disable auto-focus first.
    base.update({"supported": True, "writable": True, "reason": None})
    if ctype == "bool" and base["value"] is not None:
        base["value"] = bool(base["value"])
        base["default"] = bool(base["default"]) if base["default"] is not None else None
    return base


def camera_controls(cam: dict, state: dict | None = None, camera_count: int = 1) -> dict:
    state = state if state is not None else load_state()
    key = camera_state_key(cam)
    device = str(cam.get("device") or "")
    raw, access_error = read_device_controls(device)
    layers = []
    for layer in LAYER_DEFINITIONS:
        controls = [_control_view(d, raw, key, state, access_error, cam=cam, camera_count=camera_count) for d in layer["controls"]]
        layers.append({"id": layer["id"], "key": layer["key"], "name": layer["name"], "controls": controls})
    modes = camera_modes(cam)
    decorated = decorate_camera_alias(cam, load_alias_table(state))
    return {
        "modes": modes,
        "supported_modes": modes,
        "supported_resolutions": [mode["resolution"] for mode in modes],
        "resolutions": [mode["resolution"] for mode in modes],
        "alias_key": decorated.get("alias_key"),
        "display_name": decorated.get("display_name", ""),
        "effective_name": decorated.get("effective_name"),
        "key": key, "slot": cam.get("slot"), "label": cam.get("label"),
        "model": cam.get("model") or "USB V4L2 Camera",
        "by_path": cam.get("by_path"), "usb_port": cam.get("usb_port"),
        "id_path": cam.get("id_path"), "device": device,
        "accessible": raw is not None, "access_error": access_error,
        "hardware_control_count": sum(1 for l in layers for c in l["controls"] if c["reported"]),
        "layers": layers,
    }


def calibration_export() -> dict:
    state = load_state()
    cameras = []
    inventory = inventory_cameras()
    aliases = load_alias_table(state)
    for cam in inventory:
        enriched = decorate_camera_alias(enrich_camera(cam), aliases)
        ctrl = camera_controls(enriched, state, camera_count=len(inventory))
        key = camera_state_key(enriched)
        sw = software_state(state, key)
        cameras.append({
            **{k: enriched.get(k) for k in ("slot", "label", "model", "by_path", "usb_port", "id_path", "device", "format", "encoder", "fps", "resolution", "stream_url", "ui_url")},
            "modes": enriched.get("modes") or [],
            "supported_modes": enriched.get("supported_modes") or [],
            "supported_resolutions": enriched.get("supported_resolutions") or [],
            "resolutions": enriched.get("resolutions") or [],
            "alias_key": enriched.get("alias_key") or camera_alias_key(enriched),
            "display_name": enriched.get("display_name", ""),
            "effective_name": enriched.get("effective_name") or enriched.get("label") or f"cam{_cam_slot(enriched)}",
            "key": key, "software": dict(sw),
            "accessible": ctrl["accessible"], "access_error": ctrl["access_error"],
            "hardware_control_count": ctrl["hardware_control_count"],
            "controls": ctrl["layers"],
            "presets": state.get("presets", {}).get(key, {}),
        })
    return {
        "version": 1, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_host": backend_host(), "cameras": cameras,
        "aliases": load_alias_table(state),
        "presets": state.get("presets", {}),
        "stereo": _stereo_roles(cameras),
    }


def _stereo_roles(cameras: list[dict]) -> dict:
    left = right = None
    for cam in cameras:
        role = (cam.get("software") or {}).get("stereo_role")
        if role == "left" and left is None:
            left = cam.get("label")
        elif role == "right" and right is None:
            right = cam.get("label")
    return {"left": left or "cam0", "right": right or "cam1"}


def _resolve_camera_ref(ref) -> tuple[dict | None, str | None]:
    cam = camera_by_ref(ref)
    if cam is None:
        return None, f"Unknown camera: {ref}"
    return enrich_camera(cam), None


def _sync_alias_to_bridge(payload: dict) -> None:
    if not bridge_url():
        return
    try:
        remote_bridge_request("POST", "/api/cameras/aliases", payload, timeout=3.0)
    except Exception:
        pass


def rename_camera(ref, name, state: dict | None = None) -> dict:
    cam, err = _resolve_camera_ref(ref)
    if err:
        raise ValueError(err)
    state = state if state is not None else load_state()
    key = camera_alias_key(cam)
    clean = set_alias_entry(state, key, name)
    save_state(state)
    _sync_alias_to_bridge({"action": "rename", "by_path": key, "name": clean})
    entry = alias_entry(cam, state)
    return {
        "key": key,
        "display_name": clean,
        "effective_name": entry["effective_name"],
        "camera": entry,
        "aliases": load_alias_table(state),
    }


def swap_camera_aliases(source_ref, target_ref, swap_roles: bool = True, state: dict | None = None) -> dict:
    src, err = _resolve_camera_ref(source_ref)
    if err:
        raise ValueError(err)
    dst, err = _resolve_camera_ref(target_ref)
    if err:
        raise ValueError(err)
    key_src = camera_alias_key(src)
    key_dst = camera_alias_key(dst)
    if key_src == key_dst:
        raise ValueError("Choose two different cameras to swap names.")
    state = state if state is not None else load_state()
    aliases = load_alias_table(state)
    src_name = aliases.get(key_src, "")
    dst_name = aliases.get(key_dst, "")
    set_alias_entry(state, key_src, dst_name)
    set_alias_entry(state, key_dst, src_name)
    if swap_roles:
        sw_src = software_state(state, key_src)
        sw_dst = software_state(state, key_dst)
        role_src = sw_src.get("stereo_role", "unassigned")
        role_dst = sw_dst.get("stereo_role", "unassigned")
        sw_src["stereo_role"] = role_dst
        sw_dst["stereo_role"] = role_src
    save_state(state)
    _sync_alias_to_bridge({"action": "swap", "from_by_path": key_src, "to_by_path": key_dst})
    src_entry = alias_entry(src, state)
    dst_entry = alias_entry(dst, state)
    return {
        "source": src_entry,
        "target": dst_entry,
        "from": src_entry,
        "to": dst_entry,
        "updated": [src_entry, dst_entry],
        "aliases": load_alias_table(state),
    }


def _preset_key(name: str) -> str:
    name = str(name or "").strip()
    if not PRESET_NAME_RE.match(name):
        raise ValueError("Preset name must be 1-64 characters (letters, digits, space, . _ -)")
    return name


def _current_hardware_values(cam: dict, state: dict) -> dict:
    ctrl = camera_controls(cam, state)
    values = {}
    for layer in ctrl["layers"]:
        for c in layer["controls"]:
            if not c["software"] and c.get("reported") and c.get("value") is not None:
                values[c["id"]] = c["value"]
    return values


def save_preset(ref, name: str) -> dict:
    cam, err = _resolve_camera_ref(ref)
    if err:
        raise ValueError(err)
    name = _preset_key(name)
    state = load_state()
    key = camera_state_key(cam)
    values = _current_hardware_values(cam, state)
    sw = dict(software_state(state, key))
    record = {"name": name, "camera": key, "values": values, "software": sw, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    state.setdefault("presets", {}).setdefault(key, {})[name] = record
    save_state(state)
    return record


def delete_preset(ref, name: str) -> dict:
    cam, err = _resolve_camera_ref(ref)
    if err:
        raise ValueError(err)
    name = _preset_key(name)
    state = load_state()
    key = camera_state_key(cam)
    removed = state.setdefault("presets", {}).setdefault(key, {}).pop(name, None)
    save_state(state)
    return {"deleted": removed is not None, "camera": key, "name": name}


def apply_values_to_camera(cam: dict, state: dict, values: dict) -> dict:
    applied, skipped = [], []
    ctrl = camera_controls(cam, state)
    defs = {c["id"]: c for layer in ctrl["layers"] for c in layer["controls"]}
    for cid, value in order_focus_updates(values):
        view = defs.get(cid)
        if view is None:
            skipped.append({"control": cid, "reason": "unknown control"})
            continue
        if cid == "resolution":
            try:
                set_camera_resolution(cam, value, state)
                applied.append(cid)
            except Exception as exc:
                skipped.append({"control": cid, "reason": str(exc)})
            continue
        if view.get("software"):
            sw = software_state(state, camera_state_key(cam))
            sw[cid] = _coerce_software_value(cid, value)
            applied.append(cid)
            continue
        if not view.get("writable"):
            skipped.append({"control": cid, "reason": view.get("reason") or "not writable"})
            continue
        try:
            write_device_control(str(cam.get("device") or ""), cid, value)
            applied.append(cid)
        except Exception as exc:
            skipped.append({"control": cid, "reason": str(exc)})
    return {"applied": applied, "skipped": skipped}


def _coerce_software_value(cid: str, value):
    defn = CONTROL_DEFS[cid]
    if defn["type"] == "bool":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("1", "true", "on", "yes"):
            return True
        if str(value).lower() in ("0", "false", "off", "no"):
            return False
        raise ValueError("Boolean value expected")
    if defn["type"] == "menu":
        valid = [m["value"] for m in defn.get("menu", [])]
        for candidate in valid:
            if str(candidate) == str(value):
                return candidate
        raise ValueError(f"Value must be one of {valid}")
    return int(value)


def load_preset(ref, name: str) -> dict:
    cam, err = _resolve_camera_ref(ref)
    if err:
        raise ValueError(err)
    name = _preset_key(name)
    state = load_state()
    key = camera_state_key(cam)
    preset = state.get("presets", {}).get(key, {}).get(name)
    if preset is None:
        raise KeyError(f"Preset {name!r} not found for {key}")
    values = dict(preset.get("values") or {})
    for sid, sval in (preset.get("software") or {}).items():
        if sid in CONTROL_DEFS and CONTROL_DEFS[sid].get("software"):
            values[sid] = sval
    result = apply_values_to_camera(cam, state, values)
    save_state(state)
    return {"preset": preset, **result, "controls": camera_controls(cam, state)}


def copy_camera_settings(source_ref, target_ref) -> dict:
    src, err = _resolve_camera_ref(source_ref)
    if err:
        raise ValueError(err)
    dst, err = _resolve_camera_ref(target_ref)
    if err:
        raise ValueError(err)
    if camera_state_key(src) == camera_state_key(dst):
        raise ValueError("Source and target cameras must differ")
    state = load_state()
    src_ctrl = camera_controls(src, state)
    src_views = {c["id"]: c for layer in src_ctrl["layers"] for c in layer["controls"]}
    dst_ctrl = camera_controls(dst, state)
    dst_views = {c["id"]: c for layer in dst_ctrl["layers"] for c in layer["controls"]}
    applied, skipped = [], []
    for cid in COPY_CONTROLS:
        sv = src_views.get(cid)
        dv = dst_views.get(cid)
        if sv is None or dv is None or not sv.get("supported") or sv.get("value") is None:
            skipped.append({"control": cid, "reason": "not supported on source"})
            continue
        if not dv.get("writable"):
            skipped.append({"control": cid, "reason": dv.get("reason") or "not writable on target"})
            continue
        try:
            write_device_control(str(dst.get("device") or ""), cid, sv["value"])
            applied.append({"control": cid, "value": sv["value"]})
        except Exception as exc:
            skipped.append({"control": cid, "reason": str(exc)})
    return {"from": camera_state_key(src), "to": camera_state_key(dst), "applied": applied, "skipped": skipped, "target_controls": camera_controls(dst, state)}


def _stereo_matching_pair() -> tuple[str | None, str | None]:
    cams = inventory_cameras()
    if len(cams) >= 2:
        ordered = sorted(cams, key=lambda c: int(c.get("slot", 0)))
        return str(ordered[0].get("slot", 0)), str(ordered[1].get("slot", 1))
    return (str(cams[0].get("slot", 0)), str(cams[1].get("slot", 1))) if len(cams) >= 2 else (None, None)


def reset_camera_hardware(ref) -> dict:
    cam, err = _resolve_camera_ref(ref)
    if err:
        raise ValueError(err)
    state = load_state()
    ctrl = camera_controls(cam, state)
    applied, skipped = [], []
    for layer in ctrl["layers"]:
        for c in layer["controls"]:
            if c.get("software"):
                continue
            if not c.get("writable") or c.get("default") is None:
                if c.get("reported"):
                    skipped.append({"control": c["id"], "reason": c.get("reason") or "no default"})
                continue
            try:
                write_device_control(str(cam.get("device") or ""), c["id"], c["default"])
                applied.append({"control": c["id"], "value": c["default"]})
            except Exception as exc:
                skipped.append({"control": c["id"], "reason": str(exc)})
    key = camera_state_key(cam)
    sw = software_state(state, key)
    sw.update(dict(SOFTWARE_DEFAULTS))
    save_state(state)
    return {"camera": key, "applied": applied, "skipped": skipped, "controls": camera_controls(cam, state)}


# ---------------------------------------------------------------------------
# HTML / CSS / JS UI
# ---------------------------------------------------------------------------

def _esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def _badge(cam: dict) -> str:
    return " · ".join(_esc(x) for x in (cam.get("format") or "?", f"{cam.get('fps', '?')} fps", cam.get("encoder") or "?", cam.get("resolution") or "?"))


def _cam_slot(cam: dict, default: int = 0) -> int:
    try:
        return int(cam.get("slot", default))
    except (TypeError, ValueError):
        return default


def card_structural_key(cam: dict) -> str:
    return "|".join([
        str(_cam_slot(cam)),
        str(cam.get("by_path") or ""),
        str(cam.get("device") or ""),
        str(cam.get("port") or ""),
    ])


def inventory_structural_key(cameras: list[dict]) -> str:
    return ";;".join(card_structural_key(cam) for cam in cameras)


def render_card(cam: dict) -> str:
    slot = _cam_slot(cam)
    technical = _esc(cam.get("label") or f"cam{slot}")
    effective = _esc(cam.get("effective_name") or cam.get("display_name") or cam.get("label") or f"cam{slot}")
    model = _esc(cam.get("model") or "USB V4L2 Camera")
    stream_url = _esc(cam.get("stream_url") or f"/cam{slot}/stream")
    snapshot_url = _esc(f"/cam{slot}/snapshot")
    ui_url = _esc(cam.get("ui_url") or f"/cam{slot}/")
    by_path = _esc(cam.get("by_path") or "none")
    usb_port = _esc(cam.get("usb_port") or "none")
    id_path = _esc(cam.get("id_path") or "none")
    device = _esc(cam.get("device") or "none")
    port = _esc(cam.get("port") or "")
    key = _esc(card_structural_key(cam))
    return f'''<article class="cam-card" data-slot="{slot}" data-label="{technical}" data-card-key="{key}">
  <header class="cam-head">
    <div class="cam-title"><span class="live-dot" data-live-dot title="stream status"></span><span class="cam-label" data-label-slot="{slot}">{effective}</span><span class="badge subtle" data-slot-badge-slot="{slot}">{technical}</span><span class="badge subtle" data-usb-badge-slot="{slot}">USB {usb_port}</span><span class="model" data-model-slot="{slot}">{model}</span></div>
    <span class="badge fmt" data-badge-slot="{slot}">{_badge(cam)}</span>
  </header>
  <div class="stream-wrap">
    <img class="cam-stream" src="{stream_url}" alt="{effective} live MJPEG stream" loading="eager" data-slot="{slot}">
    <div class="overlay" aria-hidden="true"><span class="ov-thirds"></span><span class="ov-cross"></span><span class="ov-horizon"></span></div>
    <div class="stream-hud"><span>LIVE</span><span class="actual-fps" data-fps-slot="{slot}">— fps</span><span class="state-text" data-state-slot="{slot}"></span></div>
  </div>
  <div class="cam-meta">
    <div><span class="k">USB</span> <span class="chip" data-usb-slot="{slot}" title="USB bus / port">{usb_port}</span> <span class="k">by-path</span> <span class="chip path" data-bypath-slot="{slot}" title="{by_path}">{by_path}</span></div>
    <div><span class="k">device</span> <code data-device-slot="{slot}">{device}</code> · <span class="k">port</span> <code data-port-slot="{slot}">{port}</code> · <span class="k">ID_PATH</span> <code data-idpath-slot="{slot}">{id_path}</code></div>
  </div>
  <footer class="cam-actions">
    <a class="btn" data-snapshot-slot="{slot}" href="{snapshot_url}" target="_blank" rel="noopener" download="{technical}.jpg">Snapshot</a>
    <button class="btn" type="button" data-fullscreen="{slot}">Fullscreen</button>
    <button class="btn" type="button" data-rename="{slot}">Rename</button>
    <button class="btn" type="button" data-retry="{slot}">Retry stream</button>
    <button class="btn primary" type="button" data-settings="{slot}">Settings & calibration</button>
    <a class="btn" data-ui-slot="{slot}" href="{ui_url}" target="_blank" rel="noopener">µStreamer UI</a>
  </footer>
</article>'''


def render_stereo_panel(cam: dict | None, slot: int, side: str) -> str:
    missing_key = f"stereo|{slot}|{side}|missing"
    if cam is None:
        return f'''<article class="stereo-panel missing" data-slot="{slot}" data-side="{side}" data-card-key="{_esc(missing_key)}"><header class="stereo-head"><span class="cam-label" data-stereo-label-slot="{slot}">cam{slot}</span><span class="badge" data-stereo-badge-slot="{slot}">{side} · not attached</span></header><div class="stereo-empty">No camera attached in slot cam{slot}.</div></article>'''
    technical = _esc(cam.get("label") or f"cam{slot}")
    effective = _esc(cam.get("effective_name") or cam.get("display_name") or cam.get("label") or f"cam{slot}")
    model = _esc(cam.get("model") or "USB V4L2 Camera")
    stream_url = _esc(cam.get("stream_url") or f"/cam{slot}/stream")
    ui_url = _esc(cam.get("ui_url") or f"/cam{slot}/")
    by_path = _esc(cam.get("by_path") or "none")
    usb_port = _esc(cam.get("usb_port") or "none")
    key = _esc(f"stereo|{slot}|{side}|{card_structural_key(cam)}")
    return f'''<article class="stereo-panel" data-slot="{slot}" data-side="{side}" data-card-key="{key}">
  <header class="stereo-head"><div class="cam-title"><span class="live-dot"></span><span class="cam-label" data-stereo-label-slot="{slot}">{effective}</span><span class="badge subtle" data-stereo-slot-badge-slot="{slot}">{technical}</span><span class="model" data-stereo-model-slot="{slot}">{model}</span></div><span class="badge" data-stereo-badge-slot="{slot}">{side} · {_badge(cam)}</span></header>
  <div class="stream-wrap stereo-wrap"><img class="stereo-stream" data-stream="{stream_url}" alt="{effective} live stereo stream" loading="lazy"><div class="overlay" aria-hidden="true"><span class="ov-thirds"></span><span class="ov-cross"></span><span class="ov-horizon"></span></div></div>
  <div class="cam-meta"><div><span class="k">USB</span> <span class="chip" data-stereo-usb-slot="{slot}">{usb_port}</span> <span class="k">by-path</span> <span class="chip path" data-stereo-bypath-slot="{slot}">{by_path}</span></div></div>
  <footer class="cam-actions"><a class="btn" data-stereo-ui-slot="{slot}" href="{ui_url}" target="_blank" rel="noopener">µStreamer UI</a></footer>
</article>'''


PAGE_TEMPLATE = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HIL Studio — Multi-Camera Console</title>
<style>
  :root { color-scheme:dark; --bg:#090c11; --panel:#11161e; --panel2:#151c26; --border:#26303d; --text:#e8eef7; --muted:#8b98aa; --accent:#4da3ff; --green:#47e08b; --amber:#ffbf47; --red:#ff5d6c; --violet:#a997ff; }
  * { box-sizing:border-box; }
  html,body { margin:0; padding:0; max-width:100%; overflow-x:hidden; }
  body { background:radial-gradient(1200px 600px at 75% -10%, #142133 0%, transparent 55%), var(--bg); color:var(--text); font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-size:14px; }
  a { color:var(--accent); text-decoration:none; }
  code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.76rem; }
  .topbar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:14px 20px; border-bottom:1px solid var(--border); background:rgba(10,14,20,.97); position:sticky; top:0; z-index:30; }
  .brand { display:flex; align-items:center; gap:12px; min-width:0; }
  .brand-mark { width:38px; height:38px; border-radius:10px; background:linear-gradient(135deg,#1b5fa8,#7c4dff); display:grid; place-items:center; font-weight:800; letter-spacing:-.04em; box-shadow:0 0 0 1px #3a4d66 inset; }
  .brand h1 { margin:0; font-size:1.08rem; letter-spacing:.02em; }
  .brand .sub { color:var(--muted); font-size:.76rem; margin-top:2px; }
  .top-right { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .pill { border:1px solid var(--border); background:var(--panel); padding:5px 10px; border-radius:999px; font-size:.76rem; color:var(--muted); white-space:nowrap; }
  .pill strong { color:var(--text); font-weight:600; }
  .live-pill { display:inline-flex; align-items:center; gap:6px; }
  .live-dot { width:9px; height:9px; border-radius:50%; background:var(--muted); display:inline-block; flex:0 0 auto; }
  .live-dot.online { background:var(--green); box-shadow:0 0 0 3px rgba(71,224,139,.16); }
  .live-dot.offline { background:var(--red); box-shadow:0 0 0 3px rgba(255,93,108,.14); }
  select, input[type="text"], button, .btn { font:inherit; }
  select { background:#0f141c; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 8px; }
  .btn { display:inline-flex; align-items:center; justify-content:center; gap:5px; padding:7px 10px; border-radius:8px; border:1px solid var(--border); background:#141b25; color:var(--text); cursor:pointer; font-size:.78rem; line-height:1.1; white-space:nowrap; }
  .btn:hover { border-color:#3c5573; background:#182230; }
  .btn.primary { background:#173d66; border-color:#2f6ba3; color:#dcefff; }
  .btn.danger { background:#3a1a22; border-color:#6d2d3a; color:#ffd3da; }
  .btn:disabled { opacity:.42; cursor:not-allowed; }
  main { padding:16px 20px 28px; max-width:1920px; margin:0 auto; width:100%; }
  .status-row { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px; }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .mode-tab { border:1px solid var(--border); background:var(--panel); color:var(--muted); border-radius:999px; padding:6px 12px; cursor:pointer; font-size:.78rem; }
  .mode-tab.active { background:#173d66; border-color:#2f6ba3; color:#e4f2ff; }
  .overlay-select { display:inline-flex; align-items:center; gap:6px; color:var(--muted); font-size:.78rem; }
  .grid { display:grid; gap:14px; grid-template-columns:repeat(auto-fit, minmax(340px, 1fr)); align-items:start; }
  .stereo-grid { display:grid; gap:14px; grid-template-columns:repeat(2, minmax(0, 1fr)); align-items:start; }
  @media (max-width:820px) { .stereo-grid { grid-template-columns:1fr; } }
  .cam-card, .stereo-panel { background:linear-gradient(180deg,var(--panel2),var(--panel)); border:1px solid var(--border); border-radius:12px; overflow:hidden; display:flex; flex-direction:column; box-shadow:0 12px 30px rgba(0,0,0,.22); min-width:0; }
  .cam-head, .stereo-head { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:10px 12px; border-bottom:1px solid var(--border); flex-wrap:wrap; }
  .cam-title { display:flex; align-items:center; gap:8px; min-width:0; flex-wrap:wrap; }
  .cam-label { font-weight:700; letter-spacing:.02em; color:#fff; }
  .model { color:#b8d8fa; font-size:.78rem; }
  .badge { background:#142334; color:#bfdcff; border:1px solid #2a4562; border-radius:999px; padding:3px 8px; font-size:.72rem; white-space:nowrap; }
  .badge.subtle { background:#0e141d; color:var(--muted); border-color:#253244; font-size:.68rem; padding:2px 7px; }
  .stream-wrap { position:relative; background:#000; aspect-ratio:4/3; display:flex; align-items:center; justify-content:center; overflow:hidden; }
  .stream-wrap img { width:100%; height:100%; object-fit:contain; display:block; transform:translateZ(0); }
  .stream-hud { position:absolute; left:8px; right:8px; bottom:8px; display:flex; align-items:center; justify-content:space-between; gap:8px; pointer-events:none; }
  .stream-hud span { background:rgba(7,10,14,.72); border:1px solid rgba(255,255,255,.12); color:#dce8f6; border-radius:6px; padding:3px 7px; font-size:.7rem; font-family:ui-monospace,monospace; }
  .overlay { position:absolute; inset:0; pointer-events:none; display:none; }
  .overlay .ov-thirds, .overlay .ov-cross, .overlay .ov-horizon { position:absolute; inset:0; display:none; }
  .overlay .ov-thirds { background:linear-gradient(to right, transparent calc(33.333% - .5px), rgba(255,255,255,.45) 33.333%, transparent calc(33.333% + .5px), transparent calc(66.666% - .5px), rgba(255,255,255,.45) 66.666%, transparent calc(66.666% + .5px)), linear-gradient(to bottom, transparent calc(33.333% - .5px), rgba(255,255,255,.45) 33.333%, transparent calc(33.333% + .5px), transparent calc(66.666% - .5px), rgba(255,255,255,.45) 66.666%, transparent calc(66.666% + .5px)); }
  .overlay .ov-cross { background:linear-gradient(to right, transparent calc(50% - .75px), rgba(71,224,139,.85) 50%, transparent calc(50% + .75px)), linear-gradient(to bottom, transparent calc(50% - .75px), rgba(71,224,139,.85) 50%, transparent calc(50% + .75px)); background-size:100% 100%; }
  .overlay .ov-cross::after { content:""; position:absolute; left:50%; top:50%; width:46px; height:46px; transform:translate(-50%,-50%); border:1px solid rgba(71,224,139,.7); border-radius:50%; }
  .overlay .ov-horizon { background:repeating-linear-gradient(to bottom, transparent 0, transparent calc(10% - 1px), rgba(77,163,255,.38) 10%); }
  body[data-overlay="thirds"] .overlay, body[data-overlay="all"] .overlay { display:block; }
  body[data-overlay="thirds"] .ov-thirds, body[data-overlay="all"] .ov-thirds { display:block; }
  body[data-overlay="cross"] .overlay, body[data-overlay="all"] .overlay { display:block; }
  body[data-overlay="cross"] .ov-cross, body[data-overlay="all"] .ov-cross { display:block; }
  body[data-overlay="horizon"] .overlay, body[data-overlay="all"] .overlay { display:block; }
  body[data-overlay="horizon"] .ov-horizon, body[data-overlay="all"] .ov-horizon { display:block; }
  .cam-meta { padding:9px 12px; display:flex; flex-direction:column; gap:5px; color:var(--muted); font-size:.74rem; overflow-wrap:anywhere; }
  .k { color:#718096; text-transform:uppercase; letter-spacing:.05em; font-size:.66rem; }
  .chip { background:#0e141d; border:1px solid #253244; border-radius:5px; padding:1px 5px; color:#cdd9e8; font-family:ui-monospace,monospace; font-size:.7rem; }
  .chip.path { display:inline-block; max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; vertical-align:bottom; }
  .cam-actions { display:flex; gap:6px; flex-wrap:wrap; padding:9px 12px; border-top:1px solid var(--border); }
  .empty, .stereo-empty { color:var(--muted); padding:24px; border:1px dashed var(--border); border-radius:12px; }
  .drawer-backdrop { position:fixed; inset:0; background:rgba(3,6,10,.78); z-index:60; display:none; }
  .drawer-backdrop.open { display:block; }
  .drawer { position:fixed; top:0; right:0; bottom:0; width:min(560px, 100vw); background:#0d1219; border-left:1px solid var(--border); z-index:61; display:flex; flex-direction:column; transform:translateX(105%); transition:transform .18s ease; box-shadow:-24px 0 60px rgba(0,0,0,.45); }
  .drawer.open { transform:translateX(0); }
  .drawer-head { padding:14px 16px; border-bottom:1px solid var(--border); display:flex; align-items:flex-start; justify-content:space-between; gap:12px; }
  .drawer-title-row { display:flex; align-items:center; flex-wrap:wrap; gap:7px; }
  .drawer-head h2 { margin:0; font-size:1rem; }
  .drawer-head .sub { color:var(--muted); font-size:.74rem; margin-top:4px; overflow-wrap:anywhere; }
  .drawer-name-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-top:10px; padding-top:10px; border-top:1px solid var(--border); }
  .drawer-name-row label { color:var(--muted); font-size:.72rem; }
  .drawer-name-row input[type="text"], .drawer-name-row select { background:#0f141c; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 8px; font-size:.78rem; }
  .drawer-name-row input[type="text"] { flex:1 1 190px; min-width:140px; }
  .drawer-name-row select { max-width:170px; }
  .drawer-toolbar { display:flex; align-items:center; flex-wrap:wrap; gap:8px; padding:10px 16px; border-bottom:1px solid var(--border); background:var(--panel); }
  .drawer-status { flex:1; min-width:120px; margin:0; color:var(--muted); font-size:.74rem; }
  .drawer-status.dirty { color:var(--amber); }
  .drawer-status.saved { color:var(--green); }
  .drawer-status.error { color:#ff9ca7; }
  .control-row.dirty { border-color:#6b5425; }
  .drawer-body { flex:1; overflow-y:auto; padding:0 16px 20px; }
  .drawer-preview { position:sticky; top:0; z-index:4; margin:0 -16px 10px; padding:10px 16px 12px; background:#0d1219; border-bottom:1px solid var(--border); }
  .drawer-preview-frame { position:relative; width:min(100%, 360px); aspect-ratio:4/3; margin:0 auto; overflow:hidden; border:1px solid var(--border); border-radius:10px; background:#000; display:flex; align-items:center; justify-content:center; }
  .drawer-preview-stream { display:block; width:100%; height:100%; object-fit:contain; transform:translateZ(0); }
  .drawer-preview-stream[hidden] { display:none; }
  .drawer-preview-badge, .drawer-preview-compare { position:absolute; top:8px; padding:3px 8px; border:1px solid rgba(255,255,255,.16); border-radius:999px; background:rgba(7,10,14,.78); color:#dce8f6; font-size:.68rem; font-family:ui-monospace,monospace; pointer-events:none; }
  .drawer-preview-badge { left:8px; max-width:70%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .drawer-preview-compare { right:8px; border-color:#7a5a20; color:var(--amber); }
  .drawer-preview-compare[hidden] { display:none; }
  .drawer-preview-crosshair { display:none; position:absolute; inset:0; pointer-events:none; background:linear-gradient(to right, transparent calc(50% - .5px), rgba(71,224,139,.85) 50%, transparent calc(50% + .5px)), linear-gradient(to bottom, transparent calc(50% - .5px), rgba(71,224,139,.85) 50%, transparent calc(50% + .5px)); }
  .drawer-preview-frame.crosshair-on .drawer-preview-crosshair { display:block; }
  .drawer-preview-controls { display:flex; flex-wrap:wrap; align-items:center; justify-content:center; gap:8px; margin-top:8px; }
  .drawer-preview-controls .btn.active { border-color:var(--amber); color:var(--amber); }
  .drawer-preview-controls select { max-width:170px; }
  .layer-tabs { display:flex; gap:6px; flex-wrap:wrap; margin-top:8px; margin-bottom:12px; }
  .layer-tab { border:1px solid var(--border); background:var(--panel); color:var(--muted); border-radius:8px; padding:6px 9px; cursor:pointer; font-size:.74rem; }
  .layer-tab.active { background:#173d66; border-color:#2f6ba3; color:#e6f3ff; }
  .control-row { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; margin-bottom:8px; }
  .control-row.unsupported { opacity:.68; border-style:dashed; }
  .control-top { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px; }
  .control-name { font-weight:600; font-size:.82rem; }
  .control-value { color:var(--accent); font-family:ui-monospace,monospace; font-size:.76rem; }
  .control-badge { font-size:.66rem; border:1px solid #4a3b22; color:#ffd58a; background:#2b2110; border-radius:999px; padding:2px 7px; white-space:nowrap; }
  .control-badge.ok { border-color:#234b39; color:#9df0c2; background:#10251c; }
  .control-row input[type="range"] { width:100%; accent-color:var(--accent); }
  .control-row input[type="checkbox"] { width:18px; height:18px; accent-color:var(--accent); }
  .control-row select { width:100%; }
  .control-reason { color:var(--muted); font-size:.7rem; margin-top:4px; }
  .control-hint { color:var(--amber); line-height:1.4; }
  .profile-box { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:10px; }
  .profile-box h3 { margin:0 0 8px; font-size:.86rem; }
  .profile-row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .profile-row input[type="text"] { flex:1; min-width:140px; background:#0f141c; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 8px; }
  .profile-list { display:flex; flex-direction:column; gap:6px; margin-top:8px; }
  .profile-item { display:flex; align-items:center; justify-content:space-between; gap:6px; background:#0f141c; border:1px solid var(--border); border-radius:8px; padding:6px 8px; font-size:.76rem; }
  .status-note { color:var(--muted); font-size:.74rem; margin-top:8px; white-space:pre-wrap; }
  .status-note.error { color:#ff9ca7; }
  .status-note.ok { color:#9df0c2; }
  .hidden { display:none !important; }
  @media (max-width:1280px) { .grid { grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); } }
</style>
</head>
<body data-overlay="off">
<header class="topbar">
  <div class="brand">
    <div class="brand-mark">HIL</div>
    <div><h1>HIL Studio <span style="color:var(--muted);font-weight:400">— Multi-Camera Console</span></h1><div class="sub">Broadcast grid · V4L2 calibration · µStreamer proxy</div></div>
  </div>
  <div class="top-right">
    <span class="pill live-pill"><span class="live-dot" id="globalLiveDot"></span><strong id="globalStatus">connecting</strong></span>
    <span class="pill" id="inventoryPill">__COUNT__ cam · __TIER__ · __FPS__ fps</span>
    <label class="overlay-select">Overlay <select id="overlayMode"><option value="off">Off</option><option value="thirds">Rule of thirds</option><option value="cross">Crosshair</option><option value="horizon">Horizon grid</option><option value="all">All overlays</option></select></label>
    <a class="btn" id="calibrationExport" href="/api/calibration?download=1">Export calibration JSON</a>
  </div>
</header>
<main>
  <div class="status-row">
    <div class="tabs">
      <button class="mode-tab active" type="button" data-mode="grid">Multi-camera grid</button>
      <button class="mode-tab" type="button" data-mode="stereo">Stereo side-by-side (cam0 + cam1)</button>
    </div>
    <div class="pill" id="updatedPill">updated __UPDATED__</div>
  </div>
  <section class="grid" id="gridView">__CARDS__</section>
  <section class="stereo-grid hidden" id="stereoView">__STEREO__</section>
</main>
<div class="drawer-backdrop" id="drawerBackdrop"></div>
<aside class="drawer" id="settingsDrawer" aria-label="Camera settings and calibration">
  <div class="drawer-head">
    <div><div class="drawer-title-row"><h2 id="drawerTitle">Camera settings</h2><span class="badge subtle" id="drawerSlotBadge">—</span><span class="badge subtle" id="drawerUsbBadge">—</span></div><div class="sub" id="drawerSub">—</div></div>
    <button class="btn" type="button" id="closeDrawer">Close</button>
  </div>
  <div class="drawer-toolbar">
    <span class="drawer-status" id="drawerStatus" role="status" aria-live="polite"></span>
    <button class="btn" type="button" id="reloadControls">Reload</button>
    <button class="btn" type="button" id="revertControls">Revert</button>
    <button class="btn" type="button" id="resetControls">Reset</button>
    <button class="btn primary" type="button" id="applyControls">Apply</button>
  </div>
  <div class="drawer-body">
    <div class="drawer-preview" id="drawerPreview" aria-label="Live camera preview">
      <div class="drawer-preview-frame" id="drawerPreviewFrame">
        <img class="drawer-preview-stream" id="drawerPreviewImage" alt="Selected camera live preview" hidden>
        <div class="drawer-preview-crosshair" id="drawerPreviewCrosshairOverlay" aria-hidden="true"></div>
        <div class="drawer-preview-badge" id="drawerPreviewBadge">—</div>
        <div class="drawer-preview-compare" id="drawerPreviewCompareBadge" hidden>BEFORE</div>
      </div>
      <div class="drawer-preview-controls">
        <select id="drawerCameraSelect" aria-label="Preview camera"></select>
        <button class="btn" type="button" id="drawerPreviewCrosshair" aria-pressed="false">Crosshair</button>
        <button class="btn" type="button" id="drawerPreviewCompare">Hold to compare</button>
      </div>
      <div class="drawer-name-row">
        <label for="cameraNameInput">Camera name</label>
        <input id="cameraNameInput" type="text" maxlength="40" placeholder="cam0" autocomplete="off" spellcheck="false">
        <label for="swapNameTarget">Swap name with…</label>
        <select id="swapNameTarget" aria-label="Swap name with"></select>
        <button class="btn" type="button" id="swapNameButton">Swap</button>
      </div>
    </div>
    <div class="layer-tabs" id="layerTabs"></div>
    <div id="layerContent"><p class="status-note">Loading live V4L2 controls… Layer 1 — Exposure &amp; Sensor · Layer 2 — Color &amp; Image · Layer 3 — Optics &amp; Geometry · Layer 4 — Calibration &amp; Profiles</p></div>
  </div>
</aside>
<script>
const initialSig = __SIG__;
const initialCameras = __CAMERAS__;
const serverDefaultMode = __MODE__;
let currentInventoryCameras = Array.isArray(initialCameras) ? initialCameras : [];
let currentStructuralKey = initialSig;
let currentSlot = null;
let currentControls = null;
let activeLayer = 1;
let lastMode = 'grid';
const retryTimers = new Map();
const drawer = document.getElementById('settingsDrawer');
const backdrop = document.getElementById('drawerBackdrop');
const overlayMode = document.getElementById('overlayMode');
const savedOverlay = localStorage.getItem('hilStudioOverlay') || 'off';
overlayMode.value = savedOverlay;
document.body.dataset.overlay = savedOverlay;
overlayMode.addEventListener('change', () => { document.body.dataset.overlay = overlayMode.value; localStorage.setItem('hilStudioOverlay', overlayMode.value); });
function setMode(mode) {
  lastMode = mode;
  document.querySelectorAll('.mode-tab').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  document.getElementById('gridView').classList.toggle('hidden', mode === 'stereo');
  document.getElementById('stereoView').classList.toggle('hidden', mode !== 'stereo');
  if (mode === 'stereo') document.querySelectorAll('#stereoView img[data-stream]').forEach(img => { if (!img.getAttribute('src')) img.setAttribute('src', img.dataset.stream); });
  try { const u = new URL(location.href); if (mode === 'stereo') u.searchParams.set('mode','stereo'); else u.searchParams.delete('mode'); history.replaceState(null,'',u); } catch(e) {}
}
document.querySelectorAll('.mode-tab').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
if (serverDefaultMode === 'stereo' || new URL(location.href).searchParams.get('mode') === 'stereo') setMode('stereo');
document.addEventListener('click', async event => {
  const fullscreenButton = event.target.closest('[data-fullscreen]');
  if (fullscreenButton) {
    const card = fullscreenButton.closest('.cam-card'); const view = card?.querySelector('.stream-wrap'); if (!view) return;
    try { if (document.fullscreenElement === view) await document.exitFullscreen(); else await view.requestFullscreen(); } catch (e) {}
    return;
  }
  const renameButton = event.target.closest('[data-rename]');
  if (renameButton) { openDrawer(Number(renameButton.dataset.rename), { focusName: true }); return; }
  const settingsButton = event.target.closest('[data-settings]');
  if (settingsButton) { openDrawer(Number(settingsButton.dataset.settings)); return; }
  const retryButton = event.target.closest('[data-retry]');
  if (retryButton) {
    const card = retryButton.closest('.cam-card'); const slot = card?.dataset.slot;
    const cam = currentInventoryCameras.find(item => String(camSlot(item)) === String(slot));
    const img = card?.querySelector('img.cam-stream');
    if (!cam || !img) return;
    clearRetry(cardStructuralKey(cam));
    img.src = streamUrlWithToken(cam);
  }
});
function escHtml(s) { return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
let dirtyControls = new Set();
let pendingValues = new Map();
let pendingPreviewValues = new Map();
let baselineValues = Object.freeze({});
let lastFocusedControl = null;
let previewDebounceTimer = null;
let previewFlushInFlight = false;
let previewFlushQueued = false;
let previewFlushPromise = null;
let previewRetryTimer = null;
let previewStreamSlot = null;
let previewCompareActive = false;
let resolutionReconnectToken = 0;
const PREVIEW_DEBOUNCE_MS = 180;
const RESOLUTION_CLIENT_RE = /^(\d+)x(\d+)$/;

function setDrawerStatus(message, state = '') {
  const el = document.getElementById('drawerStatus');
  if (!el) return;
  el.textContent = message || '';
  el.className = 'drawer-status' + (state ? ' ' + state : '');
}
function isEditingFocus() {
  const active = document.activeElement;
  return Boolean(active && active !== document.body && typeof active.closest === 'function' && active.closest('#settingsDrawer') && /^(INPUT|SELECT|TEXTAREA)$/.test(active.tagName || ''));
}
function clearPreviewDebounce() {
  if (previewDebounceTimer) clearTimeout(previewDebounceTimer);
  previewDebounceTimer = null;
}
function clearPreviewRetry() {
  if (previewRetryTimer) clearTimeout(previewRetryTimer);
  previewRetryTimer = null;
}
function resetDrawerEditState() {
  dirtyControls.clear();
  pendingValues.clear();
  pendingPreviewValues.clear();
  previewFlushQueued = false;
  clearPreviewDebounce();
  lastFocusedControl = null;
}
function snapshotControlValues(controls) {
  const values = {};
  if (!controls || !Array.isArray(controls.layers)) return Object.freeze(values);
  controls.layers.forEach(layer => (layer.controls || []).forEach(c => {
    if (c && c.writable && c.value !== undefined && c.value !== null) values[c.id] = c.value;
  }));
  return Object.freeze(values);
}
function readControlValue(c, el) {
  let value = el.type === 'checkbox' ? el.checked : el.value;
  if (c.type === 'int' || (c.type === 'menu' && c.min !== undefined && c.min !== null)) value = Number(value);
  return value;
}
function previewValue(controlId, fallback) {
  if (previewCompareActive && Object.prototype.hasOwnProperty.call(baselineValues, controlId)) return baselineValues[controlId];
  if (pendingValues.has(controlId)) return pendingValues.get(controlId);
  return fallback;
}
function findInventoryCamera(slot) {
  return currentInventoryCameras.find(item => Number(camSlot(item)) === Number(slot)) || null;
}
function effectiveCameraName(cam, slot) {
  const fallback = String(cam?.label || `cam${slot}`);
  const name = String(cam?.effective_name || cam?.display_name || '').trim();
  return name || fallback;
}
function orderedControlValues(values) {
  const ordered = {};
  const source = values || {};
  if (Object.prototype.hasOwnProperty.call(source, 'focus_auto')) ordered.focus_auto = source.focus_auto;
  if (Object.prototype.hasOwnProperty.call(source, 'focus_absolute')) ordered.focus_absolute = source.focus_absolute;
  Object.keys(source).forEach(key => {
    if (!Object.prototype.hasOwnProperty.call(ordered, key)) ordered[key] = source[key];
  });
  return ordered;
}
function controlValuesOnly(values) {
  const result = {};
  Object.keys(values || {}).forEach(key => {
    if (key !== 'display_name') result[key] = values[key];
  });
  return orderedControlValues(result);
}
function currentDisplayName() {
  if (dirtyControls.has('display_name')) return String(pendingValues.get('display_name') || '').trim();
  if (currentControls && currentControls.display_name !== undefined) return String(currentControls.display_name || '');
  return String(findInventoryCamera(currentSlot)?.display_name || '');
}
function refreshDrawerIdentity() {
  if (currentSlot === null) return;
  const controls = currentControls || {};
  const inventoryCam = findInventoryCamera(currentSlot) || {};
  const technical = String(controls.label || inventoryCam.label || `cam${currentSlot}`);
  const usbPort = String(controls.usb_port || inventoryCam.usb_port || 'none');
  const effective = currentDisplayName() || technical;
  const model = String(controls.model || inventoryCam.model || 'USB V4L2 Camera');
  const title = document.getElementById('drawerTitle'); if (title) title.textContent = effective;
  const slotBadge = document.getElementById('drawerSlotBadge'); if (slotBadge) slotBadge.textContent = technical;
  const usbBadge = document.getElementById('drawerUsbBadge'); if (usbBadge) usbBadge.textContent = `USB ${usbPort}`;
  const previewBadge = document.getElementById('drawerPreviewBadge'); if (previewBadge) previewBadge.textContent = `${effective} · ${model}`;
  const sub = document.getElementById('drawerSub');
  if (sub) sub.textContent = [technical, controls.model || inventoryCam.model, controls.by_path || inventoryCam.by_path, controls.device || inventoryCam.device].filter(Boolean).join(' · ');
  const input = document.getElementById('cameraNameInput');
  if (input) {
    input.placeholder = technical;
    if (!dirtyControls.has('display_name')) {
      input.value = String(controls.display_name ?? inventoryCam.display_name ?? '');
    }
  }
  const swapSelect = document.getElementById('swapNameTarget');
  if (swapSelect) {
    const previous = swapSelect.value;
    const targets = currentInventoryCameras.filter(cam => Number(camSlot(cam)) !== Number(currentSlot));
    swapSelect.replaceChildren();
    targets.forEach(cam => {
      const slot = Number(camSlot(cam));
      const technicalName = String(cam.label || `cam${slot}`);
      const eff = effectiveCameraName(cam, slot);
      const option = document.createElement('option');
      option.value = technicalName;
      option.textContent = eff === technicalName ? eff : `${eff} (${technicalName})`;
      swapSelect.appendChild(option);
    });
    if (targets.some(cam => String(cam.label || `cam${camSlot(cam)}`) === previous)) swapSelect.value = previous;
    else if (targets.length) swapSelect.selectedIndex = 0;
    swapSelect.disabled = !targets.length;
  }
  const swapButton = document.getElementById('swapNameButton');
  if (swapButton) swapButton.disabled = !swapSelect || !swapSelect.options.length;
}
function markDisplayNameDirty() {
  const input = document.getElementById('cameraNameInput');
  if (!input) return;
  dirtyControls.add('display_name');
  pendingValues.set('display_name', input.value);
  refreshDrawerIdentity();
  setDrawerStatus('Unsaved changes', 'dirty');
}
function schedulePreviewRetry(slot) {
  if (previewRetryTimer) return;
  previewRetryTimer = setTimeout(() => {
    previewRetryTimer = null;
    if (!drawer.classList.contains('open') || currentSlot === null || Number(currentSlot) !== Number(slot)) return;
    const img = document.getElementById('drawerPreviewImage');
    if (img) img.src = `/cam${slot}/stream?retry=${Date.now()}`;
  }, 2000);
}
function mountDrawerPreview(slot, controls = null) {
  const targetSlot = Number(slot);
  const img = document.getElementById('drawerPreviewImage');
  const select = document.getElementById('drawerCameraSelect');
  const camera = controls || findInventoryCamera(targetSlot);
  const effective = effectiveCameraName(camera, targetSlot);
  const model = (controls && controls.model) || camera?.model || 'USB V4L2 Camera';
  const badge = document.getElementById('drawerPreviewBadge');
  if (badge) badge.textContent = `${effective} · ${model}`;
  if (select && Number(select.value) !== targetSlot) select.value = String(targetSlot);
  if (!img) return;
  if (Number(previewStreamSlot) !== targetSlot || !img.getAttribute('src')) {
    clearPreviewRetry();
    previewStreamSlot = targetSlot;
    img.hidden = false;
    img.alt = `${effective} live preview`;
    img.src = `/cam${targetSlot}/stream`;
  }
  if (currentControls && Number(currentControls.slot) === targetSlot) updateOrientationPreview();
  refreshDrawerIdentity();
}
function detachDrawerPreview() {
  clearPreviewRetry();
  resolutionReconnectToken += 1;
  previewCompareActive = false;
  previewStreamSlot = null;
  const img = document.getElementById('drawerPreviewImage');
  if (img) {
    img.removeAttribute('src');
    img.hidden = true;
    img.style.transform = 'none';
  }
  const compareBadge = document.getElementById('drawerPreviewCompareBadge');
  if (compareBadge) compareBadge.hidden = true;
  const compareButton = document.getElementById('drawerPreviewCompare');
  if (compareButton) compareButton.classList.remove('active');
}
function initDrawerCameraSelect() {
  const select = document.getElementById('drawerCameraSelect');
  if (!select) return;
  const cameras = currentInventoryCameras.length
    ? currentInventoryCameras
    : [0, 1, 2, 3].map(slot => ({ slot, label: `cam${slot}` }));
  select.replaceChildren();
  cameras.forEach(camera => {
    const slot = Number(camSlot(camera));
    const technical = String(camera.label || `cam${slot}`);
    const effective = effectiveCameraName(camera, slot);
    const option = document.createElement('option');
    option.value = String(slot);
    option.textContent = effective === technical ? effective : `${effective} (${technical})`;
    select.appendChild(option);
  });
  if (currentSlot !== null) select.value = String(currentSlot);
  select.addEventListener('change', () => { openDrawer(Number(select.value)); });
}
function markControlDirty(c, el) {
  dirtyControls.add(c.id);
  let value = readControlValue(c, el);
  if (c.id === 'focus_auto' && el.type === 'checkbox') value = el.checked ? 1 : 0;
  pendingValues.set(c.id, value);
  pendingPreviewValues.set(c.id, value);
  const row = el.closest ? el.closest('.control-row') : null;
  if (row) row.classList.add('dirty');
  if (c.id === 'focus_absolute') {
    // Changing absolute focus must disable auto-focus in the same batch;
    // mark the focus-mode control dirty so preview/Apply/Revert stay coherent.
    const allControls = (currentControls?.layers || []).flatMap(layer => layer.controls || []);
    const autoControl = allControls.find(item => item.id === 'focus_auto');
    if (autoControl && autoControl.writable) {
      dirtyControls.add('focus_auto');
      pendingValues.set('focus_auto', 0);
      pendingPreviewValues.set('focus_auto', 0);
      const autoEl = document.getElementById(`ctl_${currentSlot}_focus_auto`);
      if (autoEl) {
        if (autoEl.type === 'checkbox') autoEl.checked = false;
        else autoEl.value = '0';
        const autoRow = autoEl.closest ? autoEl.closest('.control-row') : null;
        if (autoRow) autoRow.classList.add('dirty');
      }
    }
  }
  if (c.id === 'orientation') {
    const orientPreview = document.getElementById('orientPreview');
    if (orientPreview) orientPreview.textContent = `Software preview orientation: ${escHtml(el.value)}° (applied to stream preview via CSS class on this card)`;
  }
  updateOrientationPreview();
  setDrawerStatus('Unsaved changes', 'dirty');
  clearPreviewDebounce();
  previewDebounceTimer = setTimeout(() => {
    previewDebounceTimer = null;
    flushLivePreview();
  }, PREVIEW_DEBOUNCE_MS);
}
async function postControlValues(slot, values) {
  const res = await fetch(`/api/cameras/${slot}/controls`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({values: orderedControlValues(controlValuesOnly(values))})
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Update failed');
  return data;
}
async function postAliasAction(payload) {
  const res = await fetch('/api/cameras/aliases', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Alias update failed');
  return data;
}
function applyAliasEntries(updated) {
  (Array.isArray(updated) ? updated : []).forEach(entry => {
    if (!entry || entry.slot === undefined || entry.slot === null) return;
    const slot = Number(entry.slot);
    const camera = findInventoryCamera(slot);
    if (camera) {
      camera.display_name = entry.display_name || '';
      camera.effective_name = entry.effective_name || entry.display_name || entry.label || camera.label;
      if (entry.key) camera.alias_key = entry.key;
    }
    if (currentControls && currentSlot !== null && Number(currentSlot) === slot) {
      currentControls.display_name = entry.display_name || '';
      currentControls.effective_name = entry.effective_name || currentControls.label || `cam${slot}`;
      if (entry.key) currentControls.alias_key = entry.key;
      (currentControls.layers || []).forEach(layer => (layer.controls || []).forEach(control => {
        if (control.id === 'stereo_role' && entry.stereo_role !== undefined) control.value = entry.stereo_role;
      }));
    }
  });
  document.querySelectorAll('#gridView .cam-card[data-slot]').forEach(card => {
    const slot = Number(card.dataset.slot);
    const camera = findInventoryCamera(slot);
    if (camera) patchCardElement(card, camera);
  });
  patchStereoText(currentInventoryCameras);
}
async function swapNamesWithSelected() {
  if (currentSlot === null) return;
  const select = document.getElementById('swapNameTarget');
  const target = select ? select.value : '';
  if (!target) return;
  const button = document.getElementById('swapNameButton');
  if (button) button.disabled = true;
  try {
    const data = await postAliasAction({action: 'swap', from: currentSlot, to: target, swap_roles: true});
    dirtyControls.delete('display_name');
    pendingValues.delete('display_name');
    const updated = Array.isArray(data.updated) ? data.updated : [data.from, data.to].filter(Boolean);
    applyAliasEntries(updated);
    const currentEntry = updated.find(entry => entry && Number(entry.slot) === Number(currentSlot)) || null;
    if (currentEntry) {
      const nextBaseline = Object.assign({}, baselineValues);
      nextBaseline.display_name = currentEntry.display_name || '';
      if (Object.prototype.hasOwnProperty.call(nextBaseline, 'stereo_role') && currentEntry.stereo_role !== undefined) {
        nextBaseline.stereo_role = currentEntry.stereo_role;
      }
      baselineValues = Object.freeze(nextBaseline);
      if (currentControls) {
        currentControls.display_name = currentEntry.display_name || '';
        currentControls.effective_name = currentEntry.effective_name || currentControls.label || `cam${currentSlot}`;
      }
    }
    syncControlRowsFromModel();
    refreshDrawerIdentity();
    setDrawerStatus(dirtyControls.size ? 'Unsaved changes' : 'Saved', dirtyControls.size ? 'dirty' : 'saved');
  } catch (e) {
    setDrawerStatus(e.message, 'error');
  } finally {
    if (button) button.disabled = false;
    refreshDrawerIdentity();
  }
}
function resolutionRestartRequested(data, values) {
  if (!values || !Object.prototype.hasOwnProperty.call(values, 'resolution')) return false;
  if (data && Array.isArray(data.results)) {
    const item = data.results.find(entry => entry && entry.control === 'resolution');
    if (item) return Boolean(item.restart);
  }
  return true;
}
function reconnectPreviewAfterResolution(slot, resolution) {
  const targetSlot = Number(slot);
  const token = ++resolutionReconnectToken;
  const match = String(resolution || '').match(RESOLUTION_CLIENT_RE);
  const expectedWidth = match ? Number(match[1]) : 0;
  const expectedHeight = match ? Number(match[2]) : 0;
  const attempt = async () => {
    if (token !== resolutionReconnectToken || !drawer.classList.contains('open') || currentSlot === null || Number(currentSlot) !== targetSlot) return;
    let ready = false;
    try {
      const res = await fetch(`/cam${targetSlot}/state`, {cache: 'no-store'});
      if (res.ok) {
        const data = await res.json();
        const source = data.result?.source || {};
        const dims = source.resolution || {};
        const online = source.online !== false;
        const dimsMatch = !expectedWidth || !expectedHeight || (Number(dims.width) === expectedWidth && Number(dims.height) === expectedHeight);
        ready = online && dimsMatch;
      }
    } catch (e) {}
    if (ready) {
      const img = document.getElementById('drawerPreviewImage');
      if (img) {
        clearPreviewRetry();
        previewStreamSlot = targetSlot;
        img.hidden = false;
        img.src = `/cam${targetSlot}/stream?resolution=${encodeURIComponent(resolution)}&reconnect=${Date.now()}`;
      }
      return;
    }
    setTimeout(attempt, 250);
  };
  setTimeout(attempt, 250);
}
async function flushLivePreview() {
  if (previewCompareActive) return previewFlushPromise;
  if (previewFlushInFlight) {
    previewFlushQueued = true;
    return previewFlushPromise;
  }
  if (!pendingPreviewValues.size || currentSlot === null || !currentControls) return null;
  const slot = Number(currentSlot);
  const values = {};
  pendingPreviewValues.forEach((value, controlId) => { values[controlId] = value; });
  pendingPreviewValues.clear();
  previewFlushInFlight = true;
  previewFlushQueued = false;
  const promise = (async () => {
    try {
      const data = await postControlValues(slot, values);
      if (resolutionRestartRequested(data, values)) {
        reconnectPreviewAfterResolution(slot, values.resolution);
      }
    } catch (e) {
      setDrawerStatus(e.message, 'error');
      const st = document.getElementById('controlStatus');
      if (st) { st.className = 'status-note error'; st.textContent = e.message; }
    } finally {
      previewFlushInFlight = false;
      if ((previewFlushQueued || pendingPreviewValues.size) && !previewCompareActive && currentSlot !== null && Number(currentSlot) === slot) {
        previewFlushQueued = false;
        clearPreviewDebounce();
        previewDebounceTimer = setTimeout(() => {
          previewDebounceTimer = null;
          flushLivePreview();
        }, PREVIEW_DEBOUNCE_MS);
      }
    }
  })();
  previewFlushPromise = promise;
  return promise;
}
async function waitForPreviewIdle() {
  clearPreviewDebounce();
  pendingPreviewValues.clear();
  previewFlushQueued = false;
  if (previewFlushPromise) {
    try { await previewFlushPromise; } catch (e) {}
  }
  clearPreviewDebounce();
}
function dirtyValueMap() {
  const values = {};
  const allControls = (currentControls?.layers || []).flatMap(layer => layer.controls || []);
  [...dirtyControls].forEach(controlId => {
    if (controlId === 'display_name') return;
    const c = allControls.find(item => item.id === controlId);
    const el = document.getElementById(`ctl_${currentSlot}_${controlId}`);
    if (controlId === 'focus_auto' && pendingValues.has(controlId)) values[controlId] = pendingValues.get(controlId);
    else if (c && el) values[controlId] = readControlValue(c, el);
    else if (pendingValues.has(controlId)) values[controlId] = pendingValues.get(controlId);
  });
  return orderedControlValues(values);
}
async function revertActiveEdits() {
  clearPreviewDebounce();
  pendingPreviewValues.clear();
  previewFlushQueued = false;
  if (previewFlushPromise) {
    try { await previewFlushPromise; } catch (e) {}
  }
  clearPreviewDebounce();
  if (!dirtyControls.size) return true;
  const slot = Number(currentSlot);
  const restore = controlValuesOnly(baselineValues);
  const nameDirty = dirtyControls.has('display_name');
  if (!Object.keys(restore).length && !nameDirty) {
    dirtyControls.clear();
    pendingValues.clear();
    return true;
  }
  setDrawerStatus('Reverting…', '');
  try {
    if (Object.keys(restore).length) {
      const data = await postControlValues(slot, restore);
      if (resolutionRestartRequested(data, restore)) {
        reconnectPreviewAfterResolution(slot, restore.resolution);
      }
      if (data && data.controls) {
        currentControls = data.controls;
      } else if (currentControls) {
        (currentControls.layers || []).forEach(layer => (layer.controls || []).forEach(c => {
          if (Object.prototype.hasOwnProperty.call(restore, c.id)) c.value = restore[c.id];
        }));
      }
    }
    if (nameDirty) {
      const baselineName = String(baselineValues.display_name || '');
      if (currentControls) currentControls.display_name = baselineName;
      const input = document.getElementById('cameraNameInput');
      if (input) input.value = baselineName;
    }
    dirtyControls.clear();
    pendingValues.clear();
    previewCompareActive = false;
    const compareBadge = document.getElementById('drawerPreviewCompareBadge');
    if (compareBadge) compareBadge.hidden = true;
    const compareButton = document.getElementById('drawerPreviewCompare');
    if (compareButton) compareButton.classList.remove('active');
    syncControlRowsFromModel(true);
    refreshDrawerIdentity();
    setDrawerStatus('Saved', 'saved');
    return true;
  } catch (e) {
    setDrawerStatus(e.message, 'error');
    return false;
  }
}
async function openDrawer(slot, options = {}) {
  const targetSlot = Number(slot);
  const wasOpen = drawer.classList.contains('open');
  if (wasOpen && currentSlot !== null && Number(currentSlot) === targetSlot) {
    if (options.focusName) {
      const input = document.getElementById('cameraNameInput');
      if (input) { try { input.focus(); input.select(); } catch (e) {} }
    }
    return;
  }
  if (wasOpen && currentSlot !== null && Number(currentSlot) !== targetSlot && dirtyControls.size) {
    const ok = await revertActiveEdits();
    if (!ok) return;
  }
  currentSlot = targetSlot;
  currentControls = null;
  activeLayer = 1;
  resetDrawerEditState();
  baselineValues = Object.freeze({});
  detachDrawerPreview();
  drawer.classList.add('open'); backdrop.classList.add('open');
  setDrawerStatus('Loading…', '');
  document.getElementById('layerTabs').innerHTML = '';
  document.getElementById('layerContent').innerHTML = '<p class="status-note">Loading live V4L2 controls…</p>';
  mountDrawerPreview(targetSlot, findInventoryCamera(targetSlot));
  const select = document.getElementById('drawerCameraSelect');
  if (select) select.value = String(targetSlot);
  await loadControls(false, { force: true });
  if (options.focusName) {
    const input = document.getElementById('cameraNameInput');
    if (input) { try { input.focus(); input.select(); } catch (e) {} }
  }
}
async function closeDrawer() {
  if (!drawer.classList.contains('open')) return;
  const ok = await revertActiveEdits();
  if (!ok) return;
  detachDrawerPreview();
  drawer.classList.remove('open'); backdrop.classList.remove('open');
  resetDrawerEditState();
  baselineValues = Object.freeze({});
  currentSlot = null;
}
document.getElementById('closeDrawer').addEventListener('click', () => { closeDrawer(); });
backdrop.addEventListener('click', () => { closeDrawer(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
document.addEventListener('focusin', event => {
  const target = event.target;
  if (!target || typeof target.closest !== 'function' || !target.closest('#settingsDrawer')) return;
  if (/^(INPUT|SELECT|TEXTAREA)$/.test(target.tagName || '')) lastFocusedControl = target;
});
document.getElementById('reloadControls').addEventListener('click', async () => {
  const ok = await revertActiveEdits();
  if (!ok) return;
  await loadControls(true, { force: true });
});
document.getElementById('revertControls').addEventListener('click', async () => {
  await revertActiveEdits();
});
document.getElementById('resetControls').addEventListener('click', async () => {
  const ok = await revertActiveEdits();
  if (!ok) return;
  await loadControls(true, { force: true });
});
document.getElementById('applyControls').addEventListener('click', () => { applyControls(); });
function controlRow(camSlot, c) {
  const disabled = !c.writable;
  const badge = c.writable ? '<span class="control-badge ok">Live</span>' : `<span class="control-badge">${escHtml(c.reason || 'Unavailable')}</span>`;
  const controlId = `ctl_${camSlot}_${c.id}`;
  let input = '';
  if (c.id === 'orientation') {
    input = `<div class="status-note" id="orientPreview" style="margin-top:0">Software preview orientation: ${escHtml(c.value)}° (applied to stream preview via CSS class on this card)</div>`;
  }
  if (c.type === 'bool') {
    input = `<input type="checkbox" id="${controlId}" ${c.value ? 'checked' : ''} ${disabled ? 'disabled' : ''}>`;
  } else if (c.type === 'menu' && Array.isArray(c.menu) && c.menu.length) {
    input = `<select id="${controlId}" ${disabled ? 'disabled' : ''}>` + c.menu.map(m => `<option value="${escHtml(m.value)}" ${String(m.value) === String(c.value) ? 'selected' : ''}>${escHtml(m.label)} (${escHtml(m.value)})</option>`).join('') + `</select>`;
  } else if (c.min !== null && c.max !== null && c.min !== undefined && c.max !== undefined) {
    const step = c.step || 1;
    input = `<input type="range" id="${controlId}" min="${escHtml(c.min)}" max="${escHtml(c.max)}" step="${escHtml(step)}" value="${escHtml(c.value ?? c.min)}" ${disabled ? 'disabled' : ''}><div class="control-top"><span class="control-reason">range ${escHtml(c.min)}..${escHtml(c.max)} · step ${escHtml(step)} · default ${escHtml(c.default ?? '—')}</span><span class="control-value" id="${controlId}_val">${escHtml(c.value ?? '—')}${c.unit ? ' ' + escHtml(c.unit) : ''}</span></div>`;
  } else {
    input = `<div class="control-reason">Value: ${escHtml(c.value ?? '—')}</div>`;
  }
  return `<div class="control-row ${disabled ? 'unsupported' : ''}" data-control="${escHtml(c.id)}">
    <div class="control-top"><span class="control-name">${escHtml(c.label)}</span>${badge}</div>
    ${input}
    ${c.v4l2_name ? `<div class="control-reason">v4l2: <code>${escHtml(c.v4l2_name)}</code> · current: ${escHtml(c.value ?? '—')}</div>` : ''}
    ${c.hint ? `<div class="control-reason control-hint">${escHtml(c.hint)}</div>` : ''}
  </div>`;
}
function findControlRow(controlId) {
  const content = document.getElementById('layerContent');
  return [...content.querySelectorAll('.control-row')].find(row => row.dataset.control === controlId) || null;
}
function updateOrientationPreview() {
  if (!currentControls || !currentControls.layers) return;
  const allControls = currentControls.layers.flatMap(l => l.controls || []);
  const orientControl = allControls.find(c => c.id === 'orientation') || {};
  const flipH = allControls.find(c => c.id === 'flip_horizontal') || {};
  const flipV = allControls.find(c => c.id === 'flip_vertical') || {};
  const orient = previewValue('orientation', orientControl.value);
  const fh = previewValue('flip_horizontal', flipH.value) ? -1 : 1;
  const fv = previewValue('flip_vertical', flipV.value) ? -1 : 1;
  const transform = `translateZ(0) rotate(${Number(orient || 0)}deg) scale(${fh}, ${fv})`;
  document.querySelectorAll(`.cam-card[data-slot="${currentControls.slot}"] img.cam-stream`).forEach(img => {
    img.style.transform = transform;
  });
  const previewImg = document.getElementById('drawerPreviewImage');
  if (previewImg) previewImg.style.transform = transform;
}
function syncControlRowsFromModel(forceUpdateActive = false) {
  if (!currentControls) return;
  const allControls = (currentControls.layers || []).flatMap(l => l.controls || []);
  allControls.forEach(c => {
    const row = findControlRow(c.id);
    if (row && !dirtyControls.has(c.id)) row.classList.remove('dirty');
    const el = document.getElementById(`ctl_${currentControls.slot}_${c.id}`);
    if (!el || dirtyControls.has(c.id) || (!forceUpdateActive && el === document.activeElement)) return;
    if (el.type === 'checkbox') el.checked = Boolean(c.value);
    else if (el.tagName === 'SELECT' || el.tagName === 'INPUT') el.value = c.value ?? '';
    if (el.type === 'range') {
      const out = document.getElementById(`ctl_${currentControls.slot}_${c.id}_val`);
      if (out) out.textContent = (c.value ?? '—') + (c.unit ? ' ' + c.unit : '');
    }
  });
  updateOrientationPreview();
}
function renderControls() {
  if (!currentControls) return;
  const tabs = document.getElementById('layerTabs');
  const content = document.getElementById('layerContent');
  const layers = currentControls.layers || [];
  tabs.innerHTML = layers.map(l => `<button class="layer-tab ${l.id === activeLayer ? 'active' : ''}" data-layer="${l.id}">Layer ${l.id} — ${escHtml(l.name)}</button>`).join('') + `<button class="layer-tab ${activeLayer === 4 ? 'active' : ''}" data-layer="4">Layer 4 — Calibration & Profiles</button>`;
  tabs.querySelectorAll('.layer-tab').forEach(b => b.addEventListener('click', () => { activeLayer = Number(b.dataset.layer); renderControls(); }));
  if (activeLayer === 4) { renderCalibrationTab(); return; }
  const layer = layers.find(l => l.id === activeLayer);
  content.innerHTML = layer ? layer.controls.map(c => controlRow(currentControls.slot, c)).join('') : '<p class="status-note">No controls in this layer.</p>';
  if (layer) layer.controls.forEach(c => {
    const el = document.getElementById(`ctl_${currentControls.slot}_${c.id}`);
    if (!el) return;
    if (pendingValues.has(c.id)) {
      if (el.type === 'checkbox') el.checked = Boolean(pendingValues.get(c.id));
      else el.value = pendingValues.get(c.id);
      if (el.type === 'range') {
        const out = document.getElementById(`ctl_${currentControls.slot}_${c.id}_val`);
        if (out) out.textContent = el.value + (c.unit ? ' ' + c.unit : '');
      }
    }
    if (dirtyControls.has(c.id)) {
      const row = findControlRow(c.id);
      if (row) row.classList.add('dirty');
    }
    if (!c.writable) return;
    if (el.type === 'range') {
      el.addEventListener('input', () => {
        const out = document.getElementById(`ctl_${currentControls.slot}_${c.id}_val`);
        if (out) out.textContent = el.value + (c.unit ? ' ' + c.unit : '');
        markControlDirty(c, el);
      });
    } else {
      el.addEventListener('input', () => markControlDirty(c, el));
    }
    el.addEventListener('change', () => markControlDirty(c, el));
  });
  updateOrientationPreview();
  const status = document.createElement('p'); status.className = 'status-note'; status.id = 'controlStatus';
  status.textContent = currentControls.accessible ? `Live v4l2 bridge connected · ${currentControls.hardware_control_count} hardware control(s) reported by sensor.` : `Hardware bridge unavailable: ${currentControls.access_error || 'not accessible'}. Software settings and presets remain available.`;
  content.appendChild(status);
  if (dirtyControls.size) setDrawerStatus('Unsaved changes', 'dirty');
}
async function loadControls(keepTab, options = {}) {
  const force = Boolean(options.force);
  const sameCamera = currentControls && Number(currentControls.slot) === Number(currentSlot);
  if (!force && sameCamera && drawer.classList.contains('open')) {
    return;
  }
  try {
    const res = await fetch(`/api/cameras/${currentSlot}/controls`, {cache: 'no-store'});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to load controls');
    if (!force && sameCamera && drawer.classList.contains('open')) return;
    currentControls = data;
    if (force) {
      dirtyControls.clear();
      pendingValues.clear();
      pendingPreviewValues.clear();
      previewFlushQueued = false;
      clearPreviewDebounce();
      baselineValues = Object.freeze({...snapshotControlValues(data), display_name: data.display_name || ''});
      previewCompareActive = false;
      const compareBadge = document.getElementById('drawerPreviewCompareBadge');
      if (compareBadge) compareBadge.hidden = true;
      const compareButton = document.getElementById('drawerPreviewCompare');
      if (compareButton) compareButton.classList.remove('active');
      const nameInput = document.getElementById('cameraNameInput');
      if (nameInput) nameInput.value = String(data.display_name || '');
    }
    mountDrawerPreview(currentSlot, data);
    renderControls();
    refreshDrawerIdentity();
    if (!dirtyControls.size) setDrawerStatus('Saved', 'saved');
  } catch (e) {
    setDrawerStatus(e.message, 'error');
    if (!currentControls) document.getElementById('layerContent').innerHTML = `<p class="status-note error">${escHtml(e.message)}</p>`;
  }
}
async function applyControls() {
  if (!currentControls || currentSlot === null) return;
  const button = document.getElementById('applyControls');
  await waitForPreviewIdle();
  if (!dirtyControls.size) {
    setDrawerStatus('Saved', 'saved');
    return;
  }
  const values = dirtyValueMap();
  const nameDirty = dirtyControls.has('display_name');
  if (!Object.keys(values).length && !nameDirty) {
    dirtyControls.clear();
    pendingValues.clear();
    setDrawerStatus('Saved', 'saved');
    return;
  }
  button.disabled = true;
  setDrawerStatus('Applying…', '');
  try {
    let data = null;
    if (Object.keys(values).length) {
      data = await postControlValues(Number(currentSlot), values);
      if (resolutionRestartRequested(data, values)) {
        reconnectPreviewAfterResolution(Number(currentSlot), values.resolution);
      }
      if (data && data.controls) {
        currentControls = data.controls;
      } else if (currentControls) {
        (currentControls.layers || []).forEach(layer => (layer.controls || []).forEach(c => {
          if (Object.prototype.hasOwnProperty.call(values, c.id)) c.value = values[c.id];
        }));
      }
    }
    if (nameDirty) {
      const input = document.getElementById('cameraNameInput');
      const rawName = input ? input.value : String(pendingValues.get('display_name') || '');
      const aliasData = await postAliasAction({action: 'rename', camera: Number(currentSlot), name: rawName});
      const entry = aliasData.camera || {
        slot: Number(currentSlot),
        label: currentControls?.label || `cam${currentSlot}`,
        display_name: aliasData.display_name || '',
        effective_name: aliasData.effective_name || aliasData.display_name || currentControls?.label || `cam${currentSlot}`,
        key: aliasData.key || currentControls?.alias_key,
      };
      applyAliasEntries([entry]);
      dirtyControls.delete('display_name');
      pendingValues.delete('display_name');
      if (input) input.value = String(aliasData.display_name || '');
      if (currentControls) {
        currentControls.display_name = String(aliasData.display_name || '');
        currentControls.effective_name = String(aliasData.effective_name || currentControls.label || `cam${currentSlot}`);
      }
    }
    dirtyControls.clear();
    pendingValues.clear();
    pendingPreviewValues.clear();
    clearPreviewDebounce();
    baselineValues = Object.freeze({
      ...snapshotControlValues(currentControls),
      display_name: String(currentControls?.display_name || ''),
    });
    syncControlRowsFromModel();
    refreshDrawerIdentity();
    setDrawerStatus('Saved', 'saved');
    const st = document.getElementById('controlStatus');
    if (st) { st.className = 'status-note ok'; st.textContent = `Applied ${Object.keys(values).length + (nameDirty ? 1 : 0)} change(s).`; }
    if (lastFocusedControl && lastFocusedControl.isConnected && drawer.classList.contains('open')) {
      try { lastFocusedControl.focus({preventScroll: true}); } catch (e) { try { lastFocusedControl.focus(); } catch (_) {} }
    }
  } catch (e) {
    setDrawerStatus(e.message, 'error');
    const st = document.getElementById('controlStatus');
    if (st) { st.className = 'status-note error'; st.textContent = e.message; }
  } finally {
    button.disabled = false;
  }
}
async function applyControl(c, el) {
  if (!c || !el) return;
  markControlDirty(c, el);
  await applyControls();
}
function setCompareVisual(active) {
  previewCompareActive = Boolean(active);
  const button = document.getElementById('drawerPreviewCompare');
  if (button) button.classList.toggle('active', previewCompareActive);
  const badge = document.getElementById('drawerPreviewCompareBadge');
  if (badge) badge.hidden = !previewCompareActive;
  updateOrientationPreview();
}
async function startPreviewCompare() {
  if (!drawer.classList.contains('open') || currentSlot === null || !currentControls || previewCompareActive) return;
  await waitForPreviewIdle();
  previewCompareActive = true;
  setCompareVisual(true);
  const restore = Object.assign({}, baselineValues);
  try {
    const data = await postControlValues(Number(currentSlot), restore);
    if (resolutionRestartRequested(data, restore)) {
      reconnectPreviewAfterResolution(Number(currentSlot), restore.resolution);
    }
  } catch (e) {
    setCompareVisual(false);
    setDrawerStatus(e.message, 'error');
  }
}
async function stopPreviewCompare() {
  if (!previewCompareActive) return;
  previewCompareActive = false;
  clearPreviewDebounce();
  pendingPreviewValues.clear();
  setCompareVisual(false);
  if (currentSlot === null) return;
  const values = dirtyValueMap();
  if (!Object.keys(values).length) return;
  try {
    const data = await postControlValues(Number(currentSlot), values);
    if (resolutionRestartRequested(data, values)) {
      reconnectPreviewAfterResolution(Number(currentSlot), values.resolution);
    }
  } catch (e) {
    setDrawerStatus(e.message, 'error');
  }
}
function revertPreviewBeacon() {
  if (!dirtyControls.size || currentSlot === null) return;
  const restore = controlValuesOnly(baselineValues);
  if (!Object.keys(restore).length) return;
  const url = `/api/cameras/${currentSlot}/controls`;
  const payload = JSON.stringify({values: restore});
  try {
    if (typeof navigator !== 'undefined' && navigator.sendBeacon) {
      navigator.sendBeacon(url, new Blob([payload], {type: 'application/json'}));
      return;
    }
  } catch (e) {}
  try {
    fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: payload, keepalive: true});
  } catch (e) {}
}
const drawerPreviewImage = document.getElementById('drawerPreviewImage');
if (drawerPreviewImage) {
  drawerPreviewImage.addEventListener('error', () => {
    if (!drawer.classList.contains('open') || currentSlot === null) return;
    const slot = Number(currentSlot);
    if (Number(previewStreamSlot) !== slot) return;
    schedulePreviewRetry(slot);
  });
}
const drawerPreviewFrame = document.getElementById('drawerPreviewFrame');
const drawerCrosshairButton = document.getElementById('drawerPreviewCrosshair');
function setDrawerCrosshair(active) {
  if (drawerPreviewFrame) drawerPreviewFrame.classList.toggle('crosshair-on', Boolean(active));
  if (drawerCrosshairButton) {
    drawerCrosshairButton.classList.toggle('active', Boolean(active));
    drawerCrosshairButton.setAttribute('aria-pressed', String(Boolean(active)));
  }
  try { localStorage.setItem('hilStudioDrawerCrosshair', active ? '1' : '0'); } catch (e) {}
}
if (drawerCrosshairButton) {
  setDrawerCrosshair(localStorage.getItem('hilStudioDrawerCrosshair') === '1');
  drawerCrosshairButton.addEventListener('click', () => {
    setDrawerCrosshair(!(drawerPreviewFrame && drawerPreviewFrame.classList.contains('crosshair-on')));
  });
}
const drawerCompareButton = document.getElementById('drawerPreviewCompare');
if (drawerCompareButton) {
  ['pointerdown', 'mousedown', 'touchstart'].forEach(type => {
    drawerCompareButton.addEventListener(type, event => {
      if (event && event.preventDefault) event.preventDefault();
      startPreviewCompare();
    });
  });
  ['pointerup', 'mouseup', 'mouseleave', 'touchend', 'touchcancel', 'pointercancel'].forEach(type => {
    drawerCompareButton.addEventListener(type, () => { stopPreviewCompare(); });
  });
}
window.addEventListener('beforeunload', revertPreviewBeacon);
window.addEventListener('pagehide', revertPreviewBeacon);
const cameraNameInputElement = document.getElementById('cameraNameInput');
if (cameraNameInputElement) {
  cameraNameInputElement.addEventListener('input', markDisplayNameDirty);
  cameraNameInputElement.addEventListener('change', markDisplayNameDirty);
}
const swapNameButtonElement = document.getElementById('swapNameButton');
if (swapNameButtonElement) {
  swapNameButtonElement.addEventListener('click', () => { swapNamesWithSelected(); });
}
initDrawerCameraSelect();
async function renderCalibrationTab() {
  const content = document.getElementById('layerContent');
  content.innerHTML = '<p class="status-note">Loading calibration presets…</p>';
  let data;
  try { const r = await fetch(`/api/cameras/${currentSlot}/controls`, {cache:'no-store'}); const c = await r.json(); const e = await fetch('/api/calibration', {cache:'no-store'}); data = await e.json(); currentControls = c; } catch (e) { content.innerHTML = `<p class="status-note error">${escHtml(e.message)}</p>`; return; }
  const cam = (data.cameras || []).find(x => Number(x.slot) === Number(currentSlot)) || {};
  const presets = cam.presets || {};
  const names = Object.keys(presets);
  content.innerHTML = `
    <div class="profile-box"><h3>Named JSON calibration presets (per physical by-path)</h3>
      <div class="control-reason">Camera key: <code>${escHtml(cam.key || '')}</code></div>
      <div class="profile-row" style="margin-top:8px"><input type="text" id="presetName" placeholder="Preset name"><button class="btn primary" id="savePreset">Save current</button></div>
      <div class="profile-list" id="presetList">${names.length ? names.map(n => `<div class="profile-item"><span><strong>${escHtml(n)}</strong> <span class="control-reason">${escHtml(presets[n]?.saved_at || '')}</span></span><span><button class="btn" data-load-preset="${escHtml(n)}">Load</button> <button class="btn danger" data-delete-preset="${escHtml(n)}">Delete</button></span></div>`).join('') : '<div class="control-reason">No saved presets for this camera yet.</div>'}</div>
      <p class="status-note" id="presetStatus"></p>
    </div>
    <div class="profile-box"><h3>Stereo matching</h3>
      <div class="profile-row"><button class="btn primary" id="copyCam0to1">Copy cam0 settings → cam1</button><button class="btn" id="copyFromOther">Copy from other camera → this camera</button></div>
      <div class="profile-row" style="margin-top:8px"><button class="btn danger" id="resetHardware">Reset hardware defaults</button><a class="btn" href="/api/calibration?download=1">Export calibration JSON</a></div>
      <p class="status-note" id="calibrationActionStatus"></p>
    </div>
    <div class="profile-box"><h3>Calibration JSON preview</h3><pre class="control-reason" style="white-space:pre-wrap;max-height:180px;overflow:auto">${escHtml(JSON.stringify({key: cam.key, software: cam.software, presets: Object.keys(presets)}, null, 2))}</pre></div>`;
  document.getElementById('savePreset').addEventListener('click', async () => {
    const name = document.getElementById('presetName').value.trim();
    try { const r = await fetch('/api/calibration/presets', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({camera: currentSlot, name, action:'save'})}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Save failed'); await loadControls(true, { force: true }); }
    catch (e) { document.getElementById('presetStatus').className='status-note error'; document.getElementById('presetStatus').textContent = e.message; }
  });
  content.querySelectorAll('[data-load-preset]').forEach(b => b.addEventListener('click', async () => {
    try { const r = await fetch('/api/calibration/presets', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({camera: currentSlot, name: b.dataset.loadPreset, action:'load'})}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Load failed'); await loadControls(true, { force: true }); }
    catch (e) { document.getElementById('presetStatus').className='status-note error'; document.getElementById('presetStatus').textContent = e.message; }
  }));
  content.querySelectorAll('[data-delete-preset]').forEach(b => b.addEventListener('click', async () => {
    try { const r = await fetch('/api/calibration/presets', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({camera: currentSlot, name: b.dataset.deletePreset, action:'delete'})}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Delete failed'); await loadControls(true, { force: true }); }
    catch (e) { document.getElementById('presetStatus').className='status-note error'; document.getElementById('presetStatus').textContent = e.message; }
  }));
  document.getElementById('copyCam0to1').addEventListener('click', async () => {
    const st = document.getElementById('calibrationActionStatus');
    try { const r = await fetch('/api/calibration/copy', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({from:'cam0', to:'cam1'})}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Copy failed'); st.className='status-note ok'; st.textContent = `Copied ${j.applied.length} control(s) from cam0 to cam1; skipped ${j.skipped.length}.`; }
    catch (e) { st.className='status-note error'; st.textContent = e.message; }
  });
  document.getElementById('copyFromOther').addEventListener('click', async () => {
    const st = document.getElementById('calibrationActionStatus'); const from = Number(currentSlot) === 0 ? 1 : 0;
    try { const r = await fetch('/api/calibration/copy', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({from: 'cam' + from, to: currentSlot})}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Copy failed'); st.className='status-note ok'; st.textContent = `Copied ${j.applied.length} control(s) from cam${from} to cam${currentSlot}; skipped ${j.skipped.length}.`; }
    catch (e) { st.className='status-note error'; st.textContent = e.message; }
  });
  document.getElementById('resetHardware').addEventListener('click', async () => {
    const st = document.getElementById('calibrationActionStatus');
    try { const r = await fetch('/api/calibration/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({camera: currentSlot})}); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Reset failed'); st.className='status-note ok'; st.textContent = `Reset ${j.applied.length} hardware control(s); skipped ${j.skipped.length}.`; }
    catch (e) { st.className='status-note error'; st.textContent = e.message; }
  });
}
function camSlot(cam) {
  const value = Number(cam?.slot ?? 0);
  return Number.isFinite(value) ? value : 0;
}
function cardStructuralKey(cam) {
  return [String(camSlot(cam)), String(cam?.by_path || ''), String(cam?.device || ''), String(cam?.port || '')].join('|');
}
function inventoryStructuralKey(cameras) {
  return (cameras || []).map(cardStructuralKey).join(';;');
}
function streamUrlFor(cam) {
  return cam?.stream_url || `/cam${camSlot(cam)}/stream`;
}
function streamUrlWithToken(cam) {
  const base = streamUrlFor(cam);
  return base + (base.includes('?') ? '&' : '?') + 'retry=' + Date.now();
}
function clearRetry(key) {
  if (retryTimers.has(key)) { clearTimeout(retryTimers.get(key)); retryTimers.delete(key); }
}
function scheduleStreamRetry(cam, img) {
  const key = cardStructuralKey(cam);
  if (retryTimers.has(key)) return;
  const timer = setTimeout(() => {
    retryTimers.delete(key);
    if (img && img.isConnected) img.src = streamUrlWithToken(cam);
  }, 2000);
  retryTimers.set(key, timer);
}
function badgeText(cam) {
  return [cam.format || '?', `${cam.fps ?? '?'} fps`, cam.encoder || '?', cam.resolution || '?'].join(' · ');
}
function setText(root, selector, text) {
  const node = root?.querySelector(selector);
  if (node && node.textContent !== String(text)) node.textContent = String(text);
}
function setAttr(root, selector, name, value) {
  const node = root?.querySelector(selector);
  if (node && node.getAttribute(name) !== String(value)) node.setAttribute(name, String(value));
}
function buildCardElement(cam) {
  const slot = camSlot(cam);
  const label = String(cam.label || `cam${slot}`);
  const effective = effectiveCameraName(cam, slot);
  const usbPort = String(cam.usb_port || 'none');
  const card = document.createElement('article');
  card.className = 'cam-card';
  card.dataset.slot = String(slot);
  card.dataset.label = label;
  card.dataset.cardKey = cardStructuralKey(cam);

  const header = document.createElement('header'); header.className = 'cam-head';
  const title = document.createElement('div'); title.className = 'cam-title';
  const dot = document.createElement('span'); dot.className = 'live-dot'; dot.dataset.liveDot = ''; dot.title = 'stream status';
  const camLabel = document.createElement('span'); camLabel.className = 'cam-label'; camLabel.dataset.labelSlot = String(slot); camLabel.textContent = effective;
  const slotBadge = document.createElement('span'); slotBadge.className = 'badge subtle'; slotBadge.dataset.slotBadgeSlot = String(slot); slotBadge.textContent = label;
  const usbBadge = document.createElement('span'); usbBadge.className = 'badge subtle'; usbBadge.dataset.usbBadgeSlot = String(slot); usbBadge.textContent = `USB ${usbPort}`;
  const model = document.createElement('span'); model.className = 'model'; model.dataset.modelSlot = String(slot); model.textContent = cam.model || 'USB V4L2 Camera';
  title.append(dot, camLabel, slotBadge, usbBadge, model);
  const badge = document.createElement('span'); badge.className = 'badge fmt'; badge.dataset.badgeSlot = String(slot); badge.textContent = badgeText(cam);
  header.append(title, badge);

  const streamWrap = document.createElement('div'); streamWrap.className = 'stream-wrap';
  const img = document.createElement('img'); img.className = 'cam-stream'; img.src = streamUrlFor(cam); img.alt = `${effective} live MJPEG stream`; img.loading = 'eager'; img.dataset.slot = String(slot);
  img.addEventListener('error', () => scheduleStreamRetry(cam, img));
  img.dataset.retryBound = '1';
  const overlay = document.createElement('div'); overlay.className = 'overlay'; overlay.setAttribute('aria-hidden', 'true');
  ['ov-thirds', 'ov-cross', 'ov-horizon'].forEach(cls => { const span = document.createElement('span'); span.className = cls; overlay.append(span); });
  const hud = document.createElement('div'); hud.className = 'stream-hud';
  const liveText = document.createElement('span'); liveText.textContent = 'LIVE';
  const fpsEl = document.createElement('span'); fpsEl.className = 'actual-fps'; fpsEl.dataset.fpsSlot = String(slot); fpsEl.textContent = '— fps';
  const stateEl = document.createElement('span'); stateEl.className = 'state-text'; stateEl.dataset.stateSlot = String(slot);
  hud.append(liveText, fpsEl, stateEl);
  streamWrap.append(img, overlay, hud);

  const meta = document.createElement('div'); meta.className = 'cam-meta';
  const metaRow1 = document.createElement('div');
  const appendMetaChip = (parent, kind, cls, dataAttr, value, title) => {
    const k = document.createElement('span'); k.className = 'k'; k.textContent = kind;
    const chip = document.createElement('span'); chip.className = `chip ${cls}`.trim(); chip.dataset[dataAttr] = String(slot); chip.textContent = value;
    if (title) chip.title = title;
    parent.append(k, document.createTextNode(' '), chip, document.createTextNode(' '));
  };
  appendMetaChip(metaRow1, 'USB', '', 'usbSlot', cam.usb_port || 'none', 'USB bus / port');
  appendMetaChip(metaRow1, 'by-path', 'path', 'bypathSlot', cam.by_path || 'none', cam.by_path || 'none');
  const metaRow2 = document.createElement('div');
  const appendMetaCode = (labelText, dataAttr, value) => {
    const k = document.createElement('span'); k.className = 'k'; k.textContent = labelText;
    const code = document.createElement('code'); code.dataset[dataAttr] = String(slot); code.textContent = value;
    metaRow2.append(k, document.createTextNode(' '), code, document.createTextNode(' '));
  };
  appendMetaCode('device', 'deviceSlot', cam.device || 'none');
  metaRow2.append(document.createTextNode('· '));
  appendMetaCode('port', 'portSlot', String(cam.port ?? ''));
  metaRow2.append(document.createTextNode('· '));
  appendMetaCode('ID_PATH', 'idpathSlot', cam.id_path || 'none');
  meta.append(metaRow1, metaRow2);

  const footer = document.createElement('footer'); footer.className = 'cam-actions';
  const snapshot = document.createElement('a'); snapshot.className = 'btn'; snapshot.dataset.snapshotSlot = String(slot); snapshot.href = `/cam${slot}/snapshot`; snapshot.target = '_blank'; snapshot.rel = 'noopener'; snapshot.download = `${label}.jpg`; snapshot.textContent = 'Snapshot';
  const fullscreen = document.createElement('button'); fullscreen.className = 'btn'; fullscreen.type = 'button'; fullscreen.dataset.fullscreen = String(slot); fullscreen.textContent = 'Fullscreen';
  const rename = document.createElement('button'); rename.className = 'btn'; rename.type = 'button'; rename.dataset.rename = String(slot); rename.textContent = 'Rename';
  const retry = document.createElement('button'); retry.className = 'btn'; retry.type = 'button'; retry.dataset.retry = String(slot); retry.textContent = 'Retry stream';
  const settings = document.createElement('button'); settings.className = 'btn primary'; settings.type = 'button'; settings.dataset.settings = String(slot); settings.textContent = 'Settings & calibration';
  const ui = document.createElement('a'); ui.className = 'btn'; ui.dataset.uiSlot = String(slot); ui.href = cam.ui_url || `/cam${slot}/`; ui.target = '_blank'; ui.rel = 'noopener'; ui.textContent = 'µStreamer UI';
  footer.append(snapshot, fullscreen, rename, retry, settings, ui);

  card.append(header, streamWrap, meta, footer);
  return card;
}
function patchCardElement(card, cam) {
  const slot = camSlot(cam);
  const label = String(cam.label || `cam${slot}`);
  const effective = effectiveCameraName(cam, slot);
  const usbPort = String(cam.usb_port || 'none');
  card.dataset.slot = String(slot);
  card.dataset.label = label;
  setText(card, `[data-label-slot="${slot}"]`, effective);
  setText(card, `[data-slot-badge-slot="${slot}"]`, label);
  setText(card, `[data-usb-badge-slot="${slot}"]`, `USB ${usbPort}`);
  setText(card, `[data-model-slot="${slot}"]`, cam.model || 'USB V4L2 Camera');
  setText(card, `[data-badge-slot="${slot}"]`, badgeText(cam));
  setText(card, `[data-usb-slot="${slot}"]`, usbPort);
  const byPath = cam.by_path || 'none';
  setText(card, `[data-bypath-slot="${slot}"]`, byPath);
  setAttr(card, `[data-bypath-slot="${slot}"]`, 'title', byPath);
  setText(card, `[data-device-slot="${slot}"]`, cam.device || 'none');
  setText(card, `[data-port-slot="${slot}"]`, String(cam.port ?? ''));
  setText(card, `[data-idpath-slot="${slot}"]`, cam.id_path || 'none');
  const img = card.querySelector('img.cam-stream');
  if (img && img.alt !== `${effective} live MJPEG stream`) img.alt = `${effective} live MJPEG stream`;
  const snapshot = card.querySelector(`[data-snapshot-slot="${slot}"]`);
  if (snapshot) { snapshot.href = `/cam${slot}/snapshot`; snapshot.download = `${label}.jpg`; }
  const ui = card.querySelector(`[data-ui-slot="${slot}"]`);
  if (ui) ui.href = cam.ui_url || `/cam${slot}/`;
}
function reconcileCards(cameras) {
  const grid = document.getElementById('gridView');
  if (!grid) return;
  const desired = new Map(cameras.map(cam => [cardStructuralKey(cam), cam]));
  [...grid.querySelectorAll('.cam-card[data-card-key]')].forEach(card => {
    if (!desired.has(card.dataset.cardKey)) { clearRetry(card.dataset.cardKey); card.remove(); }
  });
  let empty = grid.querySelector('.empty');
  if (cameras.length && empty) empty.remove();
  if (!cameras.length && !empty) {
    empty = document.createElement('p'); empty.className = 'empty';
    empty.textContent = 'No active cameras reported by the backend inventory. Waiting for the HIL hardware service…';
    grid.append(empty);
  }
  const existingByKey = new Map();
  grid.querySelectorAll('.cam-card[data-card-key]').forEach(card => existingByKey.set(card.dataset.cardKey, card));
  cameras.forEach((cam, index) => {
    const key = cardStructuralKey(cam);
    let card = existingByKey.get(key);
    if (!card) {
      card = buildCardElement(cam);
      existingByKey.set(key, card);
    } else {
      patchCardElement(card, cam);
    }
    const current = grid.children[index];
    if (current !== card) grid.insertBefore(card, current || null);
  });
}
function patchStereoText(cameras) {
  const bySlot = new Map(cameras.map(cam => [camSlot(cam), cam]));
  [0, 1].forEach(slot => {
    const side = slot === 0 ? 'LEFT' : 'RIGHT';
    const cam = bySlot.get(slot);
    const panel = document.querySelector(`.stereo-panel[data-slot="${slot}"]`);
    if (!panel) return;
    if (!cam) {
      const key = `stereo|${slot}|${side}|missing`;
      if (panel.dataset.cardKey !== key) {
        const replacement = document.createElement('article'); replacement.className = 'stereo-panel missing'; replacement.dataset.slot = String(slot); replacement.dataset.side = side; replacement.dataset.cardKey = key;
        const replacementHeader = document.createElement('header'); replacementHeader.className = 'stereo-head';
        const replacementLabel = document.createElement('span'); replacementLabel.className = 'cam-label'; replacementLabel.dataset.stereoLabelSlot = String(slot); replacementLabel.textContent = `cam${slot}`;
        const replacementBadge = document.createElement('span'); replacementBadge.className = 'badge'; replacementBadge.dataset.stereoBadgeSlot = String(slot); replacementBadge.textContent = `${side} · not attached`;
        replacementHeader.append(replacementLabel, replacementBadge);
        const replacementEmpty = document.createElement('div'); replacementEmpty.className = 'stereo-empty'; replacementEmpty.textContent = `No camera attached in slot cam${slot}.`;
        replacement.append(replacementHeader, replacementEmpty);
        panel.replaceWith(replacement);
      }
      return;
    }
    const key = `stereo|${slot}|${side}|${cardStructuralKey(cam)}`;
    const technical = String(cam.label || `cam${slot}`);
    const effective = effectiveCameraName(cam, slot);
    if (panel.dataset.cardKey !== key) {
      panel.dataset.cardKey = key;
      panel.classList.remove('missing');
      setText(panel, `[data-stereo-label-slot="${slot}"]`, effective);
      setText(panel, `[data-stereo-slot-badge-slot="${slot}"]`, technical);
      setText(panel, `[data-stereo-model-slot="${slot}"]`, cam.model || 'USB V4L2 Camera');
      setText(panel, `[data-stereo-badge-slot="${slot}"]`, `${side} · ${badgeText(cam)}`);
      setText(panel, `[data-stereo-usb-slot="${slot}"]`, cam.usb_port || 'none');
      setText(panel, `[data-stereo-bypath-slot="${slot}"]`, cam.by_path || 'none');
      const img = panel.querySelector('img.stereo-stream');
      if (img) {
        const nextSrc = streamUrlFor(cam);
        if (img.dataset.stream !== nextSrc) img.dataset.stream = nextSrc;
        if (lastMode === 'stereo' && img.getAttribute('src') !== nextSrc) img.setAttribute('src', nextSrc);
        img.alt = `${effective} live stereo stream`;
      }
      const ui = panel.querySelector(`[data-stereo-ui-slot="${slot}"]`);
      if (ui) ui.href = cam.ui_url || `/cam${slot}/`;
    } else {
      setText(panel, `[data-stereo-label-slot="${slot}"]`, effective);
      setText(panel, `[data-stereo-slot-badge-slot="${slot}"]`, technical);
      setText(panel, `[data-stereo-model-slot="${slot}"]`, cam.model || 'USB V4L2 Camera');
      setText(panel, `[data-stereo-badge-slot="${slot}"]`, `${side} · ${badgeText(cam)}`);
      setText(panel, `[data-stereo-usb-slot="${slot}"]`, cam.usb_port || 'none');
      setText(panel, `[data-stereo-bypath-slot="${slot}"]`, cam.by_path || 'none');
      const ui = panel.querySelector(`[data-stereo-ui-slot="${slot}"]`);
      if (ui) ui.href = cam.ui_url || `/cam${slot}/`;
    }
  });
}
async function refreshInventory() {
  try {
    const res = await fetch('/cameras.json', {cache:'no-store'});
    if (!res.ok) return;
    const inv = await res.json();
    const cameras = Array.isArray(inv.cameras) ? inv.cameras : [];
    currentInventoryCameras = cameras;
    const nextKey = inventoryStructuralKey(cameras);
    if (nextKey !== currentStructuralKey) {
      reconcileCards(cameras);
      patchStereoText(cameras);
      currentStructuralKey = nextKey;
    } else {
      const byKey = new Map(cameras.map(cam => [cardStructuralKey(cam), cam]));
      document.querySelectorAll('#gridView .cam-card[data-card-key]').forEach(card => {
        const cam = byKey.get(card.dataset.cardKey);
        if (cam) patchCardElement(card, cam);
      });
      patchStereoText(cameras);
    }
    const pill = document.getElementById('inventoryPill');
    if (pill) pill.textContent = `${inv.count ?? cameras.length} cam · ${inv.fps_tier || 'none'} · ${inv.fps || 0} fps`;
    const up = document.getElementById('updatedPill'); if (up) up.textContent = 'updated ' + (inv.updated_at || '—');
  } catch (e) {}
}
setInterval(refreshInventory, 5000);
async function refreshStates() {
  const cards = document.querySelectorAll('.cam-card[data-slot]');
  let anyOnline = false, anyKnown = false;
  for (const card of cards) {
    const slot = card.dataset.slot;
    try {
      const r = await fetch(`/cam${slot}/state`, {cache:'no-store'});
      if (!r.ok) throw new Error('state');
      const j = await r.json(); const s = j.result?.source || {}; const online = s.online !== false;
      anyKnown = true; if (online) anyOnline = true;
      const dot = card.querySelector('[data-live-dot]'); if (dot) { dot.classList.toggle('online', online); dot.classList.toggle('offline', !online); }
      const fpsEl = card.querySelector(`[data-fps-slot="${slot}"]`); if (fpsEl) fpsEl.textContent = `${Number(s.captured_fps || 0).toFixed(0)} fps`;
      const stEl = card.querySelector(`[data-state-slot="${slot}"]`); if (stEl) stEl.textContent = online ? `${s.resolution?.width || '?'}×${s.resolution?.height || '?'}` : 'offline';
    } catch (e) {
      const dot = card.querySelector('[data-live-dot]'); if (dot) { dot.classList.add('offline'); dot.classList.remove('online'); }
    }
  }
  const gd = document.getElementById('globalLiveDot'), gs = document.getElementById('globalStatus');
  if (gd && gs) { gd.classList.toggle('online', anyOnline); gd.classList.toggle('offline', anyKnown && !anyOnline); gs.textContent = anyOnline ? 'live' : 'no signal'; }
}
function bindExistingRetries() {
  document.querySelectorAll('#gridView .cam-card').forEach(card => {
    const img = card.querySelector('img.cam-stream');
    if (!img || img.dataset.retryBound === '1') return;
    img.dataset.retryBound = '1';
    img.addEventListener('error', () => {
      const cam = currentInventoryCameras.find(item => String(camSlot(item)) === String(card.dataset.slot));
      if (cam) scheduleStreamRetry(cam, img);
    });
  });
}
bindExistingRetries();
refreshStates(); setInterval(refreshStates, 3000);
</script>
</body>
</html>'''


def render_page(inventory: dict, default_mode: str = "grid") -> str:
    raw_cameras = inventory.get("cameras") or []
    cameras = [enrich_camera(c) for c in raw_cameras]
    cards = "\n".join(render_card(c) for c in cameras)
    if not cards:
        cards = '<p class="empty">No active cameras reported by the backend inventory. Waiting for the HIL hardware service…</p>'
    by_slot = {int(c.get("slot", i)) if str(c.get("slot", i)).isdigit() else i: c for i, c in enumerate(cameras)}
    stereo_html = render_stereo_panel(by_slot.get(0), 0, "LEFT") + "\n" + render_stereo_panel(by_slot.get(1), 1, "RIGHT")
    initial_sig = inventory_structural_key(raw_cameras)
    return (PAGE_TEMPLATE
            .replace("__CARDS__", cards)
            .replace("__STEREO__", stereo_html)
            .replace("__COUNT__", _esc(inventory.get("count", len(cameras))))
            .replace("__TIER__", _esc(inventory.get("fps_tier") or "none"))
            .replace("__FPS__", _esc(inventory.get("fps") or 0))
            .replace("__UPDATED__", _esc(inventory.get("updated_at") or "—"))
            .replace("__MODE__", json.dumps("stereo" if default_mode == "stereo" else "grid"))
            .replace("__SIG__", json.dumps(initial_sig).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
            .replace("__CAMERAS__", json.dumps(raw_cameras, sort_keys=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")))


# ---------------------------------------------------------------------------
# HTTP server / proxy
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "HILStudio/2.0"
    protocol_version = "HTTP/1.1"

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None, head: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        if not head:
            self.wfile.write(body)
            self.wfile.flush()

    def _json(self, status: int, payload: dict, extra: dict[str, str] | None = None, head: bool = False) -> None:
        self._send(status, (json.dumps(payload, indent=2) + "\n").encode("utf-8"), "application/json; charset=utf-8", extra, head=head)

    def _read_json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 256 * 1024:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _serve_inventory(self, head: bool = False) -> None:
        _data, body, source = load_inventory()
        self._send(200, body if body.endswith(b"\n") else body + b"\n", "application/json; charset=utf-8", {"X-Inventory-Source": source}, head=head)

    def _serve_grid(self, path: str, query: str, head: bool = False) -> None:
        parsed = urllib.parse.parse_qs(query)
        mode = "stereo" if path == "/stereo" or (parsed.get("mode") or [""])[0] == "stereo" else "grid"
        inv, _raw, _src = load_inventory()
        page = render_page(inv, default_mode=mode).encode("utf-8")
        self._send(200, page, "text/html; charset=utf-8", None, head=head)

    def _proxy_camera(self, slot: int, port: int, upstream_path: str, query: str, head: bool = False) -> None:
        host = backend_host()
        target = upstream_path + (("?" + query) if query else "")
        headers = {"Host": f"{host}:{port}", "User-Agent": "hil-studio-proxy/2.0", "Accept": self.headers.get("Accept", "*/*")}
        if self.headers.get("Range"):
            headers["Range"] = self.headers["Range"]
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request("HEAD" if head else "GET", target, headers=headers)
            resp = conn.getresponse()
        except Exception as exc:
            try: conn.close()
            except Exception: pass
            self._send(502, f"Upstream cam{slot} unavailable: {exc}\n".encode(), "text/plain; charset=utf-8", head=head)
            return
        try:
            self.send_response(resp.status)
            ctype = resp.getheader("Content-Type")
            clen = resp.getheader("Content-Length")
            for k, v in resp.getheaders():
                if k.lower() in HOP_BY_HOP_HEADERS or k.lower() in ("content-type", "content-length"):
                    continue
                self.send_header(k, v)
            if ctype: self.send_header("Content-Type", ctype)
            self.send_header("X-Proxy-Camera", f"cam{slot}")
            self.send_header("Cache-Control", "no-store")
            if clen is not None:
                self.send_header("Content-Length", clen)
            else:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if head: return
            while True:
                chunk = resp.read1(16384) if hasattr(resp, "read1") else resp.read(8192)
                if not chunk: break
                self.wfile.write(chunk); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            pass
        finally:
            try: resp.close()
            except Exception: pass
            try: conn.close()
            except Exception: pass

    def _handle(self, head: bool = False, method: str = "GET") -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"
        query = parsed.query or ""

        if path == "/healthz":
            self._send(200, b"ok\n", "text/plain; charset=utf-8", head=head); return
        if path == "/cameras.json":
            self._serve_inventory(head=head); return
        if path in ("/", "/index.html", "/stereo"):
            self._serve_grid(path, query, head=head); return
        if method == "GET" and path == "/api/calibration":
            payload = calibration_export()
            extra = {"Content-Disposition": 'attachment; filename="hil-calibration.json"'} if urllib.parse.parse_qs(query).get("download") else None
            self._json(200, payload, extra, head=head); return
        if method == "GET" and path == "/api/calibration/presets":
            self._json(200, {"presets": load_state().get("presets", {})}, head=head); return
        if method == "POST" and path == "/api/calibration/presets":
            body = self._read_json_body(); action = str(body.get("action") or "save").lower(); ref = body.get("camera"); name = body.get("name", "")
            try:
                if action == "save": result = save_preset(ref, name)
                elif action == "load": result = load_preset(ref, name)
                elif action == "delete": result = delete_preset(ref, name)
                else: raise ValueError("action must be save, load or delete")
                self._json(200, {"ok": True, **result}); return
            except KeyError as exc:
                self._json(404, {"error": str(exc)}); return
            except ValueError as exc:
                self._json(400, {"error": str(exc)}); return
            except Exception as exc:
                self._json(422, {"error": str(exc)}); return
        if method == "POST" and path == "/api/calibration/copy":
            body = self._read_json_body(); src = body.get("from", "cam0"); dst = body.get("to", "cam1")
            try:
                self._json(200, {"ok": True, **copy_camera_settings(src, dst)}); return
            except ValueError as exc:
                self._json(400, {"error": str(exc)}); return
            except Exception as exc:
                self._json(422, {"error": str(exc)}); return
        if method == "POST" and path == "/api/calibration/reset":
            body = self._read_json_body(); ref = body.get("camera")
            try:
                self._json(200, {"ok": True, **reset_camera_hardware(ref)}); return
            except ValueError as exc:
                self._json(400, {"error": str(exc)}); return
            except Exception as exc:
                self._json(422, {"error": str(exc)}); return
        if path in ("/api/cameras/aliases", "/api/calibration/aliases"):
            if method == "GET":
                self._json(200, {"ok": True, "aliases": load_alias_table()}, head=head); return
            if method == "POST":
                body = self._read_json_body()
                action = str(body.get("action") or "").strip().lower()
                try:
                    if action in ("rename", "set_name", "name"):
                        ref = body.get("camera", body.get("slot", body.get("ref", body.get("from"))))
                        result = rename_camera(ref, body.get("name", body.get("display_name", "")))
                    elif action == "swap":
                        src = body.get("from", body.get("source", body.get("a", body.get("camera"))))
                        dst = body.get("to", body.get("target", body.get("with", body.get("b", body.get("other")))))
                        swap_roles = body.get("swap_roles", body.get("roles", True))
                        if isinstance(swap_roles, str):
                            swap_roles = swap_roles.lower() not in ("0", "false", "no", "off")
                        result = swap_camera_aliases(src, dst, bool(swap_roles))
                    else:
                        raise ValueError("action must be rename or swap")
                    self._json(200, {"ok": True, **result}); return
                except ValueError as exc:
                    self._json(400, {"error": str(exc)}); return
                except Exception as exc:
                    self._json(422, {"error": str(exc)}); return
            self._json(405, {"error": "Method not allowed"}); return
        m_name = re.match(r"^/api/cameras/([^/]+)/name$", path)
        if m_name and method == "POST":
            body = self._read_json_body()
            ref = urllib.parse.unquote(m_name.group(1))
            try:
                result = rename_camera(ref, body.get("name", body.get("display_name", "")))
                self._json(200, {"ok": True, **result}); return
            except ValueError as exc:
                self._json(400, {"error": str(exc)}); return
            except Exception as exc:
                self._json(422, {"error": str(exc)}); return
        m_swap = re.match(r"^/api/cameras/([^/]+)/swap$", path)
        if m_swap and method == "POST":
            body = self._read_json_body()
            ref = urllib.parse.unquote(m_swap.group(1))
            target = body.get("with", body.get("to", body.get("target", body.get("other"))))
            swap_roles = body.get("swap_roles", body.get("roles", True))
            if isinstance(swap_roles, str):
                swap_roles = swap_roles.lower() not in ("0", "false", "no", "off")
            try:
                result = swap_camera_aliases(ref, target, bool(swap_roles))
                self._json(200, {"ok": True, **result}); return
            except ValueError as exc:
                self._json(400, {"error": str(exc)}); return
            except Exception as exc:
                self._json(422, {"error": str(exc)}); return
        m = re.match(r"^/api/cameras/([^/]+)/controls$", path)
        if m:
            ref = urllib.parse.unquote(m.group(1))
            cam, err = _resolve_camera_ref(ref)
            if err:
                self._json(404, {"error": err}); return
            camera_count = len(inventory_cameras())
            if method == "GET":
                ctrl = camera_controls(cam, camera_count=camera_count)
                ctrl["layers"]  # noqa
                self._json(200, ctrl, head=head); return
            if method == "POST":
                body = self._read_json_body()
                state = load_state()
                if isinstance(body.get("values"), dict):
                    values = body["values"]
                elif "control" in body:
                    values = {str(body["control"]): body.get("value")}
                else:
                    self._json(400, {"error": "Provide control/value or values object."}); return
                ctrl = camera_controls(cam, state, camera_count=camera_count)
                defs = {c["id"]: c for layer in ctrl["layers"] for c in layer["controls"]}
                results = []
                for cid, value in order_focus_updates(values):
                    view = defs.get(cid)
                    if view is None:
                        self._json(400, {"error": f"Unknown control: {cid}"}); return
                    if cid == "resolution":
                        try:
                            result = set_camera_resolution(cam, value, state)
                            results.append({
                                "control": cid,
                                "status": "applied",
                                "value": result["value"],
                                "by_path": result["by_path"],
                                "restart": result["restart"],
                            })
                        except ValueError as exc:
                            self._json(400, {"error": str(exc)}); return
                        except Exception as exc:
                            self._json(422, {"error": str(exc)}); return
                        continue
                    if view.get("software"):
                        try:
                            sw = software_state(state, camera_state_key(cam)); sw[cid] = _coerce_software_value(cid, value); save_state(state)
                            results.append({"control": cid, "status": "applied", "value": sw[cid]})
                        except Exception as exc:
                            self._json(400, {"error": str(exc)}); return
                    else:
                        if not view.get("writable"):
                            self._json(422, {"error": view.get("reason") or f"Control {cid} is not writable"}); return
                        try:
                            write_device_control(str(cam.get("device") or ""), cid, value)
                            results.append({"control": cid, "status": "applied"})
                        except ValueError as exc:
                            self._json(400, {"error": str(exc)}); return
                        except Exception as exc:
                            self._json(422, {"error": str(exc)}); return
                updated = camera_controls(cam, state, camera_count=camera_count)
                self._json(200, {"ok": True, "results": results, "controls": updated}); return
            self._json(405, {"error": "Method not allowed"}); return
        slot, upstream = parse_camera_path(path)
        if slot is None:
            if CAM_PATH_RE.match(path):
                self._send(404, b"Unknown camera slot\n", "text/plain; charset=utf-8", head=head)
            else:
                self._send(404, b"Not Found\n", "text/plain; charset=utf-8", head=head)
            return
        if method != "GET" and method != "HEAD":
            self._send(405, b"Method not allowed\n", "text/plain; charset=utf-8"); return
        if upstream is None:
            location = f"/cam{slot}/" + (("?" + query) if query else "")
            self.send_response(302); self.send_header("Location", location); self.send_header("Content-Length", "0"); self.end_headers(); return
        self._proxy_camera(slot, base_ports()[slot], upstream, query, head=head)

    def do_GET(self) -> None:  # noqa: N802
        self._handle(head=False, method="GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle(head=True, method="HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._handle(head=False, method="POST")

    def log_message(self, fmt: str, *args) -> None:
        if args and isinstance(args[0], str) and ("/cameras.json" in args[0] or "/healthz" in args[0]):
            return
        super().log_message(fmt, *args)


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    return Server((host or bind_addr(), port or listen_port()), Handler)


def main() -> None:
    port = listen_port(); host = bind_addr()
    print(f"[hil-studio] listening on {host}:{port} backend={backend_host()} inventory={inventory_url()} ports={base_ports()}", flush=True)
    create_server(host, port).serve_forever()


if __name__ == "__main__":
    main()
