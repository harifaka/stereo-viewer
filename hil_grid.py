#!/usr/bin/env python3
"""Stereo Viewer — HIL Multi-Camera Grid + unbuffered camera proxy.

Stdlib-only companion service for the `hil-esp32-webcam-infra` hardware backend.
It stores/serves the responsive HIL Multi-Camera Grid UI (with a stereo
side-by-side cam0 + cam1 mode) and proxies the upstream ustreamer cameras so
`stereo.tizedes.com` works standalone without buffering MJPEG streams.

Environment:
  CAM_BACKEND_HOST   upstream HIL backend host (default: 100.100.53.30)
  CAM_INVENTORY_URL  upstream /cameras.json URL
                     (default: http://CAM_BACKEND_HOST:8079/cameras.json)
  CAM_BASE_PORTS     comma-separated ustreamer ports for cam0..camN
                     (default: 8080,8081,8082,8083)
  PORT               HTTP listen port (default: 8088)
  BIND_ADDR          HTTP bind address (default: 0.0.0.0)
"""

from __future__ import annotations

import html
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_CAM_BACKEND_HOST = "100.100.53.30"
DEFAULT_CAM_INVENTORY_PORT = 8079
DEFAULT_CAM_BASE_PORTS = "8080,8081,8082,8083"
DEFAULT_PORT = 8088

CAM_PATH_RE = re.compile(r"^/cam(\d+)(/.*)?$")
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
JSON_FALLBACK_EMPTY = {
    "updated_at": None,
    "count": 0,
    "max_cameras": 4,
    "fps_tier": "none",
    "fps": 0,
    "cameras": [],
}


def backend_host() -> str:
    return (os.environ.get("CAM_BACKEND_HOST") or DEFAULT_CAM_BACKEND_HOST).strip()


def parse_base_ports(raw: str | None = None) -> list[int]:
    value = raw if raw is not None else os.environ.get("CAM_BASE_PORTS", DEFAULT_CAM_BASE_PORTS)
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
    return ports or [int(p) for p in DEFAULT_CAM_BASE_PORTS.split(",")]


def base_ports() -> list[int]:
    return parse_base_ports()


def listen_port() -> int:
    try:
        port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    except ValueError:
        return DEFAULT_PORT
    return port if 1 <= port <= 65535 else DEFAULT_PORT


def bind_addr() -> str:
    return os.environ.get("BIND_ADDR", "0.0.0.0")


def inventory_url() -> str:
    raw = (os.environ.get("CAM_INVENTORY_URL") or "").strip()
    host = backend_host()
    if not raw:
        return f"http://{host}:{DEFAULT_CAM_INVENTORY_PORT}/cameras.json"
    parsed = urllib.parse.urlsplit(raw)
    # Accept the shorthand from older docs (http://100.100.53) and fill in the
    # configured backend host + inventory port/path.
    if parsed.hostname == "100.100.53" or (
        parsed.scheme
        and parsed.hostname
        and parsed.port is None
        and (not parsed.path or parsed.path == "/")
    ):
        effective_host = host if parsed.hostname in (None, "100.100.53") else parsed.hostname
        return f"{parsed.scheme or 'http'}://{effective_host}:{DEFAULT_CAM_INVENTORY_PORT}/cameras.json"
    return raw


def parse_camera_path(path: str) -> tuple[int | None, str | None]:
    """Return (slot, upstream_path) for /camN[...] paths, or (None, None)."""
    match = CAM_PATH_RE.match(path)
    if not match:
        return None, None
    slot = int(match.group(1))
    rest = match.group(2) or ""
    if slot < 0 or slot >= len(base_ports()):
        return None, None
    if rest == "":
        return slot, None  # caller redirects /camN -> /camN/
    return slot, rest


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def sysfs_camera_info(device_path: str) -> dict[str, str]:
    """Best-effort USB model/manufacturer/serial lookup for a /dev/videoN node."""
    if not device_path:
        return {}
    devname = Path(device_path).name
    if not devname.startswith("video"):
        return {}
    class_dir = Path("/sys/class/video4linux") / devname / "device"
    try:
        resolved = class_dir.resolve(strict=True)
    except OSError:
        return {}
    usb_dir = resolved.parent
    manufacturer = _read_text(usb_dir / "manufacturer")
    product = _read_text(usb_dir / "product")
    serial = _read_text(usb_dir / "serial")
    vendor_id = _read_text(usb_dir / "idVendor")
    product_id = _read_text(usb_dir / "idProduct")
    model = " ".join(part for part in (manufacturer, product) if part).strip()
    info: dict[str, str] = {}
    if model:
        info["model"] = model
    if manufacturer:
        info["manufacturer"] = manufacturer
    if product:
        info["product"] = product
    if serial:
        info["serial"] = serial
    if vendor_id:
        info["vendor_id"] = vendor_id
    if product_id:
        info["product_id"] = product_id
    return info


def enrich_camera(cam: dict) -> dict:
    enriched = dict(cam)
    info = sysfs_camera_info(str(cam.get("device") or ""))
    for key, value in info.items():
        enriched.setdefault(key, value)
    if not enriched.get("model"):
        enriched["model"] = "USB V4L2 Camera"
    return enriched


def _normalize_inventory(data: object) -> dict:
    if not isinstance(data, dict):
        raise ValueError("inventory must be a JSON object")
    cameras = data.get("cameras")
    if not isinstance(cameras, list):
        cameras = []
    result = dict(data)
    result["cameras"] = [cam for cam in cameras if isinstance(cam, dict)]
    if "count" not in result:
        result["count"] = len(result["cameras"])
    return result


def fetch_upstream_inventory(timeout: float = 4.0) -> tuple[dict, bytes]:
    """Fetch /cameras.json from the HIL backend; returns (parsed, raw_bytes)."""
    url = inventory_url()
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "stereo-viewer-hil-grid/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(4 * 1024 * 1024)
    parsed = _normalize_inventory(json.loads(raw.decode("utf-8")))
    return parsed, raw


def probe_fallback_inventory(timeout: float = 1.5) -> dict:
    """Build a minimal inventory by probing ustreamer /state when upstream JSON fails."""
    host = backend_host()
    ports = base_ports()
    cameras: list[dict] = []
    for slot, port in enumerate(ports):
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/state", timeout=timeout) as resp:
                payload = json.loads(resp.read(256 * 1024).decode("utf-8"))
        except Exception:
            continue
        result = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            continue
        source = result.get("source") if isinstance(result.get("source"), dict) else {}
        if source.get("online") is False:
            continue
        resolution = source.get("resolution") if isinstance(source.get("resolution"), dict) else {}
        encoder = result.get("encoder") if isinstance(result.get("encoder"), dict) else {}
        enc_type = str(encoder.get("type") or "CPU")
        fps = source.get("desired_fps") or 0
        cameras.append(
            {
                "slot": slot,
                "label": f"cam{slot}",
                "by_path": "unknown (inventory unavailable)",
                "usb_port": "unknown",
                "id_path": "unknown",
                "device": f"{host}:{port}",
                "source": "state-probe",
                "port": port,
                "format": "MJPEG" if enc_type == "HW" else "V4L2",
                "encoder": enc_type,
                "fps": int(fps) if isinstance(fps, (int, float)) else 0,
                "resolution": f"{resolution.get('width', '?')}x{resolution.get('height', '?')}",
                "stream_url": f"/cam{slot}/stream",
                "ui_url": f"/cam{slot}/",
            }
        )
    return {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": len(cameras),
        "max_cameras": len(ports),
        "fps_tier": "unknown",
        "fps": cameras[0]["fps"] if cameras else 0,
        "cameras": cameras,
    }


def load_inventory() -> tuple[dict, bytes, str]:
    """Return (inventory_data, response_bytes, source)."""
    try:
        data, raw = fetch_upstream_inventory()
        return data, raw, "upstream"
    except Exception:
        fallback = probe_fallback_inventory()
        body = (json.dumps(fallback, indent=2) + "\n").encode("utf-8")
        return fallback, body, "fallback"


def _esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def _badge(cam: dict) -> str:
    return " · ".join(
        _esc(part)
        for part in (
            cam.get("format") or "?",
            f"{cam.get('fps', '?')} fps",
            cam.get("encoder") or "?",
            cam.get("resolution") or "?",
        )
    )


def render_camera_card(cam: dict) -> str:
    slot = int(cam.get("slot", 0)) if str(cam.get("slot", "0")).isdigit() else 0
    label = _esc(cam.get("label") or f"cam{slot}")
    model = _esc(cam.get("model") or "USB V4L2 Camera")
    stream_url = _esc(cam.get("stream_url") or f"/cam{slot}/stream")
    ui_url = _esc(cam.get("ui_url") or f"/cam{slot}/")
    by_path = _esc(cam.get("by_path") or "none")
    usb_port = _esc(cam.get("usb_port") or "none")
    id_path = _esc(cam.get("id_path") or "none")
    device = _esc(cam.get("device") or "none")
    port = _esc(cam.get("port") or "")
    serial = _esc(cam.get("serial") or "")
    serial_html = f'<div><span class="k">serial:</span> <code>{serial}</code></div>' if serial else ""
    return f'''<article class="card" data-slot="{slot}">
  <header class="card-head">
    <div class="card-title">
      <span class="cam-label">{label}</span>
      <span class="model">{model}</span>
    </div>
    <span class="badge">{_badge(cam)}</span>
  </header>
  <div class="stream-wrap"><img src="{stream_url}" alt="{label} live MJPEG stream" loading="eager"></div>
  <div class="meta">
    <div><span class="k">by-path:</span> <code>{by_path}</code></div>
    <div><span class="k">USB port:</span> <code>{usb_port}</code> &middot; <span class="k">device:</span> <code>{device}</code> &middot; <span class="k">stream port:</span> <code>{port}</code></div>
    <div><span class="k">ID_PATH:</span> <code>{id_path}</code></div>
    {serial_html}
  </div>
  <a class="ui-link" href="{ui_url}">Open {label} full ustreamer control UI (exposure / focus) &rarr;</a>
</article>'''


def render_stereo_panel(cam: dict | None, slot: int, side: str) -> str:
    if cam is None:
        return f'''<article class="stereo-panel missing">
  <header class="stereo-head"><span class="cam-label">cam{slot}</span><span class="badge">{side} · not attached</span></header>
  <div class="stereo-empty">No camera attached in slot cam{slot}.</div>
</article>'''
    label = _esc(cam.get("label") or f"cam{slot}")
    model = _esc(cam.get("model") or "USB V4L2 Camera")
    stream_url = _esc(cam.get("stream_url") or f"/cam{slot}/stream")
    ui_url = _esc(cam.get("ui_url") or f"/cam{slot}/")
    by_path = _esc(cam.get("by_path") or "none")
    usb_port = _esc(cam.get("usb_port") or "none")
    return f'''<article class="stereo-panel" data-slot="{slot}">
  <header class="stereo-head">
    <div class="card-title"><span class="cam-label">{label}</span> <span class="model">{model}</span></div>
    <span class="badge">{_esc(side)} &middot; {_badge(cam)}</span>
  </header>
  <div class="stream-wrap stereo-wrap"><img data-stream="{stream_url}" alt="{label} live stereo stream" loading="lazy"></div>
  <div class="meta">
    <div><span class="k">by-path:</span> <code>{by_path}</code> &middot; <span class="k">USB port:</span> <code>{usb_port}</code></div>
  </div>
  <a class="ui-link" href="{ui_url}">Open {label} full ustreamer control UI &rarr;</a>
</article>'''


def render_page(inventory: dict, default_mode: str = "grid") -> str:
    raw_cameras = inventory.get("cameras") or []
    cameras = [enrich_camera(cam) for cam in raw_cameras]
    cards = "\n".join(render_camera_card(cam) for cam in cameras)
    if not cards:
        cards = (
            '<p class="empty">No active cameras found. Waiting for the HIL backend '
            'at <code>/cameras.json</code> to report capture nodes&hellip;</p>'
        )
    by_slot = {int(cam.get("slot", i)) if str(cam.get("slot", i)).isdigit() else i: cam for i, cam in enumerate(cameras)}
    stereo_html = render_stereo_panel(by_slot.get(0), 0, "LEFT") + "\n" + render_stereo_panel(by_slot.get(1), 1, "RIGHT")
    updated = _esc(inventory.get("updated_at") or "—")
    count = _esc(inventory.get("count", len(cameras)))
    tier = _esc(inventory.get("fps_tier") or "none")
    fps = _esc(inventory.get("fps") or 0)
    initial_sig = json.dumps(raw_cameras, sort_keys=True)
    initial_sig_js = json.dumps(initial_sig).replace("</", "<\\/")
    mode = "stereo" if default_mode == "stereo" else "grid"
    grid_hidden = " hidden" if mode == "stereo" else ""
    stereo_hidden = "" if mode == "stereo" else " hidden"
    grid_btn_cls = "mode-btn active" if mode == "grid" else "mode-btn"
    stereo_btn_cls = "mode-btn active" if mode == "stereo" else "mode-btn"
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HIL Multi-Camera Grid · Stereo Viewer</title>
<style>
  :root {{ color-scheme: dark; --bg:#0f1115; --panel:#171a21; --border:#2a2f3a; --text:#e7eaf0; --muted:#9aa4b2; --accent:#5aa9ff; --accent2:#9b8cff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:16px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header.page {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px; }}
  .brand h1 {{ font-size:1.2rem; margin:0; }}
  .brand .sub {{ color:var(--muted); font-size:.78rem; margin-top:3px; }}
  .toolbar {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .mode-btn {{ background:#1b2029; color:var(--text); border:1px solid var(--border); border-radius:999px; padding:7px 12px; cursor:pointer; font-size:.82rem; }}
  .mode-btn.active {{ background:#1e3a5f; border-color:#3b6ea5; color:#d9ecff; }}
  .status {{ color:var(--muted); font-size:.78rem; width:100%; }}
  .grid {{ display:grid; gap:14px; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); }}
  .stereo-grid {{ display:grid; gap:14px; grid-template-columns:repeat(2, minmax(0, 1fr)); }}
  @media (max-width: 760px) {{ .stereo-grid {{ grid-template-columns:1fr; }} }}
  .card, .stereo-panel {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }}
  .card-head, .stereo-head {{ display:flex; align-items:center; justify-content:space-between; gap:8px; padding:10px 12px; border-bottom:1px solid var(--border); flex-wrap:wrap; }}
  .card-title {{ display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; }}
  .cam-label {{ font-weight:700; font-size:1rem; color:#fff; }}
  .model {{ color:#b9d9ff; font-size:.82rem; }}
  .badge {{ background:#1e2a3a; color:#b9d9ff; border:1px solid #2f4560; border-radius:999px; padding:2px 8px; font-size:.74rem; white-space:nowrap; }}
  .stream-wrap {{ background:#000; aspect-ratio:4/3; display:flex; align-items:center; justify-content:center; }}
  .stream-wrap img {{ width:100%; height:100%; object-fit:contain; display:block; }}
  .stereo-wrap {{ aspect-ratio:4/3; }}
  .meta {{ padding:9px 12px; font-size:.76rem; color:var(--muted); display:flex; flex-direction:column; gap:4px; overflow-wrap:anywhere; }}
  .meta code {{ color:#c9d6e8; background:#11151c; padding:1px 4px; border-radius:4px; }}
  .meta .k {{ color:#8b98aa; }}
  .ui-link {{ display:block; padding:9px 12px; border-top:1px solid var(--border); color:var(--accent); text-decoration:none; font-size:.84rem; }}
  .ui-link:hover {{ background:#1d2430; }}
  .empty, .stereo-empty {{ color:var(--muted); padding:24px; border:1px dashed var(--border); border-radius:10px; }}
  .stereo-head .badge {{ border-color:#4a3d78; color:#d9d0ff; background:#241f3a; }}
</style>
</head>
<body data-default-mode="{mode}">
<header class="page">
  <div class="brand">
    <h1>HIL Multi-Camera Grid</h1>
    <div class="sub">Live MJPEG grid + stereo side-by-side viewer ({count} active camera(s), {tier} tier, {fps} fps)</div>
  </div>
  <div class="toolbar">
    <button type="button" class="{grid_btn_cls}" id="btn-grid" data-mode="grid">Grid</button>
    <button type="button" class="{stereo_btn_cls}" id="btn-stereo" data-mode="stereo">Stereo side-by-side (cam0 + cam1)</button>
  </div>
  <div class="status" id="status">Updated {updated} &middot; {count} camera(s) &middot; {tier} tier ({fps} fps)</div>
</header>
<main class="grid" id="grid-view"{grid_hidden}>
{cards}
</main>
<section class="stereo-grid" id="stereo-view"{stereo_hidden} aria-label="Stereo side-by-side view">
{stereo_html}
</section>
<script>
const initialMode = {json.dumps(mode)};
let lastInventorySig = {initial_sig_js};
function setMode(mode, push) {{
  const stereo = mode === 'stereo';
  const gridView = document.getElementById('grid-view');
  const stereoView = document.getElementById('stereo-view');
  if (gridView) gridView.hidden = stereo;
  if (stereoView) stereoView.hidden = !stereo;
  document.querySelectorAll('.mode-btn').forEach(function (btn) {{
    btn.classList.toggle('active', btn.dataset.mode === mode);
  }});
  if (stereo) {{
    document.querySelectorAll('#stereo-view img[data-stream]').forEach(function (img) {{
      if (!img.getAttribute('src')) img.setAttribute('src', img.dataset.stream);
    }});
  }}
  if (push) {{
    try {{
      const url = new URL(window.location.href);
      if (mode === 'stereo') url.searchParams.set('mode', 'stereo'); else url.searchParams.delete('mode');
      window.history.replaceState(null, '', url.toString());
    }} catch (e) {{}}
  }}
}}
document.querySelectorAll('.mode-btn').forEach(function (btn) {{
  btn.addEventListener('click', function () {{ setMode(btn.dataset.mode, true); }});
}});
setMode(initialMode, false);
async function refreshInventory() {{
  try {{
    const res = await fetch('/cameras.json', {{cache: 'no-store'}});
    if (!res.ok) return;
    const inv = await res.json();
    const cams = inv.cameras || [];
    const sig = JSON.stringify(cams);
    if (sig !== lastInventorySig) {{ location.reload(); return; }}
    const status = document.getElementById('status');
    if (status) status.textContent = 'Updated ' + (inv.updated_at || '—') + ' · ' + (inv.count || cams.length) + ' camera(s) · ' + (inv.fps_tier || 'none') + ' tier (' + (inv.fps || 0) + ' fps)';
  }} catch (e) {{ /* keep last UI on transient errors */ }}
}}
setInterval(refreshInventory, 5000);
</script>
</body>
</html>
'''


class Handler(BaseHTTPRequestHandler):
    server_version = "StereoViewerHILGrid/1.0"
    protocol_version = "HTTP/1.1"

    def _send(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None, head: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if not head:
            self.wfile.write(body)
            self.wfile.flush()

    def _serve_inventory(self, head: bool = False) -> None:
        _data, body, source = load_inventory()
        self._send(
            200,
            body if body.endswith(b"\n") else body + b"\n",
            "application/json; charset=utf-8",
            {"X-Inventory-Source": source},
            head=head,
        )

    def _serve_grid(self, path: str, query: str, head: bool = False) -> None:
        parsed = urllib.parse.parse_qs(query)
        mode = "stereo" if path == "/stereo" or (parsed.get("mode") or [""])[0] == "stereo" else "grid"
        inventory, _raw, source = load_inventory()
        page = render_page(inventory, default_mode=mode).encode("utf-8")
        self._send(200, page, "text/html; charset=utf-8", {"X-Inventory-Source": source}, head=head)

    def _proxy_camera(self, slot: int, port: int, upstream_path: str, query: str, head: bool = False) -> None:
        host = backend_host()
        target = upstream_path + (("?" + query) if query else "")
        upstream_headers = {
            "Host": f"{host}:{port}",
            "User-Agent": "stereo-viewer-hil-proxy/1.0",
            "Accept": self.headers.get("Accept", "*/*"),
        }
        if self.headers.get("Range"):
            upstream_headers["Range"] = self.headers["Range"]
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request("HEAD" if head else "GET", target, headers=upstream_headers)
            resp = conn.getresponse()
        except Exception as exc:
            try:
                conn.close()
            except Exception:
                pass
            body = f"Upstream camera cam{slot} unavailable: {exc}\n".encode("utf-8")
            self._send(502, body, "text/plain; charset=utf-8", head=head)
            return

        try:
            self.send_response(resp.status)
            content_type = resp.getheader("Content-Type")
            content_length = resp.getheader("Content-Length")
            for key, value in resp.getheaders():
                lower = key.lower()
                if lower in HOP_BY_HOP_HEADERS or lower in ("content-type", "content-length"):
                    continue
                self.send_header(key, value)
            if content_type:
                self.send_header("Content-Type", content_type)
            self.send_header("X-Proxy-Camera", f"cam{slot}")
            self.send_header("Cache-Control", "no-store")
            if content_length is not None:
                self.send_header("Content-Length", content_length)
            else:
                # Streaming response without a length (MJPEG): close-delimited,
                # write+flush each chunk immediately so Traefik/clients see no buffering.
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if head:
                return

            if hasattr(resp, "read1"):
                while True:
                    chunk = resp.read1(16384)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:  # pragma: no cover - Python 3.11 HTTPResponse has read1
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            pass
        finally:
            try:
                resp.close()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

    def _handle(self, head: bool = False) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"
        query = parsed.query or ""

        if path == "/healthz":
            self._send(200, b"ok\n", "text/plain; charset=utf-8", head=head)
            return
        if path == "/cameras.json":
            self._serve_inventory(head=head)
            return
        if path in ("/", "/index.html", "/stereo"):
            self._serve_grid(path, query, head=head)
            return

        slot, upstream_path = parse_camera_path(path)
        if slot is None:
            # Invalid slot or path
            if CAM_PATH_RE.match(path):
                self._send(404, b"Unknown camera slot\n", "text/plain; charset=utf-8", head=head)
            else:
                self._send(404, b"Not Found\n", "text/plain; charset=utf-8", head=head)
            return
        if upstream_path is None:
            # Redirect /camN -> /camN/ so relative links in ustreamer HTML work.
            location = f"/cam{slot}/" + (("?" + query) if query else "")
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        port = base_ports()[slot]
        self._proxy_camera(slot, port, upstream_path, query, head=head)

    def do_GET(self) -> None:  # noqa: N802
        self._handle(head=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle(head=True)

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
    port = listen_port()
    host = bind_addr()
    print(
        f"[stereo-viewer] listening on {host}:{port} "
        f"backend={backend_host()} inventory={inventory_url()} ports={base_ports()}",
        flush=True,
    )
    create_server(host, port).serve_forever()


if __name__ == "__main__":
    main()
