"""Stdlib tests for HIL Studio webcam-layer (grid, proxy, control schema, presets)."""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import hil_grid

SAMPLE_FORMATS = """ioctl: VIDIOC_ENUM_FMT
\tType: Video Capture

\t[0]: 'YUYV' (YUYV 4:2:2)
\t\tSize: Discrete 640x480
\t\t\tInterval: Discrete 0.033s (30.000 fps)
\t\tSize: Discrete 1920x1080
\t\t\tInterval: Discrete 0.200s (5.000 fps)
\t[1]: 'MJPG' (Motion-JPEG, compressed)
\t\tSize: Discrete 1920x1080
\t\t\tInterval: Discrete 0.100s (10.000 fps)
\t\tSize: Discrete 640x480
\t\t\tInterval: Discrete 0.033s (30.000 fps)
\t\tSize: Discrete 1280x720
\t\t\tInterval: Discrete 0.067s (15.000 fps)
"""

SAMPLE_CTLS = """User Controls

                     brightness 0x00980900 (int)    : min=0 max=100 step=1 default=50 value=60
                       contrast 0x00980901 (int)    : min=0 max=100 step=1 default=40 value=40
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=1 value=2 (60 Hz)
\t\t\t\t0: Disabled
\t\t\t\t1: 50 Hz
\t\t\t\t2: 60 Hz
Camera Controls

                 focus_absolute 0x009a090a (int)    : min=0 max=1023 step=1 default=0 value=143 flags=inactive
     focus_automatic_continuous 0x009a090c (bool)   : default=1 value=1
"""


class _FakeUpstream(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/cameras.json":
            body = json.dumps({
                "updated_at": "2026-01-01T00:00:00Z", "count": 2, "fps_tier": "dual", "fps": 15,
                "cameras": [
                    {"slot": 0, "label": "cam0", "by_path": "/dev/v4l/by-path/pci-a", "usb_port": "1-1", "id_path": "pci-a", "device": "/dev/video99", "port": 8080, "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480", "stream_url": "/cam0/stream", "ui_url": "/cam0/"},
                    {"slot": 1, "label": "cam1", "by_path": "/dev/v4l/by-path/pci-b", "usb_port": "1-4", "id_path": "pci-b", "device": "/dev/video98", "port": 8081, "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480", "stream_url": "/cam1/stream", "ui_url": "/cam1/"},
                ],
            }).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == "/state":
            body = b'{"ok": true, "result": {"source": {"online": true, "desired_fps": 15, "captured_fps": 15, "resolution": {"width": 640, "height": 480}}, "encoder": {"type": "HW"}}}'
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=boundarydonotcross")
            self.end_headers()
            self.wfile.write(b"--boundarydonotcross\r\nContent-Type: image/jpeg\r\n\r\nFAKE"); self.wfile.flush()
            self.close_connection = True
        else:
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()

    def log_message(self, fmt, *args):
        return


def _post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class HilGridTests(unittest.TestCase):
    def test_parse_ports_and_inventory_url(self):
        self.assertEqual(hil_grid.parse_base_ports("8080,8081,8082,8083"), [8080, 8081, 8082, 8083])
        self.assertEqual(hil_grid.parse_base_ports("9000, bad, 9001"), [9000, 9001])
        self.assertEqual(hil_grid.parse_base_ports(""), [8080, 8081, 8082, 8083])
        old = os.environ.copy()
        try:
            os.environ.pop("CAM_INVENTORY_URL", None)
            os.environ["BACKEND_HOST"] = "10.0.0.5"
            os.environ.pop("BACKEND_INVENTORY_PORT", None)
            self.assertEqual(hil_grid.inventory_url(), "http://10.0.0.5:8079/cameras.json")
            os.environ["CAM_INVENTORY_URL"] = "http://example.test:9999/custom.json"
            self.assertEqual(hil_grid.inventory_url(), "http://example.test:9999/custom.json")
        finally:
            os.environ.clear(); os.environ.update(old)

    def test_v4l2_parser_and_control_schema(self):
        raw = hil_grid.parse_v4l2_ctrl_output(SAMPLE_CTLS)
        self.assertEqual(raw["brightness"]["value"], 60)
        self.assertEqual(raw["brightness"]["min"], 0)
        self.assertEqual(raw["power_line_frequency"]["type"], "menu")
        self.assertEqual([m["label"] for m in raw["power_line_frequency"]["menu"]], ["Disabled", "50 Hz", "60 Hz"])
        self.assertTrue(raw["focus_absolute"]["inactive"])
        self.assertEqual(raw["focus_absolute"]["section"], "Camera Controls")
        self.assertEqual(raw["focus_automatic_continuous"]["section"], "Camera Controls")
        state = {"version": 1, "cameras": {}, "presets": {}}
        view = hil_grid._control_view(hil_grid.CONTROL_DEFS["brightness"], raw, "key", state, None)
        self.assertTrue(view["supported"]); self.assertTrue(view["writable"]); self.assertEqual(view["value"], 60)
        focus = hil_grid._control_view(hil_grid.CONTROL_DEFS["focus_absolute"], raw, "key", state, None)
        self.assertTrue(focus["reported"]); self.assertTrue(focus["supported"]); self.assertTrue(focus["writable"])
        self.assertTrue(focus["inactive"]); self.assertIsNone(focus["reason"]); self.assertEqual(focus["value"], 143)
        missing = hil_grid._control_view(hil_grid.CONTROL_DEFS["gain"], raw, "key", state, None)
        self.assertFalse(missing["supported"]); self.assertEqual(missing["reason"], "Not reported by sensor")
        fauto = hil_grid._control_view(hil_grid.CONTROL_DEFS["focus_auto"], raw, "key", state, None)
        self.assertTrue(fauto["supported"]); self.assertTrue(fauto["value"])
        self.assertEqual(fauto["v4l2_name"], "focus_automatic_continuous")
        orient = hil_grid._control_view(hil_grid.CONTROL_DEFS["orientation"], raw, "key", state, None)
        self.assertTrue(orient["supported"]); self.assertEqual(orient["value"], 0)
        role = hil_grid._control_view(hil_grid.CONTROL_DEFS["stereo_role"], raw, "key", state, None)
        self.assertEqual(role["value"], "unassigned")

    def test_focus_legacy_alias_inactive_visible_and_auto_disable_before_absolute(self):
        legacy_ctls = """User Controls

                     brightness 0x00980900 (int)    : min=0 max=100 step=1 default=50 value=60
Camera Controls

                 focus_absolute 0x009a090a (int)    : min=0 max=1023 step=1 default=0 value=111 flags=inactive
                      focus_auto 0x009a0901 (bool)   : default=1 value=1
"""
        raw = hil_grid.parse_v4l2_ctrl_output(legacy_ctls)
        self.assertEqual(raw["focus_auto"]["section"], "Camera Controls")
        self.assertTrue(raw["focus_auto"]["value"])
        state = {"version": 1, "cameras": {}, "presets": {}}
        focus = hil_grid._control_view(hil_grid.CONTROL_DEFS["focus_absolute"], raw, "key", state, None)
        self.assertTrue(focus["supported"]); self.assertTrue(focus["writable"])
        self.assertEqual(focus["v4l2_name"], "focus_absolute")
        fauto = hil_grid._control_view(hil_grid.CONTROL_DEFS["focus_auto"], raw, "key", state, None)
        self.assertTrue(fauto["supported"]); self.assertEqual(fauto["v4l2_name"], "focus_auto")

        calls = []
        def fake_run(args, timeout=3.0):
            calls.append(args)
            return 0, "", ""
        with mock.patch.object(hil_grid, "read_device_controls", return_value=(raw, None)), \
                mock.patch.object(hil_grid.os.path, "exists", return_value=True), \
                mock.patch.object(hil_grid, "_run_v4l2", side_effect=fake_run):
            hil_grid.write_device_control("/dev/video0", "focus_absolute", 321)
            hil_grid.write_device_control("/dev/video0", "focus_auto", False)
        self.assertEqual(calls[0:2], [
            ["/dev/video0", "--set-ctrl=focus_auto=0"],
            ["/dev/video0", "--set-ctrl=focus_absolute=321"],
        ])
        self.assertEqual(calls[2], ["/dev/video0", "--set-ctrl=focus_auto=0"])

        modern_ctls = SAMPLE_CTLS
        modern = hil_grid.parse_v4l2_ctrl_output(modern_ctls)
        calls.clear()
        with mock.patch.object(hil_grid, "read_device_controls", return_value=(modern, None)), \
                mock.patch.object(hil_grid.os.path, "exists", return_value=True), \
                mock.patch.object(hil_grid, "_run_v4l2", side_effect=fake_run):
            hil_grid.write_device_control("/dev/video0", "focus_absolute", 500)
        self.assertEqual(calls, [
            ["/dev/video0", "--set-ctrl=focus_automatic_continuous=0"],
            ["/dev/video0", "--set-ctrl=focus_absolute=500"],
        ])
        self.assertEqual([item[0] for item in hil_grid.order_focus_updates({"focus_auto": 1, "brightness": 3, "focus_absolute": 500})],
                         ["focus_absolute", "brightness", "focus_auto"])

    def test_parse_formats_ext_filters_active_format_and_sorts_modes(self):
        mjpeg = hil_grid.parse_v4l2_formats_output(SAMPLE_FORMATS, "MJPEG")
        self.assertEqual([m["resolution"] for m in mjpeg], ["640x480", "1280x720", "1920x1080"])
        self.assertEqual([m["max_fps"] for m in mjpeg], [30, 15, 10])
        self.assertEqual(mjpeg[2]["format"], "MJPG")
        yuyv = hil_grid.parse_v4l2_formats_output(SAMPLE_FORMATS, "YUYV")
        self.assertEqual([m["resolution"] for m in yuyv], ["640x480", "1920x1080"])
        self.assertEqual([m["max_fps"] for m in yuyv], [30, 5])
        self.assertEqual([m["resolution"] for m in hil_grid.parse_v4l2_formats_output(SAMPLE_FORMATS)],
                         ["640x480", "1280x720", "1920x1080"])

    def test_resolution_override_persists_by_path_and_validates_modes(self):
        old = os.environ.copy()
        tmpdir = tempfile.mkdtemp(prefix="hil-res-test-")
        try:
            os.environ["CAMERA_RESOLUTION_STATE_FILE"] = os.path.join(tmpdir, "resolutions.json")
            os.environ["CALIBRATION_STATE_FILE"] = os.path.join(tmpdir, "calibration.json")
            os.environ["V4L2_BRIDGE_URL"] = ""
            os.environ["USTREAMER_RESOLUTION_STATE"] = os.environ["CAMERA_RESOLUTION_STATE_FILE"]
            cam = {
                "slot": 1, "label": "cam1", "by_path": "/dev/v4l/by-path/test-cam1",
                "device": "/dev/video1", "format": "MJPEG", "resolution": "640x480", "fps": 10,
                "modes": [
                    {"resolution": "640x480", "max_fps": 30},
                    {"resolution": "1280x720", "max_fps": 15},
                    {"resolution": "1920x1080", "max_fps": 10},
                ],
            }
            result = hil_grid.set_camera_resolution(cam, "1280x720")
            self.assertTrue(result["restart"])
            self.assertEqual(result["by_path"], "/dev/v4l/by-path/test-cam1")
            with open(os.environ["CAMERA_RESOLUTION_STATE_FILE"], encoding="utf-8") as handle:
                state = json.load(handle)
            self.assertEqual(state["resolutions"]["/dev/v4l/by-path/test-cam1"], "1280x720")
            self.assertEqual(hil_grid.load_resolution_overrides(), {"/dev/v4l/by-path/test-cam1": "1280x720"})
            same = hil_grid.set_camera_resolution(cam, "1280x720")
            self.assertFalse(same["restart"])
            with self.assertRaises(ValueError):
                hil_grid.set_camera_resolution(cam, "3840x2160")
            ctrl = hil_grid.camera_controls(cam, camera_count=4)
            resolution_control = next(c for layer in ctrl["layers"] for c in layer["controls"] if c["id"] == "resolution")
            self.assertEqual(resolution_control["value"], "1280x720")
            self.assertIn("USB 2.0 shared bandwidth", resolution_control["hint"] or "")
            self.assertEqual(ctrl["supported_resolutions"], ["640x480", "1280x720", "1920x1080"])
        finally:
            os.environ.clear(); os.environ.update(old)

    def test_allowlist_rejects_bad_input_without_shell(self):
        with self.assertRaises(ValueError):
            hil_grid.write_device_control("/dev/video0; rm -rf /", "brightness", 10)
        with self.assertRaises(ValueError):
            hil_grid.write_device_control("/dev/video0", "not_a_control", 1)
        with self.assertRaises(ValueError):
            hil_grid._preset_key("bad/name")

    def test_server_grid_proxy_controls_presets_and_export(self):
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
        uport = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        old = os.environ.copy()
        tmpdir = tempfile.mkdtemp(prefix="hil-test-")
        try:
            os.environ["BACKEND_HOST"] = "127.0.0.1"
            os.environ["BACKEND_CAM_PORTS"] = f"{uport},{uport}"
            os.environ["CAM_INVENTORY_URL"] = f"http://127.0.0.1:{uport}/cameras.json"
            os.environ["CALIBRATION_STATE_FILE"] = os.path.join(tmpdir, "calibration.json")
            os.environ["V4L2_BRIDGE_URL"] = ""
            server = hil_grid.create_server("127.0.0.1", 0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(base + "/healthz", timeout=3) as r:
                    self.assertEqual(r.status, 200); self.assertEqual(r.read().strip(), b"ok")
                with urllib.request.urlopen(base + "/cameras.json", timeout=3) as r:
                    self.assertEqual(r.status, 200); self.assertEqual(json.loads(r.read())["count"], 2)
                with urllib.request.urlopen(base + "/", timeout=3) as r:
                    page = r.read().decode()
                    for token in ("HIL Studio", "cam0", "cam1", "by-path", "15 fps", "MJPEG", "Layer 1", "Exposure", "api/calibration"):
                        self.assertIn(token, page)
                with urllib.request.urlopen(base + "/cam0/stream", timeout=3) as r:
                    self.assertEqual(r.status, 200); self.assertIn(b"--boundarydonotcross", r.read(128))
                with urllib.request.urlopen(base + "/api/cameras/0/controls", timeout=3) as r:
                    ctrl = json.loads(r.read())
                    self.assertEqual(len(ctrl["layers"]), 3)
                    self.assertFalse(ctrl["accessible"])
                    names = [c["id"] for l in ctrl["layers"] for c in l["controls"]]
                    self.assertIn("orientation", names); self.assertIn("white_balance_temperature", names)
                # software control update
                status, body = _post_json(base + "/api/cameras/0/controls", {"control": "orientation", "value": 90})
                self.assertEqual(status, 200)
                orient = next(c for l in body["controls"]["layers"] for c in l["controls"] if c["id"] == "orientation")
                self.assertEqual(orient["value"], 90)
                # unknown control rejected, unsupported hardware rejected
                status, _ = _post_json(base + "/api/cameras/0/controls", {"control": "evil", "value": 1})
                self.assertEqual(status, 400)
                status, _ = _post_json(base + "/api/cameras/0/controls", {"control": "brightness", "value": 10})
                self.assertEqual(status, 422)
                # presets save/load/delete by physical by-path key
                status, saved = _post_json(base + "/api/calibration/presets", {"camera": 0, "name": "desk-left", "action": "save"})
                self.assertEqual(status, 200)
                self.assertEqual(saved["camera"], "/dev/v4l/by-path/pci-a")
                status, _ = _post_json(base + "/api/calibration/presets", {"camera": 0, "name": "desk-left", "action": "load"})
                self.assertEqual(status, 200)
                with urllib.request.urlopen(base + "/api/calibration/presets", timeout=3) as r:
                    all_presets = json.loads(r.read())["presets"]
                    self.assertIn("desk-left", all_presets["/dev/v4l/by-path/pci-a"])
                status, deleted = _post_json(base + "/api/calibration/presets", {"camera": 0, "name": "desk-left", "action": "delete"})
                self.assertEqual(status, 200); self.assertTrue(deleted["deleted"])
                status, _ = _post_json(base + "/api/calibration/presets", {"camera": 0, "name": "bad/name", "action": "save"})
                self.assertEqual(status, 400)
                # copy/reset endpoints work and degrade gracefully without devices
                status, copied = _post_json(base + "/api/calibration/copy", {"from": 0, "to": 1})
                self.assertEqual(status, 200); self.assertIn("skipped", copied)
                status, reset = _post_json(base + "/api/calibration/reset", {"camera": 0})
                self.assertEqual(status, 200); self.assertIn("applied", reset)
                with urllib.request.urlopen(base + "/api/calibration", timeout=3) as r:
                    cal = json.loads(r.read()); self.assertEqual(cal["version"], 1); self.assertEqual(len(cal["cameras"]), 2)
                    self.assertEqual(cal["cameras"][0]["supported_resolutions"], ["640x480"])
                    self.assertEqual(cal["cameras"][0]["modes"][0]["resolution"], "640x480")
                with urllib.request.urlopen(base + "/cameras.json", timeout=3) as r:
                    inv = json.loads(r.read())
                    self.assertEqual(inv["cameras"][0]["supported_resolutions"], ["640x480"])
                    self.assertEqual(inv["cameras"][0]["modes"][0]["max_fps"], 15)
                with urllib.request.urlopen(base + "/api/calibration?download=1", timeout=3) as r:
                    self.assertIn("attachment", r.headers.get("Content-Disposition", ""))
            finally:
                server.shutdown(); server.server_close()
        finally:
            upstream.shutdown(); upstream.server_close()
            os.environ.clear(); os.environ.update(old)


    def test_render_page_uses_structural_keys_and_in_place_updates(self):
        cam = {
            "slot": 0, "label": "cam0", "by_path": "/dev/v4l/by-path/pci-a", "usb_port": "1-1",
            "id_path": "pci-a", "device": "/dev/video0", "port": 8080,
            "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480",
            "stream_url": "/cam0/stream", "ui_url": "/cam0/",
        }
        other = {
            **cam, "slot": 1, "label": "cam1", "by_path": "/dev/v4l/by-path/pci-b",
            "usb_port": "1-2", "device": "/dev/video1", "port": 8081, "stream_url": "/cam1/stream", "ui_url": "/cam1/",
        }
        self.assertEqual(hil_grid.card_structural_key(cam), "0|/dev/v4l/by-path/pci-a|/dev/video0|8080")
        self.assertNotEqual(hil_grid.card_structural_key(cam), hil_grid.card_structural_key(other))
        page = hil_grid.render_page({"updated_at": "now", "count": 2, "fps": 15, "fps_tier": "dual", "cameras": [cam, other]})
        for token in (
            'data-card-key="0|/dev/v4l/by-path/pci-a|/dev/video0|8080"',
            'data-badge-slot="0"',
            'data-model-slot="0"',
            'data-retry="0"',
            'function cardStructuralKey',
            'function reconcileCards',
            'function scheduleStreamRetry',
            'streamUrlWithToken',
            'translateZ(0)',
            'id="drawerStatus"',
            'id="reloadControls"',
            'id="revertControls"',
            'id="resetControls"',
            'id="applyControls"',
            'id="drawerPreviewImage"',
            'id="drawerPreviewCompare"',
            'id="drawerPreviewCrosshair"',
            'id="cameraNameInput"',
            'id="swapNameTarget"',
            'id="swapNameButton"',
            'data-rename="0"',
            'let dirtyControls = new Set();',
            'let baselineValues = Object.freeze({});',
            'PREVIEW_DEBOUNCE_MS = 180',
            'startPreviewCompare',
            'revertActiveEdits',
            'beforeunload',
            'Unsaved changes',
        ):
            self.assertIn(token, page)
        for forbidden in ("location.reload", "backdrop-filter", "initialSig) { location.reload"):
            self.assertNotIn(forbidden, page)
        # Polling must not touch <img src> directly without a retry/error path.
        refresh_block = page[page.index("async function refreshInventory"):page.index("setInterval(refreshInventory")]
        self.assertNotIn("innerHTML", refresh_block)
        self.assertNotIn(".src =", refresh_block.replace("img.src = streamUrlWithToken(cam)", ""))

    def test_alias_persistence_swap_and_xss_escaping(self):
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
        uport = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        old = os.environ.copy()
        tmpdir = tempfile.mkdtemp(prefix="hil-alias-test-")
        try:
            os.environ["BACKEND_HOST"] = "127.0.0.1"
            os.environ["BACKEND_CAM_PORTS"] = f"{uport},{uport}"
            os.environ["CAM_INVENTORY_URL"] = f"http://127.0.0.1:{uport}/cameras.json"
            os.environ["CALIBRATION_STATE_FILE"] = os.path.join(tmpdir, "calibration.json")
            os.environ["V4L2_BRIDGE_URL"] = ""
            server = hil_grid.create_server("127.0.0.1", 0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                status, renamed = _post_json(base + "/api/cameras/aliases", {
                    "action": "rename", "camera": 0, "name": "  Left   Stereo  ",
                })
                self.assertEqual(status, 200)
                self.assertEqual(renamed["display_name"], "Left Stereo")
                self.assertEqual(renamed["effective_name"], "Left Stereo")
                with open(os.environ["CALIBRATION_STATE_FILE"], encoding="utf-8") as handle:
                    saved = json.load(handle)
                self.assertEqual(saved["aliases"]["/dev/v4l/by-path/pci-a"], "Left Stereo")
                self.assertEqual(saved["cameras"]["/dev/v4l/by-path/pci-a"]["display_name"], "Left Stereo")

                status, _ = _post_json(base + "/api/cameras/1/name", {"name": "Right Stereo"})
                self.assertEqual(status, 200)
                _post_json(base + "/api/cameras/0/controls", {"values": {"stereo_role": "left"}})
                _post_json(base + "/api/cameras/1/controls", {"values": {"stereo_role": "right"}})
                status, swapped = _post_json(base + "/api/cameras/aliases", {
                    "action": "swap", "from": 0, "to": 1, "swap_roles": True,
                })
                self.assertEqual(status, 200)
                self.assertEqual(swapped["from"]["effective_name"], "Right Stereo")
                self.assertEqual(swapped["to"]["effective_name"], "Left Stereo")
                with urllib.request.urlopen(base + "/cameras.json", timeout=3) as r:
                    inventory = json.loads(r.read())
                self.assertEqual(inventory["cameras"][0]["effective_name"], "Right Stereo")
                self.assertEqual(inventory["cameras"][1]["effective_name"], "Left Stereo")
                with urllib.request.urlopen(base + "/api/calibration", timeout=3) as r:
                    calibration = json.loads(r.read())
                self.assertEqual(calibration["cameras"][0]["display_name"], "Right Stereo")
                self.assertEqual(calibration["cameras"][0]["software"]["stereo_role"], "right")
                self.assertEqual(calibration["cameras"][1]["display_name"], "Left Stereo")
                self.assertEqual(calibration["cameras"][1]["software"]["stereo_role"], "left")

                malicious = '<img src=x onerror=alert(1)>'
                status, xss = _post_json(base + "/api/cameras/aliases", {
                    "action": "rename", "camera": 0, "name": malicious,
                })
                self.assertEqual(status, 200)
                self.assertEqual(xss["display_name"], malicious)
                with urllib.request.urlopen(base + "/", timeout=3) as r:
                    page = r.read().decode("utf-8")
                self.assertIn(hil_grid._esc(malicious), page)
                self.assertNotIn(malicious, page)

                status, long_name = _post_json(base + "/api/cameras/aliases", {
                    "action": "rename", "camera": 0, "name": "X" * 100,
                })
                self.assertEqual(status, 200)
                self.assertEqual(len(long_name["display_name"]), hil_grid.MAX_DISPLAY_NAME_LENGTH)
            finally:
                server.shutdown(); server.server_close()
        finally:
            upstream.shutdown(); upstream.server_close()
            os.environ.clear(); os.environ.update(old)

    @unittest.skipUnless(shutil.which("node"), "node runtime is not installed in this test image")
    def test_drawer_runtime_preserves_edits_and_applies(self):
        cam = {
            "slot": 0, "label": "cam0", "by_path": "/dev/v4l/by-path/test-a", "usb_port": "1-1",
            "id_path": "pci-a", "device": "/dev/video0", "port": 8080,
            "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480",
            "stream_url": "/cam0/stream", "ui_url": "/cam0/",
            "display_name": "", "effective_name": "cam0",
        }
        cam1 = {
            **cam, "slot": 1, "label": "cam1", "by_path": "/dev/v4l/by-path/test-b",
            "usb_port": "1-2", "id_path": "pci-b", "device": "/dev/video1", "port": 8081,
            "stream_url": "/cam1/stream", "ui_url": "/cam1/",
            "display_name": "Right Stereo", "effective_name": "Right Stereo",
        }
        page = hil_grid.render_page({"updated_at": "now", "count": 2, "fps": 15, "fps_tier": "multi", "cameras": [cam, cam1]})
        handle = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8")
        handle.write(page)
        handle.close()
        try:
            script = os.path.join(os.path.dirname(__file__), "webcam_drawer_runtime_test.js")
            result = subprocess.run(
                ["node", script, handle.name],
                capture_output=True, text=True, timeout=30,
            )
        finally:
            os.unlink(handle.name)
        self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
        self.assertIn("webcam drawer runtime check OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
