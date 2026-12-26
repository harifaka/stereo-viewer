"""Stdlib tests for the HIL multi-camera grid/proxy service."""

import json
import os
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import hil_grid


class _FakeUpstream(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/cameras.json":
            body = json.dumps(
                {
                    "updated_at": "2026-01-01T00:00:00Z",
                    "count": 2,
                    "fps_tier": "dual",
                    "fps": 15,
                    "cameras": [
                        {"slot": 0, "label": "cam0", "by_path": "/dev/v4l/by-path/a", "usb_port": "1-1", "id_path": "pci-a", "device": "/dev/video2", "port": 8080, "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480", "stream_url": "/cam0/stream", "ui_url": "/cam0/"},
                        {"slot": 1, "label": "cam1", "by_path": "/dev/v4l/by-path/b", "usb_port": "1-4", "id_path": "pci-b", "device": "/dev/video0", "port": 8081, "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480", "stream_url": "/cam1/stream", "ui_url": "/cam1/"},
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/state":
            body = b'{"ok": true, "result": {"source": {"online": true, "desired_fps": 15, "resolution": {"width": 640, "height": 480}}, "encoder": {"type": "HW"}}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=boundarydonotcross")
            self.end_headers()
            self.wfile.write(b"--boundarydonotcross\r\nContent-Type: image/jpeg\r\n\r\nFAKE")
            self.wfile.flush()
            self.close_connection = True
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, fmt, *args):
        return


class HilGridTests(unittest.TestCase):
    def test_parse_base_ports(self):
        self.assertEqual(hil_grid.parse_base_ports("8080,8081,8082,8083"), [8080, 8081, 8082, 8083])
        self.assertEqual(hil_grid.parse_base_ports("9000, bad, 9001"), [9000, 9001])
        self.assertEqual(hil_grid.parse_base_ports(""), [8080, 8081, 8082, 8083])

    def test_inventory_url_defaults_and_shorthand(self):
        old = os.environ.copy()
        try:
            os.environ.pop("CAM_INVENTORY_URL", None)
            os.environ["CAM_BACKEND_HOST"] = "100.100.53.30"
            self.assertEqual(hil_grid.inventory_url(), "http://100.100.53.30:8079/cameras.json")
            os.environ["CAM_INVENTORY_URL"] = "http://100.100.53"
            self.assertEqual(hil_grid.inventory_url(), "http://100.100.53.30:8079/cameras.json")
            os.environ["CAM_INVENTORY_URL"] = "http://example.test:9999/custom.json"
            self.assertEqual(hil_grid.inventory_url(), "http://example.test:9999/custom.json")
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_camera_path_parsing(self):
        old = os.environ.copy()
        try:
            os.environ["CAM_BASE_PORTS"] = "8080,8081,8082,8083"
            self.assertEqual(hil_grid.parse_camera_path("/cam0/stream"), (0, "/stream"))
            self.assertEqual(hil_grid.parse_camera_path("/cam1/"), (1, "/"))
            self.assertEqual(hil_grid.parse_camera_path("/cam2/state"), (2, "/state"))
            self.assertEqual(hil_grid.parse_camera_path("/cam3"), (3, None))
            self.assertEqual(hil_grid.parse_camera_path("/cam4/state"), (None, None))
            self.assertEqual(hil_grid.parse_camera_path("/other"), (None, None))
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_grid_and_proxy_integration(self):
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
        upstream_port = upstream.server_address[1]
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        old = os.environ.copy()
        try:
            os.environ["CAM_BACKEND_HOST"] = "127.0.0.1"
            os.environ["CAM_BASE_PORTS"] = f"{upstream_port},{upstream_port}"
            os.environ["CAM_INVENTORY_URL"] = f"http://127.0.0.1:{upstream_port}/cameras.json"
            server = hil_grid.create_server("127.0.0.1", 0)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            port = server.server_address[1]
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.read().strip(), b"ok")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/cameras.json", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    data = json.loads(r.read())
                    self.assertEqual(data["count"], 2)
                    self.assertEqual(data["fps_tier"], "dual")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r:
                    page = r.read().decode()
                    self.assertIn("cam0", page)
                    self.assertIn("cam1", page)
                    self.assertIn("stereo-view", page)
                    self.assertIn("MJPEG", page)
                    self.assertIn("15 fps", page)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/cam0/state", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn('"online": true', r.read().decode())
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/cam0/stream", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn(b"--boundarydonotcross", r.read(128))
            finally:
                server.shutdown()
                server.server_close()
        finally:
            upstream.shutdown()
            upstream.server_close()
            os.environ.clear()
            os.environ.update(old)


if __name__ == "__main__":
    unittest.main()
