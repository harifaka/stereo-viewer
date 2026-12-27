"""Stdlib tests for Stereo Lab's Dual Live Webcam Source connector."""

import json
import os
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import webcam_source


class _FakeWebcam(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/cameras.json":
            body = json.dumps({
                "count": 2, "fps_tier": "dual", "fps": 15,
                "cameras": [
                    {"slot": 0, "label": "cam0", "display_name": "Left Stereo", "effective_name": "Left Stereo", "model": "SIGMASTAR FHD Camera", "by_path": "/dev/v4l/by-path/pci-a", "usb_port": "1-1", "device": "/dev/video2", "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480"},
                    {"slot": 1, "label": "cam1", "model": "SIGMASTAR FHD Camera", "by_path": "/dev/v4l/by-path/pci-b", "usb_port": "1-4", "device": "/dev/video0", "format": "MJPEG", "encoder": "HW", "fps": 15, "resolution": "640x480"},
                ],
            }).encode()
            self._send(body, "application/json")
        elif self.path == "/api/calibration":
            self._send(json.dumps({"version": 1, "cameras": [{"slot": 0, "model": "SIGMASTAR FHD Camera"}]}).encode(), "application/json")
        elif self.path in ("/cam0/stream", "/cam1/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=boundarydonotcross")
            self.end_headers()
            self.wfile.write(b"--boundarydonotcross\r\nContent-Type: image/jpeg\r\n\r\nJPEG")
            self.wfile.flush()
            self.close_connection = True
        elif self.path in ("/cam0/snapshot", "/cam1/snapshot"):
            self._send(b"\xff\xd8FAKEJPEG\xff\xd9", "image/jpeg")
        elif self.path == "/cam0/state":
            self._send(b'{"ok":true,"result":{"source":{"online":true}}}', "application/json")
        else:
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()

    def _send(self, body, ctype):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class WebcamConnectorTests(unittest.TestCase):
    def setUp(self):
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeWebcam)
        self.port = self.upstream.server_address[1]
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.old = os.environ.copy()
        self.base = f"http://127.0.0.1:{self.port}"
        os.environ["WEBCAM_INTERNAL_URL"] = self.base
        os.environ["WEBCAM_PUBLIC_URL"] = "https://webcam.example.test"
        os.environ["WEBCAM_BASE_URL"] = "https://webcam.example.test"
        os.environ.pop("BACKEND_HOST", None)
        os.environ.pop("WEBCAM_BASE_URL_OVERRIDE", None)
        os.environ["STEREO_LEFT_CAM"] = "cam0"
        os.environ["STEREO_RIGHT_CAM"] = "cam1"

    def tearDown(self):
        self.upstream.shutdown(); self.upstream.server_close()
        os.environ.clear(); os.environ.update(self.old)

    def test_config_defaults_and_env_overrides(self):
        cfg = webcam_source.config()
        self.assertTrue(cfg["configured"])
        self.assertEqual(cfg["internalUrl"], self.base)
        self.assertEqual(cfg["publicUrl"], "https://webcam.example.test")
        self.assertEqual(cfg["left"], "cam0"); self.assertEqual(cfg["right"], "cam1")
        # No hardcoded real host: default config with empty env uses loopback/generic only.
        for key in ("WEBCAM_INTERNAL_URL", "WEBCAM_PUBLIC_URL", "WEBCAM_BASE_URL", "BACKEND_HOST"):
            os.environ.pop(key, None)
        self.assertEqual(webcam_source.config()["internalUrl"], "")
        self.assertFalse(webcam_source.config()["configured"])
        self.assertFalse(webcam_source.valid_camera_name("../etc/passwd"))
        self.assertTrue(webcam_source.valid_camera_name("cam3"))

    def test_discover_cameras_and_calibration(self):
        cameras, source, error = webcam_source.fetch_cameras()
        self.assertIsNone(error); self.assertEqual(source, self.base)
        self.assertEqual([c["id"] for c in cameras], ["cam0", "cam1"])
        self.assertEqual(cameras[0]["model"], "SIGMASTAR FHD Camera")
        self.assertEqual(cameras[0]["id"], "cam0")
        self.assertEqual(cameras[0]["display_name"], "Left Stereo")
        self.assertEqual(cameras[0]["effective_name"], "Left Stereo")
        self.assertEqual(cameras[1]["effective_name"], "cam1")
        self.assertEqual(cameras[1]["stream_url"], "/api/webcam/cam1/stream")
        self.assertEqual(cameras[1]["snapshot_url"], "/api/webcam/cam1/snapshot")
        calibration, csource, cerr = webcam_source.fetch_calibration()
        self.assertIsNone(cerr); self.assertEqual(csource, self.base)
        self.assertEqual(calibration["version"], 1)
        status = webcam_source.webcam_status()
        self.assertEqual(len(status["cameras"]), 2)
        self.assertEqual(status["left"], "cam0"); self.assertEqual(status["right"], "cam1")
        self.assertEqual(status["publicUrl"], "https://webcam.example.test")
        self.assertIsNotNone(status["calibration"])

    def test_proxy_helpers_validate_and_read(self):
        with webcam_source.open_stream("cam0", "stream") as resp:
            self.assertIn(b"--boundarydonotcross", resp.read(128))
        data, ctype = webcam_source.fetch_snapshot("cam1")
        self.assertEqual(ctype, "image/jpeg"); self.assertTrue(data.startswith(b"\xff\xd8"))
        with self.assertRaises(ValueError):
            webcam_source.camera_url("../cam0", "stream")
        with self.assertRaises(ValueError):
            webcam_source.open_stream("cam0", "../state")

    def test_template_exposes_dual_webcam_connector_without_hardcoded_hosts(self):
        template_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates", "index.html")
        with open(template_path, encoding="utf-8") as handle:
            markup = handle.read()
        for token in ('id="webcamConnector"', 'value="webcam"', 'id="swapWebcamCameras"', 'id="captureWebcamPair"', 'id="openWebcamTuning"', '/api/webcam/', 'effective_name', 'webcamSelectedCameraName'):
            self.assertIn(token, markup)
        # Guard against deployment-specific hosts/IPs leaking into the template.
        for forbidden in (".".join(("100", "100", "53", "30")), ".".join(("webcam", "tizedes", "com")), "https://" + ".".join(("tizedes", "com"))):
            self.assertNotIn(forbidden, markup)


if __name__ == "__main__":
    unittest.main()
