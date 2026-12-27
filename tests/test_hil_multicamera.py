"""Tests for the HIL website source in Stereo Lab's /multi-camera monitor."""

import json
import os
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import cv2
import numpy as np

import app as stereo_app
import webcam_source


def _jpeg_bytes():
    ok, encoded = cv2.imencode(".jpg", np.full((16, 16, 3), 120, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


FAKE_JPEG = _jpeg_bytes()


class _FakeHilWebsite(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/cameras.json":
            cameras = []
            for slot in range(4):
                cameras.append({
                    "slot": slot,
                    "label": f"cam{slot}",
                    "by_path": f"/dev/v4l/by-path/test-cam{slot}",
                    "usb_port": f"1-{slot + 1}",
                    "id_path": f"test-cam{slot}",
                    "device": f"/dev/video{slot}",
                    "port": 8080 + slot,
                    "format": "MJPEG",
                    "encoder": "HW",
                    "fps": 10,
                    "resolution": "640x480",
                    "stream_url": f"/cam{slot}/stream",
                    "ui_url": f"/cam{slot}/",
                })
            self._send(json.dumps({"count": 4, "fps_tier": "multi", "fps": 10, "cameras": cameras}).encode(), "application/json")
        elif path == "/api/calibration":
            self._send(json.dumps({"version": 1, "cameras": [{"slot": 0}]}).encode(), "application/json")
        elif path.startswith("/cam") and path.endswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=boundarydonotcross")
            self.end_headers()
            self.wfile.write(b"--boundarydonotcross\r\nContent-Type: image/jpeg\r\n\r\n" + FAKE_JPEG)
            self.wfile.flush()
            self.close_connection = True
        elif path.startswith("/cam") and path.endswith("/snapshot"):
            self._send(FAKE_JPEG, "image/jpeg")
        elif path.startswith("/cam") and path.endswith("/state"):
            slot = path.split("/")[1][3:]
            self._send(json.dumps({
                "ok": True,
                "result": {
                    "source": {
                        "online": True,
                        "captured_fps": 10,
                        "resolution": {"width": 640, "height": 480},
                    },
                    "slot": slot,
                },
            }).encode(), "application/json")
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def _send(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class HilMultiCameraTests(unittest.TestCase):
    def setUp(self):
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHilWebsite)
        self.port = self.upstream.server_address[1]
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.port}"
        self.old_env = os.environ.copy()
        os.environ["WEBCAM_INTERNAL_URL"] = self.base
        os.environ["WEBCAM_PUBLIC_URL"] = "https://webcam.example.test"
        os.environ["WEBCAM_BASE_URL"] = "https://webcam.example.test"
        self.client = stereo_app.app.test_client()

    def tearDown(self):
        self.upstream.shutdown()
        self.upstream.server_close()
        os.environ.clear()
        os.environ.update(self.old_env)

    def test_discovery_proxy_populates_all_four_hil_cameras(self):
        response = self.client.get("/api/webcam/config")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["configured"])
        self.assertEqual(len(payload["cameras"]), 4)
        self.assertEqual([camera["id"] for camera in payload["cameras"]], ["cam0", "cam1", "cam2", "cam3"])
        for index, camera in enumerate(payload["cameras"]):
            self.assertEqual(camera["slot"], index)
            self.assertEqual(camera["by_path"], f"/dev/v4l/by-path/test-cam{index}")
            self.assertEqual(camera["usb_port"], f"1-{index + 1}")
            self.assertEqual(camera["stream_url"], f"/api/webcam/cam{index}/stream")
            self.assertEqual(camera["snapshot_url"], f"/api/webcam/cam{index}/snapshot")
            self.assertEqual(camera["state_url"], f"/api/webcam/cam{index}/state")
            self.assertIn("model", camera)

    def test_config_and_proxy_accept_editable_base_url_override(self):
        os.environ["WEBCAM_INTERNAL_URL"] = "http://127.0.0.1:9"
        os.environ["WEBCAM_PUBLIC_URL"] = "http://127.0.0.1:9"
        response = self.client.get(f"/api/webcam/config?baseUrl={self.base}")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["source"], self.base)
        self.assertEqual(len(payload["cameras"]), 4)
        self.assertEqual(payload["requestedBaseUrl"], self.base)

        stream = self.client.get(f"/api/webcam/cam2/stream?baseUrl={self.base}")
        self.assertEqual(stream.status_code, 200)
        self.assertIn(b"--boundarydonotcross", stream.data[:128])
        self.assertEqual(stream.headers.get("X-Accel-Buffering"), "no")

        snapshot = self.client.get(f"/api/webcam/cam3/snapshot?baseUrl={self.base}")
        self.assertEqual(snapshot.status_code, 200)
        self.assertTrue(snapshot.data.startswith(b"\xff\xd8"))
        self.assertEqual(snapshot.headers.get("Content-Type"), "image/jpeg")

        state = self.client.get(f"/api/webcam/cam1/state?baseUrl={self.base}")
        self.assertEqual(state.status_code, 200)
        self.assertTrue(state.get_json()["result"]["source"]["online"])

        invalid = self.client.get("/api/webcam/config?baseUrl=javascript:alert(1)")
        self.assertEqual(invalid.status_code, 400)

    def test_hil_frames_feed_processing_charuco_and_tap_pipelines(self):
        with patch.object(stereo_app.multiview_runtime, "capture", return_value={"message": "captured"}) as capture:
            response = self.client.post("/api/charuco/capture", json={
                "clientId": "hil-test-client",
                "source": "hil",
                "baseUrl": self.base,
                "slots": "1,2,3,4",
                "cameras": "cam0,cam1,cam2,cam3",
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()["message"], "captured")
            frames = capture.call_args.args[0]
            self.assertEqual(sorted(frames), [1, 2, 3, 4])
            self.assertEqual(frames[1].shape, (16, 16, 3))

        frames = stereo_app.multiview_frames_for(
            "webcam",
            "hil-test-client",
            targets=[(1, "cam0"), (2, "cam1")],
            base_url=self.base,
        )
        self.assertEqual(sorted(frames), [1, 2])

        self.assertEqual(stereo_app.normalize_camera_source("webcam"), "hil")
        self.assertEqual(stereo_app.parse_camera_slots("1,2,3,4"), [1, 2, 3, 4])
        self.assertEqual(
            stereo_app.resolve_hil_targets(self.base, "1,3", "cam0,cam2"),
            [(1, "cam0"), (3, "cam2")],
        )

    def test_base_url_validation_in_webcam_source(self):
        cameras, source, error = webcam_source.fetch_cameras(base_url=self.base)
        self.assertIsNone(error)
        self.assertEqual(source, self.base)
        self.assertEqual(len(cameras), 4)
        self.assertTrue(cameras[0]["online"])
        data, content_type = webcam_source.fetch_snapshot("cam0", base_url=self.base)
        self.assertEqual(content_type, "image/jpeg")
        self.assertTrue(data.startswith(b"\xff\xd8"))
        with self.assertRaises(ValueError):
            webcam_source.clean_base_url("ftp://example.test")

    def test_multi_camera_template_exposes_hil_source_and_keyed_updates(self):
        response = self.client.get("/multi-camera")
        self.assertEqual(response.status_code, 200)
        markup = response.data.decode("utf-8")
        for token in (
            'value="hil"',
            "HIL website",
            'id="hilBaseUrl"',
            'id="refreshHilCameras"',
            'id="autoActivateHilCameras"',
            "/api/webcam/",
            "/api/webcam/config",
            "cameraStructuralKey",
            "translateZ(0)",
        ):
            self.assertIn(token, markup)
        for forbidden in (
            ".".join(("100", "100", "53", "30")),
            ".".join(("webcam", "tizedes", "com")),
            ".".join(("stereo", "tizedes", "com")),
        ):
            self.assertNotIn(forbidden, markup)
        self.assertNotIn("backdrop-filter", markup)


if __name__ == "__main__":
    unittest.main()
