"""Static + optional Node runtime checks for /multi-camera and drawer stability."""

import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(__file__))


class MultiCameraRuntimeTests(unittest.TestCase):
    def test_card_factory_returns_created_item_and_guards_key_assignment(self):
        path = os.path.join(ROOT, "templates", "multi_camera.html")
        with open(path, encoding="utf-8") as handle:
            markup = handle.read()
        self.assertIn("cameraCards.set(slot, item);\n            return item;", markup)
        self.assertIn("const created = createCameraCard(camera.slot);", markup)
        self.assertIn("if (!created || !created.card) return;", markup)
        self.assertIn("item.card.dataset.structuralKey = key;", markup)
        self.assertNotIn("Cannot set properties of undefined", markup)

    @unittest.skipUnless(shutil.which("node"), "node runtime is not installed in this test image")
    def test_multi_camera_client_renders_and_polls_four_hil_cameras(self):
        script = os.path.join(ROOT, "tests", "multi_camera_runtime_test.js")
        result = subprocess.run(
            ["node", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
        self.assertIn("4 HIL cards rendered and polled in place", result.stdout)

    def test_webcam_drawer_keeps_unsaved_edits_and_focus_through_polling(self):
        path = os.path.join(ROOT, "webcam-layer", "hil_grid.py")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        for token in (
            'id="drawerStatus"',
            'id="reloadControls"',
            'id="revertControls"',
            'id="resetControls"',
            'id="applyControls"',
            'id="drawerPreviewImage"',
            'id="cameraNameInput"',
            'id="swapNameTarget"',
            'id="swapNameButton"',
            "let dirtyControls = new Set();",
            "let pendingValues = new Map();",
            "let baselineValues = Object.freeze({});",
            "document.activeElement",
            "Unsaved changes",
            "setDrawerStatus('Saved', 'saved')",
            "if (!force && sameCamera && drawer.classList.contains('open'))",
            "syncControlRowsFromModel()",
            "PREVIEW_DEBOUNCE_MS = 180",
            "revertActiveEdits",
            "beforeunload",
        ):
            self.assertIn(token, source)
        refresh_block = source[source.index("async function refreshInventory"):source.index("setInterval(refreshInventory")]
        self.assertNotIn("renderControls", refresh_block)
        self.assertNotIn("loadControls", refresh_block)
        self.assertNotIn("innerHTML", refresh_block)
        state_block = source[source.index("async function refreshStates"):source.index("function bindExistingRetries")]
        self.assertNotIn("renderControls", state_block)
        self.assertNotIn("loadControls", state_block)
        self.assertNotIn("innerHTML", state_block)


if __name__ == "__main__":
    unittest.main()
