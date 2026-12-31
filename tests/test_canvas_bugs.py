import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _install_optional_stubs():
    """Provide minimal stubs only when pygame/mediapipe are unavailable in headless CI."""
    if "pygame" not in sys.modules:
        try:
            import pygame  # noqa: F401
        except ImportError:
            pg = types.ModuleType("pygame")
            pg.mixer = types.SimpleNamespace(
                pre_init=lambda *a, **k: None,
                init=lambda *a, **k: None,
                set_num_channels=lambda *a, **k: None,
            )
            pg.sndarray = types.SimpleNamespace(make_sound=lambda arr: arr)
            sys.modules["pygame"] = pg

    if "mediapipe" not in sys.modules:
        try:
            import mediapipe  # noqa: F401
        except ImportError:
            mp = types.ModuleType("mediapipe")
            mp_tasks = types.ModuleType("mediapipe.tasks")
            mp_tasks_py = types.ModuleType("mediapipe.tasks.python")
            mp_tasks_py.BaseOptions = object
            mp_tasks_py.vision = types.SimpleNamespace()
            mp.tasks = mp_tasks
            mp_tasks.python = mp_tasks_py
            sys.modules["mediapipe"] = mp
            sys.modules["mediapipe.tasks"] = mp_tasks
            sys.modules["mediapipe.tasks.python"] = mp_tasks_py


_install_optional_stubs()

try:
    import main
    import tracker
    import ui
except ImportError:  # OpenCV or Pillow not installed
    main = tracker = ui = None


@unittest.skipIf(main is None, "OpenCV/Pillow dependencies are not installed")
class CanvasAndPlaybackBugfixTests(unittest.TestCase):
    def setUp(self):
        self.app = main.App.__new__(main.App)
        self.app.setup(1280, 720)
        self.app.synth = types.SimpleNamespace(note=lambda *a, **k: None, sfx=lambda *a: None)

    def test_erasing_all_strokes_clears_cached_ink_layers(self):
        stroke = main.Stroke(0, [(600, 400), (610, 400)])
        self.app.strokes.append(stroke)
        self.app.redraw_canvas()
        glow_before, ink_before, mask_before = self.app.ink_layers()
        self.assertGreater(int(ink_before.max()), 0)
        self.assertGreater(int(glow_before.max()), 0)
        self.assertGreater(int(mask_before.max()), 0)

        # Erase the only stroke and verify the cached glow/ink/mask are refreshed to empty
        self.app.erase_at(605, 400)
        self.assertEqual(self.app.strokes, [])
        glow_after, ink_after, mask_after = self.app.ink_layers()
        self.assertEqual(int(ink_after.max()), 0)
        self.assertEqual(int(glow_after.max()), 0)
        self.assertEqual(int(mask_after.max()), 0)

    def test_negative_x_clamps_to_first_step_instead_of_wrapping(self):
        self.app.strokes.append(main.Stroke(0, [(-45, 360), (-10, 360)]))
        self.app.start_playback()
        self.assertTrue(self.app.playing)
        self.assertEqual(len(self.app.schedule[0]), 1)
        self.assertEqual(len(self.app.schedule[-1]), 0)

    def test_switching_tools_breaks_active_hand_stroke(self):
        hand = types.SimpleNamespace(
            label="Right",
            index_tip=np.array([200.0, 360.0]),
            gesture=lambda: main.DRAW,
        )
        # Draw first stroke with Bell (tool 0)
        for i in range(main.GESTURE_FRAMES):
            self.app.handle_hand(hand, 1.0 + i * 0.03)
        self.assertIsNotNone(self.app.hands["Right"].stroke)
        self.assertEqual(self.app.hands["Right"].stroke.instrument, 0)

        # Switch to Eraser, move hand elsewhere, then switch to Flute (tool 1)
        self.app.press(main.ERASER)
        self.assertIsNone(self.app.hands["Right"].stroke)
        self.app.press(1)
        self.assertIsNone(self.app.hands["Right"].stroke)

        hand_moved = types.SimpleNamespace(
            label="Right",
            index_tip=np.array([900.0, 360.0]),
            gesture=lambda: main.DRAW,
        )
        self.app.handle_hand(hand_moved, 2.0)
        self.assertEqual(len(self.app.strokes), 2)
        self.assertEqual(self.app.strokes[-1].instrument, 1)
        self.assertEqual(len(self.app.strokes[-1].points), 1)

    def test_draw_toast_and_blank_frame_render_both_modes(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        # Empty toast and future toast_t must not fail or produce negative alpha
        self.app.toast_msg = ""
        self.app.toast_t = 10.0
        self.app.draw_toast(frame, 10.1)
        self.app.toast_msg = "Hello"
        self.app.toast_t = 20.0
        self.app.draw_toast(frame, 10.0)

        self.app.show_camera = True
        out_cam = self.app.render(frame, [], 10.5, 60.0)
        self.assertEqual(out_cam.shape, (720, 1280, 3))

        self.app.show_camera = False
        out_dark = self.app.render(frame, [], 10.6, 60.0)
        self.assertEqual(out_dark.shape, (720, 1280, 3))

    def test_ui_empty_text_and_empty_overlay_rect_are_safe(self):
        out = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(ui.text_size(""), (0, 0))
        self.assertEqual(ui.text(out, "", 10, 10), 0)
        cache = ui.OverlayCache(1280, 720)
        cache.draw(out, "empty", (50, 50, 50, 60), lambda img: None)
        cache.draw(out, "offscreen", (2000, 10, 2100, 50), lambda img: None)

    def test_ensure_model_is_atomic_and_cleans_up_partial_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "hand_landmarker.task"
            with patch.object(tracker, "MODEL_PATH", target):
                def fail_download(url, dest):
                    Path(dest).write_bytes(b"partial")
                    raise OSError("network dropped")

                with patch.object(tracker.urllib.request, "urlretrieve", side_effect=fail_download):
                    with self.assertRaises(OSError):
                        tracker.ensure_model()
                self.assertFalse(target.exists())
                self.assertFalse(target.with_suffix(".tmp").exists())

                def ok_download(url, dest):
                    Path(dest).write_bytes(b"valid-model")

                with patch.object(tracker.urllib.request, "urlretrieve", side_effect=ok_download):
                    result = tracker.ensure_model()
                self.assertEqual(result, target)
                self.assertEqual(target.read_bytes(), b"valid-model")
                self.assertFalse(target.with_suffix(".tmp").exists())


if __name__ == "__main__":
    unittest.main()
