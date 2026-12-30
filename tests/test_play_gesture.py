import sys
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import main
except ImportError:  # OpenCV, MediaPipe or pygame is not installed
    main = None


@unittest.skipIf(main is None, "app dependencies are not installed")
class PlayGestureTests(unittest.TestCase):
    def setUp(self):
        self.app = main.App.__new__(main.App)
        self.app.setup(1280, 720)
        self.app.synth = types.SimpleNamespace(note=lambda *a, **k: None, sfx=lambda *a: None)
        self.app.strokes.append(main.Stroke(0, [(600, 400), (640, 420)]))
        self.starts = 0
        original = self.app.start_playback

        def counted():
            self.starts += 1
            original()

        self.app.start_playback = counted

    def show(self, gesture, start, seconds):
        hand = types.SimpleNamespace(label="Right", index_tip=np.array([640.0, 400.0]), gesture=lambda: gesture)
        for frame in range(int(seconds * 30)):
            self.app.handle_hand(hand, start + frame / 30)

    def test_holding_the_gesture_plays_once(self):
        self.show(main.ROCK, 10, 6)
        self.assertEqual(self.starts, 1)

    def test_repeating_the_gesture_plays_again(self):
        self.show(main.ROCK, 10, 1)
        self.show(main.HOVER, 11, 2)
        self.show(main.ROCK, 13, 1)
        self.assertEqual(self.starts, 2)


if __name__ == "__main__":
    unittest.main()
