"""Hand tracking with MediaPipe Hand Landmarker + simple gesture reading."""
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
               (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

# Gesture names
DRAW, HOVER, PALM, ROCK, IDLE = "draw", "hover", "palm", "rock", "idle"


@dataclass
class Hand:
    label: str
    pts: np.ndarray             # landmarks in canvas pixels (after reach mapping)
    raw: np.ndarray = None      # landmarks in camera pixels, used for gesture shape

    @property
    def index_tip(self):
        return self.pts[8]

    def fingers_up(self):
        """[index, middle, ring, pinky] extended? Rotation-independent:
        a finger is up when its tip is clearly farther from the wrist than its middle joint."""
        p = self.raw if self.raw is not None else self.pts
        wrist = p[0]
        dist = lambda i: np.linalg.norm(p[i] - wrist)
        return [dist(tip) > dist(pip) * 1.12 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]

    def gesture(self):
        i, m, r, p = self.fingers_up()
        if i and m and r and p:
            return PALM
        if i and p and not m and not r:
            return ROCK
        if i and m and not r and not p:
            return HOVER
        if i and not m and not r and not p:
            return DRAW
        return IDLE


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading MediaPipe hand model (~8 MB) ...")
        tmp_path = MODEL_PATH.with_suffix(".tmp")
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp_path)
            os.replace(tmp_path, MODEL_PATH)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    return MODEL_PATH


class HandTracker:
    def __init__(self, max_hands=2, reach=(1.0, 1.0)):
        self.reach = np.array(reach, np.float32)
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(self._last_ts + 1, int((time.monotonic() - self._t0) * 1000))
        self._last_ts = ts
        res = self.landmarker.detect_for_video(image, ts)
        hands = []
        for k, lms in enumerate(res.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
            label = res.handedness[k][0].category_name if k < len(res.handedness) else str(k)
            # two hands with the same label (rare misclassification) -> keep them distinct
            if any(hd.label == label for hd in hands):
                label += "2"
            hands.append(Hand(label, pts / self.reach, raw=pts))
        return hands

    def close(self):
        self.landmarker.close()


def draw_skeleton(img, hand: Hand, color=(255, 255, 255)):
    pts = hand.pts.astype(int)
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 2, color, -1, cv2.LINE_AA)
