"""Small drawing toolkit on top of OpenCV: anti-aliased TTF text (via Pillow),
translucent rounded panels, icons and alpha blending. Everything is cached
so it stays fast enough for 30+ fps."""
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_DIRS = [
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    "/System/Library/Fonts",
    "/Library/Fonts",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/truetype/noto",
    "/usr/share/fonts/TTF",
]
_FONTS = {
    "regular": ["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"],
    "semibold": ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"],
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"],
    "emoji": ["seguiemj.ttf", "NotoColorEmoji.ttf", "Apple Color Emoji.ttc"],
}


@lru_cache(maxsize=None)
def _font(weight, size):
    for name in _FONTS[weight]:
        candidates = [os.path.join(d, name) for d in _FONT_DIRS] + [name]
        for path in candidates:
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None if weight == "emoji" else ImageFont.load_default()


def has_emoji():
    return _font("emoji", 20) is not None


@lru_cache(maxsize=512)
def _text_sprite(text, size, color, weight):
    """Render text once -> (bgr float32, alpha float32)."""
    if not text:
        return None
    font = _font(weight, size)
    if font is None:
        return None
    emoji = weight == "emoji"
    bbox = font.getbbox(text)
    if bbox is None:
        return None
    l, t, r, b = bbox
    w, h = max(1, r - l + 4), max(1, b - t + 4)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, font=font,
                            fill=(color[2], color[1], color[0], 255), embedded_color=emoji)
    arr = np.asarray(im).astype(np.float32) / 255.0
    return arr[..., 2::-1].copy(), arr[..., 3:4].copy()


def text_size(text, size=16, weight="regular"):
    s = _text_sprite(text, size, (255, 255, 255), weight)
    return (0, 0) if s is None else (s[0].shape[1], s[0].shape[0])


def blit(out, bgr, alpha, x, y, opacity=1.0):
    h, w = bgr.shape[:2]
    H, W = out.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    sb = bgr[y0 - y:y1 - y, x0 - x:x1 - x]
    sa = alpha[y0 - y:y1 - y, x0 - x:x1 - x] * opacity
    roi = out[y0:y1, x0:x1]
    roi[:] = (roi * (1 - sa) + sb * 255 * sa).astype(np.uint8)


def text(out, txt, x, y, size=16, color=(255, 255, 255), weight="regular", anchor="lt", opacity=1.0):
    """anchor: two letters, horizontal l/c/r + vertical t/m/b."""
    s = _text_sprite(txt, size, tuple(color), weight)
    if s is None:
        return 0
    w, h = s[0].shape[1], s[0].shape[0]
    x -= {"l": 0, "c": w // 2, "r": w}[anchor[0]]
    y -= {"t": 0, "m": h // 2, "b": h}[anchor[1]]
    blit(out, s[0], s[1], int(x), int(y), opacity)
    return w


@lru_cache(maxsize=256)
def _rounded_mask(w, h, r):
    r = max(0, min(r, w // 2, h // 2))
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return (m.astype(np.float32) / 255.0)[..., None]


def panel(out, x0, y0, x1, y1, r, color, alpha=1.0, border=None, border_alpha=0.35):
    """Translucent rounded rectangle (optionally with a 1px light border)."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    H, W = out.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H or x1 <= x0 or y1 <= y0:
        return
    if border is None and r <= 0:  
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        roi = out[ya:yb, xa:xb]
        cv2.add(cv2.addWeighted(roi, 1 - alpha, roi, 0, 0),
                tuple(float(c) * alpha for c in color) + (0.0,), dst=roi)
    elif border is None:
        _fill(out, x0, y0, _rounded_mask(x1 - x0, y1 - y0, int(r)), color, alpha)
    else:
        ring, inner = _border_masks(x1 - x0, y1 - y0, int(r))
        _fill(out, x0, y0, ring, border, border_alpha)
        _fill(out, x0, y0, inner, color, alpha)


@lru_cache(maxsize=128)
def _border_masks(w, h, r):
    outer = _rounded_mask(w, h, r)
    inner = np.zeros_like(outer)
    if w > 2 and h > 2:
        inner[1:-1, 1:-1] = _rounded_mask(w - 2, h - 2, max(0, r - 1))
    return outer - inner, inner


def _fill(out, x, y, mask, color, alpha):
    H, W = out.shape[:2]
    h, w = mask.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    a = mask[y0 - y:y1 - y, x0 - x:x1 - x] * alpha
    roi = out[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


class OverlayCache:
    """Caches a translucent UI region. On a cache miss the draw function runs once
    on a black and once on a white image; the difference gives exact per-pixel
    transmission, so later frames composite it with two fast uint8 operations."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.store = {}

    def draw(self, out, key, rect, fn):
        x0, y0, x1, y1 = (int(v) for v in rect)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1)
        if x0 >= x1 or y0 >= y1:
            return
        entry = self.store.get(key)
        if entry is None:
            if len(self.store) > 96:
                self.store.clear()
            black = np.zeros((self.h, self.w, 3), np.uint8)
            white = np.full((self.h, self.w, 3), 255, np.uint8)
            fn(black)
            fn(white)
            b = black[y0:y1, x0:x1].copy()
            trans = cv2.subtract(white[y0:y1, x0:x1], b)
            entry = self.store[key] = (b, trans)
        b, trans = entry
        roi = out[y0:y1, x0:x1]
        cv2.add(cv2.multiply(roi, trans, scale=1 / 255), b, dst=roi)


def mix(c1, c2, t):
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(c1, c2))


# icons
def icon_play(out, cx, cy, s, color=(255, 255, 255)):
    pts = np.array([[cx - s * 0.35, cy - s * 0.45], [cx - s * 0.35, cy + s * 0.45], [cx + s * 0.5, cy]], np.int32)
    cv2.fillPoly(out, [pts], color, cv2.LINE_AA)


def icon_stop(out, cx, cy, s, color=(255, 255, 255)):
    panel(out, cx - s * 0.38, cy - s * 0.38, cx + s * 0.38, cy + s * 0.38, 3, color)


def icon_trash(out, cx, cy, s, color=(255, 255, 255)):
    s = s * 0.5
    cv2.line(out, (int(cx - s), int(cy - s * 0.6)), (int(cx + s), int(cy - s * 0.6)), color, 2, cv2.LINE_AA)
    cv2.line(out, (int(cx - s * 0.3), int(cy - s * 0.85)), (int(cx + s * 0.3), int(cy - s * 0.85)), color, 2, cv2.LINE_AA)
    body = np.array([[cx - s * 0.75, cy - s * 0.45], [cx - s * 0.6, cy + s], [cx + s * 0.6, cy + s], [cx + s * 0.75, cy - s * 0.45]], np.int32)
    cv2.polylines(out, [body], False, color, 2, cv2.LINE_AA)
    for dx in (-0.25, 0.25):
        cv2.line(out, (int(cx + s * dx), int(cy - s * 0.2)), (int(cx + s * dx), int(cy + s * 0.7)), color, 1, cv2.LINE_AA)


def icon_eraser(out, cx, cy, s, color=(255, 255, 255)):
    box = cv2.boxPoints(((cx, cy), (s * 0.95, s * 0.5), -40)).astype(np.int32)
    cv2.polylines(out, [box], True, color, 2, cv2.LINE_AA)
    half = cv2.boxPoints(((cx - s * 0.17, cy + s * 0.14), (s * 0.42, s * 0.5), -40)).astype(np.int32)
    cv2.fillPoly(out, [half], color, cv2.LINE_AA)


def icon_loop(out, cx, cy, s, color=(255, 255, 255)):
    r = int(s * 0.38)
    cv2.ellipse(out, (int(cx), int(cy)), (r, r), 0, 20, 320, color, 2, cv2.LINE_AA)
    tip = (cx + r * 0.94, cy - r * 0.34)
    pts = np.array([[tip[0] - 6, tip[1] - 2], [tip[0] + 5, tip[1] - 4], [tip[0] + 1, tip[1] + 7]], np.int32)
    cv2.fillPoly(out, [pts], color, cv2.LINE_AA)


def ring_progress(out, cx, cy, r, frac, color, thickness=3):
    cv2.ellipse(out, (int(cx), int(cy)), (int(r), int(r)), -90, 0, 360, mix(color, (40, 40, 40), 0.7), thickness, cv2.LINE_AA)
    if frac > 0:
        cv2.ellipse(out, (int(cx), int(cy)), (int(r), int(r)), -90, 0, 360 * min(1, frac), color, thickness, cv2.LINE_AA)


@lru_cache(maxsize=4)
def vignette(w, h, strength=0.65):
    xs = np.linspace(-1, 1, w)[None, :]
    ys = np.linspace(-1, 1, h)[:, None]
    d = np.sqrt(xs ** 2 * 0.8 + ys ** 2)
    v = 1 - strength * np.clip(d - 0.35, 0, 1) ** 1.4
    return v.astype(np.float32)[..., None]
