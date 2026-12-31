"""ARI CANVAS NI JUSWA"""
import argparse
import math
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

import ui
from synth import INSTRUMENTS, SCALE_MIDI, Synth, note_name
from tracker import CONNECTIONS, DRAW, HOVER, IDLE, PALM, ROCK, HandTracker

#look & feel
UI_W = 1280                     
TOP = 104                       
BOTTOM_BAR = 62                 
RAIL_W = 58                   
INK_COLORS = [(255, 196, 40), (110, 230, 90), (250, 90, 220), (40, 205, 255)]  
INSTR_EMOJI = ["\U0001F514", "\U0001FA88", "\U0001F3B9", "\U0001FA89"]          
ACCENT = (255, 255, 255)
PANEL = (28, 22, 20)
MUTED = (165, 160, 160)
THICKNESS = 9
ERASER_R = 36
DWELL_SELECT = 0.45
PALM_CLEAR = 1.0
STEPS = 32
STEP_DUR = 0.13
# The camera loses a hand once its wrist/fingers leave the frame, which happens when
# you reach for the low notes near the bottom edge. So the camera's top-left
# REACH_X x REACH_Y region is stretched to fill the whole canvas. Lower values =
# easier to reach the bottom; raise them toward 1.0 if your hand goes off-screen.
GESTURE_FRAMES = 7     # gesture is decided over the last ~7 frames (about 0.2 s)
REACH_X = 0.85
REACH_Y = 0.75

ERASER, CLEAR, PLAY, LOOP = 4, 5, 6, 7
BUTTON_NAMES = [n for n, _ in INSTRUMENTS] + ["Eraser", "Clear canvas", "Play song", "Loop"]


@dataclass
class Stroke:
    instrument: int
    points: list = field(default_factory=list)


@dataclass
class HandState:
    pos: np.ndarray = None
    gesture: str = IDLE
    stroke: Stroke = None
    last_note: int = -1
    last_note_t: float = 0.0
    moved_since_note: float = 0.0
    dwell_btn: int = -1
    dwell_t: float = 0.0
    palm_t: float = 0.0
    rock_held: bool = False
    seen_t: float = 0.0
    history: list = field(default_factory=list)


class App:
    def __init__(self, cam_index, width, height):
        if sys.platform == "win32":
            self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(cam_index)
        else:
            self.cap = cv2.VideoCapture(cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            raise SystemExit(f"Could not read from camera {cam_index}. Try --camera 1")
        h0, w0 = frame.shape[:2]
        self.setup(UI_W, int(round(UI_W * h0 / w0 / 2)) * 2)
        self.tracker = HandTracker(max_hands=2, reach=(REACH_X, REACH_Y))
        self.synth = Synth()

    def setup(self, w, h):
        """Everything that doesn't need a camera (also used by tests)."""
        self.w, self.h = w, h
        self.bottom = h - BOTTOM_BAR
        self.strokes: list[Stroke] = []
        self.canvas = np.zeros((h, w, 3), np.uint8)   
        self.core = np.zeros((h, w, 3), np.uint8)     
        self.tool = 0
        self.hands: dict[str, HandState] = {}
        self.effects, self.particles = [], []
        self.note_flash = [(0.0, 0)] * len(SCALE_MIDI)  # (time, instrument)
        self.playing = self.loop = False
        self.play_t0, self.play_step, self.schedule = 0.0, -1, []
        self.show_camera = True
        self.last_rock_t = 0.0
        self.last_hand_t = -10.0
        self.toast_msg, self.toast_t = "", -10.0
        self.t_start = time.monotonic()
        self._last_render = time.monotonic()
        self.layout_dock()
        self.build_static_layers()
        self.overlays = ui.OverlayCache(w, h)
        g = 0.45 * np.array([[0.114, 0.587, 0.299]] * 3, np.float32) 
        self.bg_matrix = 0.42 * (0.55 * np.eye(3, dtype=np.float32) + g)

    #layout 
    def layout_dock(self):
        chip_w, chip_h, icon = 140, 50, 50
        gap, sep = 8, 18
        widths = [chip_w] * 4 + [icon] * 4
        total = sum(widths) + gap * 6 + sep * 2 + 24
        x = (self.w - total) // 2 + 12
        y = 14 + (72 - chip_h) // 2
        self.dock = ((self.w - total) // 2, 14, (self.w + total) // 2, 14 + 72)
        self.buttons = []
        for i, bw in enumerate(widths):
            self.buttons.append((x, y, x + bw, y + chip_h))
            x += bw + (sep if i in (3, 5) else gap)

    def build_static_layers(self):
        w, h = self.w, self.h
        lanes = np.zeros((h, w, 3), np.uint8)
        for i in range(len(SCALE_MIDI)):
            y0, y1 = self.lane_bounds(i)
            if i % 2 == 0:
                lanes[y0:y1, RAIL_W + 12:] = 7
            cv2.line(lanes, (RAIL_W + 12, y1), (w, y1), (16, 16, 16), 1)
        self.lanes_layer = lanes
        # dark backdrop for "no camera" mode: navy gradient + dot grid
        g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        bg = (np.array([38, 22, 16], np.float32) * (1 - g) + np.array([14, 10, 10], np.float32) * g)
        bg = np.broadcast_to(bg, (h, w, 3)).copy().astype(np.uint8)
        for yy in range(TOP, h, 32):
            for xx in range(RAIL_W + 28, w, 32):
                bg[yy, xx] = (60, 52, 50)
        self.dark_bg = bg
        self.vig = np.repeat((ui.vignette(w, h) * 255).astype(np.uint8), 3, axis=2)
        self.ink_dirty = True

    def ink_layers(self):
        """Glow + composited ink, rebuilt only when the drawing changes."""
        if self.ink_dirty:
            small = cv2.resize(self.canvas, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 2.6)
            self.glow = cv2.resize(cv2.multiply(small, 1.6), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            self.ink = cv2.max(self.canvas, self.core)
            # only fully-covered pixels are copied; soft anti-aliased edges are max-blended (no dark fringe)
            self.ink_mask = (self.canvas.max(axis=2) > 150).astype(np.uint8)
            self.ink_dirty = False
        return self.glow, self.ink, self.ink_mask

    def lane_bounds(self, i):
        lane_h = (self.bottom - TOP) / len(SCALE_MIDI)
        y1 = int(self.bottom - i * lane_h)
        return int(y1 - lane_h), y1

    def y_to_note(self, y):
        frac = (y - TOP) / max(1, self.bottom - TOP)
        idx = int((1 - frac) * len(SCALE_MIDI))
        return min(len(SCALE_MIDI) - 1, max(0, idx))

    def hit_button(self, x, y, pad=8):
        for i, (x0, y0, x1, y1) in enumerate(self.buttons):
            if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
                return i
        return -1

    # ---------- feedback ----------
    def toast(self, msg):
        self.toast_msg, self.toast_t = msg, time.monotonic()

    def play_note(self, instrument, idx, x, y, vol=1.0):
        now = time.monotonic()
        self.synth.note(instrument, idx, pan=x / self.w, vol=vol)
        color = INK_COLORS[instrument]
        self.effects.append([x, y, color, now])
        self.note_flash[idx] = (now, instrument)
        for _ in range(7):
            a, sp = random.uniform(0, 2 * math.pi), random.uniform(60, 180)
            self.particles.append([x, y, math.cos(a) * sp, math.sin(a) * sp, color, now])

    # ---------- canvas ----------
    def ink_segment(self, p0, p1, instrument):
        color = INK_COLORS[instrument]
        cv2.line(self.canvas, p0, p1, color, THICKNESS, cv2.LINE_AA)
        cv2.line(self.core, p0, p1, ui.mix(color, (255, 255, 255), 0.65), 3, cv2.LINE_AA)
        self.ink_dirty = True

    def redraw_canvas(self):
        self.canvas[:] = 0
        self.core[:] = 0
        self.ink_dirty = True
        for s in self.strokes:
            if not s.points:
                continue
            pts = s.points if len(s.points) > 1 else s.points * 2
            for p0, p1 in zip(pts, pts[1:]):
                self.ink_segment(p0, p1, s.instrument)

    def erase_at(self, x, y):
        changed, new = False, []
        for s in self.strokes:
            seg = []
            for p in s.points:
                if (p[0] - x) ** 2 + (p[1] - y) ** 2 < ERASER_R ** 2:
                    changed = True
                    if seg:
                        new.append(Stroke(s.instrument, seg))
                    seg = []
                else:
                    seg.append(p)
            if seg:
                new.append(Stroke(s.instrument, seg))
        if changed:
            self.strokes = new
            for st in self.hands.values():
                st.stroke = None
            self.redraw_canvas()

    def clear(self):
        if not self.strokes:
            return
        self.strokes.clear()
        self.canvas[:] = 0
        self.core[:] = 0
        self.ink_dirty = True
        self.playing = False
        for st in self.hands.values():
            st.stroke = None
        self.synth.sfx("whoosh")
        self.toast("Canvas cleared")

    # ---------- playback ----------
    def start_playback(self):
        if not self.strokes:
            self.toast("Draw something first")
            return
        col_w = self.w / STEPS
        self.schedule = [[] for _ in range(STEPS)]
        for s in self.strokes:
            buckets = {}
            for x, y in s.points:
                step_idx = max(0, min(STEPS - 1, int(x / col_w)))
                buckets.setdefault(step_idx, []).append(y)
            for step, ys in buckets.items():
                y = float(np.mean(ys))
                self.schedule[step].append((s.instrument, self.y_to_note(y), (step + 0.5) * col_w, y))
        for i, notes in enumerate(self.schedule):
            uniq = {(n[0], n[1]): n for n in notes}
            self.schedule[i] = list(uniq.values())[:4]
        self.playing = True
        self.play_t0 = time.monotonic()
        self.play_step = -1

    def stop_playback(self):
        self.playing = False

    def update_playback(self, now):
        if not self.playing:
            return
        step = int((now - self.play_t0) / STEP_DUR)
        while self.play_step < step:
            self.play_step += 1
            if self.play_step >= STEPS:
                if self.loop and self.strokes:
                    self.start_playback()
                else:
                    self.playing = False
                return
            if self.play_step % 8 == 0:
                self.synth.sfx("kick")
            elif self.play_step % 4 == 2:
                self.synth.sfx("hat")
            notes = self.schedule[self.play_step]
            for inst, idx, x, y in notes:
                self.play_note(inst, idx, x, y, vol=0.8 if len(notes) > 1 else 1.0)

    # ---------- input ----------
    def handle_hand(self, hand, now):
        st = self.hands.setdefault(hand.label, HandState())
        st.seen_t = self.last_hand_t = now
        tip = hand.index_tip
        st.pos = tip.copy() if st.pos is None else st.pos * 0.45 + tip * 0.55
        x, y = int(st.pos[0]), int(st.pos[1])
        # Majority vote over the last few frames: a gesture only changes once it has
        # held steady, so noisy frames (e.g. near the bottom edge) don't flicker.
        st.history.append(hand.gesture())
        del st.history[:-GESTURE_FRAMES]
        g = st.gesture = Counter(st.history).most_common(1)[0][0]

        if g == PALM:
            st.palm_t = st.palm_t or now
            if now - st.palm_t > PALM_CLEAR:
                self.clear()
                st.palm_t = now + 2
        else:
            st.palm_t = 0.0

        # Play once per gesture: holding it would otherwise restart the song.
        rock_started = g == ROCK and not st.rock_held
        st.rock_held = g == ROCK
        if rock_started and now - self.last_rock_t > 1.5:
            self.last_rock_t = now
            self.start_playback()
            if self.playing:
                self.toast("Playing your drawing")

        btn = self.hit_button(x, y) if g in (DRAW, HOVER) else -1
        if btn >= 0 or (y < TOP and g in (DRAW, HOVER)):
            if btn != st.dwell_btn:
                st.dwell_btn, st.dwell_t = btn, now
            elif btn >= 0 and st.dwell_t and now - st.dwell_t > DWELL_SELECT:
                self.press(btn)
                st.dwell_t = 0.0
            st.stroke = None
            return st, g
        st.dwell_btn = -1

        if g != DRAW:
            st.stroke = None
            st.last_note = -1
            return st, g

        if self.tool == ERASER:
            self.erase_at(x, y)
            return st, g

        if st.stroke is None:
            st.stroke = Stroke(self.tool, [(x, y)])
            self.strokes.append(st.stroke)
            self.ink_segment((x, y), (x, y), self.tool)
            st.moved_since_note = 999
        else:
            px, py = st.stroke.points[-1]
            d = math.hypot(x - px, y - py)
            if d < 2:
                return st, g
            self.ink_segment((px, py), (x, y), st.stroke.instrument)
            st.stroke.points.append((x, y))
            st.moved_since_note += d

        idx = self.y_to_note(y)
        if now - st.last_note_t > 0.09 and (idx != st.last_note or st.moved_since_note > 120):
            self.play_note(st.stroke.instrument, idx, x, y)
            st.last_note, st.last_note_t, st.moved_since_note = idx, now, 0.0
        return st, g

    def press(self, btn):
        self.synth.sfx("click")
        if btn < len(INSTRUMENTS):
            self.tool = btn
            for st in self.hands.values():
                st.stroke = None
            self.toast(f"{INSTRUMENTS[btn][0]} selected")
        elif btn == ERASER:
            self.tool = ERASER
            for st in self.hands.values():
                st.stroke = None
            self.toast("Eraser")
        elif btn == CLEAR:
            self.clear()
        elif btn == PLAY:
            if self.playing:
                self.stop_playback()
            else:
                self.start_playback()
        elif btn == LOOP:
            self.loop = not self.loop
            self.toast("Loop on" if self.loop else "Loop off")

    # ---------- rendering ----------
    def render(self, frame, hand_views, now, fps):
        dt = min(0.1, now - self._last_render)
        self._last_render = now

        # background
        if self.show_camera:
            out = cv2.multiply(cv2.transform(frame, self.bg_matrix), self.vig, scale=1 / 255)
        else:
            out = self.dark_bg.copy()
        out = cv2.add(out, self.lanes_layer)

        # lane under each drawing finger
        for _, st, g in hand_views:
            if g == DRAW and TOP <= st.pos[1] < self.bottom and self.tool != ERASER:
                y0, y1 = self.lane_bounds(self.y_to_note(st.pos[1]))
                ui.panel(out, RAIL_W + 12, y0, self.w, y1, 0, INK_COLORS[self.tool], 0.07)

        # playback column + playhead
        if self.playing and 0 <= self.play_step < STEPS:
            col_w = self.w / STEPS
            frac = (now - self.play_t0) / STEP_DUR / STEPS
            px = int(min(1, frac) * self.w)
            ui.panel(out, int(self.play_step * col_w), TOP, int((self.play_step + 1) * col_w), self.bottom, 0, ACCENT, 0.05)
            for wdt, a in ((14, 0.06), (6, 0.15)):
                ui.panel(out, px - wdt // 2, TOP, px + wdt // 2, self.bottom, 0, ACCENT, a)
            cv2.line(out, (px, TOP), (px, self.bottom), (255, 255, 255), 2, cv2.LINE_AA)

        # ink: glow + colored body + bright core
        glow, ink, ink_mask = self.ink_layers()
        out = cv2.max(cv2.add(out, glow), ink)
        cv2.copyTo(ink, ink_mask, out)

        self.draw_effects(out, now, dt)
        self.draw_rail(out, now, hand_views)
        self.draw_dock(out, now, hand_views)
        self.draw_hands(out, now, hand_views)
        self.draw_bottom_bar(out, hand_views, fps)
        self.draw_toast(out, now)
        if now - self.last_hand_t > 1.5 and not self.strokes:
            self.draw_welcome(out, now)
        return out

    def draw_effects(self, out, now, dt):
        alive = []
        for x, y, color, t0 in self.effects:
            age = now - t0
            if age < 0.55:
                k = age / 0.55
                cv2.circle(out, (int(x), int(y)), int(12 + 70 * k), color, max(1, int(4 * (1 - k))), cv2.LINE_AA)
                alive.append([x, y, color, t0])
        self.effects = alive
        alive = []
        for p in self.particles:
            age = now - p[5]
            if age < 0.6:
                p[0] += p[2] * dt
                p[1] += p[3] * dt
                p[3] += 220 * dt  # a little gravity
                r = max(1, int(4 * (1 - age / 0.6)))
                cv2.circle(out, (int(p[0]), int(p[1])), r, ui.mix(p[4], (255, 255, 255), 0.4), -1, cv2.LINE_AA)
                alive.append(p)
        self.particles = alive

    def draw_rail(self, out, now, hand_views):
        def base(img):
            ui.panel(img, 10, TOP, RAIL_W, self.bottom, 14, PANEL, 0.6, border=(255, 255, 255), border_alpha=0.08)
            for i, midi in enumerate(SCALE_MIDI):
                y0, y1 = self.lane_bounds(i)
                ui.text(img, note_name(midi), (10 + RAIL_W) // 2, (y0 + y1) // 2, 15, MUTED, "semibold", "cm")
        self.overlays.draw(out, "rail", (10, TOP, RAIL_W, self.bottom), base)

        active = {self.y_to_note(st.pos[1]) for _, st, g in hand_views
                  if g == DRAW and TOP <= st.pos[1] < self.bottom}
        for i, midi in enumerate(SCALE_MIDI):
            t, inst = self.note_flash[i]
            k = max(0.0, 1 - (now - t) / 0.45)
            if k <= 0 and i not in active:
                continue
            y0, y1 = self.lane_bounds(i)
            if k > 0:
                ui.panel(out, 14, y0 + 3, RAIL_W - 4, y1 - 3, 9, INK_COLORS[inst], 0.35 + 0.6 * k)
            else:
                ui.panel(out, 14, y0 + 3, RAIL_W - 4, y1 - 3, 9, (255, 255, 255), 0.14)
            ui.text(out, note_name(midi), (10 + RAIL_W) // 2, (y0 + y1) // 2, 15,
                    (20, 20, 20) if k > 0.5 else (255, 255, 255), "semibold", "cm")

    def draw_dock(self, out, now, hand_views):
        x0, y0, x1, y1 = self.dock
        hover = {st.dwell_btn: st for _, st, _ in hand_views if st.dwell_btn >= 0}
        key = ("dock", self.tool, self.playing, self.loop, frozenset(hover))
        self.overlays.draw(out, key, (x0, y0, x1, y1), lambda img: self._dock_base(img, hover))

        for i, st in hover.items():
            if not st.dwell_t:
                continue
            bx0, by0, bx1, by1 = self.buttons[i]
            frac = (now - st.dwell_t) / DWELL_SELECT
            if i < len(INSTRUMENTS):
                w = int((bx1 - bx0 - 30) * min(1, frac))
                ui.panel(out, bx0 + 15, by1 + 5, bx0 + 15 + max(4, w), by1 + 9, 2, (255, 255, 255), 0.9)
            else:
                ui.ring_progress(out, (bx0 + bx1) // 2, (by0 + by1) // 2, 31, frac, (255, 255, 255), 3)

        # tooltip under hovered icon button
        for i in hover:
            if i >= len(INSTRUMENTS):
                bx0, _, bx1, _ = self.buttons[i]
                label = BUTTON_NAMES[i]
                tw, th = ui.text_size(label, 14, "semibold")
                cx = (bx0 + bx1) // 2
                ui.panel(out, cx - tw // 2 - 10, y1 + 8, cx + tw // 2 + 10, y1 + 8 + th + 10, 10, PANEL, 0.85)
                ui.text(out, label, cx, y1 + 13, 14, (240, 240, 240), "semibold", "ct")

        # playback progress under the dock
        if self.playing:
            frac = min(1.0, (now - self.play_t0) / (STEP_DUR * STEPS))
            ui.panel(out, x0 + 22, y1 - 4, x1 - 22, y1 - 1, 2, (255, 255, 255), 0.12)
            ui.panel(out, x0 + 22, y1 - 4, x0 + 22 + max(4, int((x1 - x0 - 44) * frac)), y1 - 1, 2, (110, 200, 60), 0.95)

    def _dock_base(self, out, hover):
        x0, y0, x1, y1 = self.dock
        ui.panel(out, x0, y0, x1, y1, 22, PANEL, 0.78, border=(255, 255, 255), border_alpha=0.12)
        for sx in (self.buttons[3][2] + 9, self.buttons[5][2] + 9):
            cv2.line(out, (sx, y0 + 18), (sx, y1 - 18), (70, 70, 70), 1, cv2.LINE_AA)
        for i, (bx0, by0, bx1, by1) in enumerate(self.buttons):
            cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
            hovered = i in hover
            if i < len(INSTRUMENTS):
                color = INK_COLORS[i]
                selected = self.tool == i
                if selected:
                    ui.panel(out, bx0, by0, bx1, by1, 25, color, 0.95)
                else:
                    ui.panel(out, bx0, by0, bx1, by1, 25, (255, 255, 255), 0.13 if hovered else 0.06)
                tx = bx0 + 16
                if ui.has_emoji():
                    ui.text(out, INSTR_EMOJI[i], tx, cy, 22, (255, 255, 255), "emoji", "lm")
                    tx += 32
                else:
                    cv2.circle(out, (tx + 7, cy), 7, color, -1, cv2.LINE_AA)
                    tx += 22
                ui.text(out, INSTRUMENTS[i][0], tx, cy, 18,
                        (25, 20, 20) if selected else (235, 235, 235), "semibold", "lm")
                if not selected:
                    cv2.circle(out, (bx1 - 16, cy), 5, color, -1, cv2.LINE_AA)
            else:
                on = (i == ERASER and self.tool == ERASER) or (i == PLAY and self.playing) or (i == LOOP and self.loop)
                bg = {PLAY: (110, 200, 60), LOOP: (230, 160, 70)}.get(i, (255, 255, 255))
                if on:
                    ui.panel(out, bx0, by0, bx1, by1, 16, bg, 0.92)
                else:
                    ui.panel(out, bx0, by0, bx1, by1, 16, (255, 255, 255), 0.13 if hovered else 0.06)
                fg = (25, 20, 20) if on else (240, 240, 240)
                draw_icon = {ERASER: ui.icon_eraser, CLEAR: ui.icon_trash, LOOP: ui.icon_loop,
                             PLAY: ui.icon_stop if self.playing else ui.icon_play}[i]
                draw_icon(out, cx, cy, 26, fg)

    def draw_hands(self, out, now, hand_views):
        for hand, st, g in hand_views:
            pts = hand.pts.astype(int)
            for a, b in CONNECTIONS:
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), (150, 150, 150), 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(out, tuple(p), 2, (200, 200, 200), -1, cv2.LINE_AA)

            x, y = int(st.pos[0]), int(st.pos[1])
            in_canvas = y >= TOP and st.dwell_btn < 0
            if g == PALM:
                cx, cy = hand.pts[9].astype(int)
                frac = (now - st.palm_t) / PALM_CLEAR if st.palm_t and st.palm_t <= now else 0
                ui.ring_progress(out, cx, cy, 54, frac, (90, 90, 255), 6)
                self.pill(out, cx, cy + 74, "Hold to clear", (90, 90, 255))
            elif g == ROCK:
                self.pill(out, x, y - 34, "Play!", (110, 200, 60))
            elif g == DRAW and in_canvas and self.tool == ERASER:
                cv2.circle(out, (x, y), ERASER_R, (255, 255, 255), 2, cv2.LINE_AA)
                ui.panel(out, x - ERASER_R, y - ERASER_R, x + ERASER_R, y + ERASER_R, ERASER_R, (255, 255, 255), 0.08)
            elif g == DRAW and in_canvas:
                color = INK_COLORS[self.tool]
                cv2.circle(out, (x, y), 17, color, 2, cv2.LINE_AA)
                cv2.circle(out, (x, y), 6, (255, 255, 255), -1, cv2.LINE_AA)
                self.pill(out, x + 30, y - 28, note_name(SCALE_MIDI[self.y_to_note(y)]), color, anchor="l")
            else:
                cv2.circle(out, (x, y), 13, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(out, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)

    def pill(self, out, x, y, label, color, anchor="c"):
        tw, th = ui.text_size(label, 15, "bold")
        w, h = tw + 22, th + 12
        x0 = x - w // 2 if anchor == "c" else x
        ui.panel(out, x0, y - h // 2, x0 + w, y + h // 2, h // 2, color, 0.92)
        ui.text(out, label, x0 + w // 2, y, 15, (20, 20, 20), "bold", "cm")

    def draw_bottom_bar(self, out, hand_views, fps):
        gestures = {g for _, _, g in hand_views}
        hints = [("☝", "Draw", DRAW), ("✌", "Move / select", HOVER),
                 ("\U0001F918", "Play song", ROCK), ("\U0001F590", "Hold to clear", PALM)]
        emoji = ui.has_emoji()
        widths = [ui.text_size(lbl, 15, "semibold")[0] + (52 if emoji else 28) for _, lbl, _ in hints]
        total = sum(widths) + 10 * (len(hints) - 1)
        cy = self.h - BOTTOM_BAR // 2
        x0 = (self.w - total) // 2
        self.overlays.draw(out, ("hints", frozenset(gestures)), (x0, cy - 19, x0 + total, cy + 19),
                           lambda img: self._hint_chips(img, hints, widths, x0, cy, gestures, emoji))
        ui.text(out, f"{fps:.0f} fps", self.w - 18, cy, 13, MUTED, "regular", "rm")
        ui.text(out, f"{len(self.strokes)} strokes", 18, cy, 13, MUTED, "regular", "lm")

    def _hint_chips(self, out, hints, widths, x, cy, gestures, emoji):
        for (em, lbl, g), w in zip(hints, widths):
            active = g in gestures
            ui.panel(out, x, cy - 18, x + w, cy + 18, 18, (255, 255, 255) if active else PANEL,
                     0.9 if active else 0.62, border=None if active else (255, 255, 255), border_alpha=0.1)
            tx = x + 14
            if emoji:
                ui.text(out, em, tx, cy, 18, (255, 255, 255), "emoji", "lm")
                tx += 26
            ui.text(out, lbl, tx, cy, 15, (25, 20, 20) if active else (225, 225, 225), "semibold", "lm")
            x += w + 10

    def draw_toast(self, out, now):
        age = now - self.toast_t
        if not self.toast_msg or age < 0 or age > 1.4:
            return
        op = min(1.0, age / 0.12, (1.4 - age) / 0.3)
        tw, th = ui.text_size(self.toast_msg, 17, "semibold")
        y = self.dock[3] + 34
        cx = self.w // 2
        ui.panel(out, cx - tw // 2 - 20, y - th // 2 - 10, cx + tw // 2 + 20, y + th // 2 + 10,
                 th // 2 + 10, (255, 255, 255), 0.92 * op)
        ui.text(out, self.toast_msg, cx, y, 17, (25, 20, 20), "semibold", "cm", opacity=op)

    def draw_welcome(self, out, now):
        cx, cy = self.w // 2, (TOP + self.bottom) // 2
        pulse = 0.5 + 0.5 * math.sin((now - self.t_start) * 3)
        ui.panel(out, cx - 270, cy - 110, cx + 270, cy + 110, 28, PANEL, 0.82, border=(255, 255, 255), border_alpha=0.15)
        if ui.has_emoji():
            ui.text(out, "✋", cx, cy - 52, int(44 + 6 * pulse), (255, 255, 255), "emoji", "cm")
        ui.text(out, "Raise your hand to start", cx, cy + 8, 28, (255, 255, 255), "bold", "cm")
        ui.text(out, "Point one finger and draw - every line is a melody", cx, cy + 46, 16, MUTED, "regular", "cm")
        ui.text(out, "Higher = higher notes  ·  colors = instruments", cx, cy + 72, 14, (130, 130, 130), "regular", "cm")

    # ---------- main loop ----------
    def run(self):
        win = "Air Canvas Music"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, self.w, self.h)
        fps, last, fullscreen = 0.0, time.monotonic(), False
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                if frame.shape[1] != self.w or frame.shape[0] != self.h:
                    frame = cv2.resize(frame, (self.w, self.h))
                now = time.monotonic()
                hands = self.tracker.process(frame)  # landmarks are already mapped to canvas pixels
                # show the same reachable camera area stretched over the canvas, so the
                # camera picture, the skeleton and the cursor all line up
                view = cv2.resize(frame[:int(self.h * REACH_Y), :int(self.w * REACH_X)], (self.w, self.h))
                hand_views = [(hand, *self.handle_hand(hand, now)) for hand in hands]
                for label, st in list(self.hands.items()):
                    if now - st.seen_t > 0.3:
                        del self.hands[label]
                self.update_playback(now)

                dt, last = now - last, now
                fps = fps * 0.9 + (1 / dt if dt > 0 else 0) * 0.1
                cv2.imshow(win, self.render(view, hand_views, now, fps))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                elif key == ord("c"):
                    self.clear()
                elif key == ord("p"):
                    self.press(PLAY)
                elif key == ord("l"):
                    self.press(LOOP)
                elif key == ord("b"):
                    self.show_camera = not self.show_camera
                elif key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                elif key == ord("s"):
                    name = time.strftime("air_canvas_%Y%m%d_%H%M%S.png")
                    glow, ink, ink_mask = self.ink_layers()
                    art = cv2.max(glow, ink)
                    cv2.copyTo(ink, ink_mask, art)
                    if cv2.imwrite(name, art):
                        self.toast(f"Saved {name}")
                    else:
                        self.toast("Could not save image")
                elif ord("1") <= key <= ord("4"):
                    self.press(key - ord("1"))
                elif key == ord("e"):
                    self.press(ERASER)
        finally:
            self.cap.release()
            self.tracker.close()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    App(args.camera, args.width, args.height).run()


if __name__ == "__main__":
    main()
