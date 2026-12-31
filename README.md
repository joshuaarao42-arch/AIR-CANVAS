# Air Canvas Music 🎨🎵

Draw in the air with your finger using your webcam, and your drawing turns into music.

Computer vision (MediaPipe Hand Landmarker) tracks up to two hands. Every sound is
synthesized in code with NumPy, so there are no audio files to download.

## Requirements

- Windows 10/11 (macOS/Linux should work but are untested)
- Python 3.12 (3.11+ should also work)
- A webcam
- Speakers or headphones

## Quick start

```powershell
git clone https://github.com/joshuaarao42-arch/AIR-CANVAS.git
cd AIR-CANVAS
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The first run downloads the hand-tracking model (~8 MB) into `models/`.

**Options**

| Flag | Default | Purpose |
|---|---|---|
| `--camera N` | `0` | Use another webcam (try `1`) |
| `--width W --height H` | `1280 x 720` | Requested camera resolution |

## How to play

| Gesture | What it does |
|---|---|
| ☝️ Index finger up | **Draw.** Notes play as you draw: higher on screen = higher pitch, left/right = stereo pan |
| ✌️ Index + middle up | **Move / select.** Hover over a top-bar button for ~0.45 s to press it |
| 🤘 Index + pinky up | **Play song.** A playhead sweeps left to right over a simple beat and plays your drawing |
| 🖐️ Open palm, hold 1 s | **Clear** the canvas |

Gestures are decided over the last few frames, so a gesture change takes about 0.2 s to register.

## The screen

- **Dock (top):** four instruments (**Bell, Flute, Synth, Harp**), each with its own ink color,
  then Eraser, Clear, Play/Stop and Loop.
- **Pitch rail (left):** the note for each horizontal lane. Lanes light up in the instrument's
  color as notes sound. Notes use a C-major pentatonic scale, so any doodle sounds good.
- **Hint bar (bottom):** the four gestures. The one you're making is highlighted.
- Strokes glow, notes burst into rings and sparks, and a playhead sweeps during playback.

**Keyboard shortcuts**

| Key | Action |
|---|---|
| `1`–`4` | Pick instrument |
| `e` | Eraser |
| `p` | Play / stop |
| `l` | Loop playback |
| `c` | Clear canvas |
| `b` | Toggle camera background / dark background |
| `f` | Fullscreen |
| `s` | Save drawing as PNG |
| `q` / `Esc` | Quit |

## Settings

Edit the constants at the top of [main.py](main.py):

- `REACH_X`, `REACH_Y` (default `0.85`, `0.75`): the part of the camera image used for the canvas.
  Lower values make the bottom notes easier to reach; raise them if your hand goes off-screen.
- `GESTURE_FRAMES` (default `7`): how many frames a gesture must hold before it changes.
  Lower it for quicker response, raise it if gestures still flicker.
- `STEP_DUR` (default `0.13` s): playback speed.

## Project structure

```
air-canvas-music/
├── main.py          # app loop, gestures, drawing, playback, rendering
├── tracker.py       # MediaPipe hand tracking and gesture detection
├── synth.py         # software synthesizer: instruments, drums, UI sounds
├── ui.py            # drawing toolkit: text/emoji, panels, icons, cached overlays
├── requirements.txt
├── README.md
├── CONTRIBUTING.md
└── .gitignore
```

## Troubleshooting

- **Wrong camera opens:** run with `--camera 1` (or `2`).
- **Hand disappears near the bottom of the screen:** lower `REACH_Y` in `main.py`.
- **Emoji icons show as blank boxes:** your Windows emoji font is older. The app falls back to
  plain colored dots. Newer emoji such as the harp need a recent Windows emoji font.
- **Tracking is jumpy:** improve lighting, use a plain background, and keep your hand about
  40–80 cm from the camera.
- **No sound:** check that the default playback device is set correctly in Windows sound settings.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
