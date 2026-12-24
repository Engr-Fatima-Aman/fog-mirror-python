# Fog Mirror (Python)

A real-time "foggy mirror" for your webcam. Breathe on the glass, write on it with your finger, and wipe it clear with your hand. Everything runs locally and offline.

**[Watch the demo on LinkedIn](LINKEDIN_POST_URL)** | **[Download for Windows](https://github.com/GITHUB_USERNAME/fog-mirror-python/releases/latest)** | **[Web version](WEB_DEMO_URL)**

## Features

- **Mouth fog:** open your mouth and a frosted haze builds up at your lips and follows your head
- **Finger writing:** point with your index finger to write in the fog, as if on real glass
- **Pen lift:** raise two fingers to move without drawing
- **Palm wipe:** open your whole hand to wipe the glass clear
- **Stamps:** pinch your thumb and index finger to stamp a heart or a smiley
- **Fog types:** Frost, Steam, Smoke and Glitter
- **Frosted glass look:** the fog shows a blurred, whitened copy of the camera picture
- **Realistic sounds:** a breath when your mouth opens, and glass rub that follows your hand speed
- **Full-screen, no menus:** everything is controlled by gestures and keys
- **Screenshots:** save your creation with one key

## Download (Windows, no install)

1. Open the [Releases page](https://github.com/GITHUB_USERNAME/fog-mirror-python/releases/latest)
2. Download `FogMirror-Windows.zip` and unzip the whole folder
3. Double-click `FogMirror.exe` and allow camera access

## Run from source

Requires Windows and Python PYTHON_VERSION. MediaPipe does not support every Python release, so a close version is safest.

```bash
git clone https://github.com/GITHUB_USERNAME/fog-mirror-python.git
cd fog-mirror-python
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The first start generates the sound files in a `sounds/` folder. You can replace them with your own recordings (same file names) for even more realistic audio.

## Gestures

| Gesture | Action |
|---|---|
| Open your mouth | Fog builds at your mouth |
| Index finger only | Write (clears the fog) |
| Index and middle finger | Pen lifted, move without drawing |
| Open hand, all fingers | Wipe the glass |
| Pinch thumb and index finger | Stamp a heart or smiley |

## Controls

| Key | Action |
|---|---|
| F | Change fog type |
| T | Change stamp (heart or smiley) |
| B | Change background darkness |
| [ and ] | Pen size |
| - and = | Fog intensity |
| C | Clear all fog |
| S | Save screenshot (saved in `screenshots/`) |
| M | Mute sound |
| K | Show or hide the pen cursor |
| D | Show debug info (FPS, gestures) |
| Q or Esc | Quit |

## How it works

- **Threaded camera capture:** the webcam is read in its own thread, so the display never waits on it
- **Tracking:** MediaPipe Face Mesh and Hands run on a downscaled frame in a background thread. The mouth-open test uses lip landmark distances, and the gestures come from per-finger extension ratios with two thresholds (hysteresis) plus frame debouncing, which stops them flickering
- **Smooth pen:** the fingertip is filtered with a One Euro filter (heavy smoothing when slow, light when fast) and drawn as curved strokes between points
- **Fog layer:** a NumPy float array (0 is clear, 1 is fogged) at reduced resolution. Mouth puffs are soft blobs added with array operations, and the pen, palm and stamps erase from it with OpenCV drawing
- **Frosted glass:** the camera frame is downscaled, blurred, tinted and blended in wherever the fog is
- **Sound:** breath and glass-rub sounds are synthesized from shaped noise. The rub loops play silently in the background, and their volume follows your hand speed, but only while you touch fogged glass

## Tech stack

Python, OpenCV, MediaPipe, NumPy, pygame, PyInstaller

## Project structure

```
main.py       app loop, gestures to fog, keyboard controls
camera.py     threaded webcam capture
tracker.py    MediaPipe face and hand tracking, gesture logic
fog.py        fog layer, frosted rendering, fog types, stamps
filters.py    One Euro filter for pen smoothing
sounds.py     sound generation and playback
```

## Tuning

If gestures feel off in your lighting, adjust these values:

- `tracker.py`: `FINGER_ON` and `FINGER_OFF` (finger detection), `MOUTH_ON` (mouth open), `PINCH_ON` (pinch), `TRACK_W` (lower for more speed)
- `fog.py`: the `TYPES` table (fog colors, blur and strength)

## Notes

- Windows only, because the screen size is read through the Windows API
- Good lighting and a hand facing the camera give the best tracking
- Pointing straight at the lens is the hardest pose for the tracker

## Related

The same idea built for the browser with JavaScript and MediaPipe Tasks Vision: [WEB_DEMO_URL](WEB_DEMO_URL)

## License

MIT. See the [LICENSE](LICENSE) file.
