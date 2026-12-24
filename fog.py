import cv2
import numpy as np

DIV = 3                 # fog layer is 1/3 of the work resolution (fast + soft)
FROST_STRENGTH = 0.93   # how opaque the frosted glass gets
BLUR_DIV = 10           # higher = blurrier glass


def _make_blob(n=64):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot((x + 0.5) / n * 2 - 1, (y + 0.5) / n * 2 - 1)
    a = np.clip(1 - d, 0, 1)
    return a * a * (3 - 2 * a)


class Fog:
    def __init__(self, ww, wh):
        self.ww, self.wh = ww, wh
        self.w, self.h = ww // DIV, wh // DIV
        self.fog = np.zeros((self.h, self.w), np.float32)
        self.blob = _make_blob()

    def clear(self):
        self.fog[:] = 0

    def add_blob(self, x, y, r, amount):
        cx, cy, r = int(x / DIV), int(y / DIV), max(2, int(r / DIV))
        size = r * 2
        x0, y0 = cx - r, cy - r
        fx0, fy0 = max(x0, 0), max(y0, 0)
        fx1, fy1 = min(x0 + size, self.w), min(y0 + size, self.h)
        if fx1 <= fx0 or fy1 <= fy0:
            return
        b = cv2.resize(self.blob, (size, size))[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
        reg = self.fog[fy0:fy1, fx0:fx1]
        reg += b * amount
        np.minimum(reg, 1.0, out=reg)

    def erase_circle(self, p, r):
        cv2.circle(self.fog, (int(p[0] / DIV), int(p[1] / DIV)), max(1, int(r / DIV)), 0, -1)

    def erase_line(self, p0, p1, width):
        cv2.line(self.fog, (int(p0[0] / DIV), int(p0[1] / DIV)),
                 (int(p1[0] / DIV), int(p1[1] / DIV)), 0, max(1, int(width / DIV)))

    def erase_curve(self, p0, c, p1, width):
        t = np.linspace(0, 1, 7)[:, None]
        pts = (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(c) + t ** 2 * np.array(p1)
        pts = (pts / DIV).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(self.fog, [pts], False, 0, max(1, int(width / DIV)))

    def render(self, frame, darkness):
        base = frame if darkness <= 0 else cv2.convertScaleAbs(frame, alpha=1 - darkness)
        if self.fog.max() < 0.01:
            return base
        a = cv2.GaussianBlur(self.fog, (0, 0), 1.6)
        a = np.clip(a * 1.35, 0, 1) * FROST_STRENGTH
        a = cv2.resize(a, (self.ww, self.wh), interpolation=cv2.INTER_LINEAR)
        tiny = cv2.resize(frame, (self.ww // BLUR_DIV, self.wh // BLUR_DIV),
                          interpolation=cv2.INTER_AREA)
        tiny = cv2.GaussianBlur(tiny, (0, 0), 1.2)
        frost = cv2.resize(tiny, (self.ww, self.wh), interpolation=cv2.INTER_CUBIC)
        frost = cv2.convertScaleAbs(frost, alpha=0.62, beta=255 * 0.38)
        return cv2.blendLinear(base, frost, 1 - a, a)