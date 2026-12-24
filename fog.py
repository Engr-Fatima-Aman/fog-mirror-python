import cv2
import numpy as np

DIV = 3  # fog layer is 1/3 of the work resolution (fast + soft)

# tint is BGR; mix = how much tint blends into the blurred glass
TYPES = {
    "Frost": dict(tint=(255, 247, 240), mix=0.38, strength=0.93, blur=10),
    "Steam": dict(tint=(245, 245, 245), mix=0.55, strength=0.97, blur=14),
    "Smoke": dict(tint=(230, 170, 190), mix=0.50, strength=0.92, blur=12),
    "Glitter": dict(tint=(255, 235, 245), mix=0.40, strength=0.90, blur=10, glitter=True),
}
ORDER = list(TYPES)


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
        self._tint_key = None
        self._tint_img = None
        self._sp = None
        self._gt = 0

    def clear(self):
        self.fog[:] = 0

    def level_at(self, p, r):
        x, y, r = int(p[0] / DIV), int(p[1] / DIV), max(1, int(r / DIV))
        reg = self.fog[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        return float(reg.max()) if reg.size else 0.0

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

    def stamp_heart(self, c, r):
        t = np.linspace(0, 2 * np.pi, 60)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        pts = np.stack([c[0] + x * r / 17, c[1] + y * r / 17], 1) / DIV
        cv2.fillPoly(self.fog, [pts.astype(np.int32)], 0)

    def stamp_smiley(self, c, r):
        cx, cy, rr = int(c[0] / DIV), int(c[1] / DIV), max(4, int(r / DIV))
        cv2.circle(self.fog, (cx, cy), rr, 0, -1)
        ex, ey, er = int(rr * 0.38), int(rr * 0.3), max(1, int(rr * 0.13))
        cv2.circle(self.fog, (cx - ex, cy - ey), er, 1.0, -1)
        cv2.circle(self.fog, (cx + ex, cy - ey), er, 1.0, -1)
        cv2.ellipse(self.fog, (cx, cy + int(rr * 0.05)), (int(rr * 0.55), int(rr * 0.5)),
                    0, 20, 160, 1.0, max(1, int(rr * 0.1)))

    def _tint(self, color, shape):
        key = (color, shape)
        if self._tint_key != key:
            self._tint_img = np.full(shape, color, np.uint8)
            self._tint_key = key
        return self._tint_img

    def _glitter(self, out):
        self._gt += 1
        if self._gt % 3 == 0:
            m = (np.random.rand(self.h, self.w) < 0.012) & (self.fog > 0.35)
            m = cv2.resize(m.astype(np.uint8), (self.ww, self.wh), interpolation=cv2.INTER_NEAREST)
            self._sp = cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0
        if self._sp is not None:
            out[self._sp] = (255, 255, 255)

    def render(self, frame, darkness, kind="Frost"):
        p = TYPES[kind]
        base = frame if darkness <= 0 else cv2.convertScaleAbs(frame, alpha=1 - darkness)
        if self.fog.max() < 0.01:
            return base
        a = cv2.GaussianBlur(self.fog, (0, 0), 1.6)
        a = np.clip(a * 1.35, 0, 1) * p["strength"]
        a = cv2.resize(a, (self.ww, self.wh), interpolation=cv2.INTER_LINEAR)
        bd = p["blur"]
        tiny = cv2.resize(frame, (self.ww // bd, self.wh // bd), interpolation=cv2.INTER_AREA)
        tiny = cv2.GaussianBlur(tiny, (0, 0), 1.2)
        frost = cv2.resize(tiny, (self.ww, self.wh), interpolation=cv2.INTER_CUBIC)
        frost = cv2.addWeighted(frost, 1 - p["mix"], self._tint(p["tint"], frost.shape), p["mix"], 0)
        out = cv2.blendLinear(base, frost, 1 - a, a)
        if p.get("glitter"):
            self._glitter(out)
        return out