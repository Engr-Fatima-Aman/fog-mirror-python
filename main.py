import ctypes
import math
import os
import random
import time
from datetime import datetime

import cv2
import numpy as np

from camera import Camera
from fog import Fog
from tracker import Tracker

ctypes.windll.user32.SetProcessDPIAware()
SW = ctypes.windll.user32.GetSystemMetrics(0)
SH = ctypes.windll.user32.GetSystemMetrics(1)
WW = 1280
WH = int(round(WW * SH / SW))
WINDOW = "Fog Mirror"
DARK_LEVELS = [0.0, 0.3, 0.5, 0.7]
settings = {"pen": 3, "intensity": 0.85, "dark": 2}


def pen_width():
    return WW * 0.004 * settings["pen"]


def cover(img, w, h):
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = max(int(round(iw * s)), w), max(int(round(ih * s)), h)
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x, y = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(r[y:y + h, x:x + w])


def make_mapper(iw, ih):
    s = max(WW / iw, WH / ih)
    dw, dh = iw * s, ih * s
    ox, oy = (dw - WW) / 2, (dh - WH) / 2
    return (lambda nx, ny: ((1 - nx) * dw - ox, ny * dh - oy)), dw


def interact(st, fog, mem, to_work, dw):
    m, h = st["mouth"], st["hand"]

    # mouth: soft puffs that wander around the mouth and build up
    open_ = m["visible"] and m["open"]
    mem["breath"] = min(1.0, mem["breath"] + 0.025) if open_ else max(0.0, mem["breath"] - 0.04)
    if open_:
        x, y = to_work(m["x"], m["y"])
        r = m["size"] * dw * (0.35 + 0.5 * mem["breath"])
        amount = 0.04 + 0.08 * settings["intensity"]
        for _ in range(2):
            fog.add_blob(x + random.uniform(-0.5, 0.5) * r, y + random.uniform(-0.5, 0.5) * r,
                         r * random.uniform(0.6, 1.1), amount)

    # forget old strokes when the tool changes
    if not h["visible"] or h["mode"] != "point":
        mem["tip"] = mem["mid"] = None
    if not h["visible"] or h["mode"] != "erase":
        mem["palm"] = None
    if not h["visible"] or h["seq"] == mem["seq"]:
        return
    mem["seq"] = h["seq"]

    if h["mode"] == "point":
        p, w, t = to_work(*h["tip"]), pen_width(), mem["tip"]
        if t is None or math.hypot(p[0] - t[0], p[1] - t[1]) > WW * 0.15:
            mem["tip"] = mem["mid"] = p
            fog.erase_circle(p, w / 2)
        else:
            mid = ((t[0] + p[0]) / 2, (t[1] + p[1]) / 2)
            fog.erase_curve(mem["mid"], t, mid, w)
            mem["tip"], mem["mid"] = p, mid
    elif h["mode"] == "erase":
        p, r = to_work(*h["palm"]), h["size"] * dw * 1.4
        fog.erase_circle(p, r)
        if mem["palm"]:
            fog.erase_line(mem["palm"], p, 2 * r)
        mem["palm"] = p


def draw_cursor(img, h, to_work, dw):
    if not h["visible"]:
        return
    if h["mode"] in ("point", "hover"):
        x, y = map(int, to_work(*h["tip"]))
        r = int(pen_width() / 2) + 4
        if h["mode"] == "point":
            cv2.circle(img, (x, y), r, (255, 210, 120), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, (255, 255, 255), 2, cv2.LINE_AA)
    elif h["mode"] == "erase":
        x, y = map(int, to_work(*h["palm"]))
        cv2.circle(img, (x, y), int(h["size"] * dw * 1.4), (255, 255, 255), 2, cv2.LINE_AA)


def main():
    cam, tracker, fog = Camera(), Tracker(), Fog(WW, WH)
    mem = {"breath": 0.0, "seq": -1, "tip": None, "mid": None, "palm": None}
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    debug, fps, n, t0, last_count = False, 0, 0, time.time(), -1
    try:
        while True:
            if cam.count == last_count:
                time.sleep(0.002)
                continue
            frame = cam.read()
            if frame is None:
                continue
            last_count = cam.count
            tracker.submit(frame)
            ih, iw = frame.shape[:2]
            to_work, dw = make_mapper(iw, ih)
            st = tracker.get()
            interact(st, fog, mem, to_work, dw)

            work = cover(cv2.flip(frame, 1), WW, WH)
            out = fog.render(work, DARK_LEVELS[settings["dark"]])
            draw_cursor(out, st["hand"], to_work, dw)

            n += 1
            if time.time() - t0 >= 1:
                fps, n, t0 = n, 0, time.time()
            if debug:
                m, h = st["mouth"], st["hand"]
                txt = (f"{fps} FPS | track {st['tps']} | mouth {m['ratio']:.2f} "
                       f"{'OPEN' if m['open'] else 'closed'} | hand {h['mode']} {h['fingers']}")
                cv2.putText(out, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            show = cv2.resize(out, (SW, SH), interpolation=cv2.INTER_LINEAR)
            cv2.imshow(WINDOW, show)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            elif k == ord("d"):
                debug = not debug
            elif k == ord("b"):
                settings["dark"] = (settings["dark"] + 1) % len(DARK_LEVELS)
            elif k == ord("c"):
                fog.clear()
            elif k == ord("s"):
                os.makedirs("screenshots", exist_ok=True)
                cv2.imwrite(datetime.now().strftime("screenshots/fog_%Y%m%d_%H%M%S.png"), show)
            elif k == ord("["):
                settings["pen"] = max(1, settings["pen"] - 1)
            elif k == ord("]"):
                settings["pen"] = min(8, settings["pen"] + 1)
            elif k == ord("-"):
                settings["intensity"] = max(0.2, settings["intensity"] - 0.1)
            elif k == ord("="):
                settings["intensity"] = min(1.0, settings["intensity"] + 0.1)
    finally:
        tracker.stop()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()