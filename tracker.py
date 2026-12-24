import copy
import math
import threading
import time

import cv2
import mediapipe as mp

from filters import OneEuro

TRACK_W = 640
MOUTH_ON, MOUTH_OFF = 0.28, 0.20
FINGER_ON = [1.5, 1.6, 1.6, 1.4]
FINGER_OFF = [1.15, 1.3, 1.3, 1.2]
SWITCH, PEN_SWITCH, TO_ERASE = 3, 2, 5
HAND_HOLD = 0.2
FINGER_IDS = [(8, 5), (12, 9), (16, 13), (20, 17)]
PALM_IDS = [0, 5, 9, 13, 17]
PINCH_ON, PINCH_OFF = 0.28, 0.45


class Tracker:
    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1, model_complexity=0,
            min_detection_confidence=0.5, min_tracking_confidence=0.4)
        self.face = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mouth = {"visible": False, "open": False, "x": 0.5, "y": 0.5,
                      "size": 0.3, "ratio": 0.0}
        self.hand = {"visible": False, "mode": "none", "tip": (0, 0),
                     "palm": (0, 0), "size": 0.1, "seq": 0, "fingers": [0, 0, 0, 0],
                     "pinch": False, "pinch_pos": (0, 0)}
        self.tps = 0
        self.fx, self.fy = OneEuro(1.0, 15.0), OneEuro(1.0, 15.0)
        self.fingers = [False] * 4
        self.pinch = False
        self.cand, self.cnt, self.last_hand = "none", 0, 0.0
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.pending = None
        self.running = True
        self.snap = self._snapshot()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _snapshot(self):
        return copy.deepcopy({"mouth": self.mouth, "hand": self.hand, "tps": self.tps})

    def submit(self, frame):
        with self.lock:
            self.pending = frame
        self.event.set()

    def get(self):
        with self.lock:
            return self.snap

    def stop(self):
        self.running = False
        self.event.set()
        self.thread.join(timeout=1)

    def _hand(self, rgb, tw, th):
        res = self.hands.process(rgb)
        now = time.time()
        h = self.hand
        if not res.multi_hand_landmarks:
            if now - self.last_hand > HAND_HOLD:
                h["visible"], h["mode"] = False, "none"
                h["pinch"] = self.pinch = False
                self.cand, self.cnt = "none", 0
                self.fx.reset()
                self.fy.reset()
            return
        self.last_hand = now
        lm = res.multi_hand_landmarks[0].landmark

        def d3(a, b):
            return math.sqrt(((a.x - b.x) * tw) ** 2 + ((a.y - b.y) * th) ** 2
                             + ((a.z - b.z) * tw) ** 2)

        for i, (tip, mcp) in enumerate(FINGER_IDS):
            r = d3(lm[0], lm[tip]) / max(d3(lm[0], lm[mcp]), 1e-6)
            if r > FINGER_ON[i]:
                self.fingers[i] = True
            elif r < FINGER_OFF[i]:
                self.fingers[i] = False
        index, middle, ring, pinky = self.fingers

        raw = "idle"
        if index and not middle:
            raw = "point"
        elif index and middle and ring and pinky:
            raw = "erase"
        elif index and middle:
            raw = "hover"

        if raw == self.cand:
            self.cnt += 1
        else:
            self.cand, self.cnt = raw, 1
        need = SWITCH
        if h["mode"] in ("point", "hover") and self.cand in ("point", "hover"):
            need = PEN_SWITCH
        elif h["mode"] == "point" and self.cand == "erase":
            need = TO_ERASE
        if self.cnt >= need and h["mode"] != self.cand:
            h["mode"] = self.cand

        if h["mode"] in ("point", "hover"):
            h["tip"] = (self.fx(lm[8].x, now), self.fy(lm[8].y, now))
        else:
            self.fx.reset()
            self.fy.reset()
            h["tip"] = (lm[8].x, lm[8].y)

        h["palm"] = (sum(lm[i].x for i in PALM_IDS) / 5, sum(lm[i].y for i in PALM_IDS) / 5)
        h["size"] = math.hypot((lm[0].x - lm[9].x) * tw, (lm[0].y - lm[9].y) * th) / tw
        h["fingers"] = [int(f) for f in self.fingers]
        pr = d3(lm[4], lm[8]) / max(d3(lm[0], lm[9]), 1e-6)
        if pr < PINCH_ON:
            self.pinch = True
        elif pr > PINCH_OFF:
            self.pinch = False
        h["pinch"] = self.pinch
        h["pinch_pos"] = ((lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2)
        h["visible"] = True
        h["seq"] += 1

    def _face(self, rgb, tw, th):
        res = self.face.process(rgb)
        m = self.mouth
        if not res.multi_face_landmarks:
            m["visible"], m["open"] = False, False
            return
        lm = res.multi_face_landmarks[0].landmark

        def d2(a, b):
            return math.hypot((a.x - b.x) * tw, (a.y - b.y) * th)

        ratio = d2(lm[13], lm[14]) / max(d2(lm[61], lm[291]), 1e-6)
        m["ratio"] = ratio
        if not m["open"] and ratio > MOUTH_ON:
            m["open"] = True
        elif m["open"] and ratio < MOUTH_OFF:
            m["open"] = False
        m["visible"] = True
        m["x"] = (lm[13].x + lm[14].x) / 2
        m["y"] = (lm[13].y + lm[14].y) / 2
        m["size"] = abs(lm[454].x - lm[234].x)

    def _loop(self):
        n, count, t0 = 0, 0, time.time()
        while self.running:
            if not self.event.wait(0.1):
                continue
            self.event.clear()
            with self.lock:
                frame, self.pending = self.pending, None
            if frame is None:
                continue
            h, w = frame.shape[:2]
            tw = min(TRACK_W, w)
            th = int(round(tw * h / w))
            small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self._hand(rgb, tw, th)
            n += 1
            if n % 2 == 0:
                self._face(rgb, tw, th)
            count += 1
            if time.time() - t0 >= 1:
                self.tps, count, t0 = count, 0, time.time()
            snap = self._snapshot()
            with self.lock:
                self.snap = snap