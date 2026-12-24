import os
import random
import time
import wave

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

SR = 44100
DIR = "sounds"


def _shape(noise, curve):
    """Filter noise in the frequency domain (circular, so loops are seamless)."""
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(noise), 1 / SR)
    return np.fft.irfft(spec * curve(freqs), len(noise))


def _g(f, c, w):
    return np.exp(-0.5 * ((f - c) / w) ** 2)


def _breath(seed, dur):
    """Voiceless 'haaah': airflow through an open mouth with 'ah' resonances."""
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    curve = lambda f: (_g(f, 700, 220) + 0.8 * _g(f, 1150, 300) + 0.45 * _g(f, 2500, 600)
                       + 0.25 * _g(f, 4200, 1200)) * np.clip(f / 150, 0, 1)
    x = _shape(rng.standard_normal(n), curve)
    t = np.linspace(0, 1, n)
    slow = _shape(rng.standard_normal(n), lambda f: _g(f, 0, 7))
    slow /= np.max(np.abs(slow))
    env = np.minimum(1, t / 0.15) ** 1.5 * np.minimum(1, (1 - t) / 0.5) ** 1.8
    x = x * env * (1 + 0.25 * slow)
    return 0.85 * x / np.max(np.abs(x))


def _rub(seed, dur, lo, hi, rate, sq_f, sq_amt):
    """Skin on glass: filtered rub noise + sparse squeaks. Loops seamlessly."""
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n) / SR
    mid, wid = (lo + hi) / 2, (hi - lo) / 3
    rub = _shape(rng.standard_normal(n), lambda f: _g(f, mid, wid) * np.clip(f / 200, 0, 1))
    rub /= np.max(np.abs(rub))
    mod = _shape(rng.standard_normal(n), lambda f: _g(f, rate, rate * 0.6))
    mod = (mod - mod.min()) / (mod.max() - mod.min())
    gate = _shape(rng.standard_normal(n), lambda f: _g(f, 2.5, 1.5))
    gate = np.clip((gate - 0.6 * gate.std()) / gate.std(), 0, 1)
    f0 = round(sq_f * dur) / dur
    k = round(5 * dur) / dur
    sq = np.sin(2 * np.pi * f0 * t + 6 * np.sin(2 * np.pi * k * t)) * gate ** 1.5
    x = rub * (0.35 + 0.65 * mod) + sq_amt * sq
    return 0.8 * x / np.max(np.abs(x))


def _save(name, x):
    data = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(os.path.join(DIR, name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def ensure_sounds():
    os.makedirs(DIR, exist_ok=True)
    jobs = {
        "breath1.wav": lambda: _breath(1, 1.7),
        "breath2.wav": lambda: _breath(2, 1.4),
        "wipe.wav": lambda: _rub(3, 2.0, 400, 3500, 1.5, 1700, 0.25),
        "write.wav": lambda: _rub(4, 1.7, 1500, 6500, 3.5, 3300, 0.45),
    }
    for name, make in jobs.items():
        if not os.path.exists(os.path.join(DIR, name)):
            _save(name, make())


class Sounds:
    def __init__(self):
        ensure_sounds()
        pygame.mixer.init(frequency=SR, size=-16, channels=1, buffer=512)
        pygame.mixer.set_num_channels(8)
        pygame.mixer.set_reserved(3)
        load = lambda n: pygame.mixer.Sound(os.path.join(DIR, n))
        self.breaths = [load("breath1.wav"), load("breath2.wav")]
        self.ch_breath, self.ch_wipe, self.ch_write = (pygame.mixer.Channel(i) for i in range(3))
        self.ch_wipe.play(load("wipe.wav"), loops=-1)
        self.ch_write.play(load("write.wav"), loops=-1)
        self.ch_wipe.set_volume(0)
        self.ch_write.set_volume(0)
        self.v_wipe = self.v_write = 0.0
        self.was_open = False
        self.last_breath = 0.0
        self.muted = False

    def toggle_mute(self):
        self.muted = not self.muted
        if self.muted:
            self.ch_breath.stop()
        return self.muted

    def update(self, mouth_open, write_lvl, wipe_lvl):
        now = time.time()
        if mouth_open and not self.was_open and now - self.last_breath > 1.0 and not self.muted:
            self.ch_breath.play(random.choice(self.breaths))
            self.ch_breath.set_volume(0.9)
            self.last_breath = now
        if not mouth_open and self.was_open:
            self.ch_breath.fadeout(300)
        self.was_open = mouth_open

        self.v_wipe += (wipe_lvl - self.v_wipe) * (0.4 if wipe_lvl > self.v_wipe else 0.15)
        self.v_write += (write_lvl - self.v_write) * (0.4 if write_lvl > self.v_write else 0.15)
        on = 0.0 if self.muted else 1.0
        self.ch_wipe.set_volume(self.v_wipe * 0.9 * on)
        self.ch_write.set_volume(self.v_write * 0.8 * on)

    def stop(self):
        pygame.mixer.quit()