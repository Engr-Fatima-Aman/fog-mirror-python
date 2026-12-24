import math


class LowPass:
    def __init__(self):
        self.y = None

    def __call__(self, x, a):
        self.y = x if self.y is None else a * x + (1 - a) * self.y
        return self.y


def _alpha(cutoff, dt):
    tau = 1 / (2 * math.pi * cutoff)
    return 1 / (1 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=15.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x, self.dx = LowPass(), LowPass()
        self.t = None
        self.prev = None

    def __call__(self, v, t):
        if self.t is None:
            self.t, self.prev = t, v
            self.x(v, 1)
            self.dx(0, 1)
            return v
        dt = max(t - self.t, 1 / 120)
        ed = self.dx((v - self.prev) / dt, _alpha(self.d_cutoff, dt))
        out = self.x(v, _alpha(self.min_cutoff + self.beta * abs(ed), dt))
        self.t, self.prev = t, v
        return out