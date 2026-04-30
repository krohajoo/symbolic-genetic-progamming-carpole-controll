class EulerIntegrator:
    def __init__(self, dt=0.01):
        self._dt = dt

    def __call__(self, s, f):
        return s + self._dt * f(s)

    @property
    def dt(self):
        return self._dt


class RK4Integrator:
    def __init__(self, dt=0.01):
        self._dt = dt

    def __call__(self, s, f):
        dt = self._dt
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    @property
    def dt(self):
        return self._dt


class CarPole:
    def __init__(self, M=10.0, m=1.0, l=1.0, g=9.81):
        self.M = M
        self.m = m
        self.l = l
        self.g = g