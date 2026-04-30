import numpy as np


class MonteCarloSampler:
    """Sample initial cart-pole states from symmetric uniform ranges.

    The angular ranges theta and theta_dot are specified in degrees and
    converted to radians in the returned state vectors. The returned states
    have the form [x, x_dot, theta, theta_dot].
    """
    def __init__(self, theta=5.0, theta_dot=50.0, x=0.0, x_dot=0.0):
        self.theta = float(theta)
        self.theta_dot = float(theta_dot)
        self.x = float(x)
        self.x_dot = float(x_dot)

    def __call__(self, rng, n, theta=None, theta_dot=None, x=None, x_dot=None):
        theta = self.theta if theta is None else float(theta)
        theta_dot = self.theta_dot if theta_dot is None else float(theta_dot)
        x = self.x if x is None else float(x)
        x_dot = self.x_dot if x_dot is None else float(x_dot)

        th = np.deg2rad(rng.uniform(-theta, theta, size=n))
        om = np.deg2rad(rng.uniform(-theta_dot, theta_dot, size=n))
        xx = rng.uniform(-x, x, size=n) if x > 0 else np.zeros(n)
        vv = rng.uniform(-x_dot, x_dot, size=n) if x_dot > 0 else np.zeros(n)
        return np.stack([xx, vv, th, om], axis=1)
    

class BandMonteCarloSampler:
    """Sample initial cart-pole states from an angular magnitude band.

    The initial pole angle is sampled with an absolute value between
    theta_low and theta_high degrees. If both_signs is true, the sign of the
    angle is sampled uniformly. Returned states have the form
    [x, x_dot, theta, theta_dot].
    """
    def __init__(self, theta_low=45.0, theta_high=50.0, theta_dot=50.0, x=0.0, x_dot=0.0, both_signs=True):
        self.theta_low = float(theta_low)
        self.theta_high = float(theta_high)
        self.theta_dot = float(theta_dot)
        self.x = float(x)
        self.x_dot = float(x_dot)
        self.both_signs = bool(both_signs)

    def __call__(self, rng, n, theta=None, theta_dot=None, x=None, x_dot=None):
        theta_high = self.theta_high if theta is None else float(theta)
        theta_low = self.theta_low
        theta_dot = self.theta_dot if theta_dot is None else float(theta_dot)
        x = self.x if x is None else float(x)
        x_dot = self.x_dot if x_dot is None else float(x_dot)

        if theta_low < 0:
            raise ValueError("theta_low must be >= 0.")
        if theta_high < theta_low:
            raise ValueError("theta_high must be >= theta_low.")

        th_abs = rng.uniform(theta_low, theta_high, size=n)

        if self.both_signs:
            signs = rng.choice(np.array([-1.0, 1.0]), size=n)
            th = np.deg2rad(signs * th_abs)
        else:
            th = np.deg2rad(th_abs)

        om = np.deg2rad(rng.uniform(-theta_dot, theta_dot, size=n))
        xx = rng.uniform(-x, x, size=n) if x > 0 else np.zeros(n)
        vv = rng.uniform(-x_dot, x_dot, size=n) if x_dot > 0 else np.zeros(n)

        return np.stack([xx, vv, th, om], axis=1)


class Criterion:
    def __init__(self, theta_tol_deg=5.0, theta_dot_tol_deg_s=20.0, x_tol=0.1, x_dot_tol=0.1, dwell_time=4.0):
        self.theta_tol = np.deg2rad(theta_tol_deg)
        self.theta_dot_tol = np.deg2rad(theta_dot_tol_deg_s)
        self.x_tol = float(x_tol)
        self.x_dot_tol = float(x_dot_tol)
        self.dwell_time = float(dwell_time)
    
