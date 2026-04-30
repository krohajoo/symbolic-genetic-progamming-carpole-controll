from utils import deg_to_rad
from scipy.linalg import solve_continuous_are
import numpy as np


def brysonRQ(x_max=10.0, x_dot_max=10.0, theta_max_deg=12.0, theta_dot_max_deg=360.0, u_max=10.0):
    """Return Q and R weights using Bryson-style inverse-square scaling."""
    Q = np.diag([
        1.0 / x_max**2,
        1.0 / x_dot_max**2,
        1.0 / deg_to_rad(theta_max_deg)**2,
        1.0 / deg_to_rad(theta_dot_max_deg)**2,
    ])
    R = np.array([[1.0 / u_max**2]])
    return Q, R


def iRQ(u_max=10.0, *_):
    """Return identity state weights and inverse-square input weighting."""
    return np.eye(4), np.array([[1.0 / u_max**2]])


class StateFeedbackControllerLQR:
    """Continuous-time LQR state-feedback controller for the linearized cart-pole.

    The feedback gain is computed from the continuous algebraic Riccati
    equation. Calling the controller returns the scalar input -K s.
    """
    def __init__(self, carpole, Q, R, u_max=10.0):
        self.carpole = carpole
        self.u_max = float(u_max)

        self.Q = np.asarray(Q, float)
        self.R = np.asarray(R, float)

        self.A = self._init_A()
        self.B = self._init_B()

        self.P, self.K = self._init_K()

    def _init_K(self):
        A, B, Q, R = self.A, self.B, self.Q, self.R

        if B.ndim == 1:
            B = B.reshape(-1, 1)
            self.B = B

        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
        return P, K

    def _init_A(self):
        A = np.array([
            [0, 1, 0, 0],
            [0, -self.carpole.b / self.carpole.M, self.carpole.m * self.carpole.g / self.carpole.M, 0],
            [0, 0, 0, 1],
            [0, -self.carpole.b / (self.carpole.l * self.carpole.M),
             ((self.carpole.M + self.carpole.m) * self.carpole.g) / (self.carpole.l * self.carpole.M), 0],
        ], float)
        return A

    def _init_B(self):
        return np.array([0, 1.0 / self.carpole.M, 0, 1.0 / (self.carpole.l * self.carpole.M)], float)

    def __call__(self, s):
        s = np.asarray(s, float).reshape(-1)
        return float((-self.K @ s).squeeze())