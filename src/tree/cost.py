import numpy as np


class QuadraticCost:
    def __init__(self, Q=None, R=None):
        self.Q = np.eye(4, dtype=float) if Q is None else np.asarray(Q, float)
        self.R = np.array([[1.0]], dtype=float) if R is None else np.asarray(R, float)

    def __call__(self, hist, u_hist, dt):
        x = np.asarray(hist, float)
        u = np.asarray(u_hist, float).reshape(-1, 1)

        x[:, 2] = (x[:, 2] + np.pi) % (2.0 * np.pi) - np.pi

        Jx = float(dt * np.sum(np.einsum("bi,ij,bj->b", x, self.Q, x)))
        Ju = float(dt * np.sum(np.einsum("bi,ij,bj->b", u, self.R, u)))
        return float(Jx + Ju)