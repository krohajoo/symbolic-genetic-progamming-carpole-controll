import numpy as np
from sampler import MonteCarloSampler


class Criterion:
    """Tolerance criterion for successful stabilization.

    The angular tolerances are provided in degrees and converted to radians.
    A trajectory is considered settled only if all tolerances are satisfied
    continuously for the specified dwell time.
    """
    def __init__(self, theta_tol_deg=5.0, theta_dot_tol_deg_s=20.0,
                 x_tol=0.1, x_dot_tol=0.1, dwell_time=4.0):
        self.theta_tol = np.deg2rad(theta_tol_deg)
        self.theta_dot_tol = np.deg2rad(theta_dot_tol_deg_s)
        self.x_tol = float(x_tol)
        self.x_dot_tol = float(x_dot_tol)
        self.dwell_time = float(dwell_time)


class Evaluator:
    """Monte Carlo evaluator for closed-loop cart-pole simulations.

    The evaluator samples initial states, runs one simulation episode per
    sample, and computes success flags, settling times, state costs, control
    costs, and failure reasons.
    """
    def __init__(self, env, criterion, sampler=None, Q=None, R=None, x_limit=2.4, theta_fail_deg=None, seed=42):
        self.rng = np.random.default_rng(seed)

        self.env = env
        self.criterion = criterion

        self.x_limit = float(x_limit)
        self.theta_fail = None if theta_fail_deg is None else float(np.deg2rad(theta_fail_deg))

        self.Q = np.eye(4, dtype=float) if Q is None else np.asarray(Q, float)
        self.R = np.array([[1.0]], dtype=float) if R is None else np.asarray(R, float)

        self.sampler = MonteCarloSampler() if sampler is None else sampler

    def run(self, T=20.0, N=100, label="sample"):
        """Run N sampled simulation episodes over a horizon of T seconds.

        Returns a list containing one result block with the given label and
        all episode-level metrics.
        """
        S0 = self.sampler(self.rng, N)

        episodes = []
        for j in range(N):
            s0 = np.asarray(S0[j], float)

            self.env.reset(s0)
            hist, u_hist = self.env.run(T=T)

            metrics = self._evaluate_episode(hist, u_hist, dt=self.env.dt)

            episodes.append({
                "theta_level_deg": label,
                "ep": int(j),
                "x0": float(s0[0]),
                "x_dot0": float(s0[1]),
                "theta0": float(s0[2]),
                "theta_dot0": float(s0[3]),
                **metrics
            })

        return [{"theta_deg": label, "episodes": episodes}]

    def _evaluate_episode(self, hist, u_hist, dt):
        hist = np.asarray(hist, float)
        u_hist = np.asarray(u_hist, float)

        if hist.size == 0 or not np.all(np.isfinite(hist)) or not np.all(np.isfinite(u_hist)):
            return {
                "success": False,
                "t_settle": None,
                "J_state": float("inf"),
                "J_u": float("inf"),
                "fail_reason": "nan_or_empty",
                "max_abs_x": float("inf"),
                "max_abs_theta": float("inf"),
            }

        success, t_settle, fail_reason = self._success_time_reason(dt, hist)
        J_state = self._state_performance(dt, hist)
        J_u = self._control_effort(dt, u_hist)

        x, x_dot, th, th_dot = hist.T
        th = (th + np.pi) % (2.0 * np.pi) - np.pi

        return {
            "success": bool(success),
            "t_settle": None if t_settle is None else float(t_settle),
            "J_state": float(J_state),
            "J_u": float(J_u),
            "fail_reason": fail_reason,
            "max_abs_x": float(np.max(np.abs(x))),
            "max_abs_theta": float(np.max(np.abs(th))),
        }

    def _success_time_reason(self, dt, hist):
        dwell_steps = max(1, int(np.ceil(self.criterion.dwell_time / float(dt))))

        x, x_dot, th, th_dot = hist.T
        th = (th + np.pi) % (2.0 * np.pi) - np.pi

        if np.any(np.abs(x) > self.x_limit):
            return False, None, "track_limit"

        if self.theta_fail is not None and np.any(np.abs(th) > self.theta_fail):
            return False, None, "theta_fail"

        ok = (
            (np.abs(x) <= self.criterion.x_tol) &
            (np.abs(x_dot) <= self.criterion.x_dot_tol) &
            (np.abs(th) <= self.criterion.theta_tol) &
            (np.abs(th_dot) <= self.criterion.theta_dot_tol)
        )

        if len(ok) >= dwell_steps and np.all(ok[-dwell_steps:]):            # stay-in
            t_settle = (len(ok) - dwell_steps) * float(dt)
            return True, t_settle, None

        return False, None, "no_settle"

    def _state_performance(self, dt, hist):
        x = np.asarray(hist, float).copy()
        x[:, 2] = (x[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        return float(dt * np.sum(np.einsum("bi,ij,bj->b", x, self.Q, x)))

    def _control_effort(self, dt, u_hist):
        u = np.asarray(u_hist, float).reshape(-1, 1)
        return float(dt * np.sum(np.einsum("bi,ij,bj->b", u, self.R, u)))