import numpy as np
from .controller import GeneticProgrammController


class FitnessBase:
    """Base class for simulation-based controller fitness functions.

    The sampled initial states are fixed at construction time so that all
    evaluated controllers are tested on the same episodes. Fitness is defined
    as the negative mean episode cost, because the genetic programming loop
    maximizes scores.
    """
    def __init__(self, env, sampler, T=15.0, N=50, seed=42, nan_penalty=1000.0):
        self.env = env
        self.sampler = sampler
        self.T = float(T)
        self.N = int(N)
        self.rng = np.random.default_rng(seed)
        self.nan_penalty = float(nan_penalty)
        self.S0_fixed = np.asarray(self.sampler(self.rng, self.N), float)

    def episode_cost(self, hist, u_hist):
        raise NotImplementedError

    def score_controller(self, controller):
        self.env.set_controller(controller)

        Js = []
        for s0 in self.S0_fixed:
            self.env.reset(s0)
            hist, u_hist = self.env.run(T=self.T)
            Js.append(self.episode_cost(hist, u_hist))

        return -float(np.mean(Js))

    def evaluate(self, individual):
        controller = GeneticProgrammController(individual, u_max=self.env.u_max)
        return self.score_controller(controller)


class QuadraticTrajectoryFitness(FitnessBase):
    """Trajectory cost with quadratic penalties on state deviations.

    The pole angle is wrapped to [-pi, pi) before evaluating the cost.
    Invalid or empty trajectories receive the configured nan_penalty.
    """
    def episode_cost(self, hist, u_hist):
        hist = np.asarray(hist, float)
        u_hist = np.asarray(u_hist, float)

        if hist.size == 0 or not np.all(np.isfinite(hist)) or not np.all(np.isfinite(u_hist)):
            return self.nan_penalty

        x, x_dot, th, th_dot = hist.T
        th = (th + np.pi) % (2.0 * np.pi) - np.pi

        return float(self.env.dt * np.sum(
            0.1 * x**2
            + 0.1 * x_dot**2
            + th**2
            + 0.1 * th_dot**2
        ))


class TrackLimitFitness(FitnessBase):
    """Trajectory cost emphasizing cart track-limit avoidance.

    The cart-position penalty grows with a high even power, making states near
    the track boundary disproportionately expensive. Early termination is
    penalized by extending the last observed stage cost over the missing
    horizon.
    """
    def episode_cost(self, hist, u_hist):
        hist = np.asarray(hist, float)
        u_hist = np.asarray(u_hist, float)

        if hist.size == 0 or not np.all(np.isfinite(hist)) or not np.all(np.isfinite(u_hist)):
            return self.nan_penalty

        z = hist.copy()
        z[:, 2] = (z[:, 2] + np.pi) % (2.0 * np.pi) - np.pi

        x = z[:, 0]
        x_dot = z[:, 1]
        th = z[:, 2]
        th_dot = z[:, 3]

        x_limit = 2.4
        x_dot_ref = 6.605784
        theta_ref = np.deg2rad(50.0)
        theta_dot_ref = np.deg2rad(50.0)
        u_ref = 10.0

        p_x = 8

        u = np.asarray(u_hist, float)

        x_cost = np.abs(x / x_limit) ** (2 * p_x)
        x_dot_cost = (x_dot / x_dot_ref) ** 2
        theta_cost = (th / theta_ref) ** 2
        theta_dot_cost = (th_dot / theta_dot_ref) ** 2
        u_cost = 0.01 * (u / u_ref) ** 2

        stage = (
            x_cost
            + 0.1 * x_dot_cost
            + theta_cost
            + 0.1 * theta_dot_cost
            + u_cost
        )

        cost = self.env.dt * np.sum(stage)

        expected_steps = int(self.T / self.env.dt)
        missing = expected_steps - len(hist)

        if missing > 0:
            last_x = x[-1]
            last_x_dot = x_dot[-1]
            last_th = th[-1]
            last_th_dot = th_dot[-1]
            last_u = u[-1] if len(u) else u_ref

            tail_stage = (
                np.abs(last_x / x_limit) ** (2 * p_x)
                + 0.1 * (last_x_dot / x_dot_ref) ** 2
                + (last_th / theta_ref) ** 2
                + 0.1 * (last_th_dot / theta_dot_ref) ** 2
                + 0.01 * (last_u / u_ref) ** 2
            )

            cost += self.env.dt * missing * tail_stage

        return float(cost)