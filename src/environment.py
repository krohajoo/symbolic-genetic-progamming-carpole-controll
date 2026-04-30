import numpy as np
from integrator import RK4Integrator, EulerIntegrator


class CarPole:
    """Physical parameters of the cart-pole system.

    Parameters
    ----------
    M : float
        Cart mass.
    m : float
        Pole mass.
    l : float
        Pole length.
    g : float
        Gravitational acceleration.
    b : float
        Linear damping coefficient of the cart.
    """
    def __init__(self, M=1.0, m=0.1, l=0.5, g=9.8, b=0.05):
        self.M = M
        self.m = m
        self.l = l
        self.g = g
        self.b = b


class CarPoleEnvironment:
    """Controlled simulation environment for a cart-pole system.

    The state is represented as ``[x, x_dot, theta, theta_dot]``.
    Control inputs are saturated to ``[-u_max, u_max]``. The simulation
    terminates when ``abs(x) > x_limit``.
    """
    def __init__(self, carpole, integrator, controller=None, u_max=10.0, x_limit=2.4):
        self.carpole = carpole
        self.integrator = integrator
        self.controller = controller

        self.u_max = float(u_max)
        self.x_limit = float(x_limit)

        self._s = None
        self.done = False

    @property
    def s(self):
        return self._s

    @property
    def dt(self):
        return float(self.integrator.dt)

    def set_controller(self, controller):
        self.controller = controller

    def set_integrator(self, integrator):
        self.integrator = integrator

    def reset(self, s0):
        self._s = np.asarray(s0, float).copy()
        self.done = False
        th0 = (float(self._s[2]) + np.pi) % (2.0 * np.pi) - np.pi
        self._theta0_abs = abs(th0)
        return self._s


    def _wrap_theta(self, theta):
        return (theta + np.pi) % (2.0 * np.pi) - np.pi

    def _u(self, s):
        if self.controller is None:
            raise RuntimeError("CarPoleEnvironment: controller is None. Call set_controller(controller) first.")

        s_ctrl = np.asarray(s, float).copy()
        s_ctrl[2] = self._wrap_theta(float(s_ctrl[2]))
        u = float(self.controller(s_ctrl))
        return float(np.clip(u, -self.u_max, self.u_max))

    def state_derivative(self, s):
        """Return the continuous-time derivative for state ``s``.

        The returned vector is ``[x_dot, x_ddot, theta_dot, theta_ddot]``.
        """
        u = self._u(s)

        x, x_dot, theta, theta_dot = map(float, s)
        M = float(self.carpole.M)
        m = float(self.carpole.m)
        l = float(self.carpole.l)
        g = float(self.carpole.g)
        b = float(self.carpole.b)

        s_dot = np.zeros(4, dtype=float)

        s_dot[0] = x_dot
        s_dot[1] = (u - b * x_dot + m * np.sin(theta) * (g * np.cos(theta) - l * theta_dot**2)) / (M + m * np.sin(theta)**2)
        s_dot[2] = theta_dot
        s_dot[3] = (s_dot[1] * np.cos(theta) + g * np.sin(theta)) / l

        return s_dot

    def step(self):
        """Advance the simulation by one integration step."""
        if self.done:
            return self._s
        if self._s is None:
            raise RuntimeError("CarPoleEnvironment: call reset(s0) before step().")

        self._s = self.integrator(self._s, self.state_derivative)

        if abs(float(self._s[0])) > self.x_limit:
            self.done = True
            return self._s

        return self._s

    def run(self, T=10.0):
        """Run the simulation for at most ``T`` seconds.

        Returns
        -------
        tuple of numpy.ndarray
            State trajectory and applied control inputs.
        """
        if self._s is None:
            raise RuntimeError("CarPoleEnvironment: call reset(s0) before run().")

        num_steps = int(float(T) / self.dt)
        hist, u_hist = [], []

        for _ in range(num_steps):
            u = self._u(self._s)
            u_hist.append(u)

            self.step()
            hist.append(self._s.copy())

            if self.done:
                break

        return np.asarray(hist, float), np.asarray(u_hist, float)