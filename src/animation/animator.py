import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML


class CarPoleAnimator:
    """Animate simulated cart-pole trajectories with Matplotlib."""
    def __init__(self, carpole):
        self.carpole = carpole

    def animate(self, history, dt, interval=100, deg=False, cart_w=0.6, cart_h=0.3,
                bob_r=0.08, x_margin=1.0, y_margin=0.5, y_min_range=10.0):
        """Create an HTML animation from a simulated state trajectory.

        history must contain rows of the form [x, x_dot, theta, theta_dot].
        If deg is true, theta is interpreted in degrees; otherwise in radians.
        """
        
        if history is None or len(history) == 0:
            raise RuntimeError("History is empty. Run the simulation first.")

        S = np.asarray(history, float)
        if S.ndim != 2 or S.shape[1] != 4:
            raise ValueError("history must be array-like with shape (N, 4): [x, x_dot, theta, theta_dot].")

        t = np.arange(S.shape[0], dtype=float) * float(dt)
        x, v, th, om = S.T
        th = th if not deg else th * np.pi / 180.0

        l = float(self.carpole.l)

        theta_phys = np.pi - th
        xb = x + l * np.sin(theta_phys)
        yb = -l * np.cos(theta_phys)

        x_limit = 2.4
        xmin = -x_limit - x_margin - l
        xmax =  x_limit + x_margin + l

        ymin = -l - y_margin - cart_h        
        ymax =  l + y_margin + cart_h        

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.set_aspect("auto", adjustable="box")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(True)

        ax.plot([xmin, xmax], [0, 0])  # ground line

        cart_outline, = ax.plot([], [], lw=2)
        pole_line, = ax.plot([], [], lw=2)
        bob_point, = ax.plot([], [], marker="o", markersize=12, linestyle="None")
        time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes)

        def cart_rect(cx):
            w, h = cart_w, cart_h
            y0 = cart_h / 2.0
            xs = np.array([cx - w/2, cx + w/2, cx + w/2, cx - w/2, cx - w/2])
            ys = np.array([y0 - h,  y0 - h,  y0,      y0,      y0 - h])
            return xs, ys

        def init():
            cart_outline.set_data([], [])
            pole_line.set_data([], [])
            bob_point.set_data([], [])
            time_text.set_text("")
            return cart_outline, pole_line, bob_point, time_text

        def update(i):
            cx = x[i]
            xs, ys = cart_rect(cx)
            cart_outline.set_data(xs, ys)

            px, py = cx, cart_h / 2.0  # pivot at cart top center
            pole_line.set_data([px, xb[i]], [py, yb[i]])

            bob_point.set_data([xb[i]], [yb[i]])
            time_text.set_text(f"t = {t[i]:.2f} s")
            return cart_outline, pole_line, bob_point, time_text

        # Draw ~50 FPS max (adjust as you like)
        step = max(1, int(0.02 / float(dt)))
        frames = range(0, len(t), step)

        ani = FuncAnimation(fig, update, frames=frames, init_func=init, interval=interval, blit=True)
        plt.show()
        return HTML(ani.to_jshtml())