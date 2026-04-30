import numpy as np
import matplotlib.pyplot as plt


def plot_carpole_snapshots(history, carpole, dt, n_frames=10,
                          cart_w=0.6, cart_h=0.3, bob_r=0.08,
                          zoom=0.6, track_cart=True, annotate=True):
    """Plot selected cart-pole states as static trajectory snapshots.

    history must contain rows of the form [x, x_dot, theta, theta_dot].
    The angle theta is interpreted in radians.
    """
    S = np.asarray(history, float)
    x, _, th, _ = S.T
    l = float(carpole.l)

    idx = np.linspace(0, len(S)-1, n_frames, dtype=int)

    theta_phys = np.pi - th
    xb = x + l * np.sin(theta_phys)
    yb = -l * np.cos(theta_phys)

    view_w = (l + 0.6*cart_w) / max(1e-9, zoom)
    view_h = (l + 1.2*cart_h) / max(1e-9, zoom)

    fig, axes = plt.subplots(1, n_frames, figsize=(2.3*n_frames, 3.0), sharey=True)
    if n_frames == 1:
        axes = [axes]

    for ax, i in zip(axes, idx):
        cx = x[i]
        t = i * float(dt)

        w, h = cart_w, cart_h
        y0 = cart_h / 2.0
        xs = [cx-w/2, cx+w/2, cx+w/2, cx-w/2, cx-w/2]
        ys = [y0-h,   y0-h,   y0,     y0,     y0-h]
        ax.plot(xs, ys, lw=2)

        px, py = cx, cart_h/2.0
        ax.plot([px, xb[i]], [py, yb[i]], lw=2)
        ax.plot(xb[i], yb[i], "o")

        if track_cart:
            ax.set_xlim(cx - view_w, cx + view_w)
        else:
            ax.set_xlim(-view_w, view_w)
        ax.set_ylim(-view_h, view_h)
        ax.set_aspect("equal")
        ax.axis("off")

        ax.set_title(f"t={t:.2f}s", fontsize=10)
        if annotate:
            ax.text(0.02, 0.02, f"x={cx:+.2f} m\n|x|={abs(cx):.2f} m",
                    transform=ax.transAxes, va="bottom", ha="left", fontsize=9)

    plt.tight_layout()
    return fig
